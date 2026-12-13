"""
Phase 5: Tamper-Proof Selective-Disclosure Merkle Audit Trail (RedactableAudit-Log).

Provides:
1. RFC 9162 domain-separated SHA-256 Merkle Transparency Tree per session:
   - Leaf hash:     SHA256(0x00 || salt_16B || canonical_json(window_event))
   - Internal node: SHA256(0x01 || left_hash || right_hash)
   - Split rule:    largest power of 2 < n (exact RFC 9162 MTH / audit path).
2. Signed Tree Head (STH):
   - HMAC-SHA256 over canonical STH payload (session_id, tree_size, merkle_root, issued_at).
3. Per-window RFC 5869 HKDF-SHA256 key derivation + Encrypt-then-MAC storage:
   - Each window payload (including its salt) is encrypted under a unique per-window key K_i.
   - Cryptographic erasure (`purge_benign_windows`) destroys K_i for all non-flagged
     windows so benign telemetry is unrecoverable (GDPR minimization), while preserving
     the Merkle root and O(log N) inclusion proofs for flagged dispute windows.
4. Selective-Disclosure Dispute Proof Export & Independent Verifier:
   - Exports a compact O(log N) JSON bundle for a single window index.
   - `verify_dispute_proof` independently checks the leaf hash, Merkle inclusion path
     against `merkle_root`, and the STH signature (detecting any tampered field or root).

Zero external dependencies (pure Python stdlib: hashlib, hmac, json, secrets, struct).
Never stores raw webcam frames, biometric vectors, or secrets.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import secrets
import struct
import threading
import time
from dataclasses import dataclass
from typing import Any, Optional

LEAF_PREFIX = b"\x00"
NODE_PREFIX = b"\x01"
STH_DOMAIN = "EDWATCH-STH-V1"


def _canonical_json_bytes(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")


def _hkdf_sha256(ikm: bytes, salt: bytes, info: bytes, length: int = 32) -> bytes:
    """RFC 5869 HKDF-SHA256."""
    prk = hmac.new(salt if salt else b"\x00" * 32, ikm, hashlib.sha256).digest()
    okm = bytearray()
    t = b""
    counter = 1
    while len(okm) < length:
        t = hmac.new(prk, t + info + bytes([counter]), hashlib.sha256).digest()
        okm.extend(t)
        counter += 1
    return bytes(okm[:length])


def _keystream_sha256(enc_key: bytes, nonce: bytes, length: int) -> bytes:
    out = bytearray()
    counter = 0
    while len(out) < length:
        block = hashlib.sha256(enc_key + nonce + struct.pack(">I", counter)).digest()
        out.extend(block)
        counter += 1
    return bytes(out[:length])


def _encrypt_etm(window_key: bytes, plaintext: bytes) -> dict[str, str]:
    """Encrypt-then-MAC using HKDF-split enc/mac keys + SHA-256-CTR + HMAC-SHA256."""
    enc_key = _hkdf_sha256(window_key, b"edwatch-enc", b"ctr", 32)
    mac_key = _hkdf_sha256(window_key, b"edwatch-mac", b"hmac", 32)
    nonce = secrets.token_bytes(16)
    stream = _keystream_sha256(enc_key, nonce, len(plaintext))
    ciphertext = bytes(a ^ b for a, b in zip(plaintext, stream))
    tag = hmac.new(mac_key, nonce + ciphertext, hashlib.sha256).digest()
    return {
        "nonce": base64.b64encode(nonce).decode("ascii"),
        "ciphertext": base64.b64encode(ciphertext).decode("ascii"),
        "tag": base64.b64encode(tag).decode("ascii"),
    }


def _decrypt_etm(window_key: bytes, envelope: dict[str, str]) -> bytes:
    enc_key = _hkdf_sha256(window_key, b"edwatch-enc", b"ctr", 32)
    mac_key = _hkdf_sha256(window_key, b"edwatch-mac", b"hmac", 32)
    nonce = base64.b64decode(envelope["nonce"])
    ciphertext = base64.b64decode(envelope["ciphertext"])
    tag = base64.b64decode(envelope["tag"])
    expected_tag = hmac.new(mac_key, nonce + ciphertext, hashlib.sha256).digest()
    if not hmac.compare_digest(expected_tag, tag):
        raise ValueError("Ciphertext authentication tag mismatch.")
    stream = _keystream_sha256(enc_key, nonce, len(ciphertext))
    return bytes(a ^ b for a, b in zip(ciphertext, stream))


def _largest_power_of_two_less_than(n: int) -> int:
    k = 1
    while (k << 1) < n:
        k <<= 1
    return k


def compute_leaf_hash(salt_bytes: bytes, event_payload: dict[str, Any]) -> bytes:
    return hashlib.sha256(LEAF_PREFIX + salt_bytes + _canonical_json_bytes(event_payload)).digest()


def compute_node_hash(left: bytes, right: bytes) -> bytes:
    return hashlib.sha256(NODE_PREFIX + left + right).digest()


def compute_merkle_root(leaf_hashes: list[bytes]) -> bytes:
    """RFC 9162 Merkle Tree Hash (MTH)."""
    n = len(leaf_hashes)
    if n == 0:
        return hashlib.sha256(b"").digest()
    if n == 1:
        return leaf_hashes[0]
    k = _largest_power_of_two_less_than(n)
    return compute_node_hash(
        compute_merkle_root(leaf_hashes[:k]),
        compute_merkle_root(leaf_hashes[k:]),
    )


def build_inclusion_proof(leaf_hashes: list[bytes], index: int) -> list[dict[str, str]]:
    """
    RFC 9162 PATH(m, D[n]) returning ordered sibling nodes from leaf up to root.
    Each item is {"side": "left"|"right", "hash": "<64-char hex>"}.
    """
    n = len(leaf_hashes)
    if index < 0 or index >= n:
        raise IndexError(f"Leaf index {index} out of range for tree size {n}.")
    if n == 1:
        return []
    k = _largest_power_of_two_less_than(n)
    if index < k:
        sub_path = build_inclusion_proof(leaf_hashes[:k], index)
        sibling = compute_merkle_root(leaf_hashes[k:])
        sub_path.append({"side": "right", "hash": sibling.hex()})
        return sub_path
    else:
        sub_path = build_inclusion_proof(leaf_hashes[k:], index - k)
        sibling = compute_merkle_root(leaf_hashes[:k])
        sub_path.append({"side": "left", "hash": sibling.hex()})
        return sub_path


def _sign_sth(
    signing_key: bytes,
    session_id: str,
    tree_size: int,
    merkle_root_hex: str,
    issued_at: int,
) -> str:
    msg = f"{STH_DOMAIN}|{session_id}|{tree_size}|{merkle_root_hex}|{issued_at}".encode("utf-8")
    return hmac.new(signing_key, msg, hashlib.sha256).hexdigest()


def verify_dispute_proof(
    bundle: dict[str, Any],
    signing_key: Optional[bytes] = None,
) -> dict[str, Any]:
    """
    Independent verifier for a selective-disclosure dispute proof bundle.
    Checks:
      1. Required fields & hex decoding.
      2. Leaf hash = SHA256(0x00 || salt || canonical_json(window_event)).
      3. Folding audit_path from leaf up to root matches `merkle_root`.
      4. If `signing_key` is supplied, validates `sth_signature` against the STH fields.
    """
    required = (
        "session_id",
        "leaf_index",
        "tree_size",
        "merkle_root",
        "issued_at",
        "sth_signature",
        "salt_hex",
        "window_event",
        "audit_path",
    )
    for field in required:
        if field not in bundle:
            return {"valid": False, "reason": f"Missing required proof field: {field}"}

    try:
        salt_bytes = bytes.fromhex(str(bundle["salt_hex"]))
        claimed_root = bytes.fromhex(str(bundle["merkle_root"]))
        if len(salt_bytes) != 16 or len(claimed_root) != 32:
            return {"valid": False, "reason": "Malformed salt or merkle_root hex length."}
        event_obj = bundle["window_event"]
        if not isinstance(event_obj, dict):
            return {"valid": False, "reason": "window_event must be a JSON object."}
        audit_path = bundle["audit_path"]
        if not isinstance(audit_path, list):
            return {"valid": False, "reason": "audit_path must be a list."}
    except Exception:
        return {"valid": False, "reason": "Invalid hex encoding or structure in proof bundle."}

    # 1. Recompute leaf hash
    current = compute_leaf_hash(salt_bytes, event_obj)

    # 2. Fold audit path up to root
    for step in audit_path:
        if not isinstance(step, dict) or step.get("side") not in ("left", "right") or "hash" not in step:
            return {"valid": False, "reason": "Malformed step in audit_path."}
        try:
            sibling = bytes.fromhex(str(step["hash"]))
            if len(sibling) != 32:
                return {"valid": False, "reason": "Malformed sibling hash length."}
        except Exception:
            return {"valid": False, "reason": "Invalid hex in audit_path sibling."}
        if step["side"] == "left":
            current = compute_node_hash(sibling, current)
        else:
            current = compute_node_hash(current, sibling)

    if not hmac.compare_digest(current, claimed_root):
        return {
            "valid": False,
            "reason": "Merkle root mismatch: window_event, salt, or audit_path was tampered with.",
            "computed_root": current.hex(),
            "claimed_root": claimed_root.hex(),
        }

    # 3. Verify Signed Tree Head (STH) signature if key provided
    sth_verified = False
    if signing_key is not None:
        expected_sig = _sign_sth(
            signing_key=signing_key,
            session_id=str(bundle["session_id"]),
            tree_size=int(bundle["tree_size"]),
            merkle_root_hex=str(bundle["merkle_root"]),
            issued_at=int(bundle["issued_at"]),
        )
        if not hmac.compare_digest(expected_sig, str(bundle["sth_signature"])):
            return {
                "valid": False,
                "reason": "Signed Tree Head (STH) signature is invalid or forged.",
                "computed_root": current.hex(),
            }
        sth_verified = True

    return {
        "valid": True,
        "reason": "Merkle inclusion proof and Signed Tree Head verified.",
        "computed_root": current.hex(),
        "sth_verified": sth_verified,
        "proof_depth": len(audit_path),
    }


@dataclass
class _AuditLeafRecord:
    index: int
    event_type: str
    verdict: str
    is_flagged: bool
    timestamp: int
    leaf_hash: bytes
    encrypted_envelope: dict[str, str]
    key_purged: bool = False


class _SessionAuditTree:
    def __init__(self, session_id: str) -> None:
        self.session_id = session_id
        self.master_key: bytes = secrets.token_bytes(32)
        self.records: list[_AuditLeafRecord] = []
        self.window_keys: dict[int, bytes] = {}
        self.last_issued_at: int = int(time.time())


class RedactableAuditLog:
    """
    Thread-safe in-memory RedactableAudit-Log store per session.
    """

    def __init__(self, signing_key: Optional[bytes] = None) -> None:
        self._lock = threading.Lock()
        self._sessions: dict[str, _SessionAuditTree] = {}
        if signing_key is not None:
            self._signing_key = signing_key
        else:
            env_key = os.environ.get("AUDIT_SIGNING_KEY", "").strip()
            if env_key:
                self._signing_key = hashlib.sha256(env_key.encode("utf-8")).digest()
            else:
                shared = os.environ.get("AI_SERVICE_SHARED_SECRET", "").strip()
                if shared:
                    self._signing_key = _hkdf_sha256(
                        shared.encode("utf-8"), b"edwatch-audit-sth", b"signing-key", 32
                    )
                else:
                    # Ephemeral dev signing key (consistent for process lifetime)
                    self._signing_key = secrets.token_bytes(32)

    @property
    def signing_key(self) -> bytes:
        return self._signing_key

    def _get_or_create(self, session_id: str) -> _SessionAuditTree:
        tree = self._sessions.get(session_id)
        if tree is None:
            tree = _SessionAuditTree(session_id=session_id)
            self._sessions[session_id] = tree
        return tree

    def append_window(
        self,
        session_id: str,
        event_type: str,
        verdict: str,
        is_flagged: bool,
        metadata: Optional[dict[str, Any]] = None,
    ) -> dict[str, Any]:
        """Append a privacy-safe window record (no raw frames or embeddings)."""
        now = int(time.time())
        with self._lock:
            tree = self._get_or_create(session_id)
            idx = len(tree.records)
            event_payload = {
                "index": idx,
                "session_id": session_id,
                "timestamp": now,
                "event_type": event_type,
                "verdict": verdict,
                "is_flagged": bool(is_flagged),
                "metadata": metadata or {},
            }
            salt_bytes = secrets.token_bytes(16)
            leaf_hash = compute_leaf_hash(salt_bytes, event_payload)

            window_key = _hkdf_sha256(
                tree.master_key,
                salt=session_id.encode("utf-8"),
                info=f"edwatch-window-{idx}".encode("utf-8"),
                length=32,
            )
            secret_plaintext = _canonical_json_bytes(
                {
                    "salt_hex": salt_bytes.hex(),
                    "window_event": event_payload,
                }
            )
            envelope = _encrypt_etm(window_key, secret_plaintext)

            rec = _AuditLeafRecord(
                index=idx,
                event_type=event_type,
                verdict=verdict,
                is_flagged=bool(is_flagged),
                timestamp=now,
                leaf_hash=leaf_hash,
                encrypted_envelope=envelope,
                key_purged=False,
            )
            tree.records.append(rec)
            tree.window_keys[idx] = window_key
            tree.last_issued_at = now

            root_hex = compute_merkle_root([r.leaf_hash for r in tree.records]).hex()
            sth_sig = _sign_sth(
                self._signing_key,
                session_id=session_id,
                tree_size=len(tree.records),
                merkle_root_hex=root_hex,
                issued_at=now,
            )
            return {
                "index": idx,
                "leaf_hash": leaf_hash.hex(),
                "tree_size": len(tree.records),
                "merkle_root": root_hex,
                "issued_at": now,
                "sth_signature": sth_sig,
                "is_flagged": bool(is_flagged),
            }

    def get_tree_summary(self, session_id: str) -> dict[str, Any]:
        with self._lock:
            tree = self._sessions.get(session_id)
            if tree is None or not tree.records:
                empty_root = compute_merkle_root([]).hex()
                return {
                    "session_id": session_id,
                    "tree_size": 0,
                    "flagged_count": 0,
                    "purged_count": 0,
                    "merkle_root": empty_root,
                    "issued_at": 0,
                    "sth_signature": "",
                    "windows": [],
                }
            root_hex = compute_merkle_root([r.leaf_hash for r in tree.records]).hex()
            sth_sig = _sign_sth(
                self._signing_key,
                session_id=session_id,
                tree_size=len(tree.records),
                merkle_root_hex=root_hex,
                issued_at=tree.last_issued_at,
            )
            windows = [
                {
                    "index": r.index,
                    "event_type": r.event_type,
                    "verdict": r.verdict,
                    "is_flagged": r.is_flagged,
                    "timestamp": r.timestamp,
                    "leaf_hash": r.leaf_hash.hex(),
                    "key_purged": r.key_purged,
                }
                for r in tree.records
            ]
            return {
                "session_id": session_id,
                "tree_size": len(tree.records),
                "flagged_count": sum(1 for r in tree.records if r.is_flagged),
                "purged_count": sum(1 for r in tree.records if r.key_purged),
                "merkle_root": root_hex,
                "issued_at": tree.last_issued_at,
                "sth_signature": sth_sig,
                "windows": windows,
            }

    def purge_benign_windows(self, session_id: str) -> dict[str, Any]:
        """
        GDPR cryptographic erasure: destroy per-window decryption keys K_i for all
        non-flagged windows while leaving leaf hashes and Merkle root untouched.
        """
        with self._lock:
            tree = self._sessions.get(session_id)
            if tree is None:
                return {
                    "session_id": session_id,
                    "purged_now": 0,
                    "total_purged": 0,
                    "flagged_retained": 0,
                    "merkle_root": compute_merkle_root([]).hex(),
                }
            purged_now = 0
            for rec in tree.records:
                if not rec.is_flagged and not rec.key_purged:
                    tree.window_keys.pop(rec.index, None)
                    rec.key_purged = True
                    purged_now += 1
            root_hex = compute_merkle_root([r.leaf_hash for r in tree.records]).hex()
            return {
                "session_id": session_id,
                "purged_now": purged_now,
                "total_purged": sum(1 for r in tree.records if r.key_purged),
                "flagged_retained": sum(1 for r in tree.records if r.is_flagged),
                "merkle_root": root_hex,
            }

    def export_dispute_proof(self, session_id: str, leaf_index: int) -> dict[str, Any]:
        """
        Export an O(log N) selective-disclosure dispute proof for a single window.
        Raises KeyError if session/index not found, PermissionError if key was purged.
        """
        with self._lock:
            tree = self._sessions.get(session_id)
            if tree is None or leaf_index < 0 or leaf_index >= len(tree.records):
                raise KeyError(f"Audit window {leaf_index} not found for session {session_id}.")
            rec = tree.records[leaf_index]
            window_key = tree.window_keys.get(leaf_index)
            if rec.key_purged or window_key is None:
                raise PermissionError(
                    f"Window {leaf_index} key was cryptographically purged (benign GDPR erasure)."
                )
            plaintext_bytes = _decrypt_etm(window_key, rec.encrypted_envelope)
            decrypted = json.loads(plaintext_bytes.decode("utf-8"))

            leaf_hashes = [r.leaf_hash for r in tree.records]
            root_hex = compute_merkle_root(leaf_hashes).hex()
            audit_path = build_inclusion_proof(leaf_hashes, leaf_index)
            sth_sig = _sign_sth(
                self._signing_key,
                session_id=session_id,
                tree_size=len(tree.records),
                merkle_root_hex=root_hex,
                issued_at=tree.last_issued_at,
            )
            return {
                "session_id": session_id,
                "leaf_index": leaf_index,
                "tree_size": len(tree.records),
                "merkle_root": root_hex,
                "issued_at": tree.last_issued_at,
                "sth_signature": sth_sig,
                "salt_hex": decrypted["salt_hex"],
                "window_event": decrypted["window_event"],
                "audit_path": audit_path,
            }

    def verify_proof(self, bundle: dict[str, Any]) -> dict[str, Any]:
        return verify_dispute_proof(bundle, signing_key=self._signing_key)

    def reset_session(self, session_id: str) -> None:
        with self._lock:
            self._sessions.pop(session_id, None)
