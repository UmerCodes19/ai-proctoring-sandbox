#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"

if [ ! -d ".venv" ]; then
  python3 -m venv .venv
  .venv/bin/python -m pip install --upgrade pip
  .venv/bin/python -m pip install -r ai_verification_service/requirements.txt
fi

.venv/bin/uvicorn ai_verification_service.app:app --host 127.0.0.1 --port 8095 &
PID=$!
trap "kill $PID 2>/dev/null || true" EXIT

for i in $(seq 1 45); do
  if curl -fsS http://127.0.0.1:8095/health >/dev/null 2>&1; then
    break
  fi
  sleep 1
done

echo "AI Proctoring Sandbox running at http://127.0.0.1:8095/"
command -v xdg-open >/dev/null && xdg-open http://127.0.0.1:8095/ || true
command -v open >/dev/null && open http://127.0.0.1:8095/ || true
wait $PID
