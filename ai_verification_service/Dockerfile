FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    TF_CPP_MIN_LOG_LEVEL=2 \
    AI_SERVICE_ENV=prod \
    AI_SANDBOX_ENABLED=false

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY ai_verification_service/requirements.txt /app/ai_verification_service/requirements.txt
RUN pip install --no-cache-dir -r /app/ai_verification_service/requirements.txt

COPY ai_verification_service /app/ai_verification_service
COPY proctoring_repos/Faceplugin-Open-Source-Liveness /app/proctoring_repos/Faceplugin-Open-Source-Liveness
COPY proctoring_repos/VijayDayakaran-AI-Proctoring-System /app/proctoring_repos/VijayDayakaran-AI-Proctoring-System
COPY scratch/keras_home /app/scratch/keras_home

EXPOSE 8095

CMD ["uvicorn", "ai_verification_service.app:app", "--host", "0.0.0.0", "--port", "8095"]
