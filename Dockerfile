# The torch package brings its own CUDA libraries, so no CUDA base image is needed
FROM python:3.12-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
    HF_HOME=/models/huggingface TORCH_HOME=/models/torch

RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install Python deps (cached layer)
COPY backend/requirements.txt backend/constraints.txt ./
RUN pip install --no-cache-dir -r requirements.txt -c constraints.txt && \
    pip install --no-cache-dir --no-deps facenet-pytorch==2.6.0

# Copy application
COPY alembic.ini .
COPY backend/ backend/
COPY frontend/ frontend/

# Uploads are untrusted files, so do not process them as root
RUN useradd --create-home app && \
    mkdir -p /models /tmp/securesight/uploads /tmp/securesight/outputs && \
    chown -R app /models /tmp/securesight
USER app

WORKDIR /app/backend

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
