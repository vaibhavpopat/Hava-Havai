FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

# Install ffmpeg for browser WebM/MP4 -> 16 kHz mono WAV conversion & Opus voice note packaging
RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app ./app
COPY data ./data
COPY static ./static
COPY templates ./templates
COPY scripts ./scripts
COPY migrations ./migrations

RUN mkdir -p /app/logs /app/data/tts_cache

EXPOSE 8000

# Shell form ensures Railway's injected $PORT is respected while local Docker defaults to 8000
CMD uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000}
