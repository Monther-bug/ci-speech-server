# Wav2Vec2 pronunciation-classifier server.
#
# Build:
#   docker build -t ci-speech-server .
#
# Run (model baked into image):
#   docker run --rm -p 8000:8000 ci-speech-server
#
# Run with model mounted at runtime (skip COPY model/ below if you do this):
#   docker run --rm -p 8000:8000 -v $(pwd)/model:/app/model ci-speech-server

FROM python:3.11-slim AS base

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1

RUN apt-get update && apt-get install -y --no-install-recommends \
        libsndfile1 \
        ffmpeg \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# CPU-only torch wheel is much smaller than the default CUDA build.
COPY requirements.txt /app/requirements.txt
RUN pip install --index-url https://download.pytorch.org/whl/cpu torch==2.4.1 \
    && pip install -r /app/requirements.txt

COPY *.py /app/
COPY *.json /app/
COPY model/ /app/model/

EXPOSE 8000

# Single worker on purpose — the model is large (~1.2 GB in RAM) and we
# don't want N copies. Scale horizontally instead of with workers.
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
