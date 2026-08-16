FROM vllm/vllm-openai:latest

USER root

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    APP_HOME=/app \
    MODEL_ROOT=/runpod-volume/models/MiniMax-H3 \
    MODEL_DIR=/runpod-volume/models/MiniMax-H3/FL2VA \
    MODEL_ID=MiniMaxAI/MiniMax-H3 \
    VLLM_HOST=127.0.0.1 \
    VLLM_PORT=8091 \
    VLLM_BASE_URL=http://127.0.0.1:8091 \
    VLLM_WORKER_MULTIPROC_METHOD=spawn \
    VLLM_OMNI_VIDEO_SYNC_TIMEOUT=1800

RUN apt-get update \
    && apt-get install -y --no-install-recommends curl ffmpeg tini python-is-python3 \
    && ln -sf /usr/bin/python3 /usr/bin/python || true \
    && command -v curl \
    && command -v ffmpeg \
    && command -v ffprobe \
    && command -v tini \
    && rm -rf /var/lib/apt/lists/*

WORKDIR ${APP_HOME}

COPY requirements.txt ./requirements.txt
# The upstream image is PEP 668-managed; install into its existing runtime explicitly.
RUN python3 -m pip install --no-cache-dir --break-system-packages -r requirements.txt \
    && python3 -m pip check

COPY entrypoint.sh ./entrypoint.sh
COPY scripts/prepare_models.sh ./scripts/prepare_models.sh
RUN chmod 0755 ./entrypoint.sh ./scripts/prepare_models.sh

# Application code only; model weights and secrets stay outside the image.
COPY handler.py ./handler.py
COPY src ./src

EXPOSE 8091

ENTRYPOINT ["/usr/bin/tini", "--", "/app/entrypoint.sh"]
