# API image: FastAPI + retrieval stack on CPU-only torch. Ollama is not in the image; the
# service calls it over HTTP (on Docker Desktop: the host's Ollama via host.docker.internal).
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HOME=/opt/hf \
    HF_HUB_DISABLE_TELEMETRY=1 \
    ANONYMIZED_TELEMETRY=False \
    TOKENIZERS_PARALLELISM=false

WORKDIR /app

# Dependencies first so code changes do not reinstall them. CPU-only torch keeps the image
# free of multi-GB CUDA libraries.
COPY requirements.txt .
RUN pip install torch==2.2.2 --index-url https://download.pytorch.org/whl/cpu \
 && pip install -r requirements.txt

# Bake the embedding model into the image so the container starts without network access.
ARG EMBEDDING_MODEL=all-MiniLM-L6-v2
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('${EMBEDDING_MODEL}')"
ENV HF_HUB_OFFLINE=1

COPY pmrag ./pmrag
COPY data ./data
COPY eval ./eval

RUN useradd --create-home --uid 10001 appuser && chown -R appuser /opt/hf
USER appuser

EXPOSE 8080
HEALTHCHECK --interval=30s --timeout=5s --start-period=180s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8080/health', timeout=3)"
CMD ["uvicorn", "pmrag.api:app", "--host", "0.0.0.0", "--port", "8080"]
