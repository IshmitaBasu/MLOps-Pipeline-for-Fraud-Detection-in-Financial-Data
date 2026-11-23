FROM python:3.11-slim-bookworm

LABEL org.opencontainers.image.title="Financial fraud research API"
LABEL org.opencontainers.image.description="Local research-only FastAPI serving for the evaluated fraud model"

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# LightGBM requires the OpenMP runtime. No compiler or training toolchain is installed.
RUN apt-get update \
    && apt-get install --yes --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements-serving.txt ./requirements-serving.txt
RUN python -m pip install --upgrade pip \
    && python -m pip install --requirement requirements-serving.txt

RUN groupadd --system --gid 10001 research-api \
    && useradd --system --uid 10001 --gid research-api --create-home research-api \
    && mkdir -p /app/serving_artifacts/research_v1 \
    && chown -R research-api:research-api /app

COPY --chown=research-api:research-api fraud_detection ./fraud_detection
COPY --chown=research-api:research-api stages/15_research_prediction_api.py ./stages/15_research_prediction_api.py

USER research-api

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=10s --start-period=120s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health/ready', timeout=5)"

CMD ["python", "stages/15_research_prediction_api.py", "--mode", "serve", "--host", "0.0.0.0", "--port", "8000"]
