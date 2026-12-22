FROM python:3.12.11-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends libxrender1 libxext6 libgomp1 && rm -rf /var/lib/apt/lists/*
COPY requirements.txt requirements.lock ./
RUN pip install torch==2.14.1+cpu --index-url https://download.pytorch.org/whl/cpu && pip install -r requirements.lock
RUN useradd --create-home --uid 10001 researcher && mkdir -p /data && chown researcher:researcher /data
COPY --chown=researcher:researcher app ./app
USER researcher
ENV ARTIFACT_DIR=/artifacts DATA_DIR=/data TRAINING_HISTORY=/logs/metrics.csv ROOT_PATH=/api
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health')"
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
