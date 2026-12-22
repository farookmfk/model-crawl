FROM python:3.11-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY server.py downloader.py ./
COPY static/ ./static/

# Download dir is mounted from Synology NAS at runtime
ENV MODEL_CRAWL_HOST=0.0.0.0
ENV MODEL_CRAWL_PORT=8765
ENV MODEL_CRAWL_NO_BROWSER=1

EXPOSE 8765

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD curl -f http://localhost:8765/ || exit 1

CMD ["python", "server.py"]
