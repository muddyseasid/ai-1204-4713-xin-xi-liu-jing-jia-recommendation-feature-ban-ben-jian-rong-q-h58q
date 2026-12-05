FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src \
    AFB_DB_PATH=/app/data/ad_feature_bridge.sqlite3 \
    AFB_POLICY_PATH=/app/configs/feature_policy.json

WORKDIR /app

COPY configs/ ./configs/
COPY sample_data/ ./sample_data/
COPY src/ ./src/
COPY docs/ ./docs/
COPY tests/ ./tests/
COPY README.md pyproject.toml requirements.txt ./

RUN mkdir -p /app/data

EXPOSE 8000

HEALTHCHECK --interval=15s --timeout=5s --retries=3 \
    CMD python3 -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/healthz', timeout=3)" || exit 1

CMD ["python3", "-m", "ad_feature_bridge.server", "--host", "0.0.0.0", "--port", "8000"]
