FROM python:3.11-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml README.md /app/
COPY src /app/src

RUN pip install --no-cache-dir ".[api]"

EXPOSE 8000

CMD ["uvicorn", "traffic_mlops.serving.app:app", "--host", "0.0.0.0", "--port", "8000"]
