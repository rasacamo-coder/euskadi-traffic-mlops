FROM python:3.11-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml README.md /app/
COPY .streamlit /app/.streamlit
COPY src /app/src

RUN pip install --no-cache-dir ".[frontend]"

EXPOSE 8501

CMD ["streamlit", "run", "src/traffic_mlops/frontend/app.py", "--server.port=8501", "--server.address=0.0.0.0", "--server.headless=true", "--client.toolbarMode=minimal"]
