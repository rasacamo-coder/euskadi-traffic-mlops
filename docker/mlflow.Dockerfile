FROM python:3.11-slim

WORKDIR /mlflow

RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir \
    "mlflow>=2.16.0,<3.0.0" \
    "sqlalchemy>=1.4.36,<2.1" \
    "psycopg2-binary>=2.9.9" \
    "boto3>=1.34.0"

EXPOSE 5000

CMD ["mlflow", "server", "--host", "0.0.0.0", "--port", "5000"]
