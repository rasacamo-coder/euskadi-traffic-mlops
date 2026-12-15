FROM apache/airflow:2.10.3-python3.11

USER airflow

COPY --chown=airflow:root pyproject.toml README.md /opt/airflow/project/
COPY --chown=airflow:root src /opt/airflow/project/src

RUN pip install --no-cache-dir \
    "/opt/airflow/project[monitoring,geo]" \
    "sqlalchemy>=1.4.36,<2.0" \
    "pyOpenSSL>=25.0.0"
