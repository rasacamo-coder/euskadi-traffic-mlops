FROM apache/airflow:2.10.3-python3.11

USER airflow

RUN mkdir -p /opt/airflow/models \
    && curl -fsSL https://huggingface.co/Kalray/yolov8/resolve/main/yolov8n.onnx -o /opt/airflow/models/yolov8n.onnx

ENV YOLO_MODEL_PATH=/opt/airflow/models/yolov8n.onnx

COPY --chown=airflow:root pyproject.toml README.md /opt/airflow/project/
COPY --chown=airflow:root src /opt/airflow/project/src

RUN pip install --no-cache-dir \
    "/opt/airflow/project[monitoring]" \
    "sqlalchemy>=1.4.36,<2.0" \
    "pyOpenSSL>=25.0.0"
