FROM python:3.11-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    && rm -rf /var/lib/apt/lists/* \
    && mkdir -p /opt/models \
    && curl -fsSL https://huggingface.co/Kalray/yolov8/resolve/main/yolov8n.onnx -o /opt/models/yolov8n.onnx

ENV YOLO_MODEL_PATH=/opt/models/yolov8n.onnx

COPY pyproject.toml README.md /app/
COPY src /app/src

RUN pip install --no-cache-dir ".[api]"

EXPOSE 8000

CMD ["uvicorn", "traffic_mlops.serving.app:app", "--host", "0.0.0.0", "--port", "8000"]
