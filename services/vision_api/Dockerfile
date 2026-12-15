FROM python:3.11-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    && rm -rf /var/lib/apt/lists/* \
    && mkdir -p /opt/models \
    && curl -fsSL https://huggingface.co/Kalray/yolov8/resolve/main/yolov8n.onnx -o /opt/models/yolov8n.onnx

ENV YOLO_MODEL_PATH=/opt/models/yolov8n.onnx

COPY requirements.txt /app/
RUN pip install --no-cache-dir -r requirements.txt

COPY app.py camera_cv.py yolo_detector.py /app/

EXPOSE 8001

CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8001"]
