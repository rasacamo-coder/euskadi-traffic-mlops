# Bizkaia CCTV Vision & YOLOv8n Vehicle Counter (`vision-api`)

Microservicio FastAPI independiente para inspección visual bajo demanda con **YOLOv8n ONNX** sobre cámaras públicas de Open Data Euskadi / Bizkaimove, desacoplado del núcleo MLOps de severidad.

## Por qué corre como servicio separado (`:8001`)
- No contamina el entrenamiento ni la latencia de `api` (`:8000`), mantiene las imágenes del núcleo (`api`, `airflow`, `frontend`) libres de `onnxruntime`/`pillow`/`pyproj`, y evita llenar el mapa principal con cientos de marcadores de cámaras.
- Las cámaras con imagen activa corresponden mayoritariamente a `sourceId=2` (Bizkaimove, Bizkaia), por lo que responden únicamente bajo demanda cuando el usuario selecciona una incidencia en el mapa dentro del radio configurado (`2–5 km`).

## Contenido del directorio
- `app.py`: API FastAPI con caché de catálogo en memoria (TTL 6 h, reproyección UTM `EPSG:25830` → `WGS84`) y endpoints:
  - `GET /health`
  - `GET /nearest-analyze?lat=...&lon=...&max_km=3.0&include_images=true`
- `yolo_detector.py`: preprocesado letterbox, NMS en NumPy, decodificación de tensor YOLOv8n ONNX en CPU (`coche`, `moto`, `autobus`, `camion`) y renderizado de cajas con Pillow.
- `camera_cv.py`: métricas ligeras de iluminación/niebla (Sobel + Laplaciano), búsqueda Haversine (`find_nearest_cameras`) y etiquetas legibles.
- `Dockerfile` y `requirements.txt`: imagen aislada con pesos `yolov8n.onnx` pre-descargados.

## Ejecución autónoma
```powershell
docker build -t euskadi-vision-api .
docker run --rm -p 8001:8001 euskadi-vision-api
```
O junto al resto de servicios mediante `docker compose up -d --build`.
