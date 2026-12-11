# Euskadi CCTV Vision & YOLOv8n Vehicle Counter (`vision-api`)

Microservicio FastAPI independiente para inspección visual bajo demanda con **YOLOv8n ONNX** sobre ~247 cámaras activas en **Araba, Bizkaia y Gipuzkoa**, desacoplado del núcleo MLOps de severidad.

## Qué resuelve respecto al catálogo base de Open Data Euskadi
- La API oficial devuelve URLs heredadas (`www.trafikoa.eus` / `www.trafikoa.net`) que hoy devuelven `404` o error SSL; el microservicio las resuelve automáticamente contra `https://apps.trafikoa.euskadi.eus/static/files/tr/camaras/{id}.jpg` (140 cámaras operativas en todo Euskadi).
- Reproyecta UTM `EPSG:25830` → `WGS84`, completa las URLs faltantes de Bizkaimove (`https://www.bizkaimove.eus/camaras/cam{id}.jpg`), incorpora las cámaras activas de Vitoria-Gasteiz (`sourceId=6`) y verifica en paralelo cuáles devuelven imagen real (`active_df`).

## Contenido del directorio
- `app.py`: API FastAPI con caché de catálogo verificada (TTL 6 h) y endpoints:
  - `GET /health`
  - `GET /cameras/active`
  - `GET /cameras/{camera_id}/analyze?include_images=true`
  - `GET /nearest-analyze?lat=...&lon=...&max_km=3.0&include_images=true`
- `yolo_detector.py`: inferencia CPU YOLOv8n ONNX en dos pasadas (imagen completa + enfoque automático sobre el 72 % inferior de la calzada con fusión NMS por clase) y renderizado de cajas con Pillow.
- `camera_cv.py`: telemetría paralela de iluminación/niebla (Sobel + Laplaciano), búsqueda Haversine y etiquetas legibles.
- `Dockerfile` y `requirements.txt`: imagen aislada con pesos `yolov8n.onnx` pre-descargados.

## Ejecución autónoma
```powershell
docker build -t euskadi-vision-api .
docker run --rm -p 8001:8001 euskadi-vision-api
```
O junto al resto de servicios mediante `docker compose up -d --build`.
