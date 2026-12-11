# Bizkaia CCTV Vision & YOLOv8n Vehicle Counter

Módulo extraído del núcleo de `euskadi-traffic-mlops` para desarrollarlo como proyecto independiente enfocado en Bizkaia.

## Por qué se separó del proyecto principal
- Las cámaras con imagen real en Open Data Euskadi corresponden únicamente a `sourceId=2` (Bizkaimove, en Bizkaia), sin cobertura en Gipuzkoa ni Araba (solo coincidían geográficamente con el 18,3 % de las incidencias a < 1 km).
- No existe histórico retroactivo de imágenes CCTV en la API para entrenar el modelo principal de severidad.

## Qué contiene este directorio
- `yolo_detector.py`: preprocesado letterbox, NMS puro en NumPy, decodificación de tensor YOLOv8n ONNX (`onnxruntime` en CPU) para clases de vehículos COCO (`coche`, `moto`, `autobus`, `camion`) y renderizado de cajas con Pillow.
- `camera_cv.py`: cálculo de luminosidad, contraste, nitidez/niebla (Sobel + Laplaciano), reproyección/búsqueda espacial (`find_nearest_cameras`) y traducción a etiquetas legibles.

## Cómo retomarlo como proyecto aparte
1. Crea un entorno virtual con `onnxruntime`, `pillow`, `numpy`, `scipy`, `pandas` y `requests`.
2. Descarga `https://huggingface.co/Kalray/yolov8/resolve/main/yolov8n.onnx`.
3. Consulta el historial completo experimental previo en la rama Git `archive/experimental-vision-and-speed`.
