# Bilbao Urban Speed & Congestion Forecasting

Módulo extraído del núcleo de `euskadi-traffic-mlops` para desarrollarlo como proyecto independiente enfocado en movilidad urbana de Bilbao.

## Por qué se separó del proyecto principal
- Los 21 sensores activos con lecturas reales de `speedAvg > 0` y `totalVehicles > 0` (`sourceId=5`) cubren únicamente un rectángulo urbano de Bilbao (~2,4 x 3,7 km), cruzando con solo el 6,6 % de las incidencias de carreteras de Euskadi (< 3 km).
- Mezclar velocidades de calles urbanas (~30 km/h) con incidencias de autovías de Euskadi (`A-8`, `AP-8`, `N-1`) introducía ruido conceptual, pero como modelo urbano independiente alcanzó `R2 = 0.68` y `MAE = 4.41 km/h` sobre > 40.000 lecturas reales.

## Qué contiene este directorio
- `train_congestion.py`: ingeniería temporal cíclica (`sin_hour`, `cos_hour`), cálculo de flujo libre (`p90` en train sin fuga temporal), Walk-Forward CV y entrenamiento de regresores (`Ridge`, `RandomForestRegressor`, `HistGradientBoostingRegressor`) en MLflow.
- `dag_05_train_congestion.py`: DAG de Airflow para backfill de `/flows/byDate/{y}/{m}/{d}/byMeter/{id}`, entrenamiento semanal y recarga en serving.

## Cómo retomarlo como proyecto aparte
- Consulta también el historial completo experimental en la rama Git `archive/experimental-vision-and-speed` (incluyendo los endpoints `/meters/active`, `/predict/congestion` y el backfill paralelo en `enrichment_loader.py`).
