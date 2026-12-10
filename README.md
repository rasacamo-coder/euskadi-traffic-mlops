# 🚦 Euskadi Traffic MLOps

[![CI — Lint, Tests & Docker Validation](https://github.com/rasacamo-coder/euskadi-traffic-mlops/actions/workflows/ci.yml/badge.svg)](https://github.com/rasacamo-coder/euskadi-traffic-mlops/actions/workflows/ci.yml)
[![CD — Build, Smoke Test & Publish Images (GHCR)](https://github.com/rasacamo-coder/euskadi-traffic-mlops/actions/workflows/cd.yml/badge.svg)](https://github.com/rasacamo-coder/euskadi-traffic-mlops/actions/workflows/cd.yml)

Plataforma MLOps *end-to-end* construida sobre datos reales de la **API REST de Tráfico de Open Data Euskadi** (`https://api.euskadi.eus/traffic/v1.0/incidences`) para predecir en tiempo real el **nivel de severidad/afectación vial** (`BAJA`, `MEDIA`, `ALTA`) de incidencias en carreteras del País Vasco.

---

## Criterio Oficial de Severidad (`BAJA` / `MEDIA` / `ALTA`) y Fuentes Verificables

La variable objetivo no es arbitraria: proviene del campo oficial **`incidenceLevel`** publicado por el **Centro de Gestión de Tráfico de Euskadi (CGTE — *Trafikoa*, Departamento de Seguridad del Gobierno Vasco)** junto con Diputaciones Forales y Ayuntamientos, siguiendo la escala estándar de niveles de circulación por colores (Trafikoa / DGT / DATEX II):

| Clase en el modelo | Niveles oficiales (`incidenceLevel`) | Criterio oficial en carretera |
| :---: | :--- | :--- |
| 🟢 **`BAJA`** | `Blanco`, `Verde` *(o puerto `Abierto`)* | Circulación fluida o aviso informativo sin restricciones relevantes (p. ej., avería en arcén u obras señalizadas sin retención). |
| 🟠 **`MEDIA`** | `Amarillo` *(o `Precaución` / `Cadenas`)* | Circulación condicionada o irregular: retenciones puntuales, estrechamiento/corte parcial de carriles o restricciones parciales (p. ej., a vehículos pesados). |
| 🔴 **`ALTA`** | `Rojo`, `Negro` *(o `Cerrado` / `Cortado`)* | Circulación muy difícil, retenciones prolongadas, uso obligatorio de cadenas o **corte total** de la vía por accidente grave o temporal extremo. |

> **¿En qué se basan los operadores del CGTE?** En la sala de control asignan el color combinando señales en tiempo real que no viajan dentro del JSON de `/incidences`: **cámaras de tráfico**, **sensores de aforo/velocidad**, **partes de patrullas de la Ertzaintza** sobre el terreno y **meteorología local (Euskalmet)**. Por eso el modelo base v1 alcanza un techo natural cercano a `ROC-AUC ~0.72–0.74` usando solo la ficha de la incidencia; el **MVP multimodal v2 ya implementado** incorpora flujos (`/meters` + `/flows`), meteorología (`Open-Meteo` / `Euskalmet JWT RS256`) y cámaras (`/cameras` con reproyección UTM `EPSG:25830` + extracción CV ligera en CPU) según el plan en [docs/ROADMAP_V2.md](docs/ROADMAP_V2.md).

**Fuentes oficiales verificables:**
- Portal oficial de Tráfico del Gobierno Vasco (*Trafikoa*): https://www.trafikoa.eus
- Especificación oficial de la API REST de Tráfico (*Open Data Euskadi*): https://opendata.euskadi.eus/api-traffic/?api=traffic
- Criterios oficiales de niveles de circulación por colores (*Dirección General de Tráfico*): https://www.dgt.es/conoce-el-estado-del-trafico/recomendaciones-de-trafico/

---

## Arquitectura del Sistema

```mermaid
flowchart LR
    API["Open Data Euskadi API\n(traffic/v1.0/incidences)"] --> AF["Apache Airflow\n(Ingesta, Training, Monitoring)"]

    subgraph Storage["Almacenamiento (Docker Compose)"]
        MINIO["MinIO (Data Lake S3)\nraw-traffic | mlflow-artifacts | evidently-reports"]
        PG["PostgreSQL 16 (Multi-DB)\ntraffic_dw | mlflow | airflow"]
    end

    AF -->|"JSON crudo diario"| MINIO
    AF -->|"Upsert limpio (dw.*)"| PG
    AF -->|"Walk-Forward CV + 3-Rule Gate"| MLF["MLflow Tracking\n& Model Registry"]
    MLF -->|"Metadatos y métricas"| PG
    MLF -->|"Artefactos y modelos"| MINIO

    MLF -->|"Carga modelo @champion"| FAPI["FastAPI (Serving)\n/predict /predict/batch /reload-model"]
    ST["Streamlit (Frontend)\nSimulador + Mapa + Evidently"] <-->|"HTTP JSON"| FAPI
    FAPI -->|"Logs de inferencia y latencia"| PG

    AF -->|"Data Drift"| EV["Evidently"]
    PG -->|"Referencia vs Actual"| EV
    EV -->|"Reportes HTML"| MINIO
    EV -->|"Métricas temporales"| PG
    PG -->|"Dashboards aprovisionados"| GRAF["Grafana"]

    GH["GitHub Actions (CI/CD)\nRuff + Pytest + Docker + GHCR"] -.->|"Valida y publica"| FAPI
```

### Stack Tecnológico

| Capa | Tecnología | Puerto | Rol en la plataforma |
| :--- | :--- | :---: | :--- |
| **Orquestación** | Apache Airflow 2.10 (`LocalExecutor`) | `8080` | 5 DAGs: ingesta diaria/backfill, enriquecimiento (`@hourly`), entrenamiento severidad, congestión/velocidad (`@weekly`) y drift |
| **Infraestructura** | Docker Compose / Docker Desktop | — | Despliegue reproducible multi-servicio con healthchecks y volúmenes persistentes |
| **Data Lake** | MinIO (S3) | `9000` / `9001` | Buckets `raw-traffic`, `mlflow-artifacts`, `evidently-reports` y `camera-snapshots` |
| **Data Warehouse** | PostgreSQL 16 (Multi-DB) | `5432` | Bases `traffic_dw` (`dw.*` + Feature Store v2, `monitoring.*`), `mlflow` y `airflow` |
| **Entrenamiento** | `scikit-learn` + `onnxruntime` (`YOLOv8n`) | — | Clasificador de severidad (`euskadi-traffic-severity`), regresor de velocidad/congestión (`euskadi-traffic-congestion`) y visión `YOLOv8n` en CPU |
| **Model Tracking** | MLflow Tracking & Model Registry | `5000` | Comparativa de experimentos, versionado en MinIO y promoción automática de `@champion` |
| **Serving** | FastAPI + Uvicorn | `8000` | API REST (`/predict`, `/predict/congestion`, `/predict/congestion/day`, `/meters/active`, `/cameras/nearest`, `/reload-model`) |
| **Frontend** | Streamlit + Plotly | `8501` | Simulador combinado, mapa en tiempo real, **cámaras clicables con cajas YOLOv8n**, **curva 24h de velocidad/congestión** y Evidently |
| **Monitorización** | Evidently + Grafana | `3000` | Detección estadística de *Data Drift* (K-S, Chi-cuadrado) y dashboard aprovisionado como código |
| **CI/CD** | GitHub Actions | — | `ci.yml` (`ruff`, `pytest`, `docker compose config`, build) y `cd.yml` (publicación en GHCR + smoke test) |

---

## Recorrido Visual de la Plataforma

### 1. Frontend Interactivo y Mapa en Tiempo Real (Streamlit)
Consulta incidencias activas de Open Data Euskadi, las puntúa en lote contra FastAPI (`@champion` activo), filtra avisos rutinarios de puertos/vialidad invernal y muestra el mapa de Euskadi junto con la comparativa directa **Oficial vs Predicho** y el visor embebido de reportes HTML de Evidently.

![Streamlit Mapa en Tiempo Real](docs/screenshots/01_streamlit_realtime_map.png)

### 2. Monitorización de Drift y Serving en Producción (Evidently + Grafana)
Dashboard aprovisionado automáticamente conectado a PostgreSQL con estado de *Data Drift*, porcentaje de columnas afectadas, pruebas estadísticas por feature, volumen/distribución de predicciones y latencia de FastAPI en tiempo real.

![Grafana Dashboard de Drift y Serving](docs/screenshots/02_grafana_drift_dashboard.png)

### 3. Tracking de Experimentos y Model Registry (MLflow + MinIO)
Comparativa de candidatos con `cv_f1_macro_mean` (Walk-Forward CV), `f1_macro`, `balanced_accuracy` y `roc_auc_ovr`, versionado de modelos y promoción controlada al alias `@champion`.

![MLflow Experimentos y Modelos](docs/screenshots/03_mlflow_experiments.png)

### 4. Orquestación Automatizada de Pipelines (Apache Airflow)
Cuatro DAGs desacoplados e idempotentes: ingesta diaria/backfill (`@daily`), enriquecimiento multimodal (`04_ingest_multimodal_enrichment`, `@hourly`), entrenamiento y *Quality Gate* (`@weekly`) y vigilancia de drift con Evidently (`@daily`).

![Apache Airflow DAGs](docs/screenshots/04_airflow_dags.png)

### 5. Serving REST e Inferencia en Caliente (FastAPI Swagger)
Documentación OpenAPI 3.1 lista para pruebas individuales, inferencia en lote (`/predict/batch`) y recarga en caliente del nuevo `@champion` (`/reload-model`) sin reiniciar contenedores.

![FastAPI Swagger UI](docs/screenshots/05_fastapi_swagger.png)

---

## Política de Promoción sin Fuga de Datos y Hallazgos Experimentales

El pipeline de entrenamiento ([train.py](src/traffic_mlops/training/train.py) y [evaluate.py](src/traffic_mlops/training/evaluate.py)) aplica una **política automatizada de 3 reglas** para evitar comparaciones injustas o *data leakage* temporal:

1. **Suelo mínimo de calidad (*Quality Floor*):** rechaza automáticamente cualquier candidato con `f1_macro < 0.45` o `balanced_accuracy < 0.45`.
2. **Duelo limpio en datos estrictamente futuros (`zero_leakage_future_holdout`):** si existen `>= 30` incidencias con fecha posterior a `champion.train_end_date` (nunca vistas por ninguno de los dos modelos), evalúa al `@champion` actual y al candidato sobre exactamente esas filas.
3. **Comparación por Walk-Forward CV (`TimeSeriesSplit` de 4 cortes):** si se amplía el histórico el mismo día sin suficientes filas futuras, evita un duelo contaminado comparando `cv_f1_macro_mean`.

### Hallazgo empírico sobre ventana temporal (`11d` vs `45d` vs `365d`)
Al ingerir **1 año completo (`~79.000` registros / `19.279` incidencias etiquetadas de carretera)** y evaluar los modelos sobre datos estrictamente posteriores no vistos:
- **11 días (`v2`, RandomForest):** buena precisión en días muy cercanos (`65.8%`), pero alta variabilidad en tráfico en vivo (`47.0%`).
- **45 días (`v5`, HistGradientBoosting — `@champion`):** equilibrio óptimo entre volumen (`2.724` incidencias) y actualidad estacional → **`65.8%`** en el corte diario no visto y **`59.0%`** en vivo (+12 pp sobre `v2`).
- **365 días (`v6`, RandomForest):** mejor `ROC-AUC` anual (`0.740`), pero degradado en invierno por **concept drift estacional** (`55.3%` diario / `39.8%` en vivo) — bloqueado automáticamente por la Regla 2 del *Quality Gate*.

Por ello, el Data Warehouse conserva todo el histórico anual para monitorización y análisis de drift, mientras que el DAG de reentrenamiento utiliza por defecto una **ventana deslizante de 45 días (`lookback_days=45`)**, que también ganó a la de 60 días en la comparativa A/B descrita abajo.

---

## Estado del Enriquecimiento Multimodal v2 (en lenguaje claro)

| Fuente nueva | ¿Ayuda ya al modelo? | Motivo |
| :--- | :---: | :--- |
| 🌦️ **Clima** (Open-Meteo: temperatura, lluvia, rachas) | **Sí, ligeramente** | Tiene histórico completo (99 % de cobertura). La temperatura es la 3.ª variable más influyente del modelo. |
| 🚦 **Aforos de tráfico** (`/meters` + `/flows`) | Todavía no | Se guardan cada hora desde la puesta en marcha; aún no hay histórico suficiente. |
| 📷 **Cámaras** (`/cameras` + visión en CPU) | Todavía no | La API solo ofrece la foto actual, no un archivo de fotos pasadas. Solo las 60 cámaras de Bizkaimove sirven imagen real hoy. |

**Comparativa A/B justa** (mismos días, mismas incidencias; `cv_f1` = F1-macro medio en Walk-Forward CV de 4 cortes):

| Ventana | Algoritmo | Solo ficha de la incidencia | Ficha + clima | Diferencia |
| :---: | :--- | :---: | :---: | :---: |
| 45 días | HistGradientBoosting | 0.5296 | **0.5482** | +0.0186 |
| 45 días | RandomForest | 0.5603 | **0.5678** | +0.0075 |
| 60 días | HistGradientBoosting | 0.4924 | **0.5017** | +0.0093 |
| 60 días | RandomForest | 0.5091 | **0.5207** | +0.0116 |

### ¿Cómo funciona el módulo de visión (`YOLOv8n` + métricas de luz/niebla)?
[`yolo_detector.py`](src/traffic_mlops/vision/yolo_detector.py) ejecuta **YOLOv8n en formato ONNX (`onnxruntime` en CPU)** para detectar vehículos reales (**coches, motos, autobuses y camiones**, ignorando líneas del asfalto, señales o árboles), mientras [`camera_cv.py`](src/traffic_mlops/vision/camera_cv.py) calcula brillo y visibilidad en la mitad inferior de la calzada. La pestaña **📷 Cámaras YOLO** permite hacer clic directamente sobre cualquier punto del mapa, filtrar solo cámaras con imagen activa y ver las cajas detectadas sobre la foto en directo.

### Predicción de velocidad media y congestión (`euskadi-traffic-congestion`)
Como valor agregado paralelo a la severidad, [`train_congestion.py`](src/traffic_mlops/training/train_congestion.py) entrena un modelo de regresión sobre lecturas reales de sensores de velocidad (`/flows`) y meteorología, evaluado por `MAE` (km/h) y `R²` en Walk-Forward CV:
- En la pestaña **🚦 Velocidad & Congestión** puedes seleccionar cualquier sensor activo en el mapa y ver su **curva de velocidad estimada de 24 horas** comparada contra su velocidad libre (`p90`) y el índice de congestión (`FLUIDO` / `MODERADO` / `CONGESTIONADO`).
- Cuando lanzas una predicción en el **Simulador de Incidencia** cerca de un sensor (`<= 5 km`), FastAPI combina automáticamente ambos modelos y devuelve tanto la **severidad** como la **velocidad/congestión estimada** en ese tramo.

---

## Puesta en Marcha Rápida (Docker Desktop)

1. **Crea `.env` a partir de la plantilla** (si aún no existe):
   ```powershell
   Copy-Item .env.example .env
   ```

2. **Construye y levanta todo el stack:**
   ```powershell
   docker compose up -d --build
   ```

3. **Comprueba que todos los servicios están sanos:**
   ```powershell
   docker compose ps
   ```

### Accesos y Credenciales por Defecto

| Servicio | URL | Usuario / Contraseña |
| :--- | :--- | :--- |
| **Streamlit (Frontend)** | http://localhost:8501 | — |
| **FastAPI (Swagger UI)** | http://localhost:8000/docs | — |
| **MLflow UI** | http://localhost:5000 | — |
| **Apache Airflow UI** | http://localhost:8080 | `admin` / `admin` |
| **MinIO Console (Data Lake)** | http://localhost:9001 | `minioadmin` / `minioadmin` |
| **Grafana (Dashboard Drift)** | http://localhost:3000/d/euskadi-traffic-mlops | `admin` / `admin` |

---

## Flujo End-to-End de la Plataforma

1. **Ingesta histórica (Airflow → MinIO → PostgreSQL):**
   - En Airflow (`http://localhost:8080`), lanza `01_ingest_traffic_euskadi` → **Trigger DAG w/ config** con:
     ```json
     {"backfill_days": 60, "max_pages_per_day": 12, "workers": 4}
     ```
2. **Entrenamiento, Tracking y Registro (Airflow → `scikit-learn` → MLflow + MinIO):**
   - Lanza `02_train_and_register_model` (usa `lookback_days=45` por defecto).
   - Compara `logistic_regression`, `random_forest` y `hist_gradient_boosting` con Walk-Forward CV, aplica la política de 3 reglas, promociona el `@champion` en MLflow y recarga FastAPI vía `/reload-model`.
3. **Serving e Inferencia (FastAPI + Streamlit):**
   - Abre Streamlit (`http://localhost:8501`) para usar el **Simulador**, puntuar **Tráfico en Tiempo Real** en el mapa o inspeccionar los **reportes HTML de Evidently** desde MinIO.
4. **Monitorización de Drift (Evidently + Grafana):**
   - Lanza `03_monitor_data_drift` (con `{"simulate_drift": false}` y opcionalmente `{"simulate_drift": true}` para demos) y visualiza las métricas en Grafana (`http://localhost:3000/d/euskadi-traffic-mlops`).

---

## Desarrollo y Tests en Local

```powershell
pip install -e ".[dev]"
ruff check src tests airflow/dags
pytest --cov=traffic_mlops
```
