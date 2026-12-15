# Euskadi Traffic MLOps

[![CI — Lint, Tests & Docker Validation](https://github.com/rasacamo-coder/euskadi-traffic-mlops/actions/workflows/ci.yml/badge.svg)](https://github.com/rasacamo-coder/euskadi-traffic-mlops/actions/workflows/ci.yml)
[![CD — Build, Smoke Test & Publish Images (GHCR)](https://github.com/rasacamo-coder/euskadi-traffic-mlops/actions/workflows/cd.yml/badge.svg)](https://github.com/rasacamo-coder/euskadi-traffic-mlops/actions/workflows/cd.yml)

Plataforma MLOps *end-to-end* para el **triaje predictivo de severidad vial** (`BAJA`, `MEDIA`, `ALTA`) sobre incidencias reales publicadas por **Open Data Euskadi**, enriquecida con meteorología horaria provincial de **Open-Meteo**, **explicabilidad local y global (XAI)** en cada predicción y verificación visual *Human-in-the-Loop* bajo demanda con **YOLOv8n** sobre 248 cámaras CCTV activas de Araba, Bizkaia y Gipuzkoa.

![Demostración interactiva de Euskadi Traffic MLOps](docs/screenshots/demo_showcase.gif)

---

## El Problema: Triaje con Información Incompleta y Verificación Visual

Cuando un accidente, avería o fenómeno meteorológico entra en el feed de **Open Data Euskadi**, la ficha inicial suele incluir vía, tipo, causa preliminar y coordenadas, pero con frecuencia **llega sin `incidenceLevel` asignado**. Sin embargo, con solo esos campos tabulares existe un techo físico de predictibilidad: un aviso de accidente en la `A-8` no indica cuántos carriles están cortados.

Para resolverlo sin depender de heurísticas opacas, la plataforma combina tres capas complementarias:

1. **Triaje probabilístico calibrado (`:8000`)**: clasifica el riesgo en `BAJA`, `MEDIA` y `ALTA` usando 18 variables estructurales/temporales + 6 variables meteorológicas horarias de Open-Meteo, sirviendo probabilidades e incertidumbre por caso.
2. **Explicabilidad contrafactual (XAI)**: cada respuesta `POST /predict` calcula contribuciones locales en puntos porcentuales (`pp`) mediante oclusión vectorizada por grupos semánticos de variables, y `GET /model-info` expone la importancia global del `@champion` activo.
3. **Inspección visual desacoplada y archivo `t0` (`:8001` + DAG `04`)**: al seleccionar una incidencia o cámara en el mapa, el microservicio `services/vision_api` consulta la cámara CCTV activa más cercana y ejecuta **YOLOv8n ONNX en dos pasadas** (escena completa + ROI inferior de calzada). Además, el DAG `04_capture_live_snapshots` (cada 10 minutos) detecta avisos imprevistos recién creados, archiva su fotografía inicial (`t0`) y detecciones YOLO en MinIO (`cctv-snapshots`, retención 30d) junto a los conteos en `dw.incidence_snapshots` para comparar en Streamlit **«Captura inicial (t0)» vs «Cámara en directo»**.

---

## Criterio Oficial de Severidad (`BAJA` / `MEDIA` / `ALTA`) y Fuentes Verificables

La variable objetivo deriva del campo oficial **`incidenceLevel`** publicado por el **Centro de Gestión de Tráfico de Euskadi (CGTE — *Trafikoa*, Departamento de Seguridad del Gobierno Vasco)** junto con Diputaciones Forales y Ayuntamientos (escala Trafikoa / DGT / DATEX II):

| Clase | Niveles oficiales (`incidenceLevel`) | Criterio operativo en carretera |
| :---: | :--- | :--- |
| **`BAJA`** | `Blanco`, `Verde` *(o puerto `Abierto`)* | Circulación fluida o aviso informativo sin retenciones relevantes. |
| **`MEDIA`** | `Amarillo` *(o `Precaución` / `Cadenas`)* | Circulación condicionada, retención puntual o corte parcial de carril. |
| **`ALTA`** | `Rojo`, `Negro` *(o `Cerrado` / `Cortado`)* | Retención prolongada, cadenas obligatorias o corte total de la vía. |

**Fuentes oficiales:**
- Portal oficial de Tráfico del Gobierno Vasco (*Trafikoa*): https://www.trafikoa.eus
- Especificación REST de Tráfico (*Open Data Euskadi*): https://opendata.euskadi.eus/api-traffic/?api=traffic
- Criterios oficiales de niveles de circulación (*DGT*): https://www.dgt.es/conoce-el-estado-del-trafico/recomendaciones-de-trafico/
- Archivo y predicción meteorológica horaria (*Open-Meteo*): https://open-meteo.com/

---

## Arquitectura del Sistema

```mermaid
flowchart LR
    API["Open Data Euskadi API (/incidences y /cameras)"] --> AF["Apache Airflow (3 DAGs escalonados UTC)"]
    MET["Open-Meteo API (Clima horario provincial)"] --> AF

    subgraph Storage["Almacenamiento (Docker Compose)"]
        MINIO["MinIO S3 (raw-traffic, mlflow-artifacts, evidently-reports)"]
        PG["PostgreSQL 16 (traffic_dw, mlflow, airflow)"]
    end

    AF -->|"JSON crudo diario"| MINIO
    AF -->|"Upsert limpio + clima horario"| PG
    AF -->|"Walk-Forward CV + Gate 3 reglas"| MLF["MLflow Tracking y Model Registry"]
    MLF -->|"Metadatos"| PG
    MLF -->|"Artefactos"| MINIO

    MLF -->|"Promoción @champion + POST /reload-model"| FAPI["FastAPI Core (:8000) /predict + XAI"]
    VAPI["Vision API YOLOv8n (:8001) 248 cámaras CCTV"] -.->|"Inspección bajo demanda"| ST["Streamlit (:8501) Control Room"]
    ST <-->|"HTTP JSON"| FAPI
    FAPI -->|"Logs de inferencia y latencia"| PG

    AF -->|"Evidently Drift + JSD Predicciones"| EV["Evidently"]
    PG -->|"Ventanas por raw_date + prediction_logs"| EV
    EV -->|"Reportes HTML"| MINIO
    EV -->|"dataset_drift y prediction_drift"| PG
    PG -->|"Dashboard aprovisionado"| GRAF["Grafana (:3000) Embebido en Streamlit"]

    GH["GitHub Actions (CI/CD) Ruff + Pytest + Docker + GHCR"] -.->|"Valida y publica"| FAPI
```

### Stack Tecnológico

| Capa | Tecnología | Puerto | Rol en la plataforma |
| :--- | :--- | :---: | :--- |
| **Orquestación** | Apache Airflow 2.10 (`LocalExecutor`) | `8080` | 4 DAGs UTC: ingesta (`01:00`), *drift* (`02:00`), train (`03:00` dom.) y *snapshots* `t0` (`*/10 * * * *`) |
| **Infraestructura** | Docker Compose | — | 9 contenedores con *healthchecks* dedicados y volúmenes persistentes |
| **Data Lake** | MinIO (S3) | `9000` / `9001` | Buckets `raw-traffic`, `mlflow-artifacts`, `evidently-reports` y `cctv-snapshots` (lifecycle 30d) |
| **Data Warehouse** | PostgreSQL 16 (Multi-DB) | `5432` | Bases `traffic_dw` (`dw.*`, `monitoring.*`), `mlflow` y `airflow` |
| **Entrenamiento** | `scikit-learn` + MLflow | `5000` | Validación *Walk-Forward*, contexto geoespacial OSM (`414.918` tramos) y alias `@champion` |
| **Serving Core** | FastAPI + Uvicorn | `8000` | Inferencia *thread-safe* con clima + OSM (`cKDTree`), XAI y recarga protegida por token |
| **Visión CCTV** | Microservicio `services/vision_api` | `8001` | API independiente con YOLOv8n ONNX (doble pasada con ROI) sobre 248 cámaras activas |
| **Alertas seguras** | `AlertNotifier` (opt-in en `.env`) | — | Push saliente unidireccional vía Telegram (`sendPhoto`) o webhooks Discord/Slack permitidos |
| **Frontend** | Streamlit + Plotly + Grafana iframe | `8501` | UI editorial: `Inicio`, `Mapa en vivo` (DATEX II + OSM + `t0`), `Simulador` y `Monitorización` |
| **Monitorización** | Evidently + Grafana | `3000` | *Data drift* (Wasserstein/JSD por fecha real) + *prediction drift* JSD + HTML en MinIO |
| **CI/CD** | GitHub Actions | — | `ci.yml` (`ruff`, `pytest`, build incl. `vision-api`) y `cd.yml` (GHCR + smoke test) |

---

## Decisiones de Arquitectura (ADRs) y Hallazgos Empíricos

1. **Política de promoción anti-fuga de 3 reglas (`@champion` v14)**:
   - *Regla 1 (Suelo de calidad)*: rechaza candidatos con `f1_macro < 0.45` o `balanced_accuracy < 0.45`.
   - *Regla 2 (Holdout futuro estricto)*: si existen `>= 30` incidencias posteriores a `champion.train_end_date`, enfrenta al campeón y al candidato exactamente sobre esas mismas filas futuras.
   - *Regla 3 (Desempate Walk-Forward)*: sin nuevos días futuros disponibles, compara `cv_f1_macro_mean` (`TimeSeriesSplit` de 4 cortes).
   - *Estado observado en producción (`@champion` v14)*: `cv_f1_macro_mean = 0.583`, `f1_macro = 0.602`, `balanced_accuracy = 0.580`, `roc_auc_ovr = 0.709`, `weather_coverage_pct = 100.0%`.

2. **Benchmark multi-año (`45 días` vs `1 año` vs `3 años`) sobre imprevistos reales**:
   Al ingestar 3 años (`2023-12-11` -> `2026-12-10`) y evaluar todos los modelos sobre exactamente el mismo holdout futuro de **1.303 incidencias imprevistas** ([benchmark_multiyear_unplanned.json](docs/benchmark_multiyear_unplanned.json)):

   | Configuración (`euskadi-traffic-unplanned-multiyear`) | Filas train | `ROC-AUC` | `Balanced Acc` | `F1 Macro` | Recall `ALTA` (`n=29`) |
   | :--- | :---: | :---: | :---: | :---: | :---: |
   | `45d` · `RandomForest` | `1.313` | `0.586` | `0.355` | **`0.351`** | `0.0 %` |
   | `45d` · `HistGradientBoosting` | `1.313` | `0.526` | `0.335` | `0.328` | `0.0 %` |
   | `1 año` · `HistGradientBoosting` | `10.106` | `0.629` | **`0.510`** | `0.316` | **`75.9 %`** |
   | `3 años` · `HistGradientBoosting` + decay `365d` | `22.801` | **`0.637`** | `0.496` | `0.296` | **`75.9 %`** |
   | `3 años` · `RandomForest` + decay `365d` | `22.801` | `0.619` | `0.440` | `0.337` | `44.8 %` |

   *Conclusión*: la ventana deslizante de `45d` captura mejor la taxonomía reciente de etiquetas, mientras que ampliar a `1–3 años` dispara la sensibilidad en episodios graves `ALTA` del `0 %` al `75.9 %`, justificando combinar ambos criterios y exponer la comparativa en la pestaña de monitorización.

3. **Desacoplamiento del microservicio de visión (`services/vision_api`)**:
   Mantener `onnxruntime`, `pyproj` y `Pillow` aislados en el puerto `8001` evita sobrecargar las imágenes de Airflow y FastAPI Core (`:8000`), y permite resolver dinámicamente las URLs vigentes de cámaras en Bizkaia, Araba y Gipuzkoa sin bloquear la inferencia tabular (`< 10 ms` de latencia media en PostgreSQL).

4. **Ventanas temporales reales y *Prediction Drift* en Evidently**:
   El pipeline de monitorización (`src/traffic_mlops/monitoring/drift.py`) separa la referencia histórica frente a la ventana reciente estrictamente por `raw_date` (evitando particiones posicionales artificiales) y calcula `prediction_drift` como la distancia de Jensen-Shannon entre la distribución de severidad de entrenamiento y `monitoring.prediction_logs`.

5. **Enriquecimiento geoespacial OpenStreetMap offline (`414.918` tramos) y colector DT-GV DATEX II**:
   - **OSM offline (`pais-vasco-latest.osm.pbf`, ODbL):** ingestado una sola vez en `dw.osm_road_segments` e indexado en memoria con `cKDTree` (`< 1 ms` por consulta). Sobre la ventana de 45 días (`2.583` filas), alcanza un **`98,1 %` de cobertura** (`70,2 %` con `lanes` informado) y en comparativa A/B controlada elevó el **Holdout F1 Macro de `RandomForest` de `0,5815` a `0,5905`** (`+0,009`) y el **ROC-AUC de `HistGradientBoosting` a `0,7101`** (manteniendo la puerta anti-fuga `@champion v14` activa mientras no supere en CV o holdout futuro estricto).
   - **Colector DT-GV DATEX II (`nap.dgt.es/datex2/dt-gv/...`):** persiste `149` registros activos en `dw.datex2_situations` y enriquece `Mapa en vivo` con `accidentType`, `lengthAffected` y restricciones de carril. Las variables proxy de severidad (`impactOnTraffic`, `delaysType`) se excluyen estrictamente del entrenamiento (`test_osm_and_datex2.py`) para evitar *target leakage*.

6. **Notificaciones salientes seguras por diseño (opt-in):**
   El módulo `src/traffic_mlops/notifications/alerts.py` opera únicamente mediante peticiones HTTPS salientes sin abrir puertos entrantes ni almacenar tokens en el repositorio (`TELEGRAM_BOT_TOKEN`, `TELEGRAM_CHAT_ID` y lista blanca estricta HTTPS de Discord/Slack en `.env`), redacta credenciales en logs ante errores de red y desduplica envíos mediante `notified_at`.

---

## Recorrido Visual de la Plataforma

### 1. Inicio: Hero, KPIs en Tiempo Real y Guía Operativa
Presenta el estado consolidado del almacén PostgreSQL (`131.697` incidencias históricas, `79.200` observaciones meteorológicas, `7.189` predicciones servidas), el `@champion` activo (`v14`), los cuatro pasos de ingeniería y la referencia oficial Trafikoa / XAI.

![Streamlit Inicio](docs/screenshots/01_streamlit_inicio.png)

### 2. Mapa en Vivo: Cámaras, Halos, XAI, DT-GV + OSM y Captura Inicial (`t0`)
Filtra por defecto el ruido de obras recurrentes o puertos, superpone incidencias con halo blanco sobre 248 cámaras CCTV en azul translúcido y muestra el desglose de probabilidades, el contexto físico en vivo (**Detalle oficial DT-GV DATEX II** + **Geometría vía OSM**), los factores clave XAI (`pp`) y las pestañas **«Captura inicial (t0)» vs «Cámara en directo»** con fotogramas original y YOLOv8n lado a lado.

![Streamlit Mapa en Vivo y YOLO](docs/screenshots/02_streamlit_mapa_yolo.png)

### 3. Simulador Contrafactual *What-If* con Escenarios Rápidos
Incluye tres escenarios de ejemplo en un clic, control manual o enriquecimiento automático desde PostgreSQL, barras de probabilidad y explicación XAI instantánea.

![Streamlit Simulador](docs/screenshots/03_streamlit_simulador.png)

### 4. Monitorización MLOps, Grafana Embebido e Insights del Modelo
Reúne las métricas del `@champion`, recarga en caliente protegida por token (`X-Reload-Token`), panel embebido de Grafana (`latencia 9.63 ms`, `53.3%` *drift share*), importancia global de variables, gráfica del benchmark multi-año y reportes HTML de Evidently.

![Monitorización MLOps con Grafana Embebido](docs/screenshots/04_streamlit_monitoring_grafana.png)

### 5–8. Servicios de Orquestación, Experimentación y APIs REST

| Apache Airflow (`01`, `02`, `03`) | MLflow Experiments y `@champion` |
| :---: | :---: |
| ![Apache Airflow DAGs](docs/screenshots/05_airflow_dags.png) | ![MLflow Experiments](docs/screenshots/06_mlflow_experiments.png) |

| FastAPI Core Swagger (`:8000`) | Vision API YOLO Swagger (`:8001`) |
| :---: | :---: |
| ![FastAPI Core Swagger](docs/screenshots/07_fastapi_swagger.png) | ![Vision API Swagger](docs/screenshots/08_vision_api_swagger.png) |

---

## Puesta en Marcha Rápida (Docker Compose)

1. **Crea `.env` a partir de la plantilla**:
   ```powershell
   Copy-Item .env.example .env
   ```

2. **Construye y levanta todo el stack**:
   ```powershell
   docker compose up -d --build
   ```

3. **Verifica el estado de los contenedores y healthchecks**:
   ```powershell
   docker compose ps
   ```

### Accesos Locales

| Servicio | URL | Credenciales por defecto |
| :--- | :--- | :--- |
| **Streamlit (Interfaz principal)** | http://localhost:8501 | — |
| **FastAPI Core (Swagger UI)** | http://localhost:8000/docs | — |
| **Vision API YOLOv8n (Swagger UI)** | http://localhost:8001/docs | — |
| **MLflow UI** | http://localhost:5000 | — |
| **Apache Airflow UI** | http://localhost:8080 | `admin` / `admin` |
| **MinIO Console (S3)** | http://localhost:9001 | `minioadmin` / `minioadmin` |
| **Grafana (Dashboard Drift)** | http://localhost:3000/d/euskadi-traffic-mlops | Viewer anónimo (`admin` / `admin` para editar) |

---

## Ejemplo de Inferencia y Explicabilidad (`POST /predict`)

```powershell
$body = @{
  incidence_type = "Accidente"
  cause = "Alcance"
  province = "BIZKAIA"
  road = "A-8"
  direction = "Irun"
  latitude = 43.263
  longitude = -2.935
  pk_start = 115.0
  pk_end = 116.5
  hour = 18
  day_of_week = 4
  month = 11
  include_explanation = $true
} | ConvertTo-Json

Invoke-RestMethod -Method Post -Uri "http://localhost:8000/predict" `
  -ContentType "application/json" -Body $body | ConvertTo-Json -Depth 4
```

La respuesta devuelve `predicted_severity`, `probabilities`, `confidence`, `latency_ms` y la lista `explanation` con los factores clave locales (`feature`, `value`, `impact`, `direction`). Si se define `RELOAD_API_TOKEN` en `.env`, `POST /reload-model` exige la cabecera `X-Reload-Token`.

---

## Calidad, Tests y Estructura del Repositorio

```powershell
# Lint y formato (51 archivos Python)
.\.venv\Scripts\ruff.exe format --check src tests airflow/dags services/vision_api
.\.venv\Scripts\ruff.exe check src tests airflow/dags services/vision_api

# Batería unitaria y de integración (28 tests)
.\.venv\Scripts\pytest.exe -v --cov=traffic_mlops --cov-report=term-missing
```

*(Nota de atribución abierta: geometría vial de OpenStreetMap cargada mediante `python -m traffic_mlops.ingestion.osm_loader` © OpenStreetMap contributors bajo licencia ODbL).*

```text
.
├── .github/workflows/          # CI (ruff, pytest, compose, builds) y CD (GHCR + smoke test)
├── .streamlit/                 # Tema editorial claro para Streamlit
├── airflow/                    # Dockerfile y 4 DAGs (ingesta, train, drift y snapshots t0 cada 10m)
├── docker/                     # Dockerfiles de api, frontend y mlflow
├── docs/                       # Benchmark multi-año y capturas + demo_showcase.gif
├── infra/                      # Init multi-DB PostgreSQL y provisioning de Grafana
├── services/vision_api/        # Microservicio independiente FastAPI + YOLOv8n ONNX (puerto 8001)
├── src/traffic_mlops/          # Núcleo: config, ingestion, features, training, serving, monitoring, frontend
└── tests/                      # Suite pytest (preprocessing, training, API/XAI, DAGs, drift, clima)
```
