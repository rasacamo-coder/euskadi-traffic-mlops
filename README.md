# Euskadi Traffic MLOps

[![CI — Lint, Tests & Docker Validation](https://github.com/rasacamo-coder/euskadi-traffic-mlops/actions/workflows/ci.yml/badge.svg)](https://github.com/rasacamo-coder/euskadi-traffic-mlops/actions/workflows/ci.yml)
[![CD — Build, Smoke Test & Publish Images (GHCR)](https://github.com/rasacamo-coder/euskadi-traffic-mlops/actions/workflows/cd.yml/badge.svg)](https://github.com/rasacamo-coder/euskadi-traffic-mlops/actions/workflows/cd.yml)

Plataforma MLOps *end-to-end* construida sobre datos reales de la **API REST de Tráfico de Open Data Euskadi** (`https://api.euskadi.eus/traffic/v1.0/incidences`) enriquecidos con meteorología horaria provincial de **Open-Meteo** para predecir en tiempo real el **nivel de severidad/afectación vial** (`BAJA`, `MEDIA`, `ALTA`) en carreteras del País Vasco, acompañada de un microservicio independiente de **visión por computador (YOLOv8n)** para inspeccionar en directo las 248 cámaras públicas activas de Euskadi.

> **Guía de lectura rápida:** Si quieres entender toda la plataforma sin tecnicismos innecesarios ni rodeos, consulta la guía ilustrada [docs/GUIA_PASO_A_PASO.md](docs/GUIA_PASO_A_PASO.md).

---

## Criterio Oficial de Severidad (`BAJA` / `MEDIA` / `ALTA`) y Fuentes Verificables

La variable objetivo proviene del campo oficial **`incidenceLevel`** publicado por el **Centro de Gestión de Tráfico de Euskadi (CGTE — *Trafikoa*, Departamento de Seguridad del Gobierno Vasco)** junto con Diputaciones Forales y Ayuntamientos, siguiendo la escala estándar de niveles de circulación por colores (Trafikoa / DGT / DATEX II):

| Clase en el modelo | Niveles oficiales (`incidenceLevel`) | Criterio oficial en carretera |
| :---: | :--- | :--- |
| **`BAJA`** | `Blanco`, `Verde` *(o puerto `Abierto`)* | Circulación fluida o aviso informativo sin restricciones relevantes (p. ej., avería en arcén u obras señalizadas sin retención). |
| **`MEDIA`** | `Amarillo` *(o `Precaución` / `Cadenas`)* | Circulación condicionada o irregular: retenciones puntuales, estrechamiento o corte parcial de carriles o restricciones a vehículos pesados. |
| **`ALTA`** | `Rojo`, `Negro` *(o `Cerrado` / `Cortado`)* | Circulación muy difícil, retenciones prolongadas, uso obligatorio de cadenas o **corte total** de la vía por accidente grave o temporal extremo. |

> **Alcance de las variables del modelo:** Combina 18 variables estructurales y temporales de la ficha de incidencia (incluyendo estacionalidad anual cíclica `day_of_year_sin` / `day_of_year_cos`) con 6 variables meteorológicas horarias de Open-Meteo (`temp_c`, `precip_mm`, `precip_3h_mm`, `wind_gust_kmh`, `is_freezing_risk`, `is_heavy_rain`), con ~99,7 % de cobertura histórica y en vivo en Araba, Bizkaia y Gipuzkoa.

**Fuentes oficiales verificables:**
- Portal oficial de Tráfico del Gobierno Vasco (*Trafikoa*): https://www.trafikoa.eus
- Especificación oficial de la API REST de Tráfico (*Open Data Euskadi*): https://opendata.euskadi.eus/api-traffic/?api=traffic
- Criterios oficiales de niveles de circulación por colores (*Dirección General de Tráfico*): https://www.dgt.es/conoce-el-estado-del-trafico/recomendaciones-de-trafico/
- API de archivo y previsión horaria meteorológica (*Open-Meteo*): https://open-meteo.com/

---

## Arquitectura del Sistema

```mermaid
flowchart LR
    API["Open Data Euskadi API\n(/incidences y /cameras)"] --> AF["Apache Airflow\n(3 DAGs: Ingesta, Train, Drift)"]
    MET["Open-Meteo API\n(Clima horario por provincia)"] --> AF

    subgraph Storage["Almacenamiento (Docker Compose)"]
        MINIO["MinIO (Data Lake S3)\nraw-traffic | mlflow-artifacts | evidently-reports"]
        PG["PostgreSQL 16 (Multi-DB)\ntraffic_dw | mlflow | airflow"]
    end

    AF -->|"JSON crudo diario"| MINIO
    AF -->|"Upsert limpio (dw.traffic_incidences + dw.weather_observations)"| PG
    AF -->|"Walk-Forward CV + 3-Rule Gate"| MLF["MLflow Tracking\n& Model Registry"]
    MLF -->|"Metadatos y métricas"| PG
    MLF -->|"Artefactos y modelos"| MINIO

    MLF -->|"Carga modelo @champion"| FAPI["FastAPI Core (:8000)\n/predict /predict/batch /reload-model"]
    VAPI["Vision API YOLOv8n (:8001)\n248 cámaras activas (Araba/Bizkaia/Gipuzkoa)"] -.->|"Inspección bajo demanda"| ST
    ST["Streamlit (:8501)\nInicio | Mapa en vivo | Simulador | Monitorizacion"] <-->|"HTTP JSON"| FAPI
    FAPI -->|"Logs de inferencia y latencia"| PG

    AF -->|"Data Drift"| EV["Evidently"]
    PG -->|"Referencia vs Actual"| EV
    EV -->|"Reportes HTML"| MINIO
    EV -->|"Métricas temporales"| PG
    PG -->|"Dashboard aprovisionado"| GRAF["Grafana (:3000)\n(Embebido en Streamlit)"]

    GH["GitHub Actions (CI/CD)\nRuff + Pytest + Docker + GHCR"] -.->|"Valida y publica"| FAPI
```

### Stack Tecnológico

| Capa | Tecnología | Puerto | Rol en la plataforma |
| :--- | :--- | :---: | :--- |
| **Orquestación** | Apache Airflow 2.10 (`LocalExecutor`) | `8080` | 3 DAGs: ingesta diaria + clima Open-Meteo (`@daily`), entrenamiento + *Quality Gate* (`@weekly`) y drift con Evidently (`@daily`) |
| **Infraestructura** | Docker Compose / Docker Desktop | — | Despliegue reproducible multi-servicio con healthchecks y volúmenes persistentes |
| **Data Lake** | MinIO (S3) | `9000` / `9001` | Buckets `raw-traffic`, `mlflow-artifacts` y `evidently-reports` |
| **Data Warehouse** | PostgreSQL 16 (Multi-DB) | `5432` | Bases `traffic_dw` (`dw.traffic_incidences`, `dw.weather_observations`, `monitoring.*`), `mlflow` y `airflow` |
| **Entrenamiento** | `scikit-learn` | — | Clasificador de severidad (`euskadi-traffic-severity`) con Walk-Forward CV y benchmark multi-año (`45d` vs `1y` vs `3y`) |
| **Model Tracking** | MLflow Tracking & Model Registry | `5000` | Comparativa de experimentos, versionado en MinIO y promoción automática de `@champion` |
| **Serving** | FastAPI + Uvicorn | `8000` | 5 endpoints limpios (`/health`, `/model-info`, `/reload-model`, `/predict`, `/predict/batch`) con enriquecimiento climático online |
| **Visión bajo demanda** | Microservicio FastAPI + YOLOv8n (`vision-api`) | `8001` | API desacoplada con ~248 cámaras verificadas en Araba, Bizkaia y Gipuzkoa y detección ROI en dos pasadas |
| **Frontend** | Streamlit + Plotly (menú lateral, 4 vistas) | `8501` | `Inicio`, `Mapa en vivo` (filtro `Alcance` por defecto en imprevistos reales + cámaras + foto original/YOLO en paralelo), `Simulador` y `Monitorizacion MLOps` |
| **Monitorización** | Evidently + Grafana | `3000` | Detección estadística de *Data Drift* (Wasserstein, Jensen-Shannon), dashboard aprovisionado y embebido en Streamlit |
| **CI/CD** | GitHub Actions | — | `ci.yml` (`ruff`, `pytest`, `docker compose config`, build) y `cd.yml` (publicación en GHCR + smoke test) |

---

## Recorrido Visual de la Plataforma

### 1. Inicio: Visión General, Contadores del Almacén y Criterios (Streamlit)
Resume el propósito de la plataforma, contadores reales en PostgreSQL (`131.097` incidencias históricas, `79.056` observaciones meteorológicas, `6.144` predicciones servidas), el flujo MLOps en 4 etapas y la explicación clara de la escala de severidad y el significado de la confianza.

![Streamlit Inicio](docs/screenshots/01_streamlit_inicio.png)

### 2. Mapa en Vivo: Imprevistos Reales, 248 Cámaras y Detección YOLOv8n en Paralelo
Por defecto filtra el ruido de obras planificadas y puertos (`Alcance = Imprevistos reales`) y puntúa al instante las incidencias en vivo. Al clicar cualquier incidencia o icono de cámara, muestra el desglose de probabilidades junto con la imagen original y la detección **YOLOv8n asistida por ROI** lado a lado.

![Streamlit Mapa en Vivo y YOLO](docs/screenshots/02_streamlit_mapa_yolo.png)

### 3. Simulador «Qué Pasaría Si...» (Streamlit → FastAPI)
Permite variar carretera, causa, hora, coordenadas y clima opcional, devolviendo al momento la predicción del `@champion`, latencia y distribución de probabilidad por clase.

![Streamlit Simulador](docs/screenshots/03_streamlit_simulador.png)

### 4. Monitorización MLOps y Grafana Embebido (Evidently + Grafana)
Muestra las métricas activas del modelo en producción (`v13`, `CV F1 0.584`, `ROC-AUC 0.701`), latencia de FastAPI (`10,2 ms`), estado de *Data Drift* (`53,3 %` de columnas con drift) directamente embebido desde Grafana y reportes HTML de Evidently en MinIO.

![Monitorizacion MLOps con Grafana Embebido](docs/screenshots/04_streamlit_monitoring_grafana.png)

### 5. Orquestación Automatizada de Pipelines (Apache Airflow)
Tres DAGs desacoplados e idempotentes: `01_ingest_traffic_euskadi` (`@daily`), `02_train_and_register_model` (`@weekly`) y `03_monitor_data_drift` (`@daily`).

![Apache Airflow DAGs](docs/screenshots/05_airflow_dags.png)

### 6. Tracking de Experimentos y Model Registry (MLflow + MinIO)
Registro comparativo de ejecuciones (`logistic_regression`, `random_forest`, `hist_gradient_boosting`), métrica cruzada `cv_f1_macro_mean`, `roc_auc_ovr` y versionado del `@champion`.

![MLflow Experiments](docs/screenshots/06_mlflow_experiments.png)

### 7. Serving REST Principal (FastAPI Core Swagger `:8000`)
API de inferencia sobre severidad vial (`/health`, `/model-info`, `/reload-model`, `/predict`, `/predict/batch`) con recarga en caliente y registro automático en PostgreSQL.

![FastAPI Core Swagger](docs/screenshots/07_fastapi_swagger.png)

### 8. Microservicio Desacoplado de Visión (Vision API YOLO Swagger `:8001`)
API independiente para catálogo verificado de cámaras en las tres provincias (`/cameras/active`), análisis puntual (`/cameras/{camera_id}/analyze`) y búsqueda espacial (`/nearest-analyze`).

![Vision API Swagger](docs/screenshots/08_vision_api_swagger.png)

---

## Hallazgos Empíricos: Política Anti-Fuga y Benchmark Multi-Año (45 días vs 1 año vs 3 años)

El pipeline de entrenamiento ([train.py](src/traffic_mlops/training/train.py) y [evaluate.py](src/traffic_mlops/training/evaluate.py)) aplica una **política automatizada de 3 reglas** para evitar *data leakage* temporal:

1. **Suelo mínimo de calidad (*Quality Floor*):** rechaza cualquier candidato con `f1_macro < 0.45` o `balanced_accuracy < 0.45`.
2. **Duelo limpio en datos estrictamente futuros (`zero_leakage_future_holdout`):** si existen `>= 30` incidencias con fecha posterior a `champion.train_end_date`, evalúa al `@champion` y al candidato sobre exactamente esas mismas filas.
3. **Comparación por Walk-Forward CV (`TimeSeriesSplit` de 4 cortes):** cuando no hay suficientes días futuros aún, compara `cv_f1_macro_mean`.

### ¿Qué pasa al quitar obras repetidas y evaluar 3 años completos sobre imprevistos reales?
Al ingestar **3 años históricos** (`2023-12-11` → `2026-12-10`, **24.104 incidencias imprevistas etiquetadas**) y evaluar exactamente sobre las **1.303 incidencias imprevistas futuras nunca vistas** (`>= 2026-10-27`, resultados completos en [docs/benchmark_multiyear_unplanned.json](docs/benchmark_multiyear_unplanned.json)):

| Experimento (`euskadi-traffic-unplanned-multiyear`) | Ventana / Filas | `ROC-AUC` | `F1 Macro` | Recall `ALTA` (29 casos) | `Log-loss` | Acierto en vías raras/nuevas |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 3 clases — `45d` HGB | `1.313` | `0,526` | `0,328` | `0,0 %` | `1,273` | `43,4 %` (`n=228`) |
| 3 clases — `1 año` HGB | `10.106` | `0,629` | `0,316` | **`75,9 %`** | `1,019` | `23,6 %` (`n=72`) |
| 3 clases — `3 años` HGB + decay `365d` | `22.801` | **`0,637`** | `0,296` | **`75,9 %`** | `0,997` | `20,0 %` (`n=40`) |
| 3 clases — `3 años` HGB + decay + calibrado | `22.801` | `0,633` | `0,273` | `0,0 %` | **`0,773`** | `52,5 %` (`n=40`) |
| Riesgo binario (`BAJA` vs `COMPLICADA`) — `3 años` RF + decay + calibrado | `22.801` | `0,580` | **`0,541`** | — | **`0,690`** | **`67,5 %`** (`n=40`) |

**Conclusión práctica:** Con 45 días el modelo casi nunca detecta casos graves `ALTA` (`0,0 %` recall); con 1–3 años y decaimiento temporal detecta hasta el `75,9 %` de los `ALTA`, pero el techo de la ficha JSON inicial (`ROC-AUC ~0,58–0,64`) confirma que **ningún modelo tabular puede adivinar cuántos carriles quedaron cortados sin información visual**. Por eso el sistema combina predicción probabilística en `:8000` con inspección bajo demanda de cámaras reales mediante YOLOv8n en `:8001`.

---

## Proyectos Experimentales Separados

- [`future_projects/bizkaia-cctv-yolo/`](future_projects/bizkaia-cctv-yolo/README.md): microservicio `vision-api` (`:8001`) con `YOLOv8n` ONNX en dos pasadas sobre las 248 cámaras activas de Trafikoa (`apps.trafikoa.euskadi.eus`), Bizkaimove y Vitoria-Gasteiz.
- [`future_projects/bilbao-urban-speed/`](future_projects/bilbao-urban-speed/README.md): modelo independiente de regresión de velocidad y congestión urbana sobre aforadores de Bilbao.
- Rama Git histórica completa previa a la separación: `archive/experimental-vision-and-speed`.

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
| **FastAPI Core (Swagger UI)** | http://localhost:8000/docs | — |
| **Vision API (YOLOv8n Swagger)** | http://localhost:8001/docs | — |
| **MLflow UI** | http://localhost:5000 | — |
| **Apache Airflow UI** | http://localhost:8080 | `admin` / `admin` |
| **MinIO Console (Data Lake)** | http://localhost:9001 | `minioadmin` / `minioadmin` |
| **Grafana (Dashboard Drift)** | http://localhost:3000/d/euskadi-traffic-mlops | Acceso anónimo habilitado (`admin` / `admin` para editar) |

---

## Desarrollo y Tests en Local

```powershell
pip install -e ".[dev]"
ruff check src tests airflow/dags future_projects/bizkaia-cctv-yolo
pytest -v
```
