# 🚦 Euskadi Traffic MLOps

Plataforma MLOps *end-to-end* construida sobre datos reales de la **API REST de Tráfico de Open Data Euskadi** (`https://api.euskadi.eus/traffic/v1.0/incidences`) para predecir el **nivel de severidad/afectación vial** (`BAJA`, `MEDIA`, `ALTA`) de incidencias en carreteras del País Vasco.

---

## Arquitectura y Stack Tecnológico

| Capa | Tecnología | Puerto | Rol en el sistema |
| :--- | :--- | :---: | :--- |
| **Orquestación** | Apache Airflow 2.10 (`LocalExecutor`) | `8080` | DAGs de ingesta diaria/backfill, entrenamiento con *Quality Gate* y monitorización de drift |
| **Infraestructura** | Docker Compose / Docker Desktop | — | Despliegue reproducible multi-servicio con healthchecks y volúmenes |
| **Data Lake** | MinIO (S3) | `9000` / `9001` | Buckets `raw-traffic` (JSON crudo), `mlflow-artifacts` (modelos) y `evidently-reports` (HTML) |
| **Data Warehouse** | PostgreSQL 16 (Multi-DB) | `5432` | Bases `traffic_dw` (`dw.*`, `monitoring.*`), `mlflow` y `airflow` |
| **Entrenamiento** | `scikit-learn` | — | Pipelines (`ColumnTransformer` + `LogisticRegression`, `RandomForest`, `HistGradientBoosting`) |
| **Model Tracking** | MLflow Tracking & Model Registry | `5000` | Comparativa de experimentos, registro de versiones y promoción automática de `@champion` |
| **Serving** | FastAPI + Uvicorn | `8000` | API REST (`/health`, `/model-info`, `/predict`, `/predict/batch`, `/reload-model`) + logs a Postgres |
| **Frontend** | Streamlit + Plotly | `8501` | Simulador de severidad, mapa de incidencias en tiempo real de Euskadi y panel MLOps |
| **Monitorización** | Evidently + Grafana | `3000` | Cálculo de *Data Drift* por columna/dataset y dashboard aprovisionado automáticamente |
| **CI/CD** | GitHub Actions | — | `ci.yml` (Ruff, Pytest, DAGs, build Docker) y `cd.yml` (publicación en GHCR + smoke test) |

---

## Puesta en Marcha Rápida (Docker Desktop)

1. **Asegúrate de tener Docker Desktop arrancado** y crea tu `.env` si aún no existe:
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
| **MinIO Console** | http://localhost:9001 | `minioadmin` / `minioadmin` |
| **Grafana** | http://localhost:3000 | `admin` / `admin` |

---

## Flujo End-to-End de la Plataforma

1. **Ingesta histórica (Airflow -> MinIO -> PostgreSQL):**
   - Entra en Airflow (`http://localhost:8080`), selecciona `01_ingest_traffic_euskadi` → **Trigger DAG w/ config** con:
     ```json
     {"backfill_days": 14, "max_pages_per_day": 15}
     ```
   - Verifica los JSON crudos en MinIO (`raw-traffic`) y los registros normalizados en `traffic_dw.dw.traffic_incidences`.

2. **Entrenamiento, Tracking y Registro (Airflow -> scikit-learn -> MLflow + MinIO):**
   - Lanza el DAG `02_train_and_register_model`.
   - Entrena y compara `logistic_regression`, `random_forest` y `hist_gradient_boosting`, registra artefactos en MinIO, promociona el mejor como `@champion` en MLflow (`http://localhost:5000`) y recarga FastAPI automáticamente vía `/reload-model`.

3. **Serving e Inferencia (FastAPI + Streamlit):**
   - Abre Swagger (`http://localhost:8000/docs`) o Streamlit (`http://localhost:8501`).
   - Prueba tanto el **Simulador de Incidencia** como la pestaña **Tráfico en Tiempo Real** (consulta la API oficial en vivo y dibuja el mapa de Euskadi puntuado). Cada petición se registra automáticamente en `monitoring.prediction_logs`.

4. **Monitorización de Drift (Evidently + Grafana):**
   - Lanza el DAG `03_monitor_data_drift` primero con `{"simulate_drift": false}` y después con `{"simulate_drift": true}` para demostrar la detección de *Data Drift*.
   - Abre Grafana (`http://localhost:3000`) → Dashboards → **Euskadi Traffic MLOps — Drift & Serving Monitor**.
   - Inspecciona los reportes HTML completos de Evidently en el bucket `evidently-reports` de MinIO (`http://localhost:9001`).

5. **CI/CD (GitHub Actions):**
   - Al subir a GitHub (`push` o `pull_request`), `.github/workflows/ci.yml` ejecuta `ruff`, `pytest` y valida la construcción de las imágenes Docker; `.github/workflows/cd.yml` publica en GHCR y ejecuta un smoke test de FastAPI.

---

## Desarrollo y Tests en Local

```powershell
pip install -e ".[dev]"
ruff check src tests airflow/dags
pytest --cov=traffic_mlops
```
