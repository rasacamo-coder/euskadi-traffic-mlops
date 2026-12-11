# Euskadi Traffic MLOps

[![CI — Lint, Tests & Docker Validation](https://github.com/rasacamo-coder/euskadi-traffic-mlops/actions/workflows/ci.yml/badge.svg)](https://github.com/rasacamo-coder/euskadi-traffic-mlops/actions/workflows/ci.yml)
[![CD — Build, Smoke Test & Publish Images (GHCR)](https://github.com/rasacamo-coder/euskadi-traffic-mlops/actions/workflows/cd.yml/badge.svg)](https://github.com/rasacamo-coder/euskadi-traffic-mlops/actions/workflows/cd.yml)

Plataforma MLOps *end-to-end* construida sobre datos reales de la **API REST de Tráfico de Open Data Euskadi** (`https://api.euskadi.eus/traffic/v1.0/incidences`) enriquecidos con meteorología horaria provincial de **Open-Meteo** para predecir en tiempo real el **nivel de severidad/afectación vial** (`BAJA`, `MEDIA`, `ALTA`) en carreteras del País Vasco.

---

## Criterio Oficial de Severidad (`BAJA` / `MEDIA` / `ALTA`) y Fuentes Verificables

La variable objetivo proviene del campo oficial **`incidenceLevel`** publicado por el **Centro de Gestión de Tráfico de Euskadi (CGTE — *Trafikoa*, Departamento de Seguridad del Gobierno Vasco)** junto con Diputaciones Forales y Ayuntamientos, siguiendo la escala estándar de niveles de circulación por colores (Trafikoa / DGT / DATEX II):

| Clase en el modelo | Niveles oficiales (`incidenceLevel`) | Criterio oficial en carretera |
| :---: | :--- | :--- |
| **`BAJA`** | `Blanco`, `Verde` *(o puerto `Abierto`)* | Circulación fluida o aviso informativo sin restricciones relevantes (p. ej., avería en arcén u obras señalizadas sin retención). |
| **`MEDIA`** | `Amarillo` *(o `Precaución` / `Cadenas`)* | Circulación condicionada o irregular: retenciones puntuales, estrechamiento o corte parcial de carriles o restricciones a vehículos pesados. |
| **`ALTA`** | `Rojo`, `Negro` *(o `Cerrado` / `Cortado`)* | Circulación muy difícil, retenciones prolongadas, uso obligatorio de cadenas o **corte total** de la vía por accidente grave o temporal extremo. |

> **Alcance del enriquecimiento en producción:** El modelo combina las 16 variables estructurales/temporales de la ficha de incidencia con 6 variables meteorológicas horarias de Open-Meteo (`temp_c`, `precip_mm`, `precip_3h_mm`, `wind_gust_kmh`, `is_freezing_risk`, `is_heavy_rain`), alcanzando ~99,7 % de cobertura histórica y en vivo en Araba, Bizkaia y Gipuzkoa.

**Fuentes oficiales verificables:**
- Portal oficial de Tráfico del Gobierno Vasco (*Trafikoa*): https://www.trafikoa.eus
- Especificación oficial de la API REST de Tráfico (*Open Data Euskadi*): https://opendata.euskadi.eus/api-traffic/?api=traffic
- Criterios oficiales de niveles de circulación por colores (*Dirección General de Tráfico*): https://www.dgt.es/conoce-el-estado-del-trafico/recomendaciones-de-trafico/
- API de archivo y previsión horaria meteorológica (*Open-Meteo*): https://open-meteo.com/

---

## Arquitectura del Sistema

```mermaid
flowchart LR
    API["Open Data Euskadi API\n(/incidences)"] --> AF["Apache Airflow\n(3 DAGs: Ingesta, Train, Drift)"]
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

    MLF -->|"Carga modelo @champion"| FAPI["FastAPI (Serving)\n/health /model-info /reload-model /predict /predict/batch"]
    ST["Streamlit (Frontend)\nTrafico en vivo | Simulador | Monitorizacion MLOps"] <-->|"HTTP JSON"| FAPI
    FAPI -->|"Logs de inferencia y latencia"| PG

    AF -->|"Data Drift"| EV["Evidently"]
    PG -->|"Referencia vs Actual"| EV
    EV -->|"Reportes HTML"| MINIO
    EV -->|"Métricas temporales"| PG
    PG -->|"Dashboard aprovisionado"| GRAF["Grafana\n(Embebido en Streamlit)"]

    GH["GitHub Actions (CI/CD)\nRuff + Pytest + Docker + GHCR"] -.->|"Valida y publica"| FAPI
```

### Stack Tecnológico

| Capa | Tecnología | Puerto | Rol en la plataforma |
| :--- | :--- | :---: | :--- |
| **Orquestación** | Apache Airflow 2.10 (`LocalExecutor`) | `8080` | 3 DAGs: ingesta diaria + clima Open-Meteo (`@daily`), entrenamiento + *Quality Gate* (`@weekly`) y drift con Evidently (`@daily`) |
| **Infraestructura** | Docker Compose / Docker Desktop | — | Despliegue reproducible multi-servicio con healthchecks y volúmenes persistentes |
| **Data Lake** | MinIO (S3) | `9000` / `9001` | Buckets `raw-traffic`, `mlflow-artifacts` y `evidently-reports` |
| **Data Warehouse** | PostgreSQL 16 (Multi-DB) | `5432` | Bases `traffic_dw` (`dw.traffic_incidences`, `dw.weather_observations`, `monitoring.*`), `mlflow` y `airflow` |
| **Entrenamiento** | `scikit-learn` | — | Clasificador de severidad (`euskadi-traffic-severity`) sobre 22 variables (`v2_weather`) con Walk-Forward CV |
| **Model Tracking** | MLflow Tracking & Model Registry | `5000` | Comparativa de experimentos, versionado en MinIO y promoción automática de `@champion` |
| **Serving** | FastAPI + Uvicorn | `8000` | 5 endpoints limpios (`/health`, `/model-info`, `/reload-model`, `/predict`, `/predict/batch`) con enriquecimiento climático online |
| **Visión bajo demanda** | Microservicio FastAPI + YOLOv8n (`vision-api`) | `8001` | API desacoplada en `future_projects/bizkaia-cctv-yolo/` con ~245 cámaras verificadas en Araba, Bizkaia y Gipuzkoa y detección ROI-asistida |
| **Frontend** | Streamlit + Plotly (menú lateral, 4 vistas) | `8501` | Menú lateral con accesos directos a servicios: `Inicio`, `Mapa en vivo` (incidencias + pines de cámaras + foto original/YOLO en paralelo), `Simulador` y `Monitorizacion MLOps` |
| **Monitorización** | Evidently + Grafana | `3000` | Detección estadística de *Data Drift* (K-S, Chi-cuadrado), dashboard aprovisionado y embebido en `Monitorizacion MLOps` |
| **CI/CD** | GitHub Actions | — | `ci.yml` (`ruff`, `pytest`, `docker compose config`, build) y `cd.yml` (publicación en GHCR + smoke test) |

---

## Política de Promoción sin Fuga de Datos y Ventana Óptima

El pipeline de entrenamiento ([train.py](src/traffic_mlops/training/train.py) y [evaluate.py](src/traffic_mlops/training/evaluate.py)) aplica una **política automatizada de 3 reglas** para evitar *data leakage* temporal:

1. **Suelo mínimo de calidad (*Quality Floor*):** rechaza automáticamente cualquier candidato con `f1_macro < 0.45` o `balanced_accuracy < 0.45`.
2. **Duelo limpio en datos estrictamente futuros (`zero_leakage_future_holdout`):** si existen `>= 30` incidencias con fecha posterior a `champion.train_end_date`, evalúa al `@champion` actual y al candidato sobre exactamente esas filas.
3. **Comparación por Walk-Forward CV (`TimeSeriesSplit` de 4 cortes):** si se reentrena sin suficientes filas futuras nuevas, compara `cv_f1_macro_mean`.

### Hallazgo empírico sobre ventana temporal (`11d` vs `45d` vs `365d`)
- El Data Warehouse conserva el histórico anual completo para análisis y referencia de drift, mientras que el entrenamiento por defecto usa una **ventana deslizante de 45 días (`lookback_days=45`)** enriquecida con clima horario provincial para adaptarse a la estacionalidad sin sufrir degradación por *concept drift* estacional.

---

## Proyectos Experimentales Separados

Durante la auditoría geoespacial del proyecto se comprobó que los 21 aforadores de tráfico urbano disponibles en la API cubren únicamente Bilbao (< 2 % de las incidencias de carretera dentro de 1 km) y que las cámaras con imagen activa corresponden solo a Bizkaia (18 % dentro de 1 km). Para mantener el núcleo MLOps cohesionado en todo Euskadi, esos dos módulos experimentales se extrajeron de forma independiente:

- [`future_projects/bizkaia-cctv-yolo/`](future_projects/bizkaia-cctv-yolo/README.md): microservicio independiente (`vision-api` en el puerto `8001`) con `YOLOv8n` ONNX en dos pasadas (imagen completa + ROI inferior de calzada) sobre cámaras activas de Trafikoa (`apps.trafikoa.euskadi.eus`), Bizkaimove y Vitoria-Gasteiz.
- [`future_projects/bilbao-urban-speed/`](future_projects/bilbao-urban-speed/README.md): modelo de regresión de velocidad y congestión urbana sobre aforadores de Bilbao.
- Rama Git histórica completa antes de la refactorización: `archive/experimental-vision-and-speed`.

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
| **Vision API (YOLOv8n Swagger)** | http://localhost:8001/docs | — |
| **MLflow UI** | http://localhost:5000 | — |
| **Apache Airflow UI** | http://localhost:8080 | `admin` / `admin` |
| **MinIO Console (Data Lake)** | http://localhost:9001 | `minioadmin` / `minioadmin` |
| **Grafana (Dashboard Drift)** | http://localhost:3000/d/euskadi-traffic-mlops | Acceso anónimo habilitado (`admin` / `admin` para editar) |

---

## Flujo End-to-End de la Plataforma

1. **Ingesta diaria e histórica (`01_ingest_traffic_euskadi`):**
   - Descarga incidencias de Open Data Euskadi, guarda JSON crudo en MinIO, normaliza en `dw.traffic_incidences` e ingiere observaciones horarias de Open-Meteo en `dw.weather_observations`.
   - En Airflow (`http://localhost:8080`), puedes lanzar un backfill histórico con:
     ```json
     {"backfill_days": 60, "max_pages_per_day": 12, "workers": 4}
     ```
2. **Entrenamiento, Tracking y Registro (`02_train_and_register_model`):**
   - Carga los últimos `lookback_days=45` enriquecidos con clima, compara `logistic_regression`, `random_forest` y `hist_gradient_boosting` con Walk-Forward CV, aplica el *Quality Gate* de 3 reglas, promociona el `@champion` en MLflow y recarga FastAPI vía `/reload-model`.
3. **Serving e Inferencia (FastAPI + Streamlit + Vision API):**
   - Abre Streamlit (`http://localhost:8501`), navega por el menú lateral izquierdo desde **Inicio** hasta **Mapa en vivo** para consultar incidencias predichas, filtrar avisos nuevos sin nivel oficial y clicar cualquier punto para inspeccionar su cámara cercana con YOLOv8n (`:8001`), o probar escenarios en **Simulador**.
4. **Monitorización de Drift (`03_monitor_data_drift` + Evidently + Grafana):**
   - Lanza `03_monitor_data_drift` (`{"simulate_drift": false}` o `true` para demos) y visualiza el panel de Grafana y los reportes HTML de Evidently directamente en la pestaña **Monitorizacion MLOps**.

---

## Desarrollo y Tests en Local

```powershell
pip install -e ".[dev]"
ruff check src tests airflow/dags
pytest -v
```
