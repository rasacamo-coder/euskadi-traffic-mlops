# Plan de Arquitectura v2 — Enriquecimiento Multimodal (Flujos + Euskalmet + Cámaras)

## 1. Motivación: Romper el Techo de Información del Modelo v1

En v1 comprobamos empíricamente que, usando solo la ficha tabular de `/traffic/v1.0/incidences` (tipo, causa, carretera, ubicación y hora), el modelo alcanza `ROC-AUC ~0.72–0.74` y ~59–66% de acierto en datos no vistos. El motivo es que los operadores del **Centro de Gestión de Tráfico de Euskadi (CGTE — Trafikoa)** deciden el nivel de circulación (`Blanco` / `Amarillo` / `Rojo` / `Negro`) observando señales en tiempo real que no viajan dentro del JSON de `/incidences`:

1. **Intensidad y velocidad real del tráfico** en espiras/radares cercanos (`Open Data Euskadi — /meters` y `/flows`).
2. **Condiciones meteorológicas locales** en el momento exacto (`Euskalmet API` / Open Data Euskadi).
3. **Estado visual real de la calzada** a través de las **489 cámaras de tráfico** (`Open Data Euskadi — /cameras`).

Este plan diseña la evolución **v2** sobre la misma infraestructura MLOps (Docker Compose, Airflow, MinIO, PostgreSQL, MLflow, FastAPI, Streamlit, Evidently, Grafana y GitHub Actions) **manteniendo la latencia de FastAPI por debajo de 50 ms** y **respetando la política de promoción sin fuga de datos (3 reglas)**.

---

## 2. Hallazgos Reales Verificados en las APIs de Open Data Euskadi

Al inspeccionar directamente los endpoints reales de `api.euskadi.eus` se detectaron particularidades técnicas críticas que condicionan el diseño de ingesta y limpieza:

| Fuente | Endpoint / Acceso | Autenticación | Hallazgos reales verificados en vivo |
| :--- | :--- | :---: | :--- |
| **Medidores (Espiras)** | `GET /traffic/v1.0/meters?_page={n}` | Abierta (sin key) | Devuelve objetos **GeoJSON `Feature`** con `properties` (`meterId`, `sourceId`, `meterCode`, `description`, `province`, `municipality`, `latitude`, `longitude` en WGS84) y `geometry` (`LineString`). |
| **Flujos (Aforos)** | `GET /traffic/v1.0/flows/byDate/{y}/{m}/{d}?_page={n}` | Abierta (sin key) | Lecturas cada **15 minutos** (`timeRank: "07:45 - 08:00"`), con `totalVehicles`, `speedIntervals`, `lengthIntervals`, `meterId` y `sourceId`. **Pitfall:** existen registros huérfanos con `meterId: "-1"` que deben filtrarse. |
| **Cámaras CCTV** | `GET /traffic/v1.0/cameras?_page={n}` | Abierta (sin key) | **489 cámaras** reales. **Pitfalls críticos:** (1) fuentes como `sourceId: 2` (Bizkaimove) devuelven coordenadas en **UTM ETRS89 Huso 30N (`EPSG:25830`)** con `Y` en `latitude` (`4792953.64`) y `X` en `longitude` (`507650.15`), NO en WGS84 → detectar `abs(lat) > 90` y reproyectar `(x=longitude, y=latitude)` con `pyproj` a `EPSG:4326`; (2) `road` llega con espacios (`"N - 637"`) y `kilometer` como `"016+500"`; (3) no todas las cámaras incluyen `urlImage` (p. ej. `http://www.bizkaimove.com/camaras/cam1.jpg`). |
| **Meteorología** | `https://api.euskadi.eus/api-euskalmet/...` | **JWT `RS256`** *(registro gratuito para `privateKey.pem`)* | Requiere registro en Open Data Euskadi para firmar tokens JWT `RS256` (`aud: "met01.apikey"`, sandbox en `api.sandbox.euskadi.eus`). Se incluye **Open-Meteo** (abierto, sin clave) como conector fallback pragmático para backfill histórico inmediato por `(latitude, longitude, hour)`. |

---

## 3. Arquitectura Objetivo v2 (Offline/Online Feature Store)

```mermaid
flowchart LR
    subgraph Sources["Fuentes Externas"]
        INC["/traffic/v1.0/incidences"]
        FLW["/traffic/v1.0/meters & /flows"]
        CAM["/traffic/v1.0/cameras\n(489 cámaras + urlImage)"]
        WTH["Euskalmet (JWT RS256)\no Open-Meteo fallback"]
    end

    subgraph Ingestion["Apache Airflow (Ingesta & Feature Pipeline)"]
        D1["DAG 01a: Incidencias"]
        D2["DAG 01b: Catálogos Estáticos\n(Meters + Cameras -> WGS84)"]
        D3["DAG 01c: Flujos 15m + Clima"]
        D4["DAG 01d: Captura & CV Cámaras\n(YOLOv8n-ONNX / OpenCV)"]
    end

    INC --> D1
    FLW --> D2 & D3
    CAM --> D2 & D4
    WTH --> D3

    subgraph Storage["MinIO (Data Lake) + PostgreSQL (Feature Store)"]
        MINIO["MinIO\nraw-traffic | raw-flows | raw-weather\ncamera-snapshots | mlflow-artifacts"]
        PG["PostgreSQL (dw.*)\ntraffic_incidences | traffic_meters\ntraffic_flows | weather_observations\ntraffic_cameras | camera_cv_features"]
    end

    D1 & D2 & D3 & D4 --> MINIO
    D1 & D2 & D3 & D4 --> PG

    PG -->|"DAG 02: Walk-Forward CV\n+ 3-Rule Zero-Leakage Gate"| MLF["MLflow\nCompara v2 Enriquecido vs v5 @champion"]
    MLF -->|"Nuevo @champion"| API["FastAPI (<50ms)\nLee features precalculadas en Postgres\n(nunca ejecuta CV en /predict)"]
    API <--> ST["Streamlit\nMapa + Foto Cámara Cercana +\nClima & Flujo en Vivo"]
    PG --> EV["Evidently + Grafana\nDrift de flujos, clima y features CV"]
```

> **Regla crítica de latencia en serving:** FastAPI **nunca** descarga imágenes de cámaras ni ejecuta inferencia de visión por computador síncronamente dentro de `/predict`. Airflow/un worker ligero precalcula las features en PostgreSQL (patrón **Offline/Online Feature Store**) y FastAPI solo realiza una consulta indexada por proximidad geográfica (`<= 5 ms`).

---

## 4. Diseño Detallado por Fuente y Nuevas Features

### 4.1. Fase 2.1 — Flujos y Espiras (`/meters` + `/flows`) — *Mayor impacto / Menor complejidad*
- **Por qué empezar aquí:** API 100% abierta y con **histórico diario** (`/flows/byDate/{y}/{m}/{d}`) homólogo a `/incidences`, lo que permite backfill de 60 días y comparación justa inmediata frente a `v5` (`@champion`).
- **Tablas en PostgreSQL:**
  - `dw.traffic_meters`: catálogo normalizado (`meter_id`, `source_id`, `meter_code`, `description`, `province`, `municipality`, `latitude`, `longitude`).
  - `dw.traffic_flows`: lecturas cada 15 min (`meter_id`, `flow_date`, `slot_start_min`, `total_vehicles`, `mean_speed_kmh`, `heavy_vehicle_pct`), descartando registros con `meterId == "-1"`.
- **Cruce espacio-temporal sin fuga:**
  - Para cada incidencia `(lat, lon, start_date)`, localizar el medidor más cercano en radio `<= 3 km` (`scipy.spatial.cKDTree`) y tomar la lectura estrictamente anterior (`[-30 min, 0 min]` respecto a `start_date`, nunca posterior).
- **Nuevas features:**
  - `nearest_meter_dist_km`
  - `flow_vehicles_15m`
  - `flow_vehicles_ratio_vs_baseline` (intensidad respecto a la media histórica de ese mismo sensor a esa hora y día de la semana)
  - `flow_mean_speed_kmh` (cuando `speedIntervals` esté disponible)
  - `flow_heavy_pct` (proporción de vehículos pesados desde `lengthIntervals`)

### 4.2. Fase 2.2 — Meteorología (Euskalmet JWT `RS256` + Fallback Open-Meteo)
- **Conector dual:**
  - **Principal (Euskalmet):** firma de JWT `RS256` (`PyJWT` + `cryptography`) usando `EUSKALMET_PRIVATE_KEY_PATH` (montado como secreto local fuera de Git, con `aud: "met01.apikey"` y soporte de `api.sandbox.euskadi.eus`).
  - **Fallback abierto (Open-Meteo):** sin API key, permite backfill instantáneo por `(latitude, longitude, hour)` mientras se activan las credenciales de Euskalmet.
- **Tabla en PostgreSQL:** `dw.weather_observations` (`obs_date`, `hour`, `grid_or_station_id`, `temp_c`, `precip_mm`, `precip_3h_mm`, `wind_gust_kmh`, `weather_code`, `visibility_m`).
- **Nuevas features:** `temp_c`, `is_freezing_risk` (`temp_c <= 2.0`), `precip_mm`, `precip_3h_mm`, `wind_gust_kmh`, `is_heavy_rain` (`precip_mm >= 4.0`), `weather_code`.

### 4.3. Fase 2.3 — Cámaras (`/cameras`) + Computer Vision Ligera en CPU
- **Ingesta y limpieza del catálogo (`489` cámaras):**
  - Detección automática de coordenadas UTM (`abs(lat) > 90`) y reproyección `EPSG:25830 → EPSG:4326` mediante `pyproj`, validando el bounding box de Euskadi.
  - Normalización de `road` (`"N - 637"` → `"N-637"`) y `kilometer` (`"016+500"` → `16.5`), más comprobación de salud de `urlImage`.
- **Estrategia de Visión por Computador en 2 niveles (sin GPU en Docker Desktop):**
  - **Nivel 1 — Extractor tabular ligero en CPU (`YOLOv8n-ONNX` + `OpenCV`):**
    - Archiva snapshots JPEG periódicos de corredores principales en MinIO (`camera-snapshots/cam_{id}/{timestamp}.jpg`) y extrae 5 features tabulares explicables hacia `dw.camera_cv_features`:
      - `cam_vehicle_count`
      - `cam_heavy_vehicle_count`
      - `cam_road_occupancy_proxy`
      - `cam_brightness_mean`
      - `cam_fog_blur_score` (varianza Laplaciana + contraste)
    - Estas 5 variables numéricas se fusionan directamente en `HistGradientBoosting` / `RandomForest` y son **100% monitorizables por Evidently**.
  - **Nivel 2 — Visor en vivo en Streamlit:** al seleccionar o inspeccionar una incidencia en el mapa, mostrar la **imagen actual de la cámara más cercana** (`<= 3 km`), su distancia y el conteo de vehículos detectado.
- **Nota sobre histórico visual:** Open Data Euskadi no ofrece histórico de imágenes de cámaras (`urlImage` es solo el fotograma actual). Los snapshots se acumulan hacia adelante en MinIO desde el despliegue de la Fase 2.3; mientras tanto, `SimpleImputer` gestiona los `NaN` históricos sin romper el entrenamiento.

---

## 5. Plan de Implementación por Fases

| Fase | Entregables principales | Criterio de verificación (Quality Gate) |
| :--- | :--- | :--- |
| **Fase 2.1 — Flujos y Espiras** | Cliente `meters`/`flows`, tablas `dw.traffic_meters` y `dw.traffic_flows`, join espacio-temporal sin fuga (`<= 3 km`, `[-30m, 0m]`), backfill 60 días y reentrenamiento en MLflow. | Nuevo candidato `v2.1` debe superar a `v5` (`@champion`) en Walk-Forward CV y en el duelo 0% fuga en MLflow; tests unitarios de join temporal pasando. |
| **Fase 2.2 — Meteorología** | Conector dual (Euskalmet JWT `RS256` + Open-Meteo fallback), tabla `dw.weather_observations`, DAG de ingesta y nuevas features climáticas. | Comparativa registrada en MLflow (`v5` vs `v2.1` vs `v2.2`), validando mejora en incidencias `Meteorológica` y clase `ALTA`. |
| **Fase 2.3 — Cámaras & Visión** | Ingesta de 489 cámaras con reproyección `pyproj` (`EPSG:25830 → WGS84`), tabla `dw.traffic_cameras`, visor de cámara cercana en Streamlit, archivo en MinIO y extractor CPU (`YOLOv8n-ONNX` + `OpenCV`). | Mapa en Streamlit mostrando foto en vivo de la cámara cercana + conteo; snapshots y features CV persistidos en MinIO/Postgres. |
| **Fase 2.4 — Fusión, Drift & CI/CD** | Fusión completa en el Feature Store de PostgreSQL, nuevos paneles en Grafana (cobertura de sensores y drift de clima/flujos/CV) y ampliación de `pytest` + `ci.yml`. | `ruff` 0 errores, `pytest` 100% verde (tests `pyproj`, join sin fuga, mocks ONNX), Grafana actualizado y CI/CD en verde. |

---

## 6. Riesgos y Mitigaciones

1. **Coordenadas heterogéneas en `/cameras` (`EPSG:25830` vs `WGS84`):** mitigado con detección automática (`abs(lat) > 90`), reproyección con `pyproj` y tests unitarios sobre registros reales de Bizkaimove.
2. **Fuga temporal (*temporal leakage*) en joins de flujo/clima:** mitigado imponiendo estrictamente `obs_timestamp <= incidence.start_date` en todo cruce histórico y de evaluación.
3. **Ausencia de histórico de fotos en `/cameras`:** mitigado separando el valor inmediato en Streamlit (foto en directo + conteo) de la acumulación progresiva en MinIO para entrenamiento futuro.
4. **Consumo de recursos en Docker Desktop:** el extractor CV corre en batch sobre CPU usando `ONNX Runtime` (~150 MB) en lugar de imágenes pesadas de PyTorch CUDA (~3 GB).
