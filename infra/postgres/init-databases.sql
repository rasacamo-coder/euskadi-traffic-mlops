-- ============================================================================
-- PostgreSQL Multi-DB Initialization for Euskadi Traffic MLOps
-- Default database created by POSTGRES_DB is `traffic_dw`.
-- Here we also create `mlflow` and `airflow`, then initialize DW schemas/tables.
-- ============================================================================

CREATE DATABASE mlflow;
CREATE DATABASE airflow;

\connect traffic_dw;

CREATE SCHEMA IF NOT EXISTS dw;
CREATE SCHEMA IF NOT EXISTS monitoring;

-- Clean, deduplicated traffic incidences ingested from Open Data Euskadi
CREATE TABLE IF NOT EXISTS dw.traffic_incidences (
    incidence_id        TEXT PRIMARY KEY,
    source_id           TEXT,
    incidence_type      TEXT NOT NULL,
    autonomous_region   TEXT,
    province            TEXT NOT NULL,
    cause               TEXT,
    city_town           TEXT,
    start_date          TIMESTAMP WITH TIME ZONE,
    end_date            TIMESTAMP WITH TIME ZONE,
    pk_start            DOUBLE PRECISION,
    pk_end              DOUBLE PRECISION,
    direction           TEXT,
    incidence_name      TEXT,
    incidence_level     TEXT,
    road                TEXT,
    latitude            DOUBLE PRECISION,
    longitude           DOUBLE PRECISION,
    severity_label      TEXT,
    raw_date            DATE NOT NULL,
    ingested_at         TIMESTAMP WITH TIME ZONE NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_traffic_incidences_raw_date
    ON dw.traffic_incidences (raw_date);
CREATE INDEX IF NOT EXISTS idx_traffic_incidences_start_date
    ON dw.traffic_incidences (start_date);
CREATE INDEX IF NOT EXISTS idx_traffic_incidences_province
    ON dw.traffic_incidences (province);
CREATE INDEX IF NOT EXISTS idx_traffic_incidences_severity
    ON dw.traffic_incidences (severity_label);

-- Serving prediction logs written by FastAPI
CREATE TABLE IF NOT EXISTS monitoring.prediction_logs (
    id                  BIGSERIAL PRIMARY KEY,
    predicted_at        TIMESTAMP WITH TIME ZONE NOT NULL DEFAULT NOW(),
    model_name          TEXT NOT NULL,
    model_version       TEXT NOT NULL,
    predicted_class     TEXT NOT NULL,
    predicted_proba     DOUBLE PRECISION,
    latency_ms          DOUBLE PRECISION NOT NULL,
    incidence_type      TEXT,
    cause               TEXT,
    province            TEXT,
    road                TEXT,
    city_town           TEXT,
    direction           TEXT,
    latitude            DOUBLE PRECISION,
    longitude           DOUBLE PRECISION,
    pk_start            DOUBLE PRECISION,
    pk_end              DOUBLE PRECISION,
    hour                INTEGER,
    day_of_week         INTEGER,
    month               INTEGER,
    is_weekend          BOOLEAN,
    request_source      TEXT DEFAULT 'api'
);

CREATE INDEX IF NOT EXISTS idx_prediction_logs_predicted_at
    ON monitoring.prediction_logs (predicted_at);
CREATE INDEX IF NOT EXISTS idx_prediction_logs_predicted_class
    ON monitoring.prediction_logs (predicted_class);

-- Evidently summary drift metrics consumed by Grafana
CREATE TABLE IF NOT EXISTS monitoring.drift_metrics (
    id                  BIGSERIAL PRIMARY KEY,
    run_at              TIMESTAMP WITH TIME ZONE NOT NULL DEFAULT NOW(),
    reference_window    TEXT NOT NULL,
    current_window      TEXT NOT NULL,
    n_reference         INTEGER NOT NULL,
    n_current           INTEGER NOT NULL,
    dataset_drift       BOOLEAN NOT NULL,
    drift_share         DOUBLE PRECISION NOT NULL,
    n_drifted_columns   INTEGER NOT NULL,
    n_total_columns     INTEGER NOT NULL,
    prediction_drift    DOUBLE PRECISION,
    report_s3_uri       TEXT
);

CREATE INDEX IF NOT EXISTS idx_drift_metrics_run_at
    ON monitoring.drift_metrics (run_at);

-- Evidently per-column drift metrics consumed by Grafana
CREATE TABLE IF NOT EXISTS monitoring.column_drift_metrics (
    id                  BIGSERIAL PRIMARY KEY,
    drift_run_id        BIGINT REFERENCES monitoring.drift_metrics(id) ON DELETE CASCADE,
    run_at              TIMESTAMP WITH TIME ZONE NOT NULL DEFAULT NOW(),
    column_name         TEXT NOT NULL,
    column_type         TEXT NOT NULL,
    stattest_name       TEXT NOT NULL,
    drift_score         DOUBLE PRECISION NOT NULL,
    drift_detected      BOOLEAN NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_column_drift_run_at
    ON monitoring.column_drift_metrics (run_at);
CREATE INDEX IF NOT EXISTS idx_column_drift_column_name
    ON monitoring.column_drift_metrics (column_name);

-- ============================================================================
-- v2 Multimodal Enrichment Tables (Meters, Flows, Weather, Cameras & CV)
-- ============================================================================

CREATE TABLE IF NOT EXISTS dw.traffic_meters (
    meter_id        TEXT PRIMARY KEY,
    source_id       TEXT,
    meter_code      TEXT,
    description     TEXT,
    province        TEXT,
    municipality    TEXT,
    latitude        DOUBLE PRECISION NOT NULL,
    longitude       DOUBLE PRECISION NOT NULL,
    updated_at      TIMESTAMP WITH TIME ZONE NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS dw.traffic_flows (
    meter_id        TEXT NOT NULL,
    source_id       TEXT,
    flow_date       DATE NOT NULL,
    time_rank       TEXT NOT NULL,
    slot_start_min  INTEGER NOT NULL,
    total_vehicles  INTEGER,
    speed_avg       DOUBLE PRECISION,
    ingested_at     TIMESTAMP WITH TIME ZONE NOT NULL DEFAULT NOW(),
    PRIMARY KEY (meter_id, flow_date, time_rank)
);

CREATE INDEX IF NOT EXISTS idx_traffic_flows_date_slot
    ON dw.traffic_flows (flow_date, slot_start_min);

CREATE TABLE IF NOT EXISTS dw.weather_observations (
    province        TEXT NOT NULL,
    obs_date        DATE NOT NULL,
    hour            INTEGER NOT NULL,
    temp_c          DOUBLE PRECISION,
    precip_mm       DOUBLE PRECISION,
    precip_3h_mm    DOUBLE PRECISION,
    wind_gust_kmh   DOUBLE PRECISION,
    weather_code    INTEGER,
    source          TEXT DEFAULT 'open_meteo',
    ingested_at     TIMESTAMP WITH TIME ZONE NOT NULL DEFAULT NOW(),
    PRIMARY KEY (province, obs_date, hour)
);

CREATE INDEX IF NOT EXISTS idx_weather_obs_date_hour
    ON dw.weather_observations (obs_date, hour);

CREATE TABLE IF NOT EXISTS dw.traffic_cameras (
    camera_id       TEXT PRIMARY KEY,
    source_id       TEXT,
    camera_name     TEXT,
    road            TEXT,
    kilometer       DOUBLE PRECISION,
    address         TEXT,
    province        TEXT,
    url_image       TEXT,
    latitude        DOUBLE PRECISION,
    longitude       DOUBLE PRECISION,
    updated_at      TIMESTAMP WITH TIME ZONE NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS dw.camera_cv_features (
    id                        BIGSERIAL PRIMARY KEY,
    camera_id                 TEXT NOT NULL,
    captured_at               TIMESTAMP WITH TIME ZONE NOT NULL,
    cam_brightness_mean       DOUBLE PRECISION,
    cam_contrast_std          DOUBLE PRECISION,
    cam_edge_density          DOUBLE PRECISION,
    cam_fog_visibility_score  DOUBLE PRECISION,
    cam_road_clutter_score    DOUBLE PRECISION,
    cam_vehicle_count         INTEGER,
    cam_heavy_vehicle_count   INTEGER,
    image_width               INTEGER,
    image_height              INTEGER,
    snapshot_s3_uri           TEXT
);

CREATE INDEX IF NOT EXISTS idx_camera_cv_cam_time
    ON dw.camera_cv_features (camera_id, captured_at DESC);
