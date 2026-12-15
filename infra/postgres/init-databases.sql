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
-- Hourly Provincial Weather Enrichment (Open-Meteo)
-- ============================================================================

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

-- ============================================================================
-- First-Seen CCTV Visual Snapshots (t0 capture via Vision API YOLO)
-- ============================================================================

CREATE TABLE IF NOT EXISTS dw.incidence_snapshots (
    incidence_id      TEXT PRIMARY KEY,
    captured_at       TIMESTAMP WITH TIME ZONE NOT NULL DEFAULT NOW(),
    incidence_start   TIMESTAMP WITH TIME ZONE,
    incidence_type    TEXT NOT NULL,
    province          TEXT NOT NULL,
    road              TEXT,
    camera_id         TEXT,
    camera_name       TEXT,
    distance_km       DOUBLE PRECISION,
    status            TEXT NOT NULL,
    vehicle_count     INTEGER,
    cars              INTEGER,
    heavy_vehicles    INTEGER,
    traffic_label     TEXT,
    light_label       TEXT,
    visibility_label  TEXT,
    original_s3_uri   TEXT,
    annotated_s3_uri  TEXT,
    reason            TEXT,
    notified_at       TIMESTAMP WITH TIME ZONE
);

CREATE INDEX IF NOT EXISTS idx_incidence_snapshots_captured_at
    ON dw.incidence_snapshots (captured_at DESC);
CREATE INDEX IF NOT EXISTS idx_incidence_snapshots_status
    ON dw.incidence_snapshots (status);

-- ============================================================================
-- Offline OpenStreetMap Road Geometry Context (Geofabrik Basque Country PBF)
-- ============================================================================

CREATE TABLE IF NOT EXISTS dw.osm_road_segments (
    segment_id      TEXT PRIMARY KEY,
    way_id          BIGINT NOT NULL,
    road_ref        TEXT,
    road_name       TEXT,
    highway_type    TEXT NOT NULL,
    lanes           INTEGER,
    maxspeed_kmh    INTEGER,
    is_tunnel       BOOLEAN NOT NULL DEFAULT FALSE,
    is_bridge       BOOLEAN NOT NULL DEFAULT FALSE,
    is_oneway       BOOLEAN NOT NULL DEFAULT FALSE,
    is_link         BOOLEAN NOT NULL DEFAULT FALSE,
    lat             DOUBLE PRECISION NOT NULL,
    lon             DOUBLE PRECISION NOT NULL,
    updated_at      TIMESTAMP WITH TIME ZONE NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_osm_road_segments_ref
    ON dw.osm_road_segments (road_ref);
CREATE INDEX IF NOT EXISTS idx_osm_road_segments_coords
    ON dw.osm_road_segments (lat, lon);

-- ============================================================================
-- DT-GV DATEX II Passive Collector (NAP DGT Basque Country Situation Feed)
-- ============================================================================

CREATE TABLE IF NOT EXISTS dw.datex2_situations (
    record_id             TEXT NOT NULL,
    record_version        INTEGER NOT NULL,
    captured_at           TIMESTAMP WITH TIME ZONE NOT NULL DEFAULT NOW(),
    creation_time         TIMESTAMP WITH TIME ZONE,
    version_time          TIMESTAMP WITH TIME ZONE,
    record_type           TEXT NOT NULL,
    detail_subtype        TEXT,
    road_number           TEXT,
    province              TEXT,
    municipality          TEXT,
    latitude              DOUBLE PRECISION,
    longitude             DOUBLE PRECISION,
    length_affected_m     DOUBLE PRECISION,
    lanes_restricted      INTEGER,
    road_layout_effect    TEXT,
    traffic_restriction   TEXT,
    cause_description     TEXT,
    impact_on_traffic     TEXT,
    delays_type           TEXT,
    PRIMARY KEY (record_id, record_version)
);

CREATE INDEX IF NOT EXISTS idx_datex2_situations_road
    ON dw.datex2_situations (road_number);
CREATE INDEX IF NOT EXISTS idx_datex2_situations_captured
    ON dw.datex2_situations (captured_at DESC);
