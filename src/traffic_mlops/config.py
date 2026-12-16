"""Centralized application settings loaded from environment variables."""

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Configuration shared across ingestion, training, serving, and monitoring."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # PostgreSQL
    postgres_user: str = "mlops"
    postgres_password: str = "mlops_password"
    postgres_host: str = "localhost"
    postgres_port: int = 5432
    postgres_dw_db: str = "traffic_dw"

    # MinIO / S3
    minio_endpoint: str = "http://localhost:9000"
    aws_access_key_id: str = "minioadmin"
    aws_secret_access_key: str = "minioadmin"
    aws_default_region: str = "us-east-1"
    minio_bucket_raw: str = "raw-traffic"
    minio_bucket_mlflow: str = "mlflow-artifacts"
    minio_bucket_evidently: str = "evidently-reports"
    minio_bucket_snapshots: str = "cctv-snapshots"

    # MLflow
    mlflow_tracking_uri: str = "http://localhost:5000"
    mlflow_experiment_name: str = "euskadi-traffic-severity"
    mlflow_model_name: str = "euskadi-traffic-severity"
    mlflow_model_alias: str = "champion"

    # Serving & External APIs
    api_base_url: str = "http://localhost:8000"
    vision_api_url: str = "http://localhost:8001"
    reload_api_token: str = ""
    cors_origins: str = "http://localhost:8501,http://127.0.0.1:8501"
    euskadi_traffic_api_url: str = "https://api.euskadi.eus/traffic/v1.0"
    open_meteo_archive_url: str = "https://archive-api.open-meteo.com/v1/archive"
    open_meteo_forecast_url: str = "https://api.open-meteo.com/v1/forecast"
    osm_pbf_url: str = "https://download.geofabrik.de/europe/spain/pais-vasco-latest.osm.pbf"
    datex2_dtgv_url: str = "https://nap.dgt.es/datex2/dt-gv/SituationPublication/all/content.xml"

    # Security-first outbound-only accident notifications (strictly opt-in via .env)
    telegram_bot_token: str = ""
    telegram_chat_id: str = ""
    alert_webhook_url: str = ""
    alert_incidence_types: str = "Accidente"
    alert_high_severity_congestions: bool = True
    alert_min_yolo_vehicles: int = 6
    alert_require_image: bool = True

    # Public browser URLs exposed in UI chips & alert links
    public_frontend_url: str = "http://localhost:8501"
    public_mlflow_url: str = "http://localhost:5000"
    public_airflow_url: str = "http://localhost:8080"
    public_minio_url: str = "http://localhost:9001"
    public_grafana_url: str = "http://localhost:3000"
    public_api_docs_url: str = "http://localhost:8000/docs"
    public_vision_docs_url: str = "http://localhost:8001/docs"

    @property
    def alert_incidence_type_set(self) -> set[str]:
        items = {item.strip() for item in self.alert_incidence_types.split(",") if item.strip()}
        return items or {"Accidente"}

    @property
    def cors_origin_list(self) -> list[str]:
        origins = [item.strip() for item in self.cors_origins.split(",") if item.strip()]
        return origins or ["http://localhost:8501"]

    @property
    def dw_sqlalchemy_url(self) -> str:
        return (
            f"postgresql+psycopg2://{self.postgres_user}:{self.postgres_password}"
            f"@{self.postgres_host}:{self.postgres_port}/{self.postgres_dw_db}"
        )


@lru_cache
def get_settings() -> Settings:
    return Settings()
