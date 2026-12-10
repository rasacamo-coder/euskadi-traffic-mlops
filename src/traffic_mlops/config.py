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
    minio_bucket_cameras: str = "camera-snapshots"

    # MLflow
    mlflow_tracking_uri: str = "http://localhost:5000"
    mlflow_experiment_name: str = "euskadi-traffic-severity"
    mlflow_model_name: str = "euskadi-traffic-severity"
    mlflow_congestion_model_name: str = "euskadi-traffic-congestion"
    mlflow_model_alias: str = "champion"

    # YOLOv8n ONNX Vision
    yolo_model_path: str = ""
    yolo_model_url: str = "https://huggingface.co/Kalray/yolov8/resolve/main/yolov8n.onnx"
    yolo_conf_threshold: float = 0.25
    yolo_iou_threshold: float = 0.45

    # Serving & External APIs
    api_base_url: str = "http://localhost:8000"
    euskadi_traffic_api_url: str = "https://api.euskadi.eus/traffic/v1.0"
    open_meteo_archive_url: str = "https://archive-api.open-meteo.com/v1/archive"
    open_meteo_forecast_url: str = "https://api.open-meteo.com/v1/forecast"
    euskalmet_api_url: str = "https://api.euskadi.eus/euskalmet"
    euskalmet_private_key_path: str | None = None
    euskalmet_email: str | None = None
    euskalmet_issuer: str = "euskadi-traffic-mlops"

    @property
    def dw_sqlalchemy_url(self) -> str:
        return (
            f"postgresql+psycopg2://{self.postgres_user}:{self.postgres_password}"
            f"@{self.postgres_host}:{self.postgres_port}/{self.postgres_dw_db}"
        )


@lru_cache
def get_settings() -> Settings:
    return Settings()
