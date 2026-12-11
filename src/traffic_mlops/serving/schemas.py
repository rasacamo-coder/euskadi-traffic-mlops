"""Pydantic v2 request and response schemas for FastAPI serving."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class TrafficIncidenceInput(BaseModel):
    """Input features describing a traffic incidence in Euskadi."""

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "incidence_type": "Accidente",
                "cause": "Alcance",
                "province": "BIZKAIA",
                "road": "A-8",
                "city_town": "Bilbao",
                "direction": "Irun",
                "latitude": 43.263,
                "longitude": -2.935,
                "pk_start": 115.0,
                "pk_end": 116.5,
                "hour": 8,
                "day_of_week": 1,
                "month": 12,
                "request_source": "api",
            }
        }
    )

    incidence_type: str = Field(
        ..., min_length=1, description="Tipo de incidencia (Accidente, Obras, etc.)"
    )
    cause: str = Field(default="Desconocida", description="Causa de la incidencia")
    province: str = Field(..., min_length=1, description="Provincia (ARABA, BIZKAIA, GIPUZKOA)")
    road: str = Field(..., min_length=1, description="Carretera afectada (ej. A-8, AP-8, N-1)")
    city_town: str | None = Field(default=None, description="Municipio")
    direction: str | None = Field(default="DESCONOCIDO", description="Sentido de circulación")
    latitude: float | None = Field(default=None, description="Latitud WGS84")
    longitude: float | None = Field(default=None, description="Longitud WGS84")
    pk_start: float | None = Field(default=None, description="Punto kilométrico inicial")
    pk_end: float | None = Field(default=None, description="Punto kilométrico final")
    start_date: str | None = Field(default=None, description="Fecha/hora ISO opcional")
    hour: int | None = Field(default=12, ge=0, le=23, description="Hora del día (0-23)")
    day_of_week: int | None = Field(
        default=2, ge=0, le=6, description="Día de semana (0=Lun..6=Dom)"
    )
    month: int | None = Field(default=6, ge=1, le=12, description="Mes (1-12)")
    request_source: str = Field(
        default="api", description="Origen de la petición (api, streamlit, batch)"
    )
    enrich_from_feature_store: bool = Field(
        default=True,
        description="Si True, completa clima/flujo desde el Feature Store cuando no se envían.",
    )
    # Optional v2 multimodal features
    temp_c: float | None = Field(default=None, description="Temperatura (°C)")
    precip_mm: float | None = Field(default=None, description="Precipitación horaria (mm)")
    precip_3h_mm: float | None = Field(default=None, description="Precipitación acumulada 3h (mm)")
    wind_gust_kmh: float | None = Field(default=None, description="Rachas de viento (km/h)")
    nearest_meter_dist_km: float | None = Field(default=None, description="Distancia a espira (km)")
    flow_vehicles_15m: float | None = Field(default=None, description="Vehículos en 15 min")
    flow_speed_avg: float | None = Field(default=None, description="Velocidad media (km/h)")
    cam_brightness_mean: float | None = Field(
        default=None, description="Luminosidad cámara [0-255]"
    )
    cam_contrast_std: float | None = Field(default=None, description="Contraste imagen cámara")
    cam_edge_density: float | None = Field(default=None, description="Densidad de bordes calzada")
    cam_fog_visibility_score: float | None = Field(
        default=None, description="Índice de visibilidad / niebla [0-1]"
    )
    cam_road_clutter_score: float | None = Field(
        default=None, description="Índice visual de ocupación [0-1]"
    )


class PredictionResponse(BaseModel):
    predicted_severity: str
    probabilities: dict[str, float]
    confidence: float
    model_name: str
    model_version: str
    latency_ms: float
    congestion_context: dict[str, Any] | None = None


class CongestionInput(BaseModel):
    """Input features to predict road speed (km/h) and congestion level for an active meter."""

    meter_id: str = Field(..., min_length=1, description="ID del sensor activo (ej. 5_521)")
    hour: int = Field(default=8, ge=0, le=23, description="Hora del día (0-23)")
    day_of_week: int = Field(default=2, ge=0, le=6, description="Día (0=Lun..6=Dom)")
    slot_start_min: int | None = Field(default=None, ge=0, le=1439)
    temp_c: float | None = Field(default=12.0)
    precip_mm: float | None = Field(default=0.0, ge=0.0)
    precip_3h_mm: float | None = Field(default=0.0, ge=0.0)
    wind_gust_kmh: float | None = Field(default=15.0, ge=0.0)


class CongestionResponse(BaseModel):
    meter_id: str
    description: str | None = None
    province: str | None = None
    hour: int | None = None
    predicted_speed_kmh: float
    free_flow_speed_kmh: float
    congestion_index: float
    congestion_level: str
    model_name: str
    model_version: str


class CongestionDayResponse(BaseModel):
    meter_id: str
    hourly: list[CongestionResponse]


class ActiveMeterInfo(BaseModel):
    meter_id: str
    province: str | None = None
    description: str | None = None
    latitude: float | None = None
    longitude: float | None = None
    free_flow_speed_kmh: float | None = None
    mean_speed_kmh: float | None = None
    readings: int | None = None


class BatchPredictionRequest(BaseModel):
    incidences: list[TrafficIncidenceInput] = Field(..., min_length=1, max_length=500)


class BatchPredictionResponse(BaseModel):
    predictions: list[PredictionResponse]
    count: int
    total_latency_ms: float


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    model_name: str
    model_version: str | None
    model_alias: str


class ModelInfoResponse(BaseModel):
    model_loaded: bool
    model_name: str
    model_version: str | None
    model_alias: str
    run_id: str | None
    metrics: dict[str, float]
    loaded_at: str | None
    congestion_model_loaded: bool = False
    congestion_model_name: str | None = None
    congestion_model_version: str | None = None
    congestion_metrics: dict[str, float] = Field(default_factory=dict)


class NearestCameraResponse(BaseModel):
    found: bool
    camera_id: str | None = None
    camera_name: str | None = None
    road: str | None = None
    kilometer: float | None = None
    province: str | None = None
    url_image: str | None = None
    distance_km: float | None = None
    cv_features: dict[str, float | int] | None = None


class LiveCameraInfo(BaseModel):
    camera_id: str
    source_id: str | None = None
    camera_name: str | None = None
    road: str | None = None
    kilometer: float | None = None
    province: str | None = None
    url_image: str | None = None
    latitude: float
    longitude: float
    is_live: bool = True


class CameraAnalysisResponse(BaseModel):
    found: bool
    camera_id: str | None = None
    camera_name: str | None = None
    road: str | None = None
    kilometer: float | None = None
    province: str | None = None
    url_image: str | None = None
    distance_km: float | None = None
    cv_features: dict[str, Any] = Field(default_factory=dict)
    yolo: dict[str, Any] = Field(default_factory=dict)
    labels: dict[str, str] = Field(default_factory=dict)
    original_image_b64: str | None = None
    annotated_image_b64: str | None = None


class CorridorStatusResponse(BaseModel):
    latitude: float
    longitude: float
    province: str
    weather: dict[str, Any] = Field(default_factory=dict)
    congestion: dict[str, Any] | None = None
    nearest_camera: CameraAnalysisResponse | None = None
