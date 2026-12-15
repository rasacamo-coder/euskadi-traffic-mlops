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
    hour: int | None = Field(default=None, ge=0, le=23, description="Hora del día (0-23)")
    day_of_week: int | None = Field(
        default=None, ge=0, le=6, description="Día de semana (0=Lun..6=Dom)"
    )
    month: int | None = Field(default=None, ge=1, le=12, description="Mes (1-12)")
    request_source: str = Field(
        default="api", description="Origen de la petición (api, streamlit, batch)"
    )
    enrich_from_feature_store: bool = Field(
        default=True,
        description="Si True, completa meteorología horaria desde PostgreSQL cuando no se envía.",
    )
    include_explanation: bool = Field(
        default=True,
        description="Si True, calcula factores clave locales (XAI) mediante oclusión por grupos.",
    )
    # Optional hourly weather features
    temp_c: float | None = Field(default=None, description="Temperatura (°C)")
    precip_mm: float | None = Field(default=None, description="Precipitación horaria (mm)")
    precip_3h_mm: float | None = Field(default=None, description="Precipitación acumulada 3h (mm)")
    wind_gust_kmh: float | None = Field(default=None, description="Rachas de viento (km/h)")
    # Optional offline OSM road geometry features
    osm_highway: str | None = Field(
        default=None, description="Tipo de vía OSM (motorway, trunk, ...)"
    )
    osm_lanes: float | None = Field(default=None, description="Carriles estimados en OSM")
    osm_maxspeed: float | None = Field(default=None, description="Velocidad máxima OSM (km/h)")
    osm_is_tunnel: float | None = Field(default=None, description="1 si el tramo está en túnel")
    osm_is_bridge: float | None = Field(
        default=None, description="1 si el tramo es puente/viaducto"
    )
    osm_is_link: float | None = Field(default=None, description="1 si es ramal/enlace")


class ExplanationFactor(BaseModel):
    feature: str
    value: str
    impact: float
    direction: str


class PredictionResponse(BaseModel):
    predicted_severity: str
    probabilities: dict[str, float]
    confidence: float
    model_name: str
    model_version: str
    latency_ms: float
    explanation: list[ExplanationFactor] = Field(default_factory=list)
    context_applied: dict[str, Any] = Field(default_factory=dict)


class BatchPredictionRequest(BaseModel):
    incidences: list[TrafficIncidenceInput] = Field(..., min_length=1, max_length=2000)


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
    feature_importances: dict[str, float] = Field(default_factory=dict)
    feature_set_version: str | None = None
    n_features: int | None = None
    permutation_importances: dict[str, float] = Field(default_factory=dict)
    evaluation_summary: dict[str, Any] = Field(default_factory=dict)
