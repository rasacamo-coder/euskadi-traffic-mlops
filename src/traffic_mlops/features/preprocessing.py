"""Feature engineering and domain cleaning shared across train, serving, and monitoring."""

from __future__ import annotations

import re
import unicodedata
from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# Basque Country geographic bounding box (with small margin)
EUSKADI_LAT_MIN, EUSKADI_LAT_MAX = 42.3, 43.6
EUSKADI_LON_MIN, EUSKADI_LON_MAX = -3.6, -1.6

OSM_CATEGORICAL_FEATURES = ["osm_highway"]

CATEGORICAL_FEATURES = [
    "incidence_type",
    "cause",
    "province",
    "road_clean",
    "direction_clean",
    "time_slot",
    *OSM_CATEGORICAL_FEATURES,
]

WEATHER_FEATURES = [
    "temp_c",
    "precip_mm",
    "precip_3h_mm",
    "wind_gust_kmh",
    "is_freezing_risk",
    "is_heavy_rain",
]

OSM_NUMERIC_FEATURES = [
    "osm_lanes",
    "osm_maxspeed",
    "osm_is_tunnel",
    "osm_is_bridge",
    "osm_is_link",
]

UNPLANNED_INCIDENCE_TYPES = {
    "Accidente",
    "Seguridad vial",
    "Meteorológica",
    "Retención",
}

NUMERIC_FEATURES = [
    "latitude",
    "longitude",
    "pk_start",
    "pk_end",
    "segment_length_km",
    "hour",
    "day_of_week",
    "month",
    "day_of_year_sin",
    "day_of_year_cos",
    "is_weekend",
    "has_valid_coords",
    *WEATHER_FEATURES,
    *OSM_NUMERIC_FEATURES,
]

ALL_MODEL_FEATURES = CATEGORICAL_FEATURES + NUMERIC_FEATURES

SEVERITY_CLASSES = ["BAJA", "MEDIA", "ALTA"]


def _strip_accents(text: str) -> str:
    nfkd = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in nfkd if not unicodedata.combining(ch))


def normalize_text(value: Any, default: str = "DESCONOCIDO") -> str:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return default
    cleaned = str(value).strip()
    if not cleaned or cleaned.upper() in {"NONE", "NULL", "NAN", "NO DISPONIBLE"}:
        return default
    return cleaned


def normalize_province(value: Any) -> str:
    """Normalize heterogeneous province strings returned by Open Data Euskadi."""
    raw = _strip_accents(normalize_text(value, default="OTRA")).upper()
    if "BIZKAIA" in raw or "VIZCAYA" in raw:
        return "BIZKAIA"
    if "GIPUZKOA" in raw or "GUIPUZCOA" in raw:
        return "GIPUZKOA"
    if "ARABA" in raw or "ALAVA" in raw:
        return "ARABA"
    return "OTRA"


def normalize_road(value: Any) -> str:
    """Standardize road codes such as 'AP-1 ', 'N - 637', 'bi-636', etc."""
    raw = normalize_text(value, default="DESCONOCIDA").upper()
    raw = re.sub(r"\s*-\s*", "-", raw)
    raw = re.sub(r"\s+", " ", raw).strip()
    return raw


_INCIDENCE_TYPE_ALIASES: dict[str, str] = {
    "OBRA": "Obras",
    "OBRAS": "Obras",
    "OTRO": "Otras incidencias",
    "OTROS": "Otras incidencias",
    "OTRAS INCIDENCIAS": "Otras incidencias",
    "EVEN": "Evento",
    "EVENTO": "Evento",
    "METEOROLOGICA": "Meteorológica",
    "RETENCION": "Retención",
    "SEGURIDAD VIAL": "Seguridad vial",
    "ACCIDENTE": "Accidente",
}


def normalize_incidence_type(value: Any) -> str:
    """Unify synonymous raw incidenceType strings returned by Open Data Euskadi."""
    cleaned = normalize_text(value, default="DESCONOCIDO")
    key = _strip_accents(cleaned).upper()
    return _INCIDENCE_TYPE_ALIASES.get(key, cleaned)


def normalize_severity_level(incidence_level: Any) -> str | None:
    """Map raw Open Data Euskadi incidenceLevel strings to 3 clean severity classes.

    Returns:
        - 'BAJA'  : Blanco, Verde, or open mountain pass
        - 'MEDIA' : Amarillo, Precaución, Cadenas
        - 'ALTA'  : Rojo, Negro, Cerrado
        - None    : Missing / unlabeled record
    """
    if incidence_level is None or (
        isinstance(incidence_level, float) and np.isnan(incidence_level)
    ):
        return None
    raw = _strip_accents(str(incidence_level).strip()).upper()
    if not raw or raw in {"NONE", "NULL", "NAN"}:
        return None

    if any(token in raw for token in ("ROJO", "NEGRO", "CERRADO", "CORTADO", "MUY GRAVE")):
        return "ALTA"
    if any(token in raw for token in ("AMARILLO", "CADENAS", "PRECAUCION", "MODERAD")):
        return "MEDIA"
    if any(token in raw for token in ("BLANCO", "VERDE", "ABIERTO", "BAJ", "LEVE")):
        return "BAJA"
    return None


def safe_float(value: Any) -> float:
    if value is None:
        return float("nan")
    try:
        val = float(str(value).replace(",", ".").strip())
        return val
    except (ValueError, TypeError):
        return float("nan")


def clean_coordinates(lat: Any, lon: Any) -> tuple[float, float]:
    lat_f = safe_float(lat)
    lon_f = safe_float(lon)
    if np.isnan(lat_f) or np.isnan(lon_f):
        return float("nan"), float("nan")
    if EUSKADI_LAT_MIN <= lat_f <= EUSKADI_LAT_MAX and EUSKADI_LON_MIN <= lon_f <= EUSKADI_LON_MAX:
        return lat_f, lon_f
    return float("nan"), float("nan")


def _compute_time_slot(hour: int) -> str:
    if 0 <= hour < 6:
        return "madrugada"
    if 6 <= hour < 10:
        return "hora_punta_manana"
    if 10 <= hour < 15:
        return "mediodia"
    if 15 <= hour < 20:
        return "hora_punta_tarde"
    return "noche"


def normalize_raw_record(record: dict[str, Any], raw_date: str) -> dict[str, Any]:
    """Convert one raw API JSON object into a clean warehouse row dictionary."""
    lat, lon = clean_coordinates(record.get("latitude"), record.get("longitude"))
    pk_start = safe_float(record.get("pkStart"))
    pk_end = safe_float(record.get("pkEnd"))

    start_date_raw = record.get("startDate")
    end_date_raw = record.get("endDate")
    start_dt = _parse_iso_datetime(start_date_raw)
    end_dt = _parse_iso_datetime(end_date_raw)

    incidence_level_raw = record.get("incidenceLevel")
    severity_label = normalize_severity_level(incidence_level_raw)

    return {
        "incidence_id": str(record.get("incidenceId") or "").strip(),
        "source_id": str(record.get("sourceId") or "").strip() or None,
        "incidence_type": normalize_incidence_type(record.get("incidenceType")),
        "autonomous_region": normalize_text(record.get("autonomousRegion"), default="Euskadi"),
        "province": normalize_province(record.get("province")),
        "cause": normalize_text(record.get("cause")),
        "city_town": normalize_text(record.get("cityTown")),
        "start_date": start_dt,
        "end_date": end_dt,
        "pk_start": None if np.isnan(pk_start) else pk_start,
        "pk_end": None if np.isnan(pk_end) else pk_end,
        "direction": normalize_text(record.get("direction")),
        "incidence_name": normalize_text(record.get("incidenceName"), default=""),
        "incidence_level": str(incidence_level_raw).strip() if incidence_level_raw else None,
        "road": normalize_road(record.get("road")),
        "latitude": None if np.isnan(lat) else lat,
        "longitude": None if np.isnan(lon) else lon,
        "severity_label": severity_label,
        "raw_date": raw_date,
    }


def _parse_iso_datetime(value: Any) -> datetime | None:
    if not value:
        return None
    if isinstance(value, datetime):
        return value
    try:
        return datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except ValueError:
        return None


def extract_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create the exact feature DataFrame expected by the scikit-learn pipeline.

    Works identically for Data Warehouse rows (with `start_date`) and serving payloads
    (which may pass explicit `hour`, `day_of_week`, `month` or `start_date`).
    """
    out = pd.DataFrame(index=df.index)

    out["incidence_type"] = df.get("incidence_type", pd.Series("DESCONOCIDO", index=df.index)).map(
        normalize_incidence_type
    )
    out["cause"] = df.get("cause", pd.Series("DESCONOCIDO", index=df.index)).map(normalize_text)
    out["province"] = df.get("province", pd.Series("OTRA", index=df.index)).map(normalize_province)
    out["road_clean"] = df.get("road", pd.Series("DESCONOCIDA", index=df.index)).map(normalize_road)
    out["direction_clean"] = df.get("direction", pd.Series("DESCONOCIDO", index=df.index)).map(
        lambda v: normalize_text(v).upper()
    )

    lat_series = df.get("latitude", pd.Series(np.nan, index=df.index))
    lon_series = df.get("longitude", pd.Series(np.nan, index=df.index))
    cleaned_coords = [
        clean_coordinates(la, lo) for la, lo in zip(lat_series, lon_series, strict=False)
    ]
    out["latitude"] = [c[0] for c in cleaned_coords]
    out["longitude"] = [c[1] for c in cleaned_coords]
    out["has_valid_coords"] = (~out["latitude"].isna() & ~out["longitude"].isna()).astype(int)

    out["pk_start"] = df.get("pk_start", pd.Series(np.nan, index=df.index)).map(safe_float)
    out["pk_end"] = df.get("pk_end", pd.Series(np.nan, index=df.index)).map(safe_float)
    out["segment_length_km"] = (out["pk_end"] - out["pk_start"]).abs().fillna(0.0)

    # Temporal features from start_date or explicit columns
    if "start_date" in df.columns and df["start_date"].notna().any():
        ts = pd.to_datetime(df["start_date"], errors="coerce", utc=True)
        hour = ts.dt.hour.fillna(df["hour"] if "hour" in df.columns else 12).astype(int)
        dow = ts.dt.dayofweek.fillna(
            df["day_of_week"] if "day_of_week" in df.columns else 2
        ).astype(int)
        month = ts.dt.month.fillna(df["month"] if "month" in df.columns else 6).astype(int)
        doy_fallback = pd.Series(month.astype(float) * 30.4, index=df.index)
        day_of_year = ts.dt.dayofyear.astype(float).fillna(doy_fallback)
    else:
        hour = (
            pd.to_numeric(df.get("hour", pd.Series(12, index=df.index)), errors="coerce")
            .fillna(12)
            .astype(int)
        )
        dow = (
            pd.to_numeric(df.get("day_of_week", pd.Series(2, index=df.index)), errors="coerce")
            .fillna(2)
            .astype(int)
        )
        month = (
            pd.to_numeric(df.get("month", pd.Series(6, index=df.index)), errors="coerce")
            .fillna(6)
            .astype(int)
        )
        day_of_year = pd.Series(month.astype(float) * 30.4, index=df.index)

    out["hour"] = hour.clip(0, 23)
    out["day_of_week"] = dow.clip(0, 6)
    out["month"] = month.clip(1, 12)
    angle = 2.0 * np.pi * (day_of_year.clip(1.0, 366.0) / 365.25)
    out["day_of_year_sin"] = np.sin(angle)
    out["day_of_year_cos"] = np.cos(angle)
    out["is_weekend"] = (out["day_of_week"] >= 5).astype(int)
    out["time_slot"] = out["hour"].map(_compute_time_slot)

    # Optional hourly weather numeric features (preserved as NaN when absent)
    raw_weather_cols = ["temp_c", "precip_mm", "precip_3h_mm", "wind_gust_kmh"]
    for col in raw_weather_cols:
        if col in df.columns:
            out[col] = df[col].map(safe_float)
        else:
            out[col] = np.nan

    out["is_freezing_risk"] = np.where(
        out["temp_c"].notna(), (out["temp_c"] <= 2.0).astype(float), np.nan
    )
    out["is_heavy_rain"] = np.where(
        out["precip_mm"].notna(), (out["precip_mm"] >= 4.0).astype(float), np.nan
    )

    # Optional offline OpenStreetMap structural road attributes
    if "osm_highway" in df.columns:
        out["osm_highway"] = df["osm_highway"].map(
            lambda v: normalize_text(v, default="DESCONOCIDO")
        )
    else:
        out["osm_highway"] = "DESCONOCIDO"

    for col in OSM_NUMERIC_FEATURES:
        if col in df.columns:
            out[col] = df[col].map(safe_float)
        else:
            out[col] = np.nan

    return out[ALL_MODEL_FEATURES]


def build_preprocessor() -> ColumnTransformer:
    """Build the scikit-learn ColumnTransformer for numeric & categorical features."""
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="constant", fill_value="DESCONOCIDO")),
            (
                "encoder",
                OneHotEncoder(
                    handle_unknown="ignore",
                    min_frequency=3,
                    sparse_output=False,
                ),
            ),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, NUMERIC_FEATURES),
            ("cat", categorical_pipeline, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )
