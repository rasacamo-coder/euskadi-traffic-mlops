"""Lightweight CPU image feature extraction and spatial camera lookup."""

from __future__ import annotations

import io
import math
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
from scipy.ndimage import laplace, sobel

EARTH_RADIUS_KM = 6371.0
ANALYSIS_WIDTH = 320
ROI_TOP_FRACTION = 0.35
EDGE_THRESHOLD = 35.0


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Compute great-circle distance in kilometers between two WGS84 points."""
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2.0) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2.0) ** 2
    return 2.0 * EARTH_RADIUS_KM * math.asin(min(1.0, math.sqrt(a)))


def _load_analysis_array(image_bytes: bytes) -> tuple[np.ndarray, int, int]:
    """Decode JPEG/PNG bytes into a float RGB array resized to the analysis width."""
    with Image.open(io.BytesIO(image_bytes)) as img:
        orig_w, orig_h = img.size
        rgb = img.convert("RGB")
        if orig_w > ANALYSIS_WIDTH:
            new_h = max(1, int(round(orig_h * (ANALYSIS_WIDTH / orig_w))))
            rgb = rgb.resize((ANALYSIS_WIDTH, new_h), Image.Resampling.BILINEAR)
        arr = np.asarray(rgb, dtype=np.float32)
    return arr, orig_w, orig_h


def _roi_luma(arr: np.ndarray) -> tuple[np.ndarray, int]:
    h = arr.shape[0]
    roi_top = int(h * ROI_TOP_FRACTION)
    roi = arr[roi_top:, :]
    if roi.size == 0:
        roi, roi_top = arr, 0
    luma = 0.299 * roi[:, :, 0] + 0.587 * roi[:, :, 1] + 0.114 * roi[:, :, 2]
    return luma, roi_top


def extract_camera_cv_features(
    image_bytes: bytes,
    use_yolo: bool = True,
) -> dict[str, float | int]:
    """Extract lightweight, drift-monitorable traffic & visibility features on CPU."""
    arr, orig_w, orig_h = _load_analysis_array(image_bytes)
    # Focus on the lower 65% road ROI to avoid sky/header overlays dominating stats
    luma, _ = _roi_luma(arr)

    brightness_mean = float(np.mean(luma))
    contrast_std = float(np.std(luma))

    gx = sobel(luma, axis=1)
    gy = sobel(luma, axis=0)
    grad_mag = np.hypot(gx, gy)
    edge_density = float(np.mean(grad_mag > EDGE_THRESHOLD))

    lap_var = float(np.var(laplace(luma)))
    # Combine sharpness (Laplacian variance) and contrast into a bounded [0, 1] visibility score
    sharpness_norm = min(1.0, math.log1p(lap_var) / 9.0)
    contrast_norm = min(1.0, contrast_std / 65.0)
    fog_visibility_score = round(0.6 * sharpness_norm + 0.4 * contrast_norm, 4)

    # Fallback heuristic occupancy when YOLO is disabled/unavailable
    road_clutter_score = round(min(1.0, 0.7 * (edge_density / 0.45) + 0.3 * contrast_norm), 4)

    result: dict[str, float | int] = {
        "cam_brightness_mean": round(brightness_mean, 2),
        "cam_contrast_std": round(contrast_std, 2),
        "cam_edge_density": round(edge_density, 4),
        "cam_fog_visibility_score": fog_visibility_score,
        "cam_road_clutter_score": road_clutter_score,
        "image_width": int(orig_w),
        "image_height": int(orig_h),
    }

    if use_yolo:
        from traffic_mlops.vision.yolo_detector import detect_vehicles

        yolo_res = detect_vehicles(image_bytes)
        if yolo_res.get("yolo_available"):
            veh_count = int(yolo_res["vehicle_count"])
            heavy_count = int(yolo_res["heavy_vehicles"])
            result["cam_vehicle_count"] = veh_count
            result["cam_heavy_vehicle_count"] = heavy_count
            result["cam_road_clutter_score"] = round(min(1.0, veh_count / 15.0), 4)

    return result


def render_camera_analysis(image_bytes: bytes) -> dict[str, bytes]:
    """Render what the CV module 'sees': analyzed road area and detected edges (PNG bytes).

    - ``roi_png``: the frame with the analyzed road area outlined and the ignored sky dimmed.
    - ``edges_png``: dimmed grayscale frame with every detected edge pixel painted yellow.
    """
    arr, _, _ = _load_analysis_array(image_bytes)
    luma, roi_top = _roi_luma(arr)
    h, w = arr.shape[0], arr.shape[1]

    roi_img = Image.fromarray(arr.astype(np.uint8))
    shade = Image.new("RGBA", roi_img.size, (0, 0, 0, 0))
    shade_draw = ImageDraw.Draw(shade)
    shade_draw.rectangle([0, 0, w, roi_top], fill=(0, 0, 0, 150))
    roi_img = Image.alpha_composite(roi_img.convert("RGBA"), shade)
    draw = ImageDraw.Draw(roi_img)
    draw.rectangle([1, roi_top, w - 2, h - 2], outline=(0, 230, 118, 255), width=3)
    draw.text((6, max(roi_top - 14, 2)), "zona analizada", fill=(0, 230, 118, 255))

    gx = sobel(luma, axis=1)
    gy = sobel(luma, axis=0)
    edges = np.hypot(gx, gy) > EDGE_THRESHOLD
    gray_full = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
    base = np.repeat((gray_full * 0.35)[:, :, None], 3, axis=2)
    overlay = base.copy()
    roi_view = overlay[roi_top:, :]
    roi_view[edges] = np.array([255.0, 214.0, 0.0])
    edges_img = Image.fromarray(np.clip(overlay, 0, 255).astype(np.uint8))

    def _to_png(img: Image.Image) -> bytes:
        buf = io.BytesIO()
        img.convert("RGB").save(buf, format="PNG")
        return buf.getvalue()

    return {"roi_png": _to_png(roi_img), "edges_png": _to_png(edges_img)}


def describe_camera_features(feats: dict[str, Any]) -> dict[str, str]:
    """Translate the numeric CV features into plain-language labels for the UI."""
    brightness = float(feats.get("cam_brightness_mean", 0.0))
    visibility = float(feats.get("cam_fog_visibility_score", 0.0))
    clutter = float(feats.get("cam_road_clutter_score", 0.0))

    if brightness < 60:
        light = "Noche o muy oscuro"
    elif brightness < 110:
        light = "Poca luz"
    else:
        light = "De día"

    if visibility >= 0.6:
        vis = "Buena"
    elif visibility >= 0.4:
        vis = "Regular"
    else:
        vis = "Mala (posible niebla, lluvia o lente sucia)"

    if "cam_vehicle_count" in feats:
        veh = int(feats["cam_vehicle_count"])
        if veh == 0:
            traffic = "Sin vehículos detectados"
        elif veh <= 5:
            traffic = f"Fluido ({veh} vehículos)"
        elif veh <= 14:
            traffic = f"Moderado ({veh} vehículos)"
        else:
            traffic = f"Denso ({veh} vehículos)"
        return {"luz": light, "visibilidad": vis, "actividad": traffic, "trafico": traffic}

    if clutter >= 0.7:
        activity = "Alta (muchos contornos en la calzada)"
    elif clutter >= 0.4:
        activity = "Media"
    else:
        activity = "Baja (calzada despejada o imagen plana)"

    return {"luz": light, "visibilidad": vis, "actividad": activity}


_LIVE_SOURCE_PRIORITY = {"2": 0, "6": 1}


def find_nearest_cameras(
    lat: float,
    lon: float,
    cameras_df: pd.DataFrame,
    max_km: float = 5.0,
    require_image: bool = True,
    max_candidates: int = 20,
    prioritize_live_sources: bool = False,
) -> list[dict[str, Any]]:
    """Return ordered metadata and distance of cameras within `max_km`."""
    if cameras_df.empty or pd.isna(lat) or pd.isna(lon):
        return []

    df = cameras_df.dropna(subset=["latitude", "longitude"]).copy()
    if require_image and "url_image" in df.columns:
        df = df[df["url_image"].fillna("").astype(str).str.startswith("http")]
    if df.empty:
        return []

    matches: list[tuple[tuple[int, float], dict[str, Any]]] = []
    for _, row in df.iterrows():
        dist = haversine_km(float(lat), float(lon), float(row["latitude"]), float(row["longitude"]))
        if dist <= max_km:
            item = row.to_dict()
            item["distance_km"] = round(dist, 3)
            src = str(item.get("source_id") or "")
            rank = _LIVE_SOURCE_PRIORITY.get(src, 2) if prioritize_live_sources else 0
            matches.append(((rank, dist), item))

    matches.sort(key=lambda pair: pair[0])
    return [item for _, item in matches[:max_candidates]]


def find_nearest_camera(
    lat: float,
    lon: float,
    cameras_df: pd.DataFrame,
    max_km: float = 5.0,
    require_image: bool = True,
) -> dict[str, Any] | None:
    """Return metadata and distance of the closest valid camera within `max_km`."""
    candidates = find_nearest_cameras(
        lat=lat,
        lon=lon,
        cameras_df=cameras_df,
        max_km=max_km,
        require_image=require_image,
        max_candidates=1,
        prioritize_live_sources=False,
    )
    return candidates[0] if candidates else None
