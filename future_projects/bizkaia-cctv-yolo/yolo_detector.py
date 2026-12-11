"""Lightweight CPU vehicle detection using YOLOv8n ONNX + onnxruntime + Pillow."""

from __future__ import annotations

import io
import logging
import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import requests
from PIL import Image, ImageDraw

logger = logging.getLogger(__name__)

DEFAULT_YOLO_MODEL_URL = "https://huggingface.co/Kalray/yolov8/resolve/main/yolov8n.onnx"
DEFAULT_YOLO_MODEL_PATH = "/opt/models/yolov8n.onnx"

# Standard COCO class IDs for road vehicles
VEHICLE_CLASSES: dict[int, str] = {
    2: "coche",
    3: "moto",
    5: "autobus",
    7: "camion",
}

VEHICLE_COLORS: dict[int, tuple[int, int, int]] = {
    2: (0, 230, 118),  # Green for cars
    3: (0, 212, 255),  # Cyan for motorcycles
    5: (255, 171, 0),  # Amber for buses
    7: (255, 82, 82),  # Red-orange for trucks
}

YOLO_INPUT_SIZE = 640


def letterbox_image(
    img: Image.Image,
    target_size: int = YOLO_INPUT_SIZE,
) -> tuple[np.ndarray, float, int, int]:
    """Resize preserving aspect ratio with gray padding -> NCHW float32 [0, 1] tensor."""
    rgb = img.convert("RGB")
    orig_w, orig_h = rgb.size
    scale = min(target_size / max(orig_w, 1), target_size / max(orig_h, 1))
    new_w = max(1, int(round(orig_w * scale)))
    new_h = max(1, int(round(orig_h * scale)))

    resized = rgb.resize((new_w, new_h), Image.Resampling.BILINEAR)
    canvas = Image.new("RGB", (target_size, target_size), (114, 114, 114))
    pad_x = (target_size - new_w) // 2
    pad_y = (target_size - new_h) // 2
    canvas.paste(resized, (pad_x, pad_y))

    arr = np.asarray(canvas, dtype=np.float32) / 255.0
    tensor = np.transpose(arr, (2, 0, 1))[None, ...]
    return np.ascontiguousarray(tensor), float(scale), int(pad_x), int(pad_y)


def nms_numpy(
    boxes: np.ndarray,
    scores: np.ndarray,
    iou_threshold: float = 0.45,
) -> list[int]:
    """Pure NumPy Non-Maximum Suppression over [x1, y1, x2, y2] boxes."""
    if len(boxes) == 0:
        return []

    x1 = boxes[:, 0]
    y1 = boxes[:, 1]
    x2 = boxes[:, 2]
    y2 = boxes[:, 3]
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    order = scores.argsort()[::-1]

    keep: list[int] = []
    while order.size > 0:
        idx = int(order[0])
        keep.append(idx)
        if order.size == 1:
            break
        xx1 = np.maximum(x1[idx], x1[order[1:]])
        yy1 = np.maximum(y1[idx], y1[order[1:]])
        xx2 = np.minimum(x2[idx], x2[order[1:]])
        yy2 = np.minimum(y2[idx], y2[order[1:]])

        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        union = np.maximum(areas[idx] + areas[order[1:]] - inter, 1e-6)
        iou = inter / union
        order = order[1:][iou <= iou_threshold]
    return keep


def decode_yolov8_output(
    raw_output: np.ndarray,
    orig_w: int,
    orig_h: int,
    scale: float,
    pad_x: int,
    pad_y: int,
    conf_threshold: float = 0.25,
    iou_threshold: float = 0.45,
) -> list[dict[str, Any]]:
    """Decode raw YOLOv8 ONNX output tensor into original-image vehicle detections."""
    preds = np.asarray(raw_output, dtype=np.float32)
    if preds.ndim == 3:
        preds = preds[0]
    if preds.ndim != 2:
        return []

    # Standard YOLOv8 ONNX output is (84, 8400); transpose if (8400, 84)
    if preds.shape[0] != 84 and preds.shape[1] == 84:
        preds = preds.T
    if preds.shape[0] < 84:
        return []

    boxes_cxcywh = preds[:4, :].T
    class_scores = preds[4:, :].T
    vehicle_ids = np.array(sorted(VEHICLE_CLASSES.keys()), dtype=np.int64)
    veh_scores = class_scores[:, vehicle_ids]

    best_rel_idx = np.argmax(veh_scores, axis=1)
    best_scores = veh_scores[np.arange(len(veh_scores)), best_rel_idx]
    mask = best_scores >= float(conf_threshold)
    if not np.any(mask):
        return []

    filtered_cxcywh = boxes_cxcywh[mask]
    filtered_scores = best_scores[mask]
    filtered_cls = vehicle_ids[best_rel_idx[mask]]

    cx = filtered_cxcywh[:, 0]
    cy = filtered_cxcywh[:, 1]
    bw = filtered_cxcywh[:, 2]
    bh = filtered_cxcywh[:, 3]

    x1 = (cx - bw / 2.0 - pad_x) / max(scale, 1e-6)
    y1 = (cy - bh / 2.0 - pad_y) / max(scale, 1e-6)
    x2 = (cx + bw / 2.0 - pad_x) / max(scale, 1e-6)
    y2 = (cy + bh / 2.0 - pad_y) / max(scale, 1e-6)

    x1 = np.clip(x1, 0.0, float(orig_w))
    y1 = np.clip(y1, 0.0, float(orig_h))
    x2 = np.clip(x2, 0.0, float(orig_w))
    y2 = np.clip(y2, 0.0, float(orig_h))
    xyxy = np.stack([x1, y1, x2, y2], axis=1)

    keep_indices = nms_numpy(xyxy, filtered_scores, iou_threshold=iou_threshold)
    detections: list[dict[str, Any]] = []
    for idx in keep_indices:
        cls_id = int(filtered_cls[idx])
        bx1, by1, bx2, by2 = (int(round(v)) for v in xyxy[idx])
        if bx2 <= bx1 or by2 <= by1:
            continue
        detections.append(
            {
                "class_id": cls_id,
                "label": VEHICLE_CLASSES.get(cls_id, "vehiculo"),
                "confidence": round(float(filtered_scores[idx]), 4),
                "bbox": [bx1, by1, bx2, by2],
            }
        )
    return detections


def summarize_vehicle_detections(detections: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate class counts and congestion tier from detected vehicles."""
    cars = sum(1 for d in detections if d.get("class_id") == 2)
    motorcycles = sum(1 for d in detections if d.get("class_id") == 3)
    buses = sum(1 for d in detections if d.get("class_id") == 5)
    trucks = sum(1 for d in detections if d.get("class_id") == 7)
    heavy = buses + trucks
    total = len(detections)

    if total == 0:
        level = "Sin vehículos"
    elif total <= 5:
        level = "Fluido"
    elif total <= 14:
        level = "Moderado"
    else:
        level = "Denso"

    return {
        "vehicle_count": int(total),
        "cars": int(cars),
        "heavy_vehicles": int(heavy),
        "motorcycles": int(motorcycles),
        "traffic_level": level,
    }


def render_yolo_detections(image_bytes: bytes, detections: list[dict[str, Any]]) -> bytes:
    """Draw colored vehicle bounding boxes and confidence labels onto the original camera frame."""
    with Image.open(io.BytesIO(image_bytes)) as img:
        canvas = img.convert("RGB")

    draw = ImageDraw.Draw(canvas)
    for det in detections:
        bbox = det.get("bbox")
        if not bbox or len(bbox) != 4:
            continue
        x1, y1, x2, y2 = [int(v) for v in bbox]
        cls_id = int(det.get("class_id", 2))
        color = VEHICLE_COLORS.get(cls_id, (0, 230, 118))
        label = f"{det.get('label', 'vehiculo')} {float(det.get('confidence', 0.0)):.0%}"

        draw.rectangle([x1, y1, x2, y2], outline=color, width=2)
        tag_y = max(0, y1 - 13)
        tag_w = max(46, len(label) * 6 + 6)
        draw.rectangle([x1, tag_y, x1 + tag_w, tag_y + 13], fill=color)
        draw.text((x1 + 3, tag_y + 1), label, fill=(10, 10, 10))

    buf = io.BytesIO()
    canvas.save(buf, format="PNG")
    return buf.getvalue()


def ensure_yolo_model(
    model_path_env: str | None = None,
    model_url: str | None = None,
) -> Path:
    """Locate pre-bundled YOLOv8n ONNX weights or download them once into local cache."""
    configured_path = model_path_env or os.getenv("YOLO_MODEL_PATH", DEFAULT_YOLO_MODEL_PATH)
    if configured_path:
        configured = Path(configured_path)
        if configured.exists():
            return configured

    cache_path = Path.home() / ".cache" / "euskadi_traffic_mlops" / "yolov8n.onnx"
    if cache_path.exists() and cache_path.stat().st_size > 1_000_000:
        return cache_path

    download_url = model_url or os.getenv("YOLO_MODEL_URL", DEFAULT_YOLO_MODEL_URL)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    logger.info("Downloading YOLOv8n ONNX model from %s -> %s", download_url, cache_path)
    resp = requests.get(download_url, timeout=45)
    resp.raise_for_status()
    tmp_path = cache_path.with_suffix(".tmp")
    tmp_path.write_bytes(resp.content)
    tmp_path.replace(cache_path)
    return cache_path


@lru_cache(maxsize=2)
def _get_ort_session(model_path_str: str) -> Any:
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    return ort.InferenceSession(
        model_path_str, sess_options=opts, providers=["CPUExecutionProvider"]
    )


def _merge_detections_by_class(
    detections: list[dict[str, Any]],
    iou_threshold: float,
) -> list[dict[str, Any]]:
    """Run per-class NMS to merge full-frame and road-ROI detections without duplicates."""
    if not detections:
        return []
    merged: list[dict[str, Any]] = []
    by_cls: dict[int, list[dict[str, Any]]] = {}
    for det in detections:
        by_cls.setdefault(int(det.get("class_id", 2)), []).append(det)

    for cls_dets in by_cls.values():
        boxes = np.array([d["bbox"] for d in cls_dets], dtype=np.float32)
        scores = np.array([float(d["confidence"]) for d in cls_dets], dtype=np.float32)
        for idx in nms_numpy(boxes, scores, iou_threshold=iou_threshold):
            merged.append(cls_dets[idx])

    merged.sort(key=lambda d: float(d.get("confidence", 0.0)), reverse=True)
    return merged


def detect_vehicles(
    image_bytes: bytes,
    conf_threshold: float | None = None,
    iou_threshold: float | None = None,
    use_road_roi: bool = True,
) -> dict[str, Any]:
    """Run CPU YOLOv8n ONNX inference with optional lower road-ROI second pass."""
    conf = (
        float(os.getenv("YOLO_CONF_THRESHOLD", "0.25"))
        if conf_threshold is None
        else float(conf_threshold)
    )
    iou = (
        float(os.getenv("YOLO_IOU_THRESHOLD", "0.45"))
        if iou_threshold is None
        else float(iou_threshold)
    )

    try:
        model_path = ensure_yolo_model()
        session = _get_ort_session(str(model_path))
        input_name = session.get_inputs()[0].name

        with Image.open(io.BytesIO(image_bytes)) as img:
            rgb_img = img.convert("RGB")
            orig_w, orig_h = rgb_img.size
            tensor, scale, pad_x, pad_y = letterbox_image(rgb_img, YOLO_INPUT_SIZE)

            roi_tuple: tuple[np.ndarray, float, int, int, int, int] | None = None
            if use_road_roi and orig_h >= 180:
                y_offset = int(orig_h * 0.28)
                roi_h = orig_h - y_offset
                if roi_h >= 100:
                    roi_img = rgb_img.crop((0, y_offset, orig_w, orig_h))
                    r_tensor, r_scale, r_padx, r_pady = letterbox_image(roi_img, YOLO_INPUT_SIZE)
                    roi_tuple = (r_tensor, r_scale, r_padx, r_pady, y_offset, roi_h)

        outputs = session.run(None, {input_name: tensor})
        full_dets = decode_yolov8_output(
            raw_output=outputs[0],
            orig_w=orig_w,
            orig_h=orig_h,
            scale=scale,
            pad_x=pad_x,
            pad_y=pad_y,
            conf_threshold=conf,
            iou_threshold=iou,
        )

        combined = list(full_dets)
        if roi_tuple is not None:
            r_tensor, r_scale, r_padx, r_pady, y_offset, roi_h = roi_tuple
            roi_outputs = session.run(None, {input_name: r_tensor})
            roi_dets = decode_yolov8_output(
                raw_output=roi_outputs[0],
                orig_w=orig_w,
                orig_h=roi_h,
                scale=r_scale,
                pad_x=r_padx,
                pad_y=r_pady,
                conf_threshold=conf,
                iou_threshold=iou,
            )
            for det in roi_dets:
                x1, y1, x2, y2 = det["bbox"]
                det["bbox"] = [x1, y1 + y_offset, x2, y2 + y_offset]
                combined.append(det)

        detections = _merge_detections_by_class(combined, iou_threshold=iou)
        summary = summarize_vehicle_detections(detections)
        return {
            "yolo_available": True,
            "roi_assisted": roi_tuple is not None,
            "detections": detections,
            **summary,
        }
    except Exception as exc:
        logger.debug(
            "YOLOv8n vehicle detection unavailable (%s); continuing with image metrics.", exc
        )
        return {
            "yolo_available": False,
            "roi_assisted": False,
            "detections": [],
            "vehicle_count": 0,
            "cars": 0,
            "heavy_vehicles": 0,
            "motorcycles": 0,
            "traffic_level": "No disponible",
        }
