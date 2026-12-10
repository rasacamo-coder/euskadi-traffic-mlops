"""Offline unit tests for YOLOv8n ONNX vehicle decoding and speed/congestion training."""

from __future__ import annotations

import io

import numpy as np
import pandas as pd
from PIL import Image

from traffic_mlops.training.train_congestion import (
    classify_congestion_level,
    extract_congestion_features,
    train_congestion_model,
)
from traffic_mlops.vision.yolo_detector import (
    decode_yolov8_output,
    letterbox_image,
    nms_numpy,
    render_yolo_detections,
    summarize_vehicle_detections,
)


def test_letterbox_nms_and_yolo_decoding() -> None:
    img = Image.new("RGB", (512, 288), (30, 30, 30))
    tensor, scale, pad_x, pad_y = letterbox_image(img, target_size=640)
    assert tensor.shape == (1, 3, 640, 640)
    assert tensor.dtype == np.float32
    assert 0.0 <= float(tensor.min()) <= float(tensor.max()) <= 1.0
    assert pad_x == 0
    assert pad_y > 0

    # Synthetic YOLOv8 output (1, 84, 5): 2 overlapping cars + 1 truck + 1 person (ignored)
    raw = np.zeros((1, 84, 5), dtype=np.float32)
    # Candidate 0: car (class 2) at center (320, 320), size 80x40, conf 0.90
    raw[0, :4, 0] = [320.0, 320.0, 80.0, 40.0]
    raw[0, 4 + 2, 0] = 0.90
    # Candidate 1: heavily overlapping duplicate car, lower conf 0.60 -> should be suppressed by NMS
    raw[0, :4, 1] = [322.0, 321.0, 80.0, 40.0]
    raw[0, 4 + 2, 1] = 0.60
    # Candidate 2: truck (class 7) elsewhere, conf 0.78
    raw[0, :4, 2] = [140.0, 360.0, 100.0, 60.0]
    raw[0, 4 + 7, 2] = 0.78
    # Candidate 3: person (class 0) high conf -> must be ignored (vehicles only)
    raw[0, :4, 3] = [500.0, 300.0, 30.0, 70.0]
    raw[0, 4 + 0, 3] = 0.95

    dets = decode_yolov8_output(
        raw, orig_w=512, orig_h=288, scale=scale, pad_x=pad_x, pad_y=pad_y, conf_threshold=0.25
    )
    assert [d["label"] for d in dets] == ["coche", "camion"]
    summary = summarize_vehicle_detections(dets)
    assert summary["vehicle_count"] == 2
    assert summary["cars"] == 1
    assert summary["heavy_vehicles"] == 1
    assert summary["traffic_level"] == "Fluido"

    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    rendered = render_yolo_detections(buf.getvalue(), dets)
    with Image.open(io.BytesIO(rendered)) as out_img:
        assert out_img.format == "PNG"
        assert out_img.size == (512, 288)

    # Direct NMS check
    kept = nms_numpy(
        np.array([[0, 0, 10, 10], [1, 1, 10, 10], [50, 50, 70, 70]], dtype=np.float32),
        np.array([0.9, 0.7, 0.8], dtype=np.float32),
        iou_threshold=0.45,
    )
    assert kept == [0, 2]


def test_congestion_feature_engineering_and_training() -> None:
    idx, lvl = classify_congestion_level(12.0, 40.0)
    assert lvl == "CONGESTIONADO"
    assert idx == 0.7

    _, lvl_mod = classify_congestion_level(22.0, 40.0)
    assert lvl_mod == "MODERADO"

    _, lvl_flu = classify_congestion_level(36.0, 40.0)
    assert lvl_flu == "FLUIDO"

    rng = np.random.default_rng(42)
    n = 180
    hours = rng.integers(0, 24, size=n)
    speeds = np.clip(
        48.0
        - 18.0 * np.exp(-((hours - 8) ** 2) / 5.0)
        - 12.0 * np.exp(-((hours - 18) ** 2) / 5.0)
        + rng.normal(0, 1.5, size=n),
        5.0,
        70.0,
    )
    df = pd.DataFrame(
        {
            "meter_id": rng.choice(["5_521", "5_542"], size=n),
            "flow_date": pd.date_range("2026-11-15", periods=n, freq="3h").date,
            "slot_start_min": hours * 60,
            "total_vehicles": rng.integers(80, 900, size=n),
            "speed_avg": speeds,
            "province": "BIZKAIA",
            "description": "A-8 Bilbao",
            "latitude": 43.263,
            "longitude": -2.935,
            "temp_c": rng.uniform(6.0, 16.0, size=n),
            "precip_mm": rng.uniform(0.0, 3.0, size=n),
            "precip_3h_mm": rng.uniform(0.0, 6.0, size=n),
            "wind_gust_kmh": rng.uniform(5.0, 35.0, size=n),
        }
    )

    feats = extract_congestion_features(df, {"5_521": 50.0, "5_542": 45.0})
    assert "sin_hour" in feats.columns
    assert "meter_free_flow_kmh" in feats.columns

    outcome = train_congestion_model(df, use_mlflow=False, min_r2_floor=0.2)
    assert outcome["best_metrics"]["mae_kmh"] < 5.0
    assert outcome["best_metrics"]["r2"] > 0.4
    assert len(outcome["meter_profiles"]) == 2
