"""Automated API & Core Pipeline Tests for AI-Based Camouflage Detection."""

from __future__ import annotations

import cv2
import numpy as np
from fastapi.testclient import TestClient

from src.api.main import app

client = TestClient(app)


def _make_synthetic_camo_jpeg() -> bytes:
    """Create a synthetic forest-toned test image with a subtle silhouette."""
    img = np.zeros((320, 480, 3), dtype=np.uint8)
    img[:, :] = (38, 62, 42)  # Dark olive foliage background
    # Add texture blobs
    rng = np.random.default_rng(42)
    for _ in range(40):
        cx, cy = int(rng.integers(0, 480)), int(rng.integers(0, 320))
        r = int(rng.integers(15, 45))
        col = (int(rng.integers(25, 55)), int(rng.integers(45, 80)), int(rng.integers(30, 55)))
        cv2.circle(img, (cx, cy), r, col, -1)
    ok, buf = cv2.imencode(".jpg", img)
    assert ok
    return buf.tobytes()


def _make_synthetic_thermal_jpeg() -> bytes:
    """Create a synthetic thermal IR frame with a warm hotspot in the center."""
    thermal = np.full((24, 32), 45, dtype=np.uint8)  # MLX90640 native resolution!
    cv2.circle(thermal, (16, 12), 5, 240, -1)
    ok, buf = cv2.imencode(".jpg", thermal)
    assert ok
    return buf.tobytes()


def test_dashboard_loads() -> None:
    resp = client.get("/")
    assert resp.status_code == 200
    assert "AI-Based Camouflage Detection" in resp.text


def test_health_and_hardware_status() -> None:
    h = client.get("/api/health")
    assert h.status_code == 200
    assert h.json()["status"] == "ok"

    hw = client.get("/api/hardware/status")
    assert hw.status_code == 200
    assert hw.json()["mode"] == "simulation"
    assert len(hw.json()["components"]) >= 4


def test_image_detection_endpoint() -> None:
    jpg = _make_synthetic_camo_jpeg()
    resp = client.post(
        "/api/detect/image",
        files={"file": ("test_camo.jpg", jpg, "image/jpeg")},
        data={"conf": "0.25", "enhance": "true", "enable_fusion": "false"},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["annotated_image"].startswith("data:image/jpeg;base64,")
    assert body["texture_map"].startswith("data:image/jpeg;base64,")
    assert isinstance(body["detections"], list)


def test_rgb_thermal_fusion_detects_hotspot() -> None:
    rgb_jpg = _make_synthetic_camo_jpeg()
    ir_jpg = _make_synthetic_thermal_jpeg()
    resp = client.post(
        "/api/detect/fusion",
        files={
            "rgb_file": ("rgb.jpg", rgb_jpg, "image/jpeg"),
            "thermal_file": ("ir.jpg", ir_jpg, "image/jpeg"),
        },
        data={"conf": "0.25", "fusion_alpha": "0.45"},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["using_real_thermal"] is True
    assert body["target_count"] >= 1  # Thermal hotspot should trigger detection!
    assert any(d["thermal_confirmed"] for d in body["detections"])


def test_logs_and_csv_export() -> None:
    logs = client.get("/api/logs")
    assert logs.status_code == 200
    assert len(logs.json()["logs"]) >= 1

    csv_resp = client.get("/api/logs/export")
    assert csv_resp.status_code == 200
    assert "timestamp_utc" in csv_resp.text
