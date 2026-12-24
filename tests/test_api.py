"""Automated API & Core Pipeline Tests for AI-Based Camouflage Detection."""

from __future__ import annotations

import tempfile
from pathlib import Path

import cv2
import numpy as np
from fastapi.testclient import TestClient

from src.api.main import app
from src.config import settings
from src.core.preprocessing import estimate_camouflage_score

client = TestClient(app)


def _make_synthetic_camo_jpeg() -> bytes:
    """Create a synthetic forest-toned test image."""
    img = np.zeros((320, 480, 3), dtype=np.uint8)
    img[:, :] = (38, 62, 42)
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
    """Create a synthetic MLX90640 (32x24) thermal IR frame with a warm hotspot."""
    thermal = np.full((24, 32), 45, dtype=np.uint8)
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


def test_camouflage_score_distinguishes_contrasting_vs_blended() -> None:
    green_bg = np.full((300, 300, 3), (35, 95, 45), dtype=np.uint8)

    red_target = green_bg.copy()
    cv2.rectangle(red_target, (100, 100), (200, 200), (20, 20, 230), -1)

    camo_target = green_bg.copy()
    cv2.rectangle(camo_target, (100, 100), (200, 200), (38, 92, 48), -1)

    score_visible = estimate_camouflage_score(red_target, (100, 100, 200, 200))
    score_camo = estimate_camouflage_score(camo_target, (100, 100, 200, 200))

    assert score_visible < 0.25, f"Bright red target should score low, got {score_visible}"
    assert score_camo > 0.80, f"Blended green target should score high, got {score_camo}"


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


def test_simulated_thermal_no_false_positive_on_bright_background() -> None:
    bright_img = np.full((320, 480, 3), (235, 240, 245), dtype=np.uint8)
    ok, buf = cv2.imencode(".jpg", bright_img)
    assert ok

    resp = client.post(
        "/api/detect/image",
        files={"file": ("bright.jpg", buf.tobytes(), "image/jpeg")},
        data={"conf": "0.30", "enhance": "true", "enable_fusion": "true"},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["target_count"] == 0
    assert body["alert_triggered"] is False


def test_rgb_thermal_fusion_detects_real_hotspot() -> None:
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
    assert body["target_count"] >= 1
    assert any(d["thermal_confirmed"] for d in body["detections"])


def test_live_frame_and_tracker_reset() -> None:
    reset = client.post("/api/tracker/reset")
    assert reset.status_code == 200

    jpg = _make_synthetic_camo_jpeg()
    resp = client.post(
        "/api/detect/frame",
        files={"file": ("frame.jpg", jpg, "image/jpeg")},
        data={"conf": "0.30", "enhance": "true", "enable_fusion": "false"},
    )
    assert resp.status_code == 200
    assert resp.json()["annotated_image"].startswith("data:image/jpeg;base64,")


def test_video_tracking_endpoint() -> None:
    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tmp:
        tmp_path = Path(tmp.name)

    writer = cv2.VideoWriter(str(tmp_path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (320, 240))
    for _ in range(5):
        writer.write(np.full((240, 320, 3), (40, 70, 45), dtype=np.uint8))
    writer.release()

    try:
        resp = client.post(
            "/api/detect/video",
            files={"file": ("clip.mp4", tmp_path.read_bytes(), "video/mp4")},
            data={"conf": "0.35", "max_frames": "10"},
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["processed_frames"] == 5
        assert body["avg_camouflage_score"] == 0.0

        media_resp = client.get(body["video_url"])
        assert media_resp.status_code == 200
        assert len(media_resp.content) > 0

        # Clean up generated test video artifact
        out_name = Path(body["video_url"]).name
        (settings.uploads_dir / out_name).unlink(missing_ok=True)
    finally:
        tmp_path.unlink(missing_ok=True)


def test_logs_and_csv_export() -> None:
    logs = client.get("/api/logs")
    assert logs.status_code == 200
    assert len(logs.json()["logs"]) >= 1

    csv_resp = client.get("/api/logs/export")
    assert csv_resp.status_code == 200
    assert "timestamp_utc" in csv_resp.text
