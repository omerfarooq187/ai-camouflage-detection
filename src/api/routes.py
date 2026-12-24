"""REST API endpoints for camouflage detection, RGB-thermal fusion, video analysis, and telemetry."""

from __future__ import annotations

import base64
import time
import uuid
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse

from src.config import settings
from src.core.detector import detector
from src.core.preprocessing import compute_texture_anomaly_map
from src.hardware.interface import hardware_controller
from src.utils.logger import detection_logger

router = APIRouter(prefix="/api", tags=["Camouflage Detection API"])

# Throttle live webcam logging to avoid spamming hundreds of duplicate rows
_LIVE_LOG_COOLDOWN_SEC = 3.0
_last_live_log_time = 0.0
_last_live_signature: tuple[int, tuple[str, ...]] | None = None


def _decode_image_bytes(raw: bytes) -> np.ndarray:
    arr = np.frombuffer(raw, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(status_code=400, detail="Invalid or unreadable image file.")
    return img


def _encode_jpg_b64(img_bgr: np.ndarray, quality: int = 86) -> str:
    ok, buf = cv2.imencode(".jpg", img_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        raise HTTPException(status_code=500, detail="Failed to encode output image.")
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


@router.get("/health")
def health_check() -> dict[str, Any]:
    return {
        "status": "ok",
        "app": settings.app_name,
        "version": settings.app_version,
        "model": detector.get_model_info(),
        "hardware_mode": hardware_controller.mode,
    }


@router.get("/hardware/status")
def get_hardware_status() -> dict[str, Any]:
    return hardware_controller.get_status()


@router.get("/logs")
def get_detection_logs(limit: int = 30) -> dict[str, Any]:
    return {"logs": detection_logger.get_recent(limit=min(limit, 100))}


@router.delete("/logs")
def clear_detection_logs() -> dict[str, str]:
    detection_logger.clear()
    return {"status": "cleared"}


@router.get("/logs/export")
def export_logs_csv() -> FileResponse:
    if not detection_logger.log_file.exists():
        raise HTTPException(status_code=404, detail="No log file found.")
    return FileResponse(
        path=detection_logger.log_file,
        media_type="text/csv",
        filename="camouflage_detections_log.csv",
    )


@router.post("/detect/image")
async def detect_image(
    file: UploadFile = File(...),
    conf: float = Form(0.30),
    enhance: bool = Form(True),
    enable_fusion: bool = Form(False),
    fusion_alpha: float = Form(0.42),
    filter_priority: bool = Form(True),
) -> dict[str, Any]:
    """Run camouflage detection on an uploaded RGB image."""
    raw = await file.read()
    img_bgr = _decode_image_bytes(raw)

    result = detector.detect_image(
        frame_bgr=img_bgr,
        conf=conf,
        enhance=enhance,
        track=False,
        enable_fusion=enable_fusion,
        fusion_alpha=fusion_alpha,
        filter_priority=filter_priority,
    )

    det_dicts = [d.to_dict() for d in result.detections]
    hw_alert = hardware_controller.trigger_alert(len(det_dicts))
    detection_logger.log_event(result.mode, det_dicts, result.inference_ms)

    texture_map = compute_texture_anomaly_map(img_bgr)

    return {
        "mode": result.mode,
        "inference_ms": result.inference_ms,
        "fps": result.fps,
        "alert_triggered": result.alert_triggered,
        "hardware_alert": hw_alert,
        "target_count": len(det_dicts),
        "detections": det_dicts,
        "original_image": _encode_jpg_b64(img_bgr),
        "annotated_image": _encode_jpg_b64(result.annotated_bgr),
        "texture_map": _encode_jpg_b64(texture_map),
        "thermal_image": (
            _encode_jpg_b64(result.thermal_bgr) if result.thermal_bgr is not None else None
        ),
    }


@router.post("/detect/fusion")
async def detect_rgb_thermal_fusion(
    rgb_file: UploadFile = File(...),
    thermal_file: UploadFile | None = File(None),
    conf: float = Form(0.30),
    fusion_alpha: float = Form(0.45),
    enhance: bool = Form(True),
    filter_priority: bool = Form(True),
) -> dict[str, Any]:
    """Run dual RGB + Thermal fusion detection (supports real thermal image or simulated IR)."""
    rgb_bgr = _decode_image_bytes(await rgb_file.read())
    thermal_bgr = None
    if thermal_file is not None and thermal_file.filename:
        thermal_bytes = await thermal_file.read()
        if thermal_bytes:
            thermal_bgr = _decode_image_bytes(thermal_bytes)

    result = detector.detect_image(
        frame_bgr=rgb_bgr,
        conf=conf,
        enhance=enhance,
        track=False,
        thermal_bgr=thermal_bgr,
        enable_fusion=True,
        fusion_alpha=fusion_alpha,
        filter_priority=filter_priority,
    )

    det_dicts = [d.to_dict() for d in result.detections]
    hw_alert = hardware_controller.trigger_alert(len(det_dicts))
    detection_logger.log_event(result.mode, det_dicts, result.inference_ms)

    return {
        "mode": result.mode,
        "using_real_thermal": thermal_bgr is not None,
        "inference_ms": result.inference_ms,
        "fps": result.fps,
        "alert_triggered": result.alert_triggered,
        "hardware_alert": hw_alert,
        "target_count": len(det_dicts),
        "detections": det_dicts,
        "rgb_image": _encode_jpg_b64(rgb_bgr),
        "thermal_image": (
            _encode_jpg_b64(result.thermal_bgr) if result.thermal_bgr is not None else None
        ),
        "fused_annotated_image": _encode_jpg_b64(result.annotated_bgr),
    }


@router.post("/tracker/reset")
def reset_tracker() -> dict[str, str]:
    """Reset ByteTrack ID counter when starting a fresh webcam session."""
    detector.reset_tracker()
    return {"status": "reset"}


@router.post("/detect/frame")
async def detect_live_frame(
    file: UploadFile = File(...),
    conf: float = Form(0.35),
    enhance: bool = Form(True),
    enable_fusion: bool = Form(False),
    fusion_alpha: float = Form(0.40),
    filter_priority: bool = Form(True),
) -> dict[str, Any]:
    """Low-latency endpoint for live webcam frames with ByteTrack multi-frame tracking."""
    global _last_live_log_time, _last_live_signature

    raw = await file.read()
    frame_bgr = _decode_image_bytes(raw)

    result = detector.detect_image(
        frame_bgr=frame_bgr,
        conf=conf,
        enhance=enhance,
        track=True,
        enable_fusion=enable_fusion,
        fusion_alpha=fusion_alpha,
        filter_priority=filter_priority,
    )

    det_dicts = [d.to_dict() for d in result.detections]
    hw_alert = hardware_controller.trigger_alert(len(det_dicts))

    logged = False
    if det_dicts:
        now = time.monotonic()
        sig = (len(det_dicts), tuple(sorted({d["label"] for d in det_dicts})))
        if sig != _last_live_signature or (now - _last_live_log_time) >= _LIVE_LOG_COOLDOWN_SEC:
            detection_logger.log_event(f"live_{result.mode}", det_dicts, result.inference_ms)
            _last_live_log_time = now
            _last_live_signature = sig
            logged = True

    return {
        "mode": result.mode,
        "inference_ms": result.inference_ms,
        "fps": result.fps,
        "alert_triggered": result.alert_triggered,
        "hardware_alert": hw_alert,
        "target_count": len(det_dicts),
        "detections": det_dicts,
        "logged": logged,
        "annotated_image": _encode_jpg_b64(result.annotated_bgr, quality=78),
    }


@router.post("/detect/video")
async def detect_video(
    file: UploadFile = File(...),
    conf: float = Form(0.35),
    enhance: bool = Form(True),
    enable_fusion: bool = Form(False),
    max_frames: int = Form(240),
    filter_priority: bool = Form(True),
) -> dict[str, Any]:
    """Process an uploaded video file with YOLOv8 + ByteTrack and return annotated MP4."""
    ext = Path(file.filename or "clip.mp4").suffix.lower() or ".mp4"
    if ext not in {".mp4", ".avi", ".mov", ".mkv", ".webm"}:
        raise HTTPException(status_code=400, detail="Unsupported video format.")

    job_id = uuid.uuid4().hex[:10]
    in_path = settings.uploads_dir / f"in_{job_id}{ext}"
    out_filename = f"detected_{job_id}.mp4"
    out_path = settings.uploads_dir / out_filename

    in_path.write_bytes(await file.read())

    cap = cv2.VideoCapture(str(in_path))
    if not cap.isOpened():
        in_path.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail="Could not open uploaded video.")

    src_fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
    total_source_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 640
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 480

    # Resize large 4K/1080p videos to max width 960 for responsive CPU processing
    if width > 960:
        scale = 960.0 / width
        width = 960
        height = int(height * scale)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_path), fourcc, min(src_fps, 25.0), (width, height))

    # Reset ByteTrack IDs so each uploaded video starts fresh
    detector.reset_tracker()

    processed_frames = 0
    alert_frames = 0
    total_detections = 0
    unique_labels: set[str] = set()
    all_camo_scores: list[float] = []
    max_video_conf = 0.0
    total_ms = 0.0
    last_preview_b64: str | None = None

    try:
        while processed_frames < max_frames:
            ok, frame = cap.read()
            if not ok:
                break
            if frame.shape[1] != width or frame.shape[0] != height:
                frame = cv2.resize(frame, (width, height))

            res = detector.detect_image(
                frame_bgr=frame,
                conf=conf,
                enhance=enhance,
                track=True,
                enable_fusion=enable_fusion,
                filter_priority=filter_priority,
            )
            writer.write(res.annotated_bgr)
            processed_frames += 1
            total_ms += res.inference_ms
            if res.detections:
                alert_frames += 1
                total_detections += len(res.detections)
                for d in res.detections:
                    unique_labels.add(d.label)
                    all_camo_scores.append(d.camouflage_score)
                    max_video_conf = max(max_video_conf, d.confidence)
                last_preview_b64 = _encode_jpg_b64(res.annotated_bgr, quality=80)
            elif last_preview_b64 is None:
                last_preview_b64 = _encode_jpg_b64(res.annotated_bgr, quality=80)
    finally:
        cap.release()
        writer.release()
        in_path.unlink(missing_ok=True)
        detector.reset_tracker()

    avg_ms = round(total_ms / max(processed_frames, 1), 2)
    avg_fps = round(1000.0 / max(avg_ms, 1.0), 1)
    avg_camo = round(sum(all_camo_scores) / len(all_camo_scores), 3) if all_camo_scores else 0.0

    if total_detections > 0:
        detection_logger.log_event(
            mode="video_tracking",
            detections=[
                {
                    "label": lbl,
                    "confidence": round(max_video_conf, 3),
                    "camouflage_score": avg_camo,
                    "thermal_confirmed": False,
                }
                for lbl in sorted(unique_labels)
            ],
            inference_ms=avg_ms,
        )

    return {
        "status": "completed",
        "processed_frames": processed_frames,
        "total_source_frames": total_source_frames,
        "truncated": total_source_frames > max_frames,
        "alert_frames": alert_frames,
        "total_detections": total_detections,
        "detected_classes": sorted(unique_labels),
        "avg_camouflage_score": avg_camo,
        "avg_inference_ms": avg_ms,
        "avg_fps": avg_fps,
        "video_url": f"/api/media/{out_filename}",
        "preview_frame": last_preview_b64,
    }


@router.get("/media/{filename}")
def serve_processed_media(filename: str) -> FileResponse:
    safe_name = Path(filename).name
    target = settings.uploads_dir / safe_name
    if not target.exists():
        raise HTTPException(status_code=404, detail="Media file not found.")
    return FileResponse(path=target, media_type="video/mp4", filename=safe_name)
