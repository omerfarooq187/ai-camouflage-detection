"""YOLOv8 Camouflage Detection, ByteTrack Target Tracking, and Tactical HUD Annotation."""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from ultralytics import YOLO

from src.config import settings
from src.core.fusion import ThermalHotspot, fuse_rgb_thermal
from src.core.preprocessing import enhance_camouflage_contrast, estimate_camouflage_score


@dataclass
class DetectionItem:
    """Structured metadata for a single detected target."""

    label: str
    confidence: float
    bbox: list[int]  # [x1, y1, x2, y2]
    camouflage_score: float  # 0.0 - 1.0 background blending index
    is_camouflaged: bool
    thermal_confirmed: bool = False
    track_id: int | None = None
    source: str = "rgb"  # "rgb" | "rgb+thermal" | "thermal_only"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class InferenceResult:
    """Complete result returned by the camouflage detector."""

    annotated_bgr: np.ndarray
    detections: list[DetectionItem]
    inference_ms: float
    fps: float
    alert_triggered: bool
    mode: str
    thermal_bgr: np.ndarray | None = None
    fused_bgr: np.ndarray | None = None


def _compute_iou(box_a: tuple[int, int, int, int], box_b: tuple[int, int, int, int]) -> float:
    x1 = max(box_a[0], box_b[0])
    y1 = max(box_a[1], box_b[1])
    x2 = min(box_a[2], box_b[2])
    y2 = min(box_a[3], box_b[3])
    inter_w = max(0, x2 - x1)
    inter_h = max(0, y2 - y1)
    inter = inter_w * inter_h
    if inter == 0:
        return 0.0
    area_a = max(1, (box_a[2] - box_a[0]) * (box_a[3] - box_a[1]))
    area_b = max(1, (box_b[2] - box_b[0]) * (box_b[3] - box_b[1]))
    return inter / float(area_a + area_b - inter)


class CamouflageDetector:
    """Main AI inference engine combining YOLOv8, CLAHE preprocessing, and RGB-Thermal fusion."""

    def __init__(self, model_path: str | None = None) -> None:
        self.model_path = Path(model_path or settings.model_path)
        self._model: YOLO | None = None

    @property
    def model(self) -> YOLO:
        """Lazy-load YOLOv8 weights (auto-downloads yolov8n.pt on first run if absent)."""
        if self._model is None:
            self.model_path.parent.mkdir(parents=True, exist_ok=True)
            self._model = YOLO(str(self.model_path))
        return self._model

    def reset_tracker(self) -> None:
        """Reset Ultralytics ByteTrack state between independent videos or camera sessions."""
        if self._model is not None and getattr(self._model, "predictor", None) is not None:
            trackers = getattr(self._model.predictor, "trackers", None)
            if trackers:
                for tracker in trackers:
                    if hasattr(tracker, "reset"):
                        tracker.reset()

    def get_model_info(self) -> dict[str, Any]:
        return {
            "model_name": self.model_path.name,
            "model_path": str(self.model_path),
            "loaded": self._model is not None,
            "default_conf": settings.confidence_threshold,
            "default_iou": settings.iou_threshold,
            "priority_classes": settings.priority_classes,
        }

    def detect_image(
        self,
        frame_bgr: np.ndarray,
        conf: float | None = None,
        enhance: bool = True,
        track: bool = False,
        thermal_bgr: np.ndarray | None = None,
        enable_fusion: bool = False,
        fusion_alpha: float = 0.42,
        filter_priority: bool = True,
    ) -> InferenceResult:
        """Run end-to-end camouflage detection (and optional tracking & thermal fusion)."""
        t0 = time.perf_counter()
        conf_thresh = settings.confidence_threshold if conf is None else float(conf)

        # 1. Optional camouflage contrast enhancement
        infer_frame = enhance_camouflage_contrast(frame_bgr) if enhance else frame_bgr

        # 2. YOLOv8 detection or ByteTrack multi-frame tracking
        if track:
            results = self.model.track(
                infer_frame,
                conf=conf_thresh,
                iou=settings.iou_threshold,
                persist=True,
                verbose=False,
            )
        else:
            results = self.model.predict(
                infer_frame,
                conf=conf_thresh,
                iou=settings.iou_threshold,
                verbose=False,
            )

        detections: list[DetectionItem] = []
        raw_boxes: list[tuple[int, int, int, int]] = []

        if results and results[0].boxes is not None:
            boxes = results[0].boxes
            names = results[0].names

            for i in range(len(boxes)):
                cls_id = int(boxes.cls[i].item())
                label = str(names.get(cls_id, f"class_{cls_id}"))
                score = float(boxes.conf[i].item())

                if filter_priority and label.lower() not in settings.priority_classes:
                    continue

                x1, y1, x2, y2 = [int(v) for v in boxes.xyxy[i].tolist()]
                track_id = (
                    int(boxes.id[i].item())
                    if (boxes.id is not None and i < len(boxes.id))
                    else None
                )

                camo_score = estimate_camouflage_score(frame_bgr, (x1, y1, x2, y2))
                is_camo = camo_score >= 0.55

                raw_boxes.append((x1, y1, x2, y2))
                detections.append(
                    DetectionItem(
                        label=label,
                        confidence=round(score, 3),
                        bbox=[x1, y1, x2, y2],
                        camouflage_score=camo_score,
                        is_camouflaged=is_camo,
                        track_id=track_id,
                        source="rgb",
                    )
                )

        # 3. Optional RGB + Thermal Sensor Fusion
        thermal_out: np.ndarray | None = None
        fused_out: np.ndarray | None = None
        mode = "rgb_enhanced" if enhance else "rgb_raw"

        if enable_fusion or thermal_bgr is not None:
            using_real_thermal = thermal_bgr is not None
            mode = "rgb_thermal_fusion" if using_real_thermal else "rgb_simulated_thermal"
            fused_out, thermal_out, hotspots = fuse_rgb_thermal(
                rgb_bgr=frame_bgr,
                thermal_bgr=thermal_bgr,
                alpha=fusion_alpha,
                detected_boxes=raw_boxes if not using_real_thermal else None,
            )
            detections = self._merge_thermal_hotspots(
                detections,
                hotspots,
                frame_bgr,
                allow_thermal_only=using_real_thermal,
            )
            canvas = fused_out.copy()
        else:
            canvas = frame_bgr.copy()

        # 4. Draw tactical HUD overlay
        annotated = self._draw_tactical_hud(canvas, detections, mode)

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        fps = 1000.0 / max(elapsed_ms, 1.0)

        return InferenceResult(
            annotated_bgr=annotated,
            detections=detections,
            inference_ms=round(elapsed_ms, 2),
            fps=round(fps, 1),
            alert_triggered=len(detections) > 0,
            mode=mode,
            thermal_bgr=thermal_out,
            fused_bgr=fused_out,
        )

    def _merge_thermal_hotspots(
        self,
        detections: list[DetectionItem],
        hotspots: list[ThermalHotspot],
        frame_bgr: np.ndarray,
        allow_thermal_only: bool = True,
    ) -> list[DetectionItem]:
        """Cross-validate RGB detections with thermal hotspots and optionally add thermal-only anomalies."""
        matched_hotspots: set[int] = set()

        for det in detections:
            det_box = tuple(det.bbox)
            for idx, hs in enumerate(hotspots):
                if _compute_iou(det_box, hs.bbox) >= 0.15:
                    det.thermal_confirmed = True
                    det.source = "rgb+thermal"
                    # Mild confidence boost when real thermal confirms RGB detection
                    if allow_thermal_only:
                        det.confidence = round(min(0.99, det.confidence + 0.08), 3)
                    matched_hotspots.add(idx)
                    break

        # Only promote unmatched thermal hotspots when a real thermal IR frame is supplied
        if allow_thermal_only:
            for idx, hs in enumerate(hotspots):
                if idx not in matched_hotspots and hs.peak_intensity >= 0.78:
                    camo_score = estimate_camouflage_score(frame_bgr, hs.bbox)
                    detections.append(
                        DetectionItem(
                            label="thermal_anomaly",
                            confidence=round(hs.peak_intensity, 3),
                            bbox=list(hs.bbox),
                            camouflage_score=max(camo_score, 0.75),
                            is_camouflaged=True,
                            thermal_confirmed=True,
                            source="thermal_only",
                        )
                    )

        return detections

    def _draw_tactical_hud(
        self,
        frame_bgr: np.ndarray,
        detections: list[DetectionItem],
        mode: str,
    ) -> np.ndarray:
        """Render clean tactical targeting brackets, labels, and alert banner."""
        out = frame_bgr.copy()
        h, w = out.shape[:2]

        for det in detections:
            x1, y1, x2, y2 = det.bbox
            # Color coding: Red = thermal/camouflaged threat, Orange = standard target
            if det.thermal_confirmed or det.is_camouflaged:
                color = (45, 65, 255)  # Tactical red-orange (BGR)
            else:
                color = (0, 195, 255)  # Amber (BGR)

            # Thin bounding box + bold tactical corner brackets
            cv2.rectangle(out, (x1, y1), (x2, y2), color, 1)
            corner = max(12, min(28, (x2 - x1) // 4, (y2 - y1) // 4))
            thickness = 3
            # Top-left
            cv2.line(out, (x1, y1), (x1 + corner, y1), color, thickness)
            cv2.line(out, (x1, y1), (x1, y1 + corner), color, thickness)
            # Top-right
            cv2.line(out, (x2, y1), (x2 - corner, y1), color, thickness)
            cv2.line(out, (x2, y1), (x2, y1 + corner), color, thickness)
            # Bottom-left
            cv2.line(out, (x1, y2), (x1 + corner, y2), color, thickness)
            cv2.line(out, (x1, y2), (x1, y2 - corner), color, thickness)
            # Bottom-right
            cv2.line(out, (x2, y2), (x2 - corner, y2), color, thickness)
            cv2.line(out, (x2, y2), (x2, y2 - corner), color, thickness)

            # Label tag
            tag_parts = []
            if det.track_id is not None:
                tag_parts.append(f"ID:{det.track_id}")
            name = det.label.replace("_", " ").upper()
            if det.is_camouflaged and "CAMO" not in name:
                name = f"{name} [CAMO]"
            tag_parts.append(name)
            tag_parts.append(f"{int(det.confidence * 100)}%")
            if det.thermal_confirmed:
                tag_parts.append("IR+")
            label_text = " | ".join(tag_parts)

            font = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = max(0.45, min(0.65, w / 1400.0))
            (tw, th), _ = cv2.getTextSize(label_text, font, font_scale, 1)
            ty = max(th + 10, y1 - 6)
            cv2.rectangle(out, (x1, ty - th - 8), (x1 + tw + 10, ty + 4), color, -1)
            cv2.putText(
                out,
                label_text,
                (x1 + 5, ty - 2),
                font,
                font_scale,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )

        # Top HUD status bar
        banner_h = 34
        overlay = out.copy()
        cv2.rectangle(overlay, (0, 0), (w, banner_h), (15, 20, 18), -1)
        cv2.addWeighted(overlay, 0.72, out, 0.28, 0, out)

        if detections:
            status_text = f"TARGET DETECTED ({len(detections)})  |  MODE: {mode.upper()}"
            status_color = (60, 80, 255)
        else:
            status_text = f"SCANNING — NO TARGETS  |  MODE: {mode.upper()}"
            status_color = (100, 230, 140)

        cv2.circle(out, (16, banner_h // 2), 6, status_color, -1)
        cv2.putText(
            out,
            status_text,
            (30, 22),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (235, 245, 240),
            1,
            cv2.LINE_AA,
        )

        return out


# Shared singleton instance
detector = CamouflageDetector()
