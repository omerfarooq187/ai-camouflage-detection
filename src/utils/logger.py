"""Thread-safe detection event logger with persistent CSV export."""

from __future__ import annotations

import csv
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.config import settings


class DetectionLogger:
    """Stores detection events in memory and appends them to a CSV log file."""

    FIELDNAMES = [
        "timestamp_utc",
        "mode",
        "target_count",
        "labels",
        "max_confidence",
        "avg_camouflage_score",
        "thermal_confirmed",
        "inference_ms",
    ]

    def __init__(self, log_file: Path | None = None) -> None:
        self.log_file = log_file or (settings.logs_dir / "detections.csv")
        self.log_file.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._recent: list[dict[str, Any]] = []
        self._ensure_csv_header()

    def _ensure_csv_header(self) -> None:
        if not self.log_file.exists() or self.log_file.stat().st_size == 0:
            with self.log_file.open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=self.FIELDNAMES)
                writer.writeheader()

    def log_event(
        self,
        mode: str,
        detections: list[dict[str, Any]],
        inference_ms: float,
    ) -> dict[str, Any]:
        """Record a detection event to memory and disk."""
        labels = sorted({d["label"] for d in detections})
        max_conf = max((d["confidence"] for d in detections), default=0.0)
        avg_camo = (
            round(
                sum(d["camouflage_score"] for d in detections) / len(detections),
                3,
            )
            if detections
            else 0.0
        )
        thermal_any = any(d.get("thermal_confirmed", False) for d in detections)

        record = {
            "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
            "mode": mode,
            "target_count": len(detections),
            "labels": ", ".join(labels) if labels else "none",
            "max_confidence": round(max_conf, 3),
            "avg_camouflage_score": avg_camo,
            "thermal_confirmed": thermal_any,
            "inference_ms": round(inference_ms, 2),
        }

        with self._lock:
            self._recent.insert(0, record)
            self._recent = self._recent[:100]
            with self.log_file.open("a", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=self.FIELDNAMES)
                writer.writerow(record)

        return record

    def get_recent(self, limit: int = 30) -> list[dict[str, Any]]:
        with self._lock:
            return list(self._recent[:limit])

    def clear(self) -> None:
        with self._lock:
            self._recent.clear()
            with self.log_file.open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=self.FIELDNAMES)
                writer.writeheader()


detection_logger = DetectionLogger()
