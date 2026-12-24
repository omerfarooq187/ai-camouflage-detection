"""RGB + Thermal Sensor Fusion Module.

Supports:
1. Real dual-stream fusion: aligns a thermal frame (e.g., from MLX90640 32x24 I2C
   sensor upscaled with bicubic interpolation or FLIR thermal camera) with an RGB frame.
2. Thermal hotspot extraction: isolates warm body-temperature regions to boost
   confidence or flag concealed targets missed in visible light.
3. Simulated thermal synthesis: for Phase-1 software demos before the physical
   MLX90640 sensor is connected, generates a realistic pseudo-thermal visualization.
"""

from __future__ import annotations

from dataclasses import dataclass
import cv2
import numpy as np


@dataclass
class ThermalHotspot:
    """A high-temperature candidate region extracted from a thermal frame."""

    bbox: tuple[int, int, int, int]
    peak_intensity: float  # 0.0 - 1.0 normalized heat signature
    area: int


def upscale_thermal_to_rgb(
    thermal_img: np.ndarray,
    target_shape: tuple[int, int],
) -> tuple[np.ndarray, np.ndarray]:
    """Resize a thermal image (e.g., 32x24 MLX90640 or IR feed) to match RGB dimensions.

    Returns:
        (thermal_gray_uint8, thermal_colormap_bgr)
    """
    target_h, target_w = target_shape
    if thermal_img.ndim == 3:
        gray = cv2.cvtColor(thermal_img, cv2.COLOR_BGR2GRAY)
    else:
        gray = thermal_img.copy()

    gray = cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    resized_gray = cv2.resize(gray, (target_w, target_h), interpolation=cv2.INTER_CUBIC)
    colored = cv2.applyColorMap(resized_gray, cv2.COLORMAP_INFERNO)
    return resized_gray, colored


def generate_simulated_thermal(
    rgb_bgr: np.ndarray,
    detected_boxes: list[tuple[int, int, int, int]] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Synthesize a realistic pseudo-thermal frame for Phase-1 demos without hardware.

    Highlights warm foreground regions (detected targets or salient warm-toned regions)
    on top of a cool ambient background, mimicking an MLX90640 / IR sensor feed.
    """
    h, w = rgb_bgr.shape[:2]
    gray = cv2.cvtColor(rgb_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)

    # Cool ambient terrain baseline (values ~35-90)
    ambient = cv2.GaussianBlur(gray, (31, 31), 0)
    thermal = np.clip(ambient * 0.30 + 25.0, 20, 95)

    if detected_boxes:
        for (x1, y1, x2, y2) in detected_boxes:
            cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
            rx, ry = max(10, (x2 - x1) // 2), max(10, (y2 - y1) // 2)
            heat_mask = np.zeros((h, w), dtype=np.float32)
            cv2.ellipse(heat_mask, (cx, cy), (rx, ry), 0, 0, 360, 1.0, -1)
            heat_mask = cv2.GaussianBlur(heat_mask, (0, 0), sigmaX=max(8, rx * 0.35))
            heat_mask = heat_mask / (heat_mask.max() + 1e-6)
            thermal = np.maximum(thermal, 70.0 + heat_mask * 180.0)
    else:
        # Fallback: emphasize local saliency / warm hues
        hsv = cv2.cvtColor(rgb_bgr, cv2.COLOR_BGR2HSV)
        sal = cv2.GaussianBlur(hsv[:, :, 2].astype(np.float32), (21, 21), 0)
        thermal = np.clip(thermal + sal * 0.45, 20, 230)

    thermal_uint8 = np.clip(thermal, 0, 255).astype(np.uint8)
    colored = cv2.applyColorMap(thermal_uint8, cv2.COLORMAP_INFERNO)
    return thermal_uint8, colored


def extract_thermal_hotspots(
    thermal_gray: np.ndarray,
    intensity_threshold: int = 185,
    min_area_ratio: float = 0.004,
    max_area_ratio: float = 0.60,
) -> list[ThermalHotspot]:
    """Extract high-heat candidate regions from a normalized grayscale thermal frame.

    Filters out tiny sensor noise (< min_area_ratio) and full-frame ambient background
    glow (> max_area_ratio).
    """
    h, w = thermal_gray.shape[:2]
    frame_area = h * w
    min_area = max(120, int(frame_area * min_area_ratio))
    max_area = int(frame_area * max_area_ratio)

    _, thresh = cv2.threshold(thermal_gray, intensity_threshold, 255, cv2.THRESH_BINARY)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    cleaned = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)
    cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_OPEN, kernel)

    contours, _ = cv2.findContours(cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    hotspots: list[ThermalHotspot] = []

    for cnt in contours:
        area = int(cv2.contourArea(cnt))
        if area < min_area or area > max_area:
            continue
        x, y, bw, bh = cv2.boundingRect(cnt)
        roi = thermal_gray[y : y + bh, x : x + bw]
        peak = float(roi.max()) / 255.0 if roi.size > 0 else 0.0
        hotspots.append(
            ThermalHotspot(
                bbox=(x, y, x + bw, y + bh),
                peak_intensity=round(peak, 3),
                area=area,
            )
        )

    return hotspots


def fuse_rgb_thermal(
    rgb_bgr: np.ndarray,
    thermal_bgr: np.ndarray | None = None,
    alpha: float = 0.42,
    detected_boxes: list[tuple[int, int, int, int]] | None = None,
) -> tuple[np.ndarray, np.ndarray, list[ThermalHotspot]]:
    """Fuse RGB and Thermal frames via weighted alpha-blending + hotspot extraction.

    Args:
        rgb_bgr: Input RGB frame (BGR format).
        thermal_bgr: Optional real thermal frame. If None, uses simulated thermal.
        alpha: Thermal blend weight (0.0 = pure RGB, 1.0 = pure Thermal).
        detected_boxes: Optional boxes used when synthesizing simulated thermal.

    Returns:
        (fused_bgr, thermal_colormap_bgr, hotspots)
    """
    h, w = rgb_bgr.shape[:2]
    alpha = float(np.clip(alpha, 0.0, 1.0))

    if thermal_bgr is not None:
        thermal_gray, thermal_colored = upscale_thermal_to_rgb(thermal_bgr, (h, w))
    else:
        thermal_gray, thermal_colored = generate_simulated_thermal(rgb_bgr, detected_boxes)

    fused = cv2.addWeighted(rgb_bgr, 1.0 - alpha, thermal_colored, alpha, 0)
    hotspots = extract_thermal_hotspots(thermal_gray)
    return fused, thermal_colored, hotspots
