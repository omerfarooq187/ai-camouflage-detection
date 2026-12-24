"""Image preprocessing utilities tailored for low-contrast camouflaged targets.

Camouflaged objects blend into foliage, terrain, or debris by matching background
luminance and texture. Applying local contrast enhancement (CLAHE in LAB color space)
and subtle edge sharpening helps surface silhouette discontinuities before inference.
"""

from __future__ import annotations

import cv2
import numpy as np


def enhance_camouflage_contrast(
    frame_bgr: np.ndarray,
    clip_limit: float = 2.8,
    tile_grid_size: tuple[int, int] = (8, 8),
    sharpen: bool = True,
) -> np.ndarray:
    """Enhance local contrast using CLAHE in CIE-LAB color space.

    Args:
        frame_bgr: Input BGR image (OpenCV format).
        clip_limit: CLAHE contrast amplification cap.
        tile_grid_size: Grid size for local histogram equalization.
        sharpen: Whether to apply mild unsharp masking to emphasize edges.

    Returns:
        Contrast-enhanced BGR image.
    """
    if frame_bgr is None or frame_bgr.size == 0:
        raise ValueError("Input frame is empty.")

    lab = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2LAB)
    l_channel, a_channel, b_channel = cv2.split(lab)

    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    l_enhanced = clahe.apply(l_channel)

    merged = cv2.merge((l_enhanced, a_channel, b_channel))
    enhanced = cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)

    if sharpen:
        blurred = cv2.GaussianBlur(enhanced, (0, 0), sigmaX=1.2)
        enhanced = cv2.addWeighted(enhanced, 1.35, blurred, -0.35, 0)

    return enhanced


def compute_texture_anomaly_map(frame_bgr: np.ndarray) -> np.ndarray:
    """Generate a visual texture/edge discontinuity heatmap to highlight concealed shapes.

    Uses multi-scale gradient magnitude and local variance to expose subtle boundaries
    that disrupt natural background patterns.
    """
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)

    # Sobel edge magnitude
    gx = cv2.Sobel(blurred, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(blurred, cv2.CV_32F, 0, 1, ksize=3)
    mag = cv2.magnitude(gx, gy)
    mag_norm = cv2.normalize(mag, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

    # Local texture response
    heatmap = cv2.applyColorMap(mag_norm, cv2.COLORMAP_INFERNO)
    return heatmap


def estimate_camouflage_score(frame_bgr: np.ndarray, bbox: tuple[int, int, int, int]) -> float:
    """Estimate how strongly a detected object blends into its immediate surroundings.

    Evaluates perceptual similarity in CIE-LAB color space between the bounding box
    and its surrounding context ring by combining:
      1. Mean LAB perceptual color closeness: exp(-DeltaE / 35)
      2. Smoothed 2D chromaticity (a, b) histogram similarity (1 - Bhattacharyya dist)

    Returns a score in [0.0, 1.0]:
      - ~0.0 - 0.35: Clearly visible / high contrast against background
      - ~0.55 - 1.0: Strongly camouflaged / closely matches background colors
    """
    h, w = frame_bgr.shape[:2]
    x1, y1, x2, y2 = bbox
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)

    if x2 <= x1 + 4 or y2 <= y1 + 4:
        return 0.0

    lab = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2LAB)
    inner = lab[y1:y2, x1:x2]

    # Context ring around the bounding box
    pad_x = max(12, int((x2 - x1) * 0.35))
    pad_y = max(12, int((y2 - y1) * 0.35))
    ox1, oy1 = max(0, x1 - pad_x), max(0, y1 - pad_y)
    ox2, oy2 = min(w, x2 + pad_x), min(h, y2 + pad_y)

    mask = np.ones((oy2 - oy1, ox2 - ox1), dtype=np.uint8) * 255
    mask[(y1 - oy1) : (y2 - oy1), (x1 - ox1) : (x2 - ox1)] = 0
    outer_patch = lab[oy1:oy2, ox1:ox2]

    if np.count_nonzero(mask) < 20:
        return 0.0

    # 1. Perceptual mean LAB distance (Delta-E approximation)
    mean_inner = np.array(cv2.mean(inner)[:3], dtype=np.float32)
    mean_outer = np.array(cv2.mean(outer_patch, mask=mask)[:3], dtype=np.float32)
    delta_e = float(np.linalg.norm(mean_inner - mean_outer))
    mean_closeness = float(np.exp(-delta_e / 35.0))

    # 2. Smoothed 2D chromaticity (a, b) distribution overlap
    hist_inner = cv2.calcHist([inner], [1, 2], None, [16, 16], [0, 256, 0, 256])
    hist_outer = cv2.calcHist([outer_patch], [1, 2], mask, [16, 16], [0, 256, 0, 256])
    hist_inner = cv2.GaussianBlur(hist_inner, (3, 3), 0.7)
    hist_outer = cv2.GaussianBlur(hist_outer, (3, 3), 0.7)

    cv2.normalize(hist_inner, hist_inner, alpha=1.0, norm_type=cv2.NORM_L1)
    cv2.normalize(hist_outer, hist_outer, alpha=1.0, norm_type=cv2.NORM_L1)

    bhatt_dist = float(cv2.compareHist(hist_inner, hist_outer, cv2.HISTCMP_BHATTACHARYYA))
    hist_similarity = float(np.clip(1.0 - bhatt_dist, 0.0, 1.0))

    score = float(np.clip(0.60 * mean_closeness + 0.40 * hist_similarity, 0.0, 1.0))
    return round(score, 3)
