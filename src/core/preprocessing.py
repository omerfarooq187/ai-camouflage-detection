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

    Compares the HSV color histogram inside the bounding box against a surrounding
    ring (context margin). Higher similarity = higher camouflage score (0.0 to 1.0).
    """
    h, w = frame_bgr.shape[:2]
    x1, y1, x2, y2 = bbox
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)

    if x2 <= x1 + 4 or y2 <= y1 + 4:
        return 0.0

    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    inner = hsv[y1:y2, x1:x2]

    # Context ring around the bounding box
    pad_x = max(12, int((x2 - x1) * 0.35))
    pad_y = max(12, int((y2 - y1) * 0.35))
    ox1, oy1 = max(0, x1 - pad_x), max(0, y1 - pad_y)
    ox2, oy2 = min(w, x2 + pad_x), min(h, y2 + pad_y)

    mask = np.ones((oy2 - oy1, ox2 - ox1), dtype=np.uint8) * 255
    mask[(y1 - oy1) : (y2 - oy1), (x1 - ox1) : (x2 - ox1)] = 0
    outer_patch = hsv[oy1:oy2, ox1:ox2]

    if np.count_nonzero(mask) < 20:
        return 0.0

    hist_inner = cv2.calcHist([inner], [0, 1], None, [18, 16], [0, 180, 0, 256])
    hist_outer = cv2.calcHist([outer_patch], [0, 1], mask, [18, 16], [0, 180, 0, 256])
    cv2.normalize(hist_inner, hist_inner, 0, 1, cv2.NORM_MINMAX)
    cv2.normalize(hist_outer, hist_outer, 0, 1, cv2.NORM_MINMAX)

    similarity = cv2.compareHist(hist_inner, hist_outer, cv2.HISTCMP_CORREL)
    # Map [-1, 1] correlation to [0, 1] camouflage blending index
    score = float(np.clip((similarity + 1.0) / 2.0, 0.0, 1.0))
    return round(score, 3)
