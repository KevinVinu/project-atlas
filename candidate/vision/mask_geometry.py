"""
Mask Cleaning & Spatial Geometry Extraction (Level 3).

Computes all spatial metrics directly from the binary segmentation mask:
  - Morphological denoising (elliptical open + close)
  - Connected-component filtering & target selection
  - Centroid (pixels & normalized [0, 1]) via image moments
  - Tight axis-aligned bounding box [x, y, w, h]
  - Oriented bounding box (4 corners) & principal-axis angle theta (deg in (-90, 90])
    from second-order central moments
  - Mask area (pixels & % of frame)
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Optional, Tuple

import cv2
import numpy as np


@dataclass
class MaskGeometry:
    mask: np.ndarray                         # uint8 binary mask (0 or 255)
    area_px: int
    area_pct: float
    centroid_px: Tuple[float, float]         # (cx, cy)
    centroid_norm: Tuple[float, float]       # (cx / W, cy / H)
    bbox: List[int]                          # [x, y, w, h]
    obb_corners: List[List[float]]           # [[x, y], ...] 4 corners
    orientation_deg: float                   # principal axis angle in (-90, 90]


def _principal_axis_deg(moments: dict) -> float:
    """Principal-axis orientation in degrees (-90, 90] from central moments."""
    mu20 = moments["mu20"]
    mu02 = moments["mu02"]
    mu11 = moments["mu11"]
    if abs(mu20 - mu02) < 1e-9 and abs(mu11) < 1e-9:
        return 0.0
    angle_rad = 0.5 * math.atan2(2.0 * mu11, mu20 - mu02)
    deg = math.degrees(angle_rad)
    # Normalize strictly to (-90, 90]
    while deg <= -90.0:
        deg += 180.0
    while deg > 90.0:
        deg -= 180.0
    return deg


def measure_binary_mask(mask_u8: np.ndarray) -> Optional[MaskGeometry]:
    """Compute exact spatial geometry directly from a cleaned uint8 binary mask."""
    h, w = mask_u8.shape[:2]
    m = cv2.moments(mask_u8, binaryImage=True)
    area = float(m["m00"])
    if area < 1.0:
        return None

    cx = float(m["m10"] / area)
    cy = float(m["m01"] / area)
    orientation_deg = _principal_axis_deg(m)

    contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    pts = np.vstack(contours)
    bx, by, bw, bh = cv2.boundingRect(pts)
    rect = cv2.minAreaRect(pts)
    box_pts = cv2.boxPoints(rect)
    obb_corners = [[round(float(p[0]), 2), round(float(p[1]), 2)] for p in box_pts]

    area_px = int(round(area))
    area_pct = round(100.0 * area_px / max(1, h * w), 4)
    return MaskGeometry(
        mask=mask_u8,
        area_px=area_px,
        area_pct=area_pct,
        centroid_px=(round(cx, 2), round(cy, 2)),
        centroid_norm=(round(cx / w, 5), round(cy / h, 5)),
        bbox=[int(bx), int(by), int(bw), int(bh)],
        obb_corners=obb_corners,
        orientation_deg=round(orientation_deg, 2),
    )


def clean_binary_mask(
    raw_mask: np.ndarray,
    open_ksize: int = 5,
    close_ksize: int = 7,
) -> np.ndarray:
    """Apply elliptical morphological open (denoise) then close (fill holes)."""
    mask = (raw_mask > 0).astype(np.uint8) * 255
    if open_ksize >= 3:
        k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (open_ksize, open_ksize))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k_open)
    if close_ksize >= 3:
        k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_ksize, close_ksize))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k_close)
    return mask


def select_components(
    cleaned_mask: np.ndarray,
    min_area_px: int = 120,
    prior_centroid: Optional[Tuple[float, float]] = None,
    max_components: int = 1,
) -> List[MaskGeometry]:
    """
    Extract connected components >= min_area_px, ranked by area and proximity to prior_centroid.
    Returns up to `max_components` MaskGeometry objects (each with its own binary mask).
    """
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(cleaned_mask, connectivity=8)
    if num_labels <= 1:
        return []

    h, w = cleaned_mask.shape[:2]
    diag = math.hypot(w, h)
    scored: List[Tuple[float, int]] = []
    for label_id in range(1, num_labels):
        area = int(stats[label_id, cv2.CC_STAT_AREA])
        if area < min_area_px:
            continue
        score = float(area)
        if prior_centroid is not None:
            dist = math.hypot(centroids[label_id][0] - prior_centroid[0], centroids[label_id][1] - prior_centroid[1])
            # Prefer components close to prior centroid while still favoring substantial area
            prox_weight = math.exp(-((dist / (0.25 * diag)) ** 2))
            score = area * (0.25 + 0.75 * prox_weight)
        scored.append((score, label_id))

    if not scored:
        return []

    scored.sort(key=lambda item: item[0], reverse=True)
    results: List[MaskGeometry] = []
    for _, label_id in scored[:max_components]:
        comp_mask = np.where(labels == label_id, 255, 0).astype(np.uint8)
        geom = measure_binary_mask(comp_mask)
        if geom is not None:
            results.append(geom)
    return results


def clean_and_measure_mask(
    raw_mask: np.ndarray,
    min_area_px: int = 120,
    open_ksize: int = 5,
    close_ksize: int = 7,
    prior_centroid: Optional[Tuple[float, float]] = None,
) -> Optional[MaskGeometry]:
    """Convenience helper: clean raw binary mask, select best component, return exact geometry."""
    cleaned = clean_binary_mask(raw_mask, open_ksize=open_ksize, close_ksize=close_ksize)
    comps = select_components(cleaned, min_area_px=min_area_px, prior_centroid=prior_centroid, max_components=1)
    return comps[0] if comps else None
