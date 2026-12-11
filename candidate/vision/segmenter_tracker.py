"""
High-FPS Grounding DINO + SAM 2.1 Segmentation & Optical-Flow Mask Propagation Engine (Level 3).

Combines:
  - Asynchronous plain-English open-vocabulary detection (`GroundingDINOGrounder` or cloud VLM)
  - Pixel-level segmentation via Meta SAM 2.1 (`SAMSegmenter`) on keyframes / detections
  - Fast inter-frame SAM mask propagation via Forward-Backward Pyramidal Lucas-Kanade Optical Flow
    + RANSAC affine warp + Lab appearance/occlusion verification
  - Real binary mask morphological cleaning & moment-based geometry (`mask_geometry.py`)
  - Multi-object identity preservation, stale-detection protection & clean visual overlay rendering
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from grounder import AsyncVisionGrounder, BaseVisionGrounder, GroundedObject, GroundingResult
from mask_geometry import MaskGeometry, clean_binary_mask, select_components


STATUS_TRACKING = "TRACKING"
STATUS_REACQUIRING = "REACQUIRING"
STATUS_LOST = "LOST"

# Distinct BGR overlay palette for multi-object tracking
OVERLAY_PALETTE = [
    (40, 220, 120),   # green
    (255, 175, 40),   # cyan-blue
    (80, 140, 255),   # orange
    (220, 90, 230),   # magenta
    (60, 230, 230),   # yellow
]


@dataclass
class TrackState:
    track_id: int
    label: str
    confidence: float = 0.0
    status: str = STATUS_LOST
    bbox: Optional[List[int]] = None
    centroid_px: Optional[Tuple[float, float]] = None
    smooth_centroid: Optional[Tuple[float, float]] = None
    velocity_px_s: Tuple[float, float] = (0.0, 0.0)
    displacement_px: Tuple[float, float] = (0.0, 0.0)
    last_area_px: int = 0
    last_ts_ms: float = 0.0
    miss_streak: int = 0
    mask: Optional[np.ndarray] = None                # uint8 (H, W) binary SAM mask
    ref_lab_mean: Optional[np.ndarray] = None        # (3,) float32 mean Lab inside SAM mask
    ref_lab_std: Optional[np.ndarray] = None         # (3,) float32 std Lab inside SAM mask
    last_geometry: Optional[MaskGeometry] = None


@dataclass
class FrameResult:
    frame_idx: int
    timestamp_ms: float
    status: str
    centroid_px: Optional[List[float]]
    centroid_norm: Optional[List[float]]
    bbox: Optional[List[int]]
    obb_corners: Optional[List[List[float]]]
    orientation_deg: Optional[float]
    area_px: int
    area_pct: float
    displacement_px: List[float]
    velocity_px_s: List[float]
    fps_instant: float
    vlm_sync_age_ms: Optional[float]
    objects: List[Dict[str, Any]] = field(default_factory=list)
    mask: Optional[np.ndarray] = None                # combined uint8 binary mask
    object_masks: Dict[int, np.ndarray] = field(default_factory=dict)
    proc_ms: float = 0.0

    def to_record(self) -> Dict[str, Any]:
        return {
            "frame_idx": self.frame_idx,
            "timestamp_ms": round(self.timestamp_ms, 2),
            "status": self.status,
            "centroid_px": self.centroid_px,
            "centroid_norm": self.centroid_norm,
            "bbox": self.bbox,
            "obb_corners": self.obb_corners,
            "orientation_deg": self.orientation_deg,
            "area_px": self.area_px,
            "area_pct": self.area_pct,
            "displacement_px": self.displacement_px,
            "velocity_px_s": self.velocity_px_s,
            "fps_instant": round(self.fps_instant, 2),
            "vlm_sync_age_ms": None if self.vlm_sync_age_ms is None else round(self.vlm_sync_age_ms, 1),
            "objects": self.objects,
        }


def _bbox_iou(a: List[int], b: List[int]) -> float:
    ax1, ay1, aw, ah = a
    bx1, by1, bw, bh = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax1 + aw, bx1 + bw), min(ay1 + ah, by1 + bh)
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    union = aw * ah + bw * bh - inter
    return float(inter) / float(max(1, union))


def _mask_lab_stats(lab: np.ndarray, mask: np.ndarray) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    pts = lab[mask > 0]
    if pts.shape[0] < 16:
        return None
    pts_f = pts.astype(np.float32)
    return pts_f.mean(axis=0), pts_f.std(axis=0) + 1e-3


def _sample_mask_points(gray: np.ndarray, mask: np.ndarray, bbox: List[int], max_pts: int = 48) -> Optional[np.ndarray]:
    """Sample corner features + interior grid points strictly inside the binary mask for optical flow."""
    h, w = gray.shape[:2]
    bx, by, bw, bh = bbox
    x1, y1 = max(0, bx), max(0, by)
    x2, y2 = min(w, bx + bw), min(h, by + bh)
    if x2 - x1 < 4 or y2 - y1 < 4:
        return None

    pts_list: List[np.ndarray] = []
    roi_gray = gray[y1:y2, x1:x2]
    roi_mask = mask[y1:y2, x1:x2]
    corners = cv2.goodFeaturesToTrack(
        roi_gray,
        maxCorners=max_pts // 2,
        qualityLevel=0.02,
        minDistance=5,
        mask=roi_mask,
    )
    if corners is not None and len(corners) > 0:
        c = corners.reshape(-1, 2)
        c[:, 0] += x1
        c[:, 1] += y1
        pts_list.append(c.astype(np.float32))

    # Add uniform interior grid points (handles smooth / textureless objects)
    step = max(4, int(math.sqrt(max(1, bw * bh) / float(max_pts))))
    ys, xs = np.mgrid[y1 + 2 : y2 - 1 : step, x1 + 2 : x2 - 1 : step]
    if xs.size > 0:
        xs_f = xs.ravel()
        ys_f = ys.ravel()
        inside = mask[ys_f, xs_f] > 0
        if np.any(inside):
            grid_pts = np.stack([xs_f[inside], ys_f[inside]], axis=1).astype(np.float32)
            pts_list.append(grid_pts[:max_pts])

    if not pts_list:
        return None
    all_pts = np.vstack(pts_list)[: max_pts + 16]
    return all_pts.reshape(-1, 1, 2)


class VisionPipeline:
    """
    Core dual-mode frame-processing API:
      `process_frame(frame_bgr, timestamp_ms, description) -> FrameResult`
    """

    def __init__(
        self,
        grounder: BaseVisionGrounder,
        sam_segmenter: Optional[Any] = None,
        reground_interval_ms: float = 1800.0,
        reacquire_interval_ms: float = 450.0,
        min_area_px: int = 120,
        reacquire_grace_frames: int = 5,
        max_jump_frac: float = 0.28,
        ema_alpha: float = 0.65,
        multi_object: bool = False,
        max_width: int = 640,
        sync_first_frame: bool = False,
        lab_dist_threshold: float = 34.0,
    ) -> None:
        self.sam_segmenter = sam_segmenter
        self.async_grounder = AsyncVisionGrounder(
            grounder,
            sam_segmenter=sam_segmenter,
            min_interval_ms=min(reacquire_interval_ms, 300.0),
            multi_object=multi_object,
        )
        self.reground_interval_ms = reground_interval_ms
        self.reacquire_interval_ms = reacquire_interval_ms
        self.min_area_px = min_area_px
        self.reacquire_grace_frames = reacquire_grace_frames
        self.max_jump_frac = max_jump_frac
        self.ema_alpha = ema_alpha
        self.multi_object = multi_object
        self.max_width = max_width
        self.sync_first_frame = sync_first_frame
        self.lab_dist_threshold = lab_dist_threshold

        self._frame_idx = 0
        self._last_vlm_sync_ts_ms: Optional[float] = None
        self._last_vlm_req_ts_ms: float = -1e9
        self._tracks: List[TrackState] = []
        self._next_track_id = 1
        self._has_grounded_once = False
        self._prev_gray: Optional[np.ndarray] = None

    def close(self) -> None:
        self.async_grounder.close()

    def _mask_from_grounded(self, gobj: GroundedObject, frame_bgr: np.ndarray) -> np.ndarray:
        """Use SAM mask attached by async worker, or generate via SAM/bbox fallback if absent."""
        h, w = frame_bgr.shape[:2]
        if gobj.mask is not None and gobj.mask.shape[:2] == (h, w):
            return gobj.mask
        if self.sam_segmenter is not None:
            masks = self.sam_segmenter.segment_boxes(frame_bgr, [gobj.bbox_px])
            if masks:
                return masks[0]
        # Elliptical interior fallback only if SAM is explicitly disabled
        fallback = np.zeros((h, w), dtype=np.uint8)
        bx, by, bw, bh = gobj.bbox_px
        cv2.ellipse(fallback, (int(bx + bw * 0.5), int(by + bh * 0.5)), (max(2, bw // 2), max(2, bh // 2)), 0, 0, 360, 255, -1)
        return fallback

    def _apply_grounding(
        self,
        res: GroundingResult,
        frame_bgr: np.ndarray,
        gray: np.ndarray,
        lab: np.ndarray,
        timestamp_ms: float,
    ) -> None:
        self._last_vlm_sync_ts_ms = timestamp_ms
        self._has_grounded_once = True
        is_stale = (timestamp_ms - res.timestamp_ms) > 50.0

        if not res.found or not res.objects:
            if res.error is None:
                for tr in self._tracks:
                    if tr.miss_streak >= 1 or tr.status != STATUS_TRACKING:
                        tr.status = STATUS_LOST
                        tr.last_geometry = None
                        tr.mask = None
            return

        targets = res.objects if self.multi_object else res.objects[:1]
        h, w = frame_bgr.shape[:2]
        diag = math.hypot(w, h)

        # Build pairwise match score (IoU + proximity + Lab similarity) to preserve track IDs
        used_tracks: set = set()
        updated_tracks: List[TrackState] = []

        for gobj in targets:
            raw_mask = self._mask_from_grounded(gobj, frame_bgr)
            clean_m = clean_binary_mask(raw_mask, open_ksize=5, close_ksize=7)
            comps = select_components(clean_m, min_area_px=self.min_area_px, prior_centroid=gobj.point_px, max_components=1)
            geom = comps[0] if comps else None
            det_lab = _mask_lab_stats(lab, geom.mask) if geom is not None else None

            # Find best matching existing track
            matched: Optional[TrackState] = None
            if not self.multi_object and len(self._tracks) == 1 and self._tracks[0].track_id not in used_tracks:
                matched = self._tracks[0]
            else:
                best_score = -1.0
                for tr in self._tracks:
                    if tr.track_id in used_tracks or tr.bbox is None or tr.centroid_px is None:
                        continue
                    iou = _bbox_iou(tr.bbox, gobj.bbox_px)
                    dist = math.hypot(tr.centroid_px[0] - gobj.point_px[0], tr.centroid_px[1] - gobj.point_px[1])
                    prox = max(0.0, 1.0 - dist / (0.35 * diag))
                    score = 0.65 * iou + 0.35 * prox
                    if score > best_score and (iou > 0.05 or dist < 0.25 * diag):
                        best_score = score
                        matched = tr

            if matched is None:
                matched = TrackState(track_id=self._next_track_id, label=gobj.label, confidence=gobj.confidence)
                self._next_track_id += 1
            else:
                matched.label = gobj.label
                matched.confidence = gobj.confidence
            used_tracks.add(matched.track_id)

            # Stale-detection protection: if track is actively tracking AND the async result is stale
            # (object moved during GPU inference so the stale SAM mask now lands on background),
            # preserve the live optical-flow track instead of clobbering it!
            if is_stale and matched.status == STATUS_TRACKING and matched.ref_lab_mean is not None:
                if geom is None or det_lab is None:
                    self._propagate_track_flow(matched, gray, lab, timestamp_ms)
                    updated_tracks.append(matched)
                    continue
                lab_diff = float(np.linalg.norm(det_lab[0] - matched.ref_lab_mean))
                overlap = _bbox_iou(matched.bbox, geom.bbox) if matched.bbox else 0.0
                if lab_diff > self.lab_dist_threshold and overlap < 0.15:
                    self._propagate_track_flow(matched, gray, lab, timestamp_ms)
                    updated_tracks.append(matched)
                    continue

            # Appearance-identity gate during re-acquisition: if this track already learned a
            # verified SAM appearance signature, reject distractor objects with completely
            # different appearance (e.g., Grounding DINO matching "box" on a green distractor
            # while the red target box is occluded/absent).
            if (
                geom is not None
                and det_lab is not None
                and matched.ref_lab_mean is not None
                and matched.status != STATUS_TRACKING
            ):
                reacq_lab_diff = float(np.linalg.norm(det_lab[0] - matched.ref_lab_mean))
                if reacq_lab_diff > self.lab_dist_threshold * 1.45:
                    geom = None

            if geom is not None:
                if matched.ref_lab_mean is None or not is_stale:
                    if det_lab is not None:
                        matched.ref_lab_mean, matched.ref_lab_std = det_lab
                matched.status = STATUS_TRACKING
                matched.mask = geom.mask
                matched.bbox = geom.bbox
                matched.centroid_px = geom.centroid_px
                matched.smooth_centroid = geom.centroid_px
                matched.last_area_px = geom.area_px
                matched.last_ts_ms = timestamp_ms
                matched.miss_streak = 0
                matched.last_geometry = geom
            else:
                matched.miss_streak += 1
                matched.status = STATUS_REACQUIRING if matched.miss_streak <= self.reacquire_grace_frames else STATUS_LOST
                matched.last_geometry = None
                matched.mask = None
                if matched.status == STATUS_LOST:
                    matched.bbox = None
                    matched.centroid_px = None
            updated_tracks.append(matched)

        # In multi-object mode, keep any unmatched actively-tracking tracks alive via local flow
        if self.multi_object:
            for tr in self._tracks:
                if tr.track_id not in used_tracks and tr.status == STATUS_TRACKING:
                    self._propagate_track_flow(tr, gray, lab, timestamp_ms)
                    if tr.status == STATUS_TRACKING:
                        updated_tracks.append(tr)

        self._tracks = updated_tracks

    def _propagate_track_flow(self, tr: TrackState, gray: np.ndarray, lab: np.ndarray, timestamp_ms: float) -> None:
        """Fast inter-frame propagation of the SAM binary mask via forward-backward LK optical flow."""
        h, w = gray.shape[:2]
        diag = math.hypot(w, h)

        if (
            self._prev_gray is None
            or tr.mask is None
            or tr.bbox is None
            or tr.centroid_px is None
            or tr.ref_lab_mean is None
        ):
            tr.miss_streak += 1
            tr.last_geometry = None
            tr.status = STATUS_REACQUIRING if tr.miss_streak <= self.reacquire_grace_frames else STATUS_LOST
            return

        dt_s = max(1e-3, (timestamp_ms - tr.last_ts_ms) / 1000.0) if tr.last_ts_ms > 0 else 1.0 / 30.0
        dt_s = min(dt_s, 0.25)

        pts0 = _sample_mask_points(self._prev_gray, tr.mask, tr.bbox, max_pts=48)
        valid_geom: Optional[MaskGeometry] = None

        if pts0 is not None and len(pts0) >= 4:
            lk_params = dict(winSize=(21, 21), maxLevel=3, criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.03))
            pts1, st_fwd, _ = cv2.calcOpticalFlowPyrLK(self._prev_gray, gray, pts0, None, **lk_params)
            if pts1 is not None and st_fwd is not None:
                pts0_back, st_bwd, _ = cv2.calcOpticalFlowPyrLK(gray, self._prev_gray, pts1, None, **lk_params)
                if pts0_back is not None and st_bwd is not None:
                    fb_err = np.linalg.norm(pts0 - pts0_back, axis=2).ravel()
                    good = (st_fwd.ravel() == 1) & (st_bwd.ravel() == 1) & (fb_err < 2.5)
                    p0 = pts0[good].reshape(-1, 2)
                    p1 = pts1[good].reshape(-1, 2)

                    if len(p0) >= 4:
                        M = None
                        if len(p0) >= 6:
                            M_est, inliers = cv2.estimateAffinePartial2D(
                                p0, p1, method=cv2.RANSAC, ransacReprojThreshold=3.0, maxIters=100
                            )
                            if M_est is not None and inliers is not None and int(inliers.sum()) >= 5:
                                scale = math.hypot(M_est[0, 0], M_est[0, 1])
                                if 0.88 <= scale <= 1.12:
                                    # Normalize to pure rigid transform (scale=1.0) so optical-flow
                                    # noise never compounds mask shrinkage between SAM keyframes;
                                    # preserve centroid translation after removing scale drift.
                                    c_x, c_y = tr.centroid_px
                                    nx = M_est[0, 0] * c_x + M_est[0, 1] * c_y + M_est[0, 2]
                                    ny = M_est[1, 0] * c_x + M_est[1, 1] * c_y + M_est[1, 2]
                                    M_est[:, :2] /= scale
                                    M_est[0, 2] = nx - (M_est[0, 0] * c_x + M_est[0, 1] * c_y)
                                    M_est[1, 2] = ny - (M_est[1, 0] * c_x + M_est[1, 1] * c_y)
                                    M = M_est
                        if M is None:
                            dx_med = float(np.median(p1[:, 0] - p0[:, 0]))
                            dy_med = float(np.median(p1[:, 1] - p0[:, 1]))
                            M = np.array([[1.0, 0.0, dx_med], [0.0, 1.0, dy_med]], dtype=np.float32)

                        # Bilinear warp + local SAM-Lab band refinement eliminates optical-flow lag
                        # on low-texture objects while staying strictly anchored to the SAM mask.
                        warped = (cv2.warpAffine(tr.mask, M, (w, h), flags=cv2.INTER_LINEAR, borderValue=0) >= 128).astype(np.uint8) * 255
                        bx_w, by_w, bw_w, bh_w = cv2.boundingRect(warped) if np.any(warped) else tr.bbox
                        pad = max(14, int(0.25 * max(bw_w, bh_w)))
                        rx1, ry1 = max(0, bx_w - pad), max(0, by_w - pad)
                        rx2, ry2 = min(w, bx_w + bw_w + pad), min(h, by_w + bh_w + pad)
                        if rx2 - rx1 >= 6 and ry2 - ry1 >= 6:
                            roi_lab = lab[ry1:ry2, rx1:rx2].astype(np.float32)
                            dist_map = np.linalg.norm(roi_lab - tr.ref_lab_mean.reshape(1, 1, 3), axis=2)
                            # Allow pixels within Lab threshold inside dilated search band
                            band = cv2.dilate(warped[ry1:ry2, rx1:rx2], cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21)))
                            refined_roi = ((dist_map <= self.lab_dist_threshold) & (band > 0)).astype(np.uint8) * 255
                            refined_roi = clean_binary_mask(refined_roi, open_ksize=3, close_ksize=5)
                            refined_full = np.zeros((h, w), dtype=np.uint8)
                            refined_full[ry1:ry2, rx1:rx2] = refined_roi
                            comps = select_components(refined_full, min_area_px=self.min_area_px, prior_centroid=tr.centroid_px, max_components=1)
                        else:
                            comps = []
                        if comps:
                            cand = comps[0]
                            cand_lab = _mask_lab_stats(lab, cand.mask)
                            if cand_lab is not None:
                                lab_dist = float(np.linalg.norm(cand_lab[0] - tr.ref_lab_mean))
                                jump = math.hypot(cand.centroid_px[0] - tr.centroid_px[0], cand.centroid_px[1] - tr.centroid_px[1])
                                area_ratio = cand.area_px / float(max(1, tr.last_area_px))
                                if (
                                    lab_dist <= self.lab_dist_threshold
                                    and jump <= self.max_jump_frac * diag
                                    and 0.25 <= area_ratio <= 3.5
                                ):
                                    valid_geom = cand

        if valid_geom is not None:
            prev_c = tr.smooth_centroid or tr.centroid_px
            a = self.ema_alpha
            sm_cx = a * valid_geom.centroid_px[0] + (1.0 - a) * prev_c[0]
            sm_cy = a * valid_geom.centroid_px[1] + (1.0 - a) * prev_c[1]
            dx = sm_cx - prev_c[0]
            dy = sm_cy - prev_c[1]
            vx = 0.5 * (dx / dt_s) + 0.5 * tr.velocity_px_s[0]
            vy = 0.5 * (dy / dt_s) + 0.5 * tr.velocity_px_s[1]

            tr.status = STATUS_TRACKING
            tr.mask = valid_geom.mask
            tr.bbox = valid_geom.bbox
            tr.centroid_px = valid_geom.centroid_px
            tr.smooth_centroid = (round(sm_cx, 2), round(sm_cy, 2))
            tr.displacement_px = (round(dx, 2), round(dy, 2))
            tr.velocity_px_s = (round(vx, 1), round(vy, 1))
            tr.last_area_px = valid_geom.area_px
            tr.last_ts_ms = timestamp_ms
            tr.miss_streak = 0
            tr.last_geometry = valid_geom
        else:
            tr.miss_streak += 1
            tr.displacement_px = (0.0, 0.0)
            tr.velocity_px_s = (tr.velocity_px_s[0] * 0.5, tr.velocity_px_s[1] * 0.5)
            tr.last_geometry = None
            tr.status = STATUS_REACQUIRING if tr.miss_streak <= self.reacquire_grace_frames else STATUS_LOST
            if tr.status == STATUS_LOST:
                tr.mask = None

    def process_frame(self, frame_bgr: np.ndarray, timestamp_ms: float, description: str) -> FrameResult:
        """Core single-frame API shared by live streams and complete video files."""
        t0 = time.perf_counter()
        h_orig, w_orig = frame_bgr.shape[:2]
        if self.max_width and w_orig > self.max_width:
            scale = self.max_width / float(w_orig)
            work = cv2.resize(frame_bgr, (self.max_width, int(round(h_orig * scale))), interpolation=cv2.INTER_AREA)
        else:
            work = frame_bgr

        gray = cv2.cvtColor(work, cv2.COLOR_BGR2GRAY)
        lab = cv2.cvtColor(work, cv2.COLOR_BGR2LAB)

        # 1. Optional synchronous bootstrap on frame 0 (offline video files), otherwise 100% async
        if self.sync_first_frame and not self._has_grounded_once:
            boot_res = self.async_grounder.ground_and_segment_sync(work, timestamp_ms, description)
            self._last_vlm_req_ts_ms = timestamp_ms
            self._apply_grounding(boot_res, work, gray, lab, timestamp_ms)
        else:
            fresh_det = self.async_grounder.poll_result()
            if fresh_det is not None:
                self._apply_grounding(fresh_det, work, gray, lab, timestamp_ms)
            else:
                for tr in self._tracks:
                    if tr.status != STATUS_LOST:
                        self._propagate_track_flow(tr, gray, lab, timestamp_ms)

            # 2. Schedule non-blocking async Grounding DINO + SAM 2.1 keyframe / re-acquisition
            any_tracking = any(tr.status == STATUS_TRACKING for tr in self._tracks)
            need_startup = not self._has_grounded_once
            interval = self.reground_interval_ms if any_tracking else self.reacquire_interval_ms
            if need_startup or (timestamp_ms - self._last_vlm_req_ts_ms) >= interval:
                if self.sync_first_frame and not any_tracking:
                    # In offline video-file mode, when LOST, sync-poll at video-time intervals
                    # (matching real-time 30 FPS re-acquisition cadence); never blocks while TRACKING.
                    reacq_res = self.async_grounder.ground_and_segment_sync(work, timestamp_ms, description)
                    self._last_vlm_req_ts_ms = timestamp_ms
                    self._apply_grounding(reacq_res, work, gray, lab, timestamp_ms)
                elif self.async_grounder.request(work, timestamp_ms, description, force=need_startup):
                    self._last_vlm_req_ts_ms = timestamp_ms

        self._prev_gray = gray

        # 3. Assemble structured output
        h, w = work.shape[:2]
        combined_mask = np.zeros((h, w), dtype=np.uint8)
        obj_masks: Dict[int, np.ndarray] = {}
        obj_records: List[Dict[str, Any]] = []
        primary: Optional[TrackState] = None

        for tr in self._tracks:
            if primary is None or (tr.status == STATUS_TRACKING and primary.status != STATUS_TRACKING):
                primary = tr
            if tr.status == STATUS_TRACKING and tr.last_geometry is not None:
                g = tr.last_geometry
                combined_mask = cv2.bitwise_or(combined_mask, g.mask)
                obj_masks[tr.track_id] = g.mask
                cx, cy = tr.smooth_centroid or g.centroid_px
                obj_records.append(
                    {
                        "track_id": tr.track_id,
                        "label": tr.label,
                        "confidence": round(tr.confidence, 4),
                        "status": tr.status,
                        "centroid_px": [round(cx, 2), round(cy, 2)],
                        "centroid_norm": [round(cx / w, 5), round(cy / h, 5)],
                        "bbox": g.bbox,
                        "obb_corners": g.obb_corners,
                        "orientation_deg": g.orientation_deg,
                        "area_px": g.area_px,
                        "area_pct": g.area_pct,
                    }
                )

        proc_ms = (time.perf_counter() - t0) * 1000.0
        fps_inst = 1000.0 / max(proc_ms, 0.05)
        sync_age = None if self._last_vlm_sync_ts_ms is None else max(0.0, timestamp_ms - self._last_vlm_sync_ts_ms)

        if primary is not None and primary.status == STATUS_TRACKING and primary.last_geometry is not None:
            g = primary.last_geometry
            cx, cy = primary.smooth_centroid or g.centroid_px
            res = FrameResult(
                frame_idx=self._frame_idx,
                timestamp_ms=timestamp_ms,
                status=STATUS_TRACKING,
                centroid_px=[round(cx, 2), round(cy, 2)],
                centroid_norm=[round(cx / w, 5), round(cy / h, 5)],
                bbox=g.bbox,
                obb_corners=g.obb_corners,
                orientation_deg=g.orientation_deg,
                area_px=g.area_px,
                area_pct=g.area_pct,
                displacement_px=list(primary.displacement_px),
                velocity_px_s=list(primary.velocity_px_s),
                fps_instant=fps_inst,
                vlm_sync_age_ms=sync_age,
                objects=obj_records,
                mask=combined_mask,
                object_masks=obj_masks,
                proc_ms=proc_ms,
            )
        else:
            st = STATUS_REACQUIRING if (primary is not None and primary.status == STATUS_REACQUIRING) else (
                STATUS_REACQUIRING if not self._has_grounded_once else STATUS_LOST
            )
            res = FrameResult(
                frame_idx=self._frame_idx,
                timestamp_ms=timestamp_ms,
                status=st,
                centroid_px=None,
                centroid_norm=None,
                bbox=None,
                obb_corners=None,
                orientation_deg=None,
                area_px=0,
                area_pct=0.0,
                displacement_px=[0.0, 0.0],
                velocity_px_s=[0.0, 0.0],
                fps_instant=fps_inst,
                vlm_sync_age_ms=sync_age,
                objects=[],
                mask=combined_mask,
                object_masks={},
                proc_ms=proc_ms,
            )

        self._frame_idx += 1
        return res


def draw_overlay(frame_bgr: np.ndarray, result: FrameResult, prompt: str) -> np.ndarray:
    """Render semi-transparent per-object SAM masks, contours, OBBs, centroids, orientation arrows & HUD."""
    vis = frame_bgr.copy()
    h, w = vis.shape[:2]

    if result.object_masks:
        overlay = vis.copy()
        for idx, (tid, raw_m) in enumerate(result.object_masks.items()):
            color = OVERLAY_PALETTE[(tid - 1) % len(OVERLAY_PALETTE)]
            mask = cv2.resize(raw_m, (w, h), interpolation=cv2.INTER_NEAREST) if raw_m.shape[:2] != (h, w) else raw_m
            overlay[mask > 0] = color
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(vis, contours, -1, color, 2)
        vis = cv2.addWeighted(overlay, 0.35, vis, 0.65, 0)
    elif result.mask is not None and result.area_px > 0:
        mask = cv2.resize(result.mask, (w, h), interpolation=cv2.INTER_NEAREST) if result.mask.shape[:2] != (h, w) else result.mask
        overlay = vis.copy()
        overlay[mask > 0] = OVERLAY_PALETTE[0]
        vis = cv2.addWeighted(overlay, 0.35, vis, 0.65, 0)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(vis, contours, -1, OVERLAY_PALETTE[0], 2)

    scale_x = w / float(result.mask.shape[1]) if result.mask is not None else 1.0
    scale_y = h / float(result.mask.shape[0]) if result.mask is not None else 1.0

    for obj in result.objects:
        color = OVERLAY_PALETTE[(obj["track_id"] - 1) % len(OVERLAY_PALETTE)]
        bx, by, bw, bh = obj["bbox"]
        x1, y1 = int(bx * scale_x), int(by * scale_y)
        x2, y2 = int((bx + bw) * scale_x), int((by + bh) * scale_y)
        cv2.rectangle(vis, (x1, y1), (x2, y2), color, 1)

        if obj.get("obb_corners"):
            pts = np.array([[int(p[0] * scale_x), int(p[1] * scale_y)] for p in obj["obb_corners"]], dtype=np.int32)
            cv2.polylines(vis, [pts], True, (255, 130, 0), 2)

        cx = int(round(obj["centroid_px"][0] * scale_x))
        cy = int(round(obj["centroid_px"][1] * scale_y))
        cv2.drawMarker(vis, (cx, cy), (0, 0, 255), cv2.MARKER_CROSS, 14, 2)

        ang = math.radians(obj["orientation_deg"])
        alen = max(22, int(0.35 * max(bw * scale_x, bh * scale_y)))
        ex = int(round(cx + alen * math.cos(ang)))
        ey = int(round(cy + alen * math.sin(ang)))
        cv2.arrowedLine(vis, (cx, cy), (ex, ey), (0, 255, 255), 2, tipLength=0.25)

        tag = f"#{obj['track_id']} {obj['label']} ({obj.get('confidence', 0):.2f})"
        cv2.putText(vis, tag, (x1, max(66, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)

    cv2.rectangle(vis, (0, 0), (w, 52), (18, 22, 30), -1)
    status_color = {
        STATUS_TRACKING: (40, 220, 120),
        STATUS_REACQUIRING: (0, 185, 255),
        STATUS_LOST: (60, 60, 240),
    }.get(result.status, (200, 200, 200))

    cv2.putText(vis, result.status, (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.62, status_color, 2, cv2.LINE_AA)
    fps_txt = f"FPS: {result.fps_instant:5.1f}  |  objs: {len(result.objects)}  |  area: {result.area_px}px ({result.area_pct:.1f}%)"
    if result.orientation_deg is not None:
        fps_txt += f"  |  theta: {result.orientation_deg:+.1f} deg"
    cv2.putText(vis, fps_txt, (160, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (230, 235, 245), 1, cv2.LINE_AA)

    sync_txt = "Sync: pending" if result.vlm_sync_age_ms is None else f"Sync age: {result.vlm_sync_age_ms:.0f}ms"
    cv2.putText(vis, f'Prompt: "{prompt[:48]}"  |  {sync_txt}', (10, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 195, 215), 1, cv2.LINE_AA)
    return vis
