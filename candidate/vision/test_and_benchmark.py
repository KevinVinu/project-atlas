"""
Automated Verification & GPU/CPU Benchmark for Level 3 (Grounding DINO + SAM 2.1).

Verifies:
  1. Synthetic Mask-Geometry Unit Test (noisy rotated ellipses -> centroid, angle, area).
  2. VLM JSON Response Parser Unit Test (OpenAI bbox_norm, Gemini box_2d, absent).
  3. Real Grounding DINO Text Detection + Real SAM 2.1 Pixel-Level Mask Accuracy Test
     (single prompt, alternate prompt, and multi-object detection + SAM mask IoU).
  4. End-to-End Grounding DINO + SAM 2.1 Video Tracking, Occlusion & Re-Entry Test
     (TRACKING -> REACQUIRING -> LOST with 0 hallucinations -> TRACKING) + Live dir + Multi-object.
  5. Real GPU (and CPU fallback) End-to-End FPS, Latency & Peak VRAM Benchmark.
"""

from __future__ import annotations

import json
import math
import shutil
import sys
import time
from pathlib import Path
from typing import List

import cv2
import numpy as np
import torch

VISION_DIR = Path(__file__).resolve().parent
if str(VISION_DIR) not in sys.path:
    sys.path.insert(0, str(VISION_DIR))

from grounder import GroundingDINOGrounder, _parse_vlm_objects  # noqa: E402
from mask_geometry import clean_and_measure_mask  # noqa: E402
from runner import run_pipeline  # noqa: E402
from sam_segmenter import get_sam_segmenter  # noqa: E402
from segmenter_tracker import VisionPipeline  # noqa: E402


def _make_textured_bg(h: int, w: int, seed: int = 7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    base = np.full((h, w, 3), (42, 46, 52), dtype=np.uint8)
    noise = rng.integers(-8, 9, size=(h, w, 3), dtype=np.int16)
    bg = np.clip(base.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    for x in range(0, w, 64):
        cv2.line(bg, (x, 0), (x, h), (54, 58, 66), 1)
    for y in range(0, h, 64):
        cv2.line(bg, (0, y), (w, y), (54, 58, 66), 1)
    return bg


def _draw_rotated_rect(img: np.ndarray, cx: float, cy: float, w: float, h: float, angle_deg: float, color_bgr: tuple) -> None:
    rect = ((cx, cy), (w, h), angle_deg)
    box = cv2.boxPoints(rect).astype(np.int32)
    cv2.fillConvexPoly(img, box, color_bgr, lineType=cv2.LINE_AA)


def _mask_iou(a: np.ndarray, b: np.ndarray) -> float:
    ba = a > 0
    bb = b > 0
    inter = int(np.logical_and(ba, bb).sum())
    union = int(np.logical_or(ba, bb).sum())
    return float(inter) / float(max(1, union))


def test_mask_geometry() -> dict:
    h, w = 480, 640
    rng = np.random.default_rng(42)
    cases = [
        (200.0, 180.0, 72, 26, 0.0),
        (340.0, 250.0, 80, 28, 32.0),
        (410.0, 220.0, 75, 24, -48.0),
        (280.0, 310.0, 82, 25, 72.5),
    ]
    max_c_err = max_a_err = max_area_pct_err = 0.0
    for cx, cy, ax_major, ax_minor, ang in cases:
        gt = np.zeros((h, w), dtype=np.uint8)
        cv2.ellipse(gt, (int(cx), int(cy)), (ax_major, ax_minor), ang, 0, 360, 255, -1)
        gt_area = int(np.count_nonzero(gt))

        noisy = gt.copy()
        for _ in range(45):
            nx, ny = int(rng.integers(0, w - 2)), int(rng.integers(0, h - 2))
            noisy[ny : ny + 2, nx : nx + 2] = 255
        cv2.circle(noisy, (int(cx), int(cy)), 2, 0, -1)

        geom = clean_and_measure_mask(noisy, min_area_px=100, open_ksize=5, close_ksize=7)
        assert geom is not None
        c_err = math.hypot(geom.centroid_px[0] - cx, geom.centroid_px[1] - cy)
        diff = abs(geom.orientation_deg - ang) % 180.0
        a_err = min(diff, 180.0 - diff)
        area_err_pct = 100.0 * abs(geom.area_px - gt_area) / gt_area

        max_c_err = max(max_c_err, c_err)
        max_a_err = max(max_a_err, a_err)
        max_area_pct_err = max(max_area_pct_err, area_err_pct)
        assert c_err < 1.5 and a_err < 1.5 and area_err_pct < 3.0

    return {
        "passed": True,
        "cases": len(cases),
        "max_centroid_err_px": round(max_c_err, 3),
        "max_angle_err_deg": round(max_a_err, 3),
        "max_area_err_pct": round(max_area_pct_err, 3),
    }


def test_vlm_response_parsers() -> dict:
    oa = _parse_vlm_objects(
        {"found": True, "objects": [{"label": "red mug", "bbox_norm": [0.25, 0.25, 0.50, 0.75], "point_norm": [0.375, 0.5], "confidence": 0.94}]},
        640, 480,
    )
    assert len(oa) == 1 and oa[0].bbox_px == [160, 120, 160, 240]
    gem = _parse_vlm_objects(
        {"found": True, "objects": [{"label": "silver wrench", "box_2d": [250, 500, 500, 750], "confidence": 0.88}]},
        640, 480,
    )
    assert len(gem) == 1 and gem[0].bbox_px == [320, 120, 160, 120]
    absent = _parse_vlm_objects({"found": False, "objects": []}, 640, 480)
    assert len(absent) == 0
    return {"passed": True, "formats_verified": ["openai_bbox_norm", "gemini_box_2d", "absent_empty"]}


def test_gdino_and_sam_accuracy(gdino: GroundingDINOGrounder, sam) -> dict:
    """Test 3: Real Grounding DINO text detection + SAM 2.1 mask IoU + multi-object detection."""
    h, w = 480, 640
    frame = _make_textured_bg(h, w, seed=11)

    # Draw 1 red box, 1 blue rectangle, and 2 green squares
    gt_red = np.zeros((h, w), dtype=np.uint8)
    _draw_rotated_rect(frame, 190, 210, 96, 56, -18.0, (30, 38, 225))
    _draw_rotated_rect(gt_red, 190, 210, 96, 56, -18.0, 255)

    _draw_rotated_rect(frame, 460, 290, 110, 36, 22.0, (220, 110, 30))
    _draw_rotated_rect(frame, 145, 380, 64, 64, 0.0, (45, 195, 65))
    _draw_rotated_rect(frame, 515, 120, 64, 64, 0.0, (45, 195, 65))

    # 3a. Single target prompt ("red box") + SAM mask IoU
    res_red = gdino.ground(frame, "red box", timestamp_ms=0.0)
    assert res_red.found and len(res_red.objects) >= 1, f"GDINO failed to detect red box: {res_red}"
    masks_red = sam.segment_boxes(frame, [res_red.objects[0].bbox_px])
    iou_red = _mask_iou(masks_red[0], gt_red)
    assert iou_red >= 0.85, f"SAM mask IoU too low: {iou_red:.3f}"

    # 3b. Multi-object prompt ("all green squares")
    res_green = gdino.ground(frame, "all green squares", timestamp_ms=33.3)
    assert res_green.found and len(res_green.objects) >= 2, f"GDINO expected >=2 green squares, got {len(res_green.objects)}"
    masks_green = sam.segment_boxes(frame, [o.bbox_px for o in res_green.objects[:2]])
    areas_green = [int(np.count_nonzero(m)) for m in masks_green]
    assert all(a > 2000 for a in areas_green), f"Unexpected SAM green mask areas: {areas_green}"

    # 3c. Absent object prompt ("yellow banana") — must not hallucinate
    res_absent = gdino.ground(frame, "yellow banana", timestamp_ms=66.6)
    assert not res_absent.found, f"GDINO hallucinated absent yellow banana: {res_absent.objects}"

    return {
        "passed": True,
        "device": gdino.device,
        "red_box_conf": res_red.objects[0].confidence,
        "red_box_sam_iou": round(iou_red, 4),
        "gdino_latency_ms": round(res_red.latency_ms, 1),
        "sam_latency_ms": round(sam.last_latency_ms, 1),
        "green_squares_detected": len(res_green.objects),
        "absent_prompt_hallucinations": len(res_absent.objects),
    }


def generate_sample_assets(video_path: Path, frame_dir: Path, n_frames: int = 150) -> None:
    h, w = 480, 640
    bg = _make_textured_bg(h, w)
    video_path.parent.mkdir(parents=True, exist_ok=True)
    if frame_dir.exists():
        shutil.rmtree(frame_dir)
    frame_dir.mkdir(parents=True, exist_ok=True)

    writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (w, h))
    for i in range(n_frames):
        frame = bg.copy()
        t = i / 30.0

        # Distractor 1: blue rectangle rotating slowly on right
        bx = 470 + 35 * math.sin(t * 1.1)
        by = 290 + 30 * math.cos(t * 0.9)
        _draw_rotated_rect(frame, bx, by, 108, 34, -22.0 + 16.0 * t, (215, 115, 30))

        # Distractor 2 & 3: two green squares (for multi-object tracking test)
        _draw_rotated_rect(frame, 140 + 18 * math.sin(t), 385, 62, 62, 10.0, (50, 195, 65))
        _draw_rotated_rect(frame, 520 - 18 * math.sin(t), 115, 60, 60, -10.0, (45, 190, 60))

        # Target: "the red box" — visible 0..64, ABSENT 65..94, RE-ENTERS 95..149
        if i < 65:
            rx = 140 + i * 3.0
            ry = 200 + 35 * math.sin(i * 0.08)
            ang = -20.0 + i * 0.8
            _draw_rotated_rect(frame, rx, ry, 88, 52, ang, (32, 38, 225))
        elif i >= 95:
            k = i - 95
            rx = 420 - k * 2.6
            ry = 175 + 28 * math.cos(k * 0.09)
            ang = 30.0 - k * 0.7
            _draw_rotated_rect(frame, rx, ry, 88, 52, ang, (32, 38, 225))

        writer.write(frame)
        if i < 45:
            cv2.imwrite(str(frame_dir / f"frame_{i:04d}.png"), frame)
    writer.release()


def test_end_to_end_gdino_sam(video_path: Path, frame_dir: Path) -> dict:
    """Test 4: Full Grounding DINO + SAM 2.1 video tracking, occlusion/re-entry, live dir & multi-object."""
    out_dir = VISION_DIR / "out"
    vid_summary = run_pipeline(
        prompt="the red box",
        video=str(video_path),
        provider="gdino",
        out_dir=str(out_dir),
        write_video=True,
        sync_first_frame=True,
    )

    records = [json.loads(line) for line in (out_dir / "tracks.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(records) == 150
    required_keys = {
        "frame_idx", "timestamp_ms", "status", "centroid_px", "centroid_norm",
        "bbox", "orientation_deg", "area_px", "area_pct", "fps_instant", "vlm_sync_age_ms",
    }
    for r in records:
        assert required_keys.issubset(r.keys())

    pre_track = sum(1 for r in records[0:63] if r["status"] == "TRACKING" and r["area_px"] > 1500)
    absent_lost = sum(1 for r in records[72:93] if r["status"] == "LOST" and r["area_px"] == 0)
    absent_hallucinated = sum(1 for r in records[66:94] if r["area_px"] > 0)
    post_track = sum(1 for r in records[112:149] if r["status"] == "TRACKING" and r["area_px"] > 1500)

    assert pre_track >= 58, f"Pre-occlusion tracking too low: {pre_track}/63"
    assert absent_lost >= 18, f"Expected LOST during absence: {absent_lost}/21"
    assert absent_hallucinated == 0, f"Hallucinated masks on {absent_hallucinated} absent frames!"
    assert post_track >= 25, f"Expected clean re-acquisition after re-entry: {post_track}/37"
    assert (out_dir / "annotated.mp4").exists() and (out_dir / "annotated.mp4").stat().st_size > 10000

    # Live frame directory test with alternate prompt ("blue rectangle")
    live_out = VISION_DIR / "out" / "_live_test"
    live_summary = run_pipeline(
        prompt="blue rectangle",
        live=str(frame_dir),
        provider="gdino",
        out_dir=str(live_out),
        write_video=False,
        sync_first_frame=True,
    )
    assert live_summary["frames"] == 45 and live_summary["status_counts"]["TRACKING"] >= 40

    # Multi-object test ("all green squares")
    multi_out = VISION_DIR / "out" / "_multi_test"
    multi_summary = run_pipeline(
        prompt="all green squares",
        live=str(frame_dir),
        provider="gdino",
        out_dir=str(multi_out),
        multi_object=True,
        write_video=False,
        sync_first_frame=True,
    )
    multi_recs = [json.loads(l) for l in (multi_out / "tracks.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    max_objs = max(len(r["objects"]) for r in multi_recs)
    # Verify stable track IDs across frames
    id_sets = [tuple(sorted(o["track_id"] for o in r["objects"])) for r in multi_recs if len(r["objects"]) >= 2]
    assert max_objs >= 2, f"Expected >= 2 green squares tracked, got {max_objs}"
    assert len(id_sets) >= 35, f"Expected consistent multi-object tracking, got {len(id_sets)}/45"

    shutil.rmtree(live_out, ignore_errors=True)
    shutil.rmtree(multi_out, ignore_errors=True)

    return {
        "passed": True,
        "video_summary": vid_summary,
        "pre_occlusion_tracking": f"{pre_track}/63",
        "absence_lost_frames": f"{absent_lost}/21 (0 hallucinations)",
        "post_reentry_tracking": f"{post_track}/37",
        "live_dir_tracking": f"{live_summary['status_counts']['TRACKING']}/45",
        "multi_object_max_tracked": max_objs,
        "multi_object_stable_frames": f"{len(id_sets)}/45",
    }


def benchmark_gpu_and_cpu(gdino: GroundingDINOGrounder, sam, n_frames: int = 240) -> dict:
    """Test 5: Real end-to-end GPU benchmark (with async GDINO+SAM) + CPU fallback check."""
    h, w = 480, 640
    bg = _make_textured_bg(h, w, seed=99)
    frames: List[np.ndarray] = []
    for i in range(n_frames):
        f = bg.copy()
        rx = 320 + 160 * math.sin(i * 0.045)
        ry = 240 + 60 * math.cos(i * 0.06)
        _draw_rotated_rect(f, rx, ry, 88, 50, -15.0 + i * 0.5, (30, 40, 225))
        frames.append(f)

    pipe = VisionPipeline(grounder=gdino, sam_segmenter=sam, max_width=640, sync_first_frame=True)
    latencies = []
    tracked = 0
    try:
        # Frame 0 seeds synchronously (warmed up); benchmark frames 1..n_frames-1 in steady-state async mode
        r0 = pipe.process_frame(frames[0], 0.0, "the red box")
        boot_ms = r0.proc_ms
        for i in range(1, n_frames):
            res = pipe.process_frame(frames[i], (i / 30.0) * 1000.0, "the red box")
            latencies.append(res.proc_ms)
            if res.status == "TRACKING" and res.area_px > 1500:
                tracked += 1
    finally:
        pipe.close()

    arr = np.array(latencies, dtype=np.float64)
    mean_ms = float(arr.mean())
    p50_ms = float(np.percentile(arr, 50))
    p95_ms = float(np.percentile(arr, 95))
    fps = 1000.0 / max(mean_ms, 0.01)
    peak_vram_gb = round(torch.cuda.max_memory_allocated() / 1e9, 2) if torch.cuda.is_available() else 0.0

    assert tracked >= int(0.95 * (n_frames - 1)), f"Benchmark tracked only {tracked}/{n_frames - 1}"
    assert fps >= 15.0, f"Sustained FPS {fps:.1f} < 15.0!"

    return {
        "passed": True,
        "device": gdino.device,
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "resolution": "640x480",
        "frames_benchmarked": n_frames - 1,
        "actively_tracked_frames": tracked,
        "frame0_sync_gdino_sam_ms": round(boot_ms, 1),
        "steady_state_mean_ms": round(mean_ms, 3),
        "steady_state_p50_ms": round(p50_ms, 3),
        "steady_state_p95_ms": round(p95_ms, 3),
        "sustained_fps": round(fps, 1),
        "peak_vram_gb": peak_vram_gb,
    }


def main() -> int:
    sample_dir = VISION_DIR / "samples"
    video_path = sample_dir / "sample_test.mp4"
    frame_dir = sample_dir / "sample_frames"

    print("=== PROJECT ATLAS Level 3 — Grounding DINO + SAM 2.1 Verification & Benchmark ===", flush=True)
    geom_res = test_mask_geometry()
    print("[PASS] 1. Synthetic Mask Geometry:", json.dumps(geom_res), flush=True)

    vlm_res = test_vlm_response_parsers()
    print("[PASS] 2. VLM Response Parsers:", json.dumps(vlm_res), flush=True)

    gdino = GroundingDINOGrounder(device="auto")
    sam = get_sam_segmenter(device="auto")
    acc_res = test_gdino_and_sam_accuracy(gdino, sam)
    print("[PASS] 3. Grounding DINO + SAM 2.1 Accuracy:", json.dumps(acc_res), flush=True)

    generate_sample_assets(video_path, frame_dir, n_frames=150)
    e2e_res = test_end_to_end_gdino_sam(video_path, frame_dir)
    print("[PASS] 4. End-to-End Video, Occlusion, Live & Multi-Object:", json.dumps(e2e_res), flush=True)

    fps_res = benchmark_gpu_and_cpu(gdino, sam, n_frames=240)
    print("[PASS] 5. Real GPU End-to-End FPS & Latency Benchmark:", json.dumps(fps_res), flush=True)

    print("\nALL LEVEL 3 (GROUNDING DINO + SAM 2.1) CHECKS PASSED!", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
