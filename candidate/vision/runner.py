"""
PROJECT ATLAS — Level 3 Dual-Mode Vision Pipeline Runner (Grounding DINO + SAM 2.1).

Single CLI & Python entry point supporting:
  1. Complete video file:     python candidate/vision/runner.py --prompt "red box" --video sample.mp4
  2. Live webcam:             python candidate/vision/runner.py --prompt "silver wrench" --live 0 --show
  3. Live frame directory:    python candidate/vision/runner.py --prompt "blue cylinder" --live ./frames_dir
  4. RTSP / HTTP stream URL:  python candidate/vision/runner.py --prompt "person" --live rtsp://...

Writes:
  - <out_dir>/tracks.jsonl    (structured per-frame spatial geometry & tracking status)
  - <out_dir>/annotated.mp4   (visual overlay with SAM mask, contour, OBB, centroid, orientation & FPS)
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Iterator, Optional, Tuple

import cv2
import numpy as np

VISION_DIR = Path(__file__).resolve().parent
if str(VISION_DIR) not in sys.path:
    sys.path.insert(0, str(VISION_DIR))

from grounder import create_grounder  # noqa: E402
from sam_segmenter import get_sam_segmenter  # noqa: E402
from segmenter_tracker import VisionPipeline, draw_overlay  # noqa: E402


IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}


def iter_video_frames(video_path: str) -> Tuple[Iterator[Tuple[np.ndarray, float]], float]:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Unable to open video source: {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 1.0 or fps > 240.0:
        fps = 30.0

    def _gen() -> Iterator[Tuple[np.ndarray, float]]:
        idx = 0
        try:
            while True:
                ok, frame = cap.read()
                if not ok or frame is None:
                    break
                ts_ms = (idx / fps) * 1000.0
                yield frame, ts_ms
                idx += 1
        finally:
            cap.release()

    return _gen(), fps


def iter_live_frames(source: str, max_frames: Optional[int] = None, assumed_fps: float = 30.0) -> Tuple[Iterator[Tuple[np.ndarray, float]], float]:
    src_path = Path(source)
    if src_path.exists() and src_path.is_dir():
        files = sorted(p for p in src_path.iterdir() if p.suffix.lower() in IMAGE_EXTS)
        if not files:
            raise RuntimeError(f"No image frames found in directory: {source}")

        def _dir_gen() -> Iterator[Tuple[np.ndarray, float]]:
            for idx, fpath in enumerate(files):
                if max_frames is not None and idx >= max_frames:
                    break
                frame = cv2.imread(str(fpath))
                if frame is None:
                    continue
                yield frame, (idx / assumed_fps) * 1000.0

        return _dir_gen(), assumed_fps

    cap_arg = int(source) if source.isdigit() else source
    cap = cv2.VideoCapture(cap_arg)
    if not cap.isOpened():
        raise RuntimeError(f"Unable to open live stream/camera: {source}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 1.0 or fps > 240.0:
        fps = assumed_fps

    def _cam_gen() -> Iterator[Tuple[np.ndarray, float]]:
        t0 = time.perf_counter()
        idx = 0
        try:
            while True:
                if max_frames is not None and idx >= max_frames:
                    break
                ok, frame = cap.read()
                if not ok or frame is None:
                    break
                yield frame, (time.perf_counter() - t0) * 1000.0
                idx += 1
        finally:
            cap.release()

    return _cam_gen(), fps


def run_pipeline(
    prompt: str,
    video: Optional[str] = None,
    live: Optional[str] = None,
    provider: str = "auto",
    mock_json: Optional[str] = None,
    out_dir: str = str(VISION_DIR / "out"),
    max_width: int = 640,
    max_frames: Optional[int] = None,
    multi_object: bool = False,
    show: bool = False,
    write_video: bool = True,
    simulated_vlm_ms: float = 0.0,
    device: str = "auto",
    gdino_model: Optional[str] = None,
    sam_model: Optional[str] = None,
    use_sam: bool = True,
    box_threshold: float = 0.48,
    text_threshold: float = 0.30,
    sync_first_frame: bool = False,
) -> dict:
    if bool(video) == bool(live):
        raise ValueError("Specify exactly one of --video <file> or --live <camera|frame_dir|stream>.")

    frames_iter, src_fps = iter_video_frames(video) if video else iter_live_frames(live, max_frames=max_frames)
    grounder = create_grounder(
        provider=provider,
        mock_json=mock_json,
        simulated_latency_ms=simulated_vlm_ms,
        device=device,
        gdino_model=gdino_model,
        box_threshold=box_threshold,
        text_threshold=text_threshold,
    )
    sam = get_sam_segmenter(model_name=sam_model, device=device) if use_sam else None

    pipeline = VisionPipeline(
        grounder=grounder,
        sam_segmenter=sam,
        multi_object=multi_object,
        max_width=max_width,
        sync_first_frame=sync_first_frame,
    )

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    tracks_path = out_path / "tracks.jsonl"
    video_out_path = out_path / "annotated.mp4"

    writer = None
    latencies_ms = []
    status_counts = {"TRACKING": 0, "REACQUIRING": 0, "LOST": 0}
    total_frames = 0

    try:
        with tracks_path.open("w", encoding="utf-8") as fout:
            for frame, ts_ms in frames_iter:
                if max_frames is not None and total_frames >= max_frames:
                    break
                res = pipeline.process_frame(frame, ts_ms, prompt)
                latencies_ms.append(res.proc_ms)
                status_counts[res.status] = status_counts.get(res.status, 0) + 1
                fout.write(json.dumps(res.to_record()) + "\n")

                if write_video or show:
                    vis = draw_overlay(frame, res, prompt)
                    if write_video:
                        if writer is None:
                            vh, vw = vis.shape[:2]
                            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                            writer = cv2.VideoWriter(str(video_out_path), fourcc, src_fps, (vw, vh))
                        writer.write(vis)
                    if show:
                        cv2.imshow("ATLAS Level 3 — Grounding DINO + SAM 2.1", vis)
                        if (cv2.waitKey(1) & 0xFF) == ord("q"):
                            break

                total_frames += 1
    finally:
        pipeline.close()
        if writer is not None:
            writer.release()
        if show:
            cv2.destroyAllWindows()

    arr = np.array(latencies_ms, dtype=np.float64) if latencies_ms else np.array([0.0])
    mean_ms = float(arr.mean())
    p95_ms = float(np.percentile(arr, 95))
    sustained_fps = 1000.0 / max(mean_ms, 0.01)

    summary = {
        "prompt": prompt,
        "provider": grounder.name,
        "sam_model": sam.model_name if sam else None,
        "device": sam.device if sam else getattr(grounder, "device", "cpu"),
        "frames": total_frames,
        "status_counts": status_counts,
        "mean_latency_ms": round(mean_ms, 3),
        "p95_latency_ms": round(p95_ms, 3),
        "sustained_fps": round(sustained_fps, 2),
        "tracks_jsonl": str(tracks_path),
        "annotated_mp4": str(video_out_path) if write_video else None,
    }
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="ATLAS Level 3 — Grounding DINO + SAM 2.1 Prompt-Driven Segmentation")
    parser.add_argument("--prompt", required=True, help="Plain-English description of target object(s)")
    parser.add_argument("--video", help="Path to complete video file (e.g. clip.mp4)")
    parser.add_argument("--live", help="Live source: camera index (0), frame directory, or RTSP/HTTP URL")
    parser.add_argument("--provider", default="auto", choices=["auto", "gdino", "openai", "gemini", "offline", "mock"])
    parser.add_argument("--mock-json", help="Path to mock VLM JSON file when --provider mock")
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"], help="Compute device for Grounding DINO & SAM")
    parser.add_argument("--gdino-model", default=None, help="HuggingFace Grounding DINO model ID")
    parser.add_argument("--sam-model", default=None, help="Ultralytics SAM model name/path (default: sam2.1_t.pt)")
    parser.add_argument("--box-threshold", type=float, default=0.48, help="Grounding DINO box confidence threshold")
    parser.add_argument("--text-threshold", type=float, default=0.30, help="Grounding DINO text confidence threshold")
    parser.add_argument("--no-sam", action="store_true", help="Disable SAM mask generation (debug fallback)")
    parser.add_argument("--sync-first", action="store_true", help="Wait for frame-0 Grounding DINO + SAM detection")
    parser.add_argument("--out-dir", default=str(VISION_DIR / "out"), help="Output directory for tracks.jsonl & annotated.mp4")
    parser.add_argument("--max-width", type=int, default=640, help="Working frame width for high-FPS processing")
    parser.add_argument("--max-frames", type=int, default=None, help="Optional cap on processed frames")
    parser.add_argument("--multi", action="store_true", help="Track multiple matching objects simultaneously")
    parser.add_argument("--show", action="store_true", help="Display live OpenCV overlay window (press q to quit)")
    parser.add_argument("--no-video", action="store_true", help="Skip writing annotated.mp4")
    args = parser.parse_args()

    summary = run_pipeline(
        prompt=args.prompt,
        video=args.video,
        live=args.live,
        provider=args.provider,
        mock_json=args.mock_json,
        out_dir=args.out_dir,
        max_width=args.max_width,
        max_frames=args.max_frames,
        multi_object=args.multi,
        show=args.show,
        write_video=not args.no_video,
        device=args.device,
        gdino_model=args.gdino_model,
        sam_model=args.sam_model,
        use_sam=not args.no_sam,
        box_threshold=args.box_threshold,
        text_threshold=args.text_threshold,
        sync_first_frame=args.sync_first,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
