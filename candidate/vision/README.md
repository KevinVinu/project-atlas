# Project ATLAS — Level 3: Grounding DINO + SAM 2.1 Prompt-Driven Segmentation & Localization

Real-time, non-blocking computer vision pipeline combining **Grounding DINO** (`IDEA-Research/grounding-dino-tiny`) for open-vocabulary plain-English detection, **Meta SAM 2.1 Tiny** (`sam2.1_t.pt`) for pixel-level segmentation masks, and **Forward-Backward Lucas-Kanade Optical Flow + SAM-Lab band refinement** for high-FPS inter-frame mask propagation.

---

## Quick Setup (< 2 Minutes)

### 1. Install Dependencies
```bash
pip install -r candidate/vision/requirements.txt
```
Pretrained weights download automatically on first run and are cached locally (HuggingFace cache for `IDEA-Research/grounding-dino-tiny`; `~/.cache/atlas_vision/sam2.1_t.pt` for SAM 2.1 Tiny) and loaded **only once** per process.

### 2. Optional Cloud VLM Override (Zero Code Edits)
By default (`--provider auto`), the pipeline runs **Grounding DINO + SAM 2.1** locally on GPU (with automatic CPU fallback). To use an evaluator-supplied cloud VLM for grounding (still paired with SAM 2.1 for pixel-level masks), export credentials or copy `.env.example` to `.env`:
```powershell
# Gemini REST API (or set VISION_API_URL + VISION_MODEL for OpenAI-compatible endpoints)
$env:VISION_API_KEY="AIza..."
$env:VISION_MODEL="gemini-2.5-flash"
```

---

## How to Run

### Complete Video File
```bash
python candidate/vision/runner.py --prompt "the red box" --video candidate/vision/samples/sample_test.mp4 --sync-first
```

### Live Frame-by-Frame Stream (Webcam, Frame Directory, or RTSP/HTTP)
```bash
# Webcam (index 0) with live overlay window (press q to quit)
python candidate/vision/runner.py --prompt "the silver wrench" --live 0 --show

# Sequential image directory stream
python candidate/vision/runner.py --prompt "blue rectangle" --live candidate/vision/samples/sample_frames --sync-first

# Multi-object tracking
python candidate/vision/runner.py --prompt "all green squares" --live candidate/vision/samples/sample_frames --multi --sync-first

# Force CPU fallback or adjust detection thresholds
python candidate/vision/runner.py --prompt "the red box" --video clip.mp4 --device cpu --box-threshold 0.45
```

### Run Verification Suite & Benchmark
```bash
python candidate/vision/test_and_benchmark.py
```

### Live Vision AI Web Dashboard (FastAPI WebSocket + React TypeScript)
```bash
# Terminal 1 — FastAPI + WebSocket backend (port 8001)
python -m uvicorn api_server:app --app-dir candidate/vision --host 127.0.0.1 --port 8001

# Terminal 2 — React + TypeScript black/red UI (port 5180)
cd candidate/vision/frontend && npm install && npm run dev
```
Open **http://localhost:5180/** for live webcam streaming, voice commands, and glowing SAM 2.1 mask overlays.

---

## Architecture & Files

- `grounder.py` — `GroundingDINOGrounder` (HuggingFace `IDEA-Research/grounding-dino-tiny`, CUDA FP16 + CPU fallback, single-load cache, configurable `box_threshold`/`text_threshold`), cloud VLM adapters (`GeminiRestGrounder`, `OpenAICompatibleGrounder`), and `AsyncVisionGrounder` (background daemon thread running Grounding DINO → SAM 2.1 without blocking `process_frame()`).
- `sam_segmenter.py` — Thread-safe, single-load `SAMSegmenter` wrapping Meta **SAM 2.1 Tiny** (`sam2.1_t.pt`, batched multi-box segmentation, GPU/CPU auto-selection, cached in `~/.cache/atlas_vision/`).
- `mask_geometry.py` — Elliptical morphological denoising (`MORPH_OPEN` + `MORPH_CLOSE`), connected-component selection, and moment-based spatial geometry (centroid px/norm, AABB, OBB corners, principal-axis angle $\theta$, area px/%).
- `segmenter_tracker.py` — `VisionPipeline.process_frame(frame, timestamp_ms, description)`: async Grounding DINO + SAM 2.1 keyframes, rigid-warp Lucas-Kanade optical flow + SAM-Lab band propagation, stale-detection guard, multi-object IoU/proximity ID matching, appearance-gated re-acquisition, and per-object overlay renderer.
- `runner.py` — Unified CLI for `--video` and `--live` streams; outputs `out/tracks.jsonl` and `out/annotated.mp4`.
- `test_and_benchmark.py` — Mask-geometry unit test, VLM parser test, real Grounding DINO + SAM 2.1 accuracy/IoU test, end-to-end occlusion/re-entry + multi-object test, and real GPU FPS/VRAM benchmark.

---

## Measured Benchmark Results (`640×480`)

| Test / Hardware | Frames | Accuracy / Tracking | Latency (mean / p95) | Sustained FPS | Peak VRAM |
|---|---:|---|---:|---:|---:|
| **GPU Steady-State (RTX 3050 Laptop, CUDA)** | 239 | `239/239` tracked, `95.9%` SAM IoU | `10.03 ms` / `13.20 ms` | **99.7 FPS** | `2.42 GB` |
| **GPU End-to-End Video (with occlusion + MP4)** | 150 | `63/63` pre, `21/21` LOST (0 hall.), `37/37` post | `27.06 ms` / `12.78 ms` | **37.0 FPS** | `2.42 GB` |
| **CPU Fallback (`--device cpu`, sync frame 0)** | 30 | `30/30` tracked | `476.7 ms` (incl. ~14s frame-0) / `22.59 ms` p95 | **~44 FPS** steady-state (`2.1 FPS` w/ sync boot) | — |
