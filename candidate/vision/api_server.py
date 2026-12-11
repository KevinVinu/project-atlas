"""
PROJECT ATLAS — Level 3 Live Vision AI FastAPI + WebSocket Backend.

Wraps the existing Level 3 Grounding DINO + SAM 2.1 `VisionPipeline` directly
(zero duplicated detection/segmentation logic) and streams real-time pixel-level
segmentation masks, bounding boxes, OBBs, centroids, and telemetry to the React frontend.

Run:
  uvicorn api_server:app --app-dir candidate/vision --host 0.0.0.0 --port 8000
"""

from __future__ import annotations

import base64
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy as np
import torch
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware

VISION_DIR = Path(__file__).resolve().parent
if str(VISION_DIR) not in sys.path:
    sys.path.insert(0, str(VISION_DIR))

from grounder import create_grounder, load_dotenv_file  # noqa: E402
from sam_segmenter import DEFAULT_SAM_MODEL, get_sam_segmenter, resolve_device  # noqa: E402
from segmenter_tracker import VisionPipeline  # noqa: E402

load_dotenv_file()

app = FastAPI(title="Project ATLAS — Live Vision AI Backend", version="3.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _has_cloud_api_key() -> bool:
    return bool(
        (os.environ.get("VISION_API_KEY") or "").strip()
        or (os.environ.get("GEMINI_API_KEY") or "").strip()
        or (os.environ.get("GOOGLE_API_KEY") or "").strip()
        or (os.environ.get("OPENAI_API_KEY") or "").strip()
    )


def _extract_contours(mask: np.ndarray, epsilon_px: float = 1.5) -> List[List[List[int]]]:
    """Convert a binary uint8 mask into compact pixel-accurate polygon contours for Canvas rendering."""
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    polys: List[List[List[int]]] = []
    for cnt in contours:
        if cv2.contourArea(cnt) < 40:
            continue
        approx = cv2.approxPolyDP(cnt, epsilon_px, True)
        pts = [[int(p[0][0]), int(p[0][1])] for p in approx]
        if len(pts) >= 3:
            polys.append(pts)
    return polys


def _decode_frame_b64(data_str: str) -> Optional[np.ndarray]:
    if not data_str:
        return None
    if "," in data_str:
        data_str = data_str.split(",", 1)[1]
    try:
        raw = base64.b64decode(data_str)
        arr = np.frombuffer(raw, dtype=np.uint8)
        frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        return frame
    except Exception:
        return None


@app.get("/api/health")
async def health() -> Dict[str, Any]:
    dev = resolve_device()
    return {
        "ok": True,
        "service": "atlas-live-vision",
        "device": dev,
        "gpu_name": torch.cuda.get_device_name(0) if dev == "cuda" and torch.cuda.is_available() else "CPU",
        "default_provider": os.environ.get("VISION_PROVIDER", "auto"),
        "gdino_model": os.environ.get("GDINO_MODEL", "IDEA-Research/grounding-dino-tiny"),
        "sam_model": os.environ.get("SAM_MODEL", DEFAULT_SAM_MODEL),
        "api_key_configured": _has_cloud_api_key(),
    }


def _build_session_pipeline(
    provider: str = "auto",
    multi_object: bool = True,
    box_threshold: float = 0.42,
    text_threshold: float = 0.28,
    max_width: int = 640,
) -> tuple[VisionPipeline, Dict[str, Any]]:
    grounder = create_grounder(
        provider=provider,
        box_threshold=box_threshold,
        text_threshold=text_threshold,
    )
    sam = get_sam_segmenter()
    pipe = VisionPipeline(
        grounder=grounder,
        sam_segmenter=sam,
        reground_interval_ms=1600.0,
        reacquire_interval_ms=450.0,
        multi_object=multi_object,
        max_width=max_width,
        sync_first_frame=False,
    )
    meta = {
        "provider": grounder.name,
        "device": sam.device,
        "gpu_name": torch.cuda.get_device_name(0) if sam.device == "cuda" and torch.cuda.is_available() else "CPU",
        "sam_model": sam.model_name,
        "api_key_configured": _has_cloud_api_key(),
        "multi_object": multi_object,
        "box_threshold": box_threshold,
    }
    return pipe, meta


@app.websocket("/ws/vision")
async def ws_vision(websocket: WebSocket) -> None:
    await websocket.accept()
    pipeline: Optional[VisionPipeline] = None
    session_meta: Dict[str, Any] = {}
    current_prompt = ""
    current_provider = "auto"
    current_multi = True
    current_box_thr = 0.42
    t_start = time.perf_counter()

    try:
        # Send immediate handshake so frontend knows connection is live before models finish warming
        dev = resolve_device()
        await websocket.send_json({
            "type": "status",
            "state": "loading_models",
            "device": dev,
            "gpu_name": torch.cuda.get_device_name(0) if dev == "cuda" and torch.cuda.is_available() else "CPU",
            "sam_model": os.environ.get("SAM_MODEL", DEFAULT_SAM_MODEL),
            "api_key_configured": _has_cloud_api_key(),
        })

        pipeline, session_meta = _build_session_pipeline(
            provider=current_provider,
            multi_object=current_multi,
            box_threshold=current_box_thr,
        )
        await websocket.send_json({"type": "status", "state": "ready", **session_meta})

        while True:
            raw_msg = await websocket.receive_text()
            try:
                msg = json.loads(raw_msg)
            except json.JSONDecodeError:
                await websocket.send_json({"type": "error", "message": "Invalid JSON payload."})
                continue

            mtype = msg.get("type")

            if mtype == "config":
                new_prompt = str(msg.get("prompt", current_prompt)).strip()
                new_multi = bool(msg.get("multi", current_multi))
                new_thr = float(msg.get("box_threshold", current_box_thr))
                new_prov = str(msg.get("provider", current_provider)).strip().lower()

                need_rebuild = (
                    new_multi != current_multi
                    or abs(new_thr - current_box_thr) > 1e-3
                    or new_prov != current_provider
                    or (new_prompt != current_prompt and new_prompt != "")
                )
                current_prompt = new_prompt
                current_multi = new_multi
                current_box_thr = max(0.15, min(0.90, new_thr))
                current_provider = new_prov

                if need_rebuild:
                    if pipeline is not None:
                        pipeline.close()
                    try:
                        pipeline, session_meta = _build_session_pipeline(
                            provider=current_provider,
                            multi_object=current_multi,
                            box_threshold=current_box_thr,
                        )
                        await websocket.send_json({"type": "status", "state": "ready", "prompt": current_prompt, **session_meta})
                    except Exception as exc:
                        pipeline = None
                        await websocket.send_json({"type": "error", "message": str(exc)})
                continue

            if mtype == "reset":
                if pipeline is not None:
                    pipeline.close()
                pipeline, session_meta = _build_session_pipeline(
                    provider=current_provider,
                    multi_object=current_multi,
                    box_threshold=current_box_thr,
                )
                await websocket.send_json({"type": "status", "state": "reset", "prompt": current_prompt, **session_meta})
                continue

            if mtype == "frame":
                if pipeline is None:
                    await websocket.send_json({"type": "error", "message": "Vision pipeline not initialized."})
                    continue

                prompt = str(msg.get("prompt", current_prompt)).strip()
                if prompt and prompt != current_prompt:
                    current_prompt = prompt
                    pipeline.close()
                    pipeline, session_meta = _build_session_pipeline(
                        provider=current_provider,
                        multi_object=current_multi,
                        box_threshold=current_box_thr,
                    )

                frame_bgr = _decode_frame_b64(str(msg.get("image", "")))
                if frame_bgr is None:
                    await websocket.send_json({"type": "error", "message": "Failed to decode camera frame."})
                    continue

                ts_ms = float(msg.get("timestamp_ms") or ((time.perf_counter() - t_start) * 1000.0))

                if not current_prompt:
                    h, w = frame_bgr.shape[:2]
                    await websocket.send_json({
                        "type": "result",
                        "frame_idx": 0,
                        "timestamp_ms": round(ts_ms, 2),
                        "status": "IDLE",
                        "centroid_px": None,
                        "centroid_norm": None,
                        "bbox": None,
                        "obb_corners": None,
                        "orientation_deg": None,
                        "area_px": 0,
                        "area_pct": 0.0,
                        "displacement_px": [0.0, 0.0],
                        "velocity_px_s": [0.0, 0.0],
                        "fps_instant": 0.0,
                        "vlm_sync_age_ms": None,
                        "objects": [],
                        "frame_size": [w, h],
                        "mask_contours": {},
                        "proc_ms": 0.0,
                    })
                    continue

                res = pipeline.process_frame(frame_bgr, ts_ms, current_prompt)
                work_h, work_w = res.mask.shape[:2] if res.mask is not None else frame_bgr.shape[:2]
                mask_contours: Dict[str, List[List[List[int]]]] = {}
                for tid, obj_mask in res.object_masks.items():
                    polys = _extract_contours(obj_mask)
                    if polys:
                        mask_contours[str(tid)] = polys

                payload = res.to_record()
                payload["type"] = "result"
                payload["frame_size"] = [int(work_w), int(work_h)]
                payload["mask_contours"] = mask_contours
                payload["proc_ms"] = round(res.proc_ms, 2)
                await websocket.send_json(payload)

    except WebSocketDisconnect:
        pass
    finally:
        if pipeline is not None:
            pipeline.close()
