"""
Segment Anything Model (SAM 2.1) Wrapper for Level 3 Vision Pipeline.

- Loads pretrained SAM 2.1 Tiny (`sam2.1_t.pt`) ONCE per process via module-level singleton cache.
- Caches downloaded weights cleanly in `~/.cache/atlas_vision/` (never polluting the repo).
- Supports automatic CUDA GPU acceleration with seamless CPU fallback (`VISION_DEVICE=auto|cuda|cpu`).
- Accepts multiple Grounding DINO bounding boxes in a single batched forward pass and returns
  exact (H, W) uint8 binary segmentation masks (0 or 255).
"""

from __future__ import annotations

import os
import threading
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

CACHE_DIR = Path.home() / ".cache" / "atlas_vision"
DEFAULT_SAM_MODEL = "sam2.1_t.pt"

_SAM_CACHE: Dict[Tuple[str, str], "SAMSegmenter"] = {}
_CACHE_LOCK = threading.Lock()


def resolve_device(requested: Optional[str] = None) -> str:
    dev = (requested or os.environ.get("VISION_DEVICE") or "auto").strip().lower()
    if dev in ("cpu", "cuda"):
        if dev == "cuda":
            import torch
            return "cuda" if torch.cuda.is_available() else "cpu"
        return "cpu"
    import torch
    return "cuda" if torch.cuda.is_available() else "cpu"


def _resolve_sam_weight_path(model_name: str) -> str:
    """Store/load Ultralytics SAM weights inside ~/.cache/atlas_vision/."""
    p = Path(model_name)
    if p.is_absolute() or p.exists():
        return str(p)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    return str(CACHE_DIR / model_name)


class SAMSegmenter:
    """Thread-safe, single-load SAM 2.1 box-prompted pixel-level mask segmenter."""

    def __init__(self, model_name: str = DEFAULT_SAM_MODEL, device: Optional[str] = None) -> None:
        import torch
        from ultralytics import SAM

        self.model_name = model_name
        self.device = resolve_device(device)
        self._lock = threading.Lock()
        self._torch = torch

        weight_path = _resolve_sam_weight_path(model_name)
        t0 = time.perf_counter()
        self._model = SAM(weight_path)
        self._model.to(self.device)
        self.load_time_s = time.perf_counter() - t0
        self.last_latency_ms = 0.0

    def segment_boxes(
        self,
        frame_bgr: np.ndarray,
        bboxes_xywh: List[List[int]],
    ) -> List[np.ndarray]:
        """
        Generate exact pixel-level uint8 binary masks (0/255) for a list of [x, y, w, h] boxes.
        Returns one mask per input box (in identical order).
        """
        h, w = frame_bgr.shape[:2]
        if not bboxes_xywh:
            return []

        xyxy = []
        for bx, by, bw, bh in bboxes_xywh:
            x1 = max(0, min(w - 1, int(bx)))
            y1 = max(0, min(h - 1, int(by)))
            x2 = max(x1 + 2, min(w, int(bx + bw)))
            y2 = max(y1 + 2, min(h, int(by + bh)))
            xyxy.append([x1, y1, x2, y2])

        t0 = time.perf_counter()
        with self._lock:
            with self._torch.no_grad():
                results = self._model.predict(
                    frame_bgr,
                    bboxes=xyxy,
                    device=self.device,
                    verbose=False,
                )
        if self.device == "cuda":
            self._torch.cuda.synchronize()
        self.last_latency_ms = (time.perf_counter() - t0) * 1000.0

        masks_out: List[np.ndarray] = []
        if results and results[0].masks is not None and results[0].masks.data is not None:
            raw_masks = results[0].masks.data.detach().cpu().numpy()
            for idx in range(len(xyxy)):
                if idx < raw_masks.shape[0]:
                    m = (raw_masks[idx] > 0.5).astype(np.uint8) * 255
                    if m.shape[:2] != (h, w):
                        m = cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST)
                    masks_out.append(m)
                else:
                    masks_out.append(np.zeros((h, w), dtype=np.uint8))
        else:
            masks_out = [np.zeros((h, w), dtype=np.uint8) for _ in xyxy]

        return masks_out


def get_sam_segmenter(
    model_name: Optional[str] = None,
    device: Optional[str] = None,
) -> SAMSegmenter:
    """Return a cached SAMSegmenter singleton (loads weights only once per process)."""
    name = (model_name or os.environ.get("SAM_MODEL") or DEFAULT_SAM_MODEL).strip()
    dev = resolve_device(device)
    key = (name, dev)
    with _CACHE_LOCK:
        if key not in _SAM_CACHE:
            _SAM_CACHE[key] = SAMSegmenter(model_name=name, device=dev)
        return _SAM_CACHE[key]
