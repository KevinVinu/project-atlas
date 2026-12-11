"""
Pluggable Asynchronous Plain-English Vision Grounder (Level 3).

Supports:
  1. Grounding DINO (`gdino` — default local open-vocabulary model):
       - Pretrained `IDEA-Research/grounding-dino-tiny` via HuggingFace `transformers`
       - Single-load process cache, CUDA FP16 acceleration with automatic CPU fallback
       - Configurable thresholds (`GDINO_BOX_THRESHOLD`, `GDINO_TEXT_THRESHOLD`)
       - Plain-English prompt normalization + multi-object detection + spatial cue disambiguation
  2. Live Cloud VLM/LLM REST APIs via environment variables (zero code edits at demo time):
       - VISION_API_URL   (OpenAI-compatible /chat/completions OR Gemini generateContent URL)
       - VISION_API_KEY   (falls back to GEMINI_API_KEY, GOOGLE_API_KEY, OPENAI_API_KEY)
       - VISION_MODEL     (e.g., gemini-2.5-flash, gpt-4o-mini)
       - VISION_PROVIDER  (auto | gdino | openai | gemini | offline | mock)
  3. Offline heuristic color/spatial grounder (`offline`) & Mock JSON replay (`mock`).

Never blocks the fast frame loop: `AsyncVisionGrounder` executes Grounding DINO (or VLM)
and optional SAM 2.1 mask generation on a single background daemon thread with a latest-frame mailbox.
"""

from __future__ import annotations

import base64
import json
import os
import re
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np


GROUNDING_SYSTEM_PROMPT = (
    "You are a precise visual grounding engine for a robotics perception pipeline. "
    "Given an image and a plain-English object description, locate every matching object "
    "(usually 1 unless the prompt asks for multiple). "
    "Return ONLY valid JSON with no markdown fences using this exact schema:\n"
    '{"found": true/false, "objects": [{"label": "<short name>", '
    '"bbox_norm": [x1, y1, x2, y2], "point_norm": [cx, cy], "confidence": 0.0-1.0}]}\n'
    "All coordinates MUST be normalized floats in [0.0, 1.0] where (0,0) is top-left and (1,1) is bottom-right. "
    "If the described object is NOT visible in the image, return {\"found\": false, \"objects\": []} "
    "and do NOT hallucinate a bounding box."
)

DEFAULT_GDINO_MODEL = "IDEA-Research/grounding-dino-tiny"
_GDINO_CACHE: Dict[Tuple[str, str], Tuple[Any, Any]] = {}
_GDINO_LOCK = threading.Lock()


@dataclass
class GroundedObject:
    label: str
    bbox_px: List[int]                    # [x, y, w, h]
    point_px: Tuple[float, float]         # (cx, cy)
    confidence: float = 0.9
    color_hint: Optional[str] = None
    mask: Optional[np.ndarray] = None     # Optional (H, W) uint8 binary mask from SAM


@dataclass
class GroundingResult:
    found: bool
    objects: List[GroundedObject] = field(default_factory=list)
    timestamp_ms: float = 0.0
    latency_ms: float = 0.0
    sam_latency_ms: float = 0.0
    provider: str = "gdino"
    error: Optional[str] = None


def load_dotenv_file(dotenv_path: Optional[Path] = None) -> None:
    """Lightweight zero-dependency .env loader (does not overwrite existing env vars)."""
    candidates = [dotenv_path] if dotenv_path else [
        Path(__file__).resolve().parent / ".env",
        Path.cwd() / ".env",
    ]
    for p in candidates:
        if p and p.exists() and p.is_file():
            for raw in p.read_text(encoding="utf-8").splitlines():
                line = raw.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                k, v = line.split("=", 1)
                k = k.strip()
                v = v.strip().strip('"').strip("'")
                if k and k not in os.environ:
                    os.environ[k] = v


def _format_gdino_prompt(prompt: str) -> str:
    """
    Format plain-English prompt for Grounding DINO:
    lowercased, stripped of leading articles/quantifiers and trailing spatial clauses that
    hurt open-vocabulary recall, and period-terminated.
    """
    p = prompt.strip().lower()
    # Split comma or ' and ' lists into separate Grounding DINO phrases
    p = re.sub(r"\b(the|a|an|all|every|both|multiple)\b", " ", p)
    p = re.sub(r"\b(near|on|at|in|to)\s+(the\s+)?(left|right|top|bottom|upper|lower|center|middle)(\s+(edge|side|corner))?\b", " ", p)
    parts = [re.sub(r"\s+", " ", seg).strip(" .") for seg in re.split(r"[,.;]+|\band\b", p)]
    parts = [seg for seg in parts if seg]
    if not parts:
        clean = re.sub(r"\s+", " ", prompt.strip().lower()).strip(".")
        return f"{clean}." if clean else "object."
    return " . ".join(parts) + " ."


def _spatial_cue_weight(prompt_lower: str, cx: float, cy: float, w: int, h: int) -> float:
    weight = 1.0
    if "left" in prompt_lower:
        weight *= max(0.15, 1.0 - cx / max(1, w))
    if "right" in prompt_lower:
        weight *= max(0.15, cx / max(1, w))
    if "top" in prompt_lower or "upper" in prompt_lower:
        weight *= max(0.15, 1.0 - cy / max(1, h))
    if "bottom" in prompt_lower or "lower" in prompt_lower:
        weight *= max(0.15, cy / max(1, h))
    if "center" in prompt_lower or "middle" in prompt_lower:
        dist_c = abs(cx - w * 0.5) / max(1.0, w * 0.5) + abs(cy - h * 0.5) / max(1.0, h * 0.5)
        weight *= max(0.15, 1.0 - 0.45 * dist_c)
    return weight


def _encode_jpeg_b64(frame_bgr: np.ndarray, max_dim: int = 640, quality: int = 80) -> str:
    h, w = frame_bgr.shape[:2]
    scale = min(1.0, max_dim / max(h, w))
    img = cv2.resize(frame_bgr, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA) if scale < 1.0 else frame_bgr
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        raise RuntimeError("Failed to encode frame to JPEG")
    return base64.b64encode(buf.tobytes()).decode("ascii")


def _extract_json_payload(text: str) -> Dict[str, Any]:
    cleaned = text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
        if match:
            return json.loads(match.group(0))
        raise


def _parse_vlm_objects(payload: Dict[str, Any], frame_w: int, frame_h: int) -> List[GroundedObject]:
    if not payload.get("found", True):
        return []
    raw_objs = payload.get("objects")
    if raw_objs is None and "bbox_norm" in payload:
        raw_objs = [payload]
    if not isinstance(raw_objs, list):
        return []

    out: List[GroundedObject] = []
    for item in raw_objs:
        if not isinstance(item, dict):
            continue
        x1 = y1 = x2 = y2 = None
        if "bbox_norm" in item and len(item["bbox_norm"]) == 4:
            x1, y1, x2, y2 = [float(v) for v in item["bbox_norm"]]
            if max(x1, y1, x2, y2) > 1.5:
                x1, y1, x2, y2 = x1 / 1000.0, y1 / 1000.0, x2 / 1000.0, y2 / 1000.0
        elif "box_2d" in item and len(item["box_2d"]) == 4:
            by1, bx1, by2, bx2 = [float(v) for v in item["box_2d"]]
            scale = 1000.0 if max(by1, bx1, by2, bx2) > 1.5 else 1.0
            x1, y1, x2, y2 = bx1 / scale, by1 / scale, bx2 / scale, by2 / scale
        if x1 is None:
            continue

        x1, x2 = max(0.0, min(1.0, min(x1, x2))), max(0.0, min(1.0, max(x1, x2)))
        y1, y2 = max(0.0, min(1.0, min(y1, y2))), max(0.0, min(1.0, max(y1, y2)))
        px = int(round(x1 * frame_w))
        py = int(round(y1 * frame_h))
        pw = max(4, int(round((x2 - x1) * frame_w)))
        ph = max(4, int(round((y2 - y1) * frame_h)))
        if pw < 6 or ph < 6:
            continue

        pt = item.get("point_norm")
        if isinstance(pt, list) and len(pt) == 2:
            cx = max(0.0, min(1.0, float(pt[0]))) * frame_w
            cy = max(0.0, min(1.0, float(pt[1]))) * frame_h
        else:
            cx, cy = px + pw * 0.5, py + ph * 0.5

        out.append(
            GroundedObject(
                label=str(item.get("label", "target")),
                bbox_px=[px, py, pw, ph],
                point_px=(cx, cy),
                confidence=float(item.get("confidence", 0.9)),
                color_hint=item.get("color_hint"),
            )
        )
    out.sort(key=lambda o: o.confidence, reverse=True)
    return out


class BaseVisionGrounder:
    name: str = "base"

    def ground(self, frame_bgr: np.ndarray, prompt: str, timestamp_ms: float = 0.0) -> GroundingResult:
        raise NotImplementedError


class GroundingDINOGrounder(BaseVisionGrounder):
    """
    Open-vocabulary plain-English detector using HuggingFace Grounding DINO
    (`IDEA-Research/grounding-dino-tiny` by default).
    - Loads weights ONCE per process (module cache).
    - Runs on CUDA (with FP16 autocast) when available, with automatic CPU fallback.
    - Supports multiple detected objects, configurable thresholds, and spatial-cue ranking.
    """

    name = "gdino"

    def __init__(
        self,
        model_id: Optional[str] = None,
        device: Optional[str] = None,
        box_threshold: float = 0.48,
        text_threshold: float = 0.30,
    ) -> None:
        import torch
        from PIL import Image
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
        from sam_segmenter import resolve_device

        self.model_id = (model_id or os.environ.get("GDINO_MODEL") or DEFAULT_GDINO_MODEL).strip()
        self.device = resolve_device(device)
        self.box_threshold = float(os.environ.get("GDINO_BOX_THRESHOLD") or box_threshold)
        self.text_threshold = float(os.environ.get("GDINO_TEXT_THRESHOLD") or text_threshold)
        self._torch = torch
        self._Image = Image
        self._infer_lock = threading.Lock()

        key = (self.model_id, self.device)
        with _GDINO_LOCK:
            if key not in _GDINO_CACHE:
                t0 = time.perf_counter()
                proc = AutoProcessor.from_pretrained(self.model_id)
                model = AutoModelForZeroShotObjectDetection.from_pretrained(self.model_id).to(self.device).eval()
                _GDINO_CACHE[key] = (proc, model)
                self.load_time_s = time.perf_counter() - t0
            else:
                self.load_time_s = 0.0
            self._processor, self._model = _GDINO_CACHE[key]

    def ground(self, frame_bgr: np.ndarray, prompt: str, timestamp_ms: float = 0.0) -> GroundingResult:
        t0 = time.perf_counter()
        h, w = frame_bgr.shape[:2]
        gdino_text = _format_gdino_prompt(prompt)
        pil_img = self._Image.fromarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))

        try:
            with self._infer_lock:
                inputs = self._processor(images=pil_img, text=gdino_text, return_tensors="pt").to(self.device)
                with self._torch.no_grad():
                    if self.device == "cuda":
                        with self._torch.autocast(device_type="cuda", dtype=self._torch.float16):
                            outputs = self._model(**inputs)
                    else:
                        outputs = self._model(**inputs)

                # Handle transformers >=4.51 (`threshold=`) and older (`box_threshold=`)
                try:
                    post = self._processor.post_process_grounded_object_detection(
                        outputs,
                        inputs.input_ids,
                        threshold=self.box_threshold,
                        text_threshold=self.text_threshold,
                        target_sizes=[(h, w)],
                    )[0]
                except TypeError:
                    post = self._processor.post_process_grounded_object_detection(
                        outputs,
                        inputs.input_ids,
                        box_threshold=self.box_threshold,
                        text_threshold=self.text_threshold,
                        target_sizes=[(h, w)],
                    )[0]

                if self.device == "cuda":
                    self._torch.cuda.synchronize()

            boxes = post["boxes"].detach().cpu().numpy()
            scores = post["scores"].detach().cpu().numpy()
            labels = post.get("text_labels") or post.get("labels") or []

            p_low = prompt.lower()
            ranked: List[Tuple[float, GroundedObject]] = []
            for idx in range(len(boxes)):
                x1, y1, x2, y2 = [float(v) for v in boxes[idx]]
                px = max(0, min(w - 1, int(round(x1))))
                py = max(0, min(h - 1, int(round(y1))))
                pw = max(1, min(w - px, int(round(x2 - x1))))
                ph = max(1, min(h - py, int(round(y2 - y1))))
                # Filter degenerate or full-frame background boxes
                if pw < 8 or ph < 8 or (pw * ph) > 0.88 * (w * h):
                    continue
                conf = float(scores[idx])
                cx, cy = px + pw * 0.5, py + ph * 0.5
                lbl = str(labels[idx]) if idx < len(labels) else prompt.strip()[:40]
                rank_score = conf * _spatial_cue_weight(p_low, cx, cy, w, h)
                ranked.append(
                    (
                        rank_score,
                        GroundedObject(
                            label=lbl or prompt.strip()[:40],
                            bbox_px=[px, py, pw, ph],
                            point_px=(cx, cy),
                            confidence=round(conf, 4),
                        ),
                    )
                )

            ranked.sort(key=lambda item: item[0], reverse=True)
            objs = [item[1] for item in ranked]
            return GroundingResult(
                found=len(objs) > 0,
                objects=objs,
                timestamp_ms=timestamp_ms,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                provider=f"gdino({self.device})",
            )
        except Exception as exc:
            return GroundingResult(
                found=False,
                objects=[],
                timestamp_ms=timestamp_ms,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                provider=f"gdino({self.device})",
                error=str(exc),
            )


class OpenAICompatibleGrounder(BaseVisionGrounder):
    """Calls any OpenAI-compatible /v1/chat/completions vision endpoint."""

    name = "openai"

    def __init__(self, api_url: str, api_key: str, model: str, timeout: float = 12.0) -> None:
        self.api_url = api_url.rstrip("/")
        if not self.api_url.endswith("/chat/completions"):
            self.api_url = f"{self.api_url}/chat/completions"
        self.api_key = api_key
        self.model = model
        self.timeout = timeout

    def ground(self, frame_bgr: np.ndarray, prompt: str, timestamp_ms: float = 0.0) -> GroundingResult:
        t0 = time.perf_counter()
        h, w = frame_bgr.shape[:2]
        b64 = _encode_jpeg_b64(frame_bgr)
        body = {
            "model": self.model,
            "temperature": 0.0,
            "max_tokens": 350,
            "messages": [
                {"role": "system", "content": GROUNDING_SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": f"Find: {prompt}"},
                        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                    ],
                },
            ],
        }
        req = urllib.request.Request(
            self.api_url,
            data=json.dumps(body).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            text = data["choices"][0]["message"]["content"]
            parsed = _extract_json_payload(text)
            objs = _parse_vlm_objects(parsed, w, h)
            return GroundingResult(
                found=len(objs) > 0,
                objects=objs,
                timestamp_ms=timestamp_ms,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                provider=self.name,
            )
        except Exception as exc:
            return GroundingResult(
                found=False,
                objects=[],
                timestamp_ms=timestamp_ms,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                provider=self.name,
                error=str(exc),
            )


class GeminiRestGrounder(BaseVisionGrounder):
    """Calls Google Gemini REST generateContent endpoint directly."""

    name = "gemini"

    def __init__(self, api_key: str, model: str = "gemini-2.5-flash", api_url: Optional[str] = None, timeout: float = 12.0) -> None:
        self.api_key = api_key
        self.model = model
        self.api_url = (
            api_url
            or f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
        )
        self.timeout = timeout

    def ground(self, frame_bgr: np.ndarray, prompt: str, timestamp_ms: float = 0.0) -> GroundingResult:
        t0 = time.perf_counter()
        h, w = frame_bgr.shape[:2]
        b64 = _encode_jpeg_b64(frame_bgr)
        url = f"{self.api_url}?key={self.api_key}" if "key=" not in self.api_url else self.api_url
        body = {
            "contents": [
                {
                    "parts": [
                        {"text": f"{GROUNDING_SYSTEM_PROMPT}\n\nTarget description: {prompt}"},
                        {"inline_data": {"mime_type": "image/jpeg", "data": b64}},
                    ]
                }
            ],
            "generationConfig": {"temperature": 0.0, "responseMimeType": "application/json"},
        }
        req = urllib.request.Request(
            url,
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            text = data["candidates"][0]["content"]["parts"][0]["text"]
            parsed = _extract_json_payload(text)
            objs = _parse_vlm_objects(parsed, w, h)
            return GroundingResult(
                found=len(objs) > 0,
                objects=objs,
                timestamp_ms=timestamp_ms,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                provider=self.name,
            )
        except Exception as exc:
            return GroundingResult(
                found=False,
                objects=[],
                timestamp_ms=timestamp_ms,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                provider=self.name,
                error=str(exc),
            )


class OfflineHeuristicGrounder(BaseVisionGrounder):
    """Lightweight color/spatial fallback grounder for CI without neural weights."""

    name = "offline"

    COLOR_RANGES: Dict[str, List[Tuple[Tuple[int, int, int], Tuple[int, int, int]]]] = {
        "red": [((0, 90, 60), (10, 255, 255)), ((165, 90, 60), (179, 255, 255))],
        "orange": [((10, 100, 80), (24, 255, 255))],
        "yellow": [((22, 90, 90), (36, 255, 255))],
        "green": [((38, 70, 50), (86, 255, 255))],
        "cyan": [((85, 80, 60), (102, 255, 255))],
        "blue": [((100, 80, 50), (132, 255, 255))],
        "purple": [((130, 60, 50), (164, 255, 255))],
        "silver": [((0, 0, 165), (179, 45, 245))],
        "white": [((0, 0, 200), (179, 40, 255))],
    }

    def __init__(self, simulated_latency_ms: float = 0.0) -> None:
        self.simulated_latency_ms = simulated_latency_ms

    def ground(self, frame_bgr: np.ndarray, prompt: str, timestamp_ms: float = 0.0) -> GroundingResult:
        t0 = time.perf_counter()
        if self.simulated_latency_ms > 0:
            time.sleep(self.simulated_latency_ms / 1000.0)

        h, w = frame_bgr.shape[:2]
        p_low = prompt.lower()
        hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)

        matched_color = None
        for cname in self.COLOR_RANGES:
            if re.search(rf"\b{cname}\b", p_low):
                matched_color = cname
                break

        if matched_color:
            mask = np.zeros((h, w), dtype=np.uint8)
            for lo, hi in self.COLOR_RANGES[matched_color]:
                mask = cv2.bitwise_or(mask, cv2.inRange(hsv, np.array(lo), np.array(hi)))
        else:
            mask = cv2.inRange(hsv, np.array((0, 75, 55)), np.array((179, 255, 255)))

        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k)

        num, _, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
        candidates: List[Tuple[float, GroundedObject]] = []
        want_multi = any(tok in p_low for tok in ("all ", "every ", "both ", "multiple", "objects", "mugs", "blocks"))

        for lid in range(1, num):
            area = int(stats[lid, cv2.CC_STAT_AREA])
            if area < 150:
                continue
            bx = int(stats[lid, cv2.CC_STAT_LEFT])
            by = int(stats[lid, cv2.CC_STAT_TOP])
            bw = int(stats[lid, cv2.CC_STAT_WIDTH])
            bh = int(stats[lid, cv2.CC_STAT_HEIGHT])
            cx, cy = float(centroids[lid][0]), float(centroids[lid][1])
            score = area * _spatial_cue_weight(p_low, cx, cy, w, h)
            conf = min(0.98, 0.65 + 0.3 * min(1.0, area / 4000.0))
            candidates.append(
                (
                    score,
                    GroundedObject(
                        label=prompt.strip()[:40],
                        bbox_px=[bx, by, bw, bh],
                        point_px=(cx, cy),
                        confidence=round(conf, 3),
                        color_hint=matched_color,
                    ),
                )
            )

        candidates.sort(key=lambda item: item[0], reverse=True)
        objs = [c[1] for c in (candidates if want_multi else candidates[:1])]
        return GroundingResult(
            found=len(objs) > 0,
            objects=objs,
            timestamp_ms=timestamp_ms,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            provider=self.name,
        )


class MockJsonGrounder(BaseVisionGrounder):
    """Replays a static VLM JSON payload from disk for offline verification."""

    name = "mock"

    def __init__(self, json_path: str) -> None:
        self._payload = json.loads(Path(json_path).read_text(encoding="utf-8"))

    def ground(self, frame_bgr: np.ndarray, prompt: str, timestamp_ms: float = 0.0) -> GroundingResult:
        t0 = time.perf_counter()
        h, w = frame_bgr.shape[:2]
        objs = _parse_vlm_objects(self._payload, w, h)
        return GroundingResult(
            found=len(objs) > 0,
            objects=objs,
            timestamp_ms=timestamp_ms,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            provider=self.name,
        )


def create_grounder(
    provider: Optional[str] = None,
    mock_json: Optional[str] = None,
    simulated_latency_ms: float = 0.0,
    device: Optional[str] = None,
    gdino_model: Optional[str] = None,
    box_threshold: float = 0.48,
    text_threshold: float = 0.30,
) -> BaseVisionGrounder:
    """
    Factory resolving provider cleanly from args + environment variables.
    Default (`auto`): uses cloud VLM if VISION_API_KEY/GEMINI_API_KEY/OPENAI_API_KEY is set,
    otherwise uses local Grounding DINO (`IDEA-Research/grounding-dino-tiny`).
    """
    load_dotenv_file()
    prov = (provider or os.environ.get("VISION_PROVIDER") or "auto").strip().lower()
    if prov == "mock" or mock_json:
        if not mock_json:
            raise ValueError("mock provider requires --mock-json <path>")
        return MockJsonGrounder(mock_json)
    if prov == "offline":
        return OfflineHeuristicGrounder(simulated_latency_ms=simulated_latency_ms)
    if prov == "gdino":
        return GroundingDINOGrounder(
            model_id=gdino_model,
            device=device,
            box_threshold=box_threshold,
            text_threshold=text_threshold,
        )

    api_key = (
        os.environ.get("VISION_API_KEY")
        or os.environ.get("GEMINI_API_KEY")
        or os.environ.get("GOOGLE_API_KEY")
        or os.environ.get("OPENAI_API_KEY")
        or ""
    ).strip()
    api_url = (os.environ.get("VISION_API_URL") or "").strip()
    model = (os.environ.get("VISION_MODEL") or "").strip()
    timeout = float(os.environ.get("VISION_TIMEOUT_SEC") or "12.0")

    if not api_key:
        if prov in ("openai", "gemini"):
            raise RuntimeError(
                f"VISION_API_KEY (or GEMINI_API_KEY / OPENAI_API_KEY) is required for provider='{prov}'."
            )
        # Default local open-vocabulary grounding: Grounding DINO
        return GroundingDINOGrounder(
            model_id=gdino_model,
            device=device,
            box_threshold=box_threshold,
            text_threshold=text_threshold,
        )

    is_gemini = prov == "gemini" or (
        prov == "auto"
        and (
            "generativelanguage.googleapis.com" in api_url
            or (not api_url and bool(os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")))
            or model.lower().startswith("gemini")
        )
    )
    if is_gemini:
        return GeminiRestGrounder(
            api_key=api_key,
            model=model or "gemini-2.5-flash",
            api_url=api_url or None,
            timeout=timeout,
        )
    return OpenAICompatibleGrounder(
        api_url=api_url or "https://api.openai.com/v1/chat/completions",
        api_key=api_key,
        model=model or "gpt-4o-mini",
        timeout=timeout,
    )


class AsyncVisionGrounder:
    """
    Non-blocking single-worker wrapper around any BaseVisionGrounder + optional SAMSegmenter.
    Runs Grounding DINO (or VLM) -> SAM 2.1 pixel-level segmentation asynchronously on a
    background thread so `process_frame()` never blocks on neural inference.
    """

    def __init__(
        self,
        grounder: BaseVisionGrounder,
        sam_segmenter: Optional[Any] = None,
        min_interval_ms: float = 350.0,
        multi_object: bool = False,
    ) -> None:
        self.grounder = grounder
        self.sam_segmenter = sam_segmenter
        self.min_interval_ms = min_interval_ms
        self.multi_object = multi_object

        self._lock = threading.Lock()
        self._event = threading.Event()
        self._stop = False
        self._pending: Optional[Tuple[np.ndarray, float, str]] = None
        self._latest_result: Optional[GroundingResult] = None
        self._in_flight = False
        self._last_submit_wall = 0.0
        self._worker = threading.Thread(target=self._run, name="atlas-gdino-sam-worker", daemon=True)
        self._worker.start()

    def ground_and_segment_sync(self, frame_bgr: np.ndarray, timestamp_ms: float, prompt: str) -> GroundingResult:
        """Execute Grounding DINO/VLM + SAM 2.1 synchronously (used by background worker or frame-0 bootstrap)."""
        res = self.grounder.ground(frame_bgr, prompt, timestamp_ms)
        if res.found and res.objects and self.sam_segmenter is not None:
            targets = res.objects if self.multi_object else res.objects[:1]
            boxes = [obj.bbox_px for obj in targets]
            masks = self.sam_segmenter.segment_boxes(frame_bgr, boxes)
            res.sam_latency_ms = getattr(self.sam_segmenter, "last_latency_ms", 0.0)
            for obj, mask in zip(targets, masks):
                obj.mask = mask
            res.objects = targets
        return res

    def request(self, frame_bgr: np.ndarray, timestamp_ms: float, prompt: str, force: bool = False) -> bool:
        now = time.perf_counter() * 1000.0
        with self._lock:
            if not force and (self._in_flight or (now - self._last_submit_wall) < self.min_interval_ms):
                return False
            self._pending = (frame_bgr.copy(), timestamp_ms, prompt)
            self._last_submit_wall = now
            self._event.set()
            return True

    def poll_result(self) -> Optional[GroundingResult]:
        with self._lock:
            res = self._latest_result
            self._latest_result = None
            return res

    @property
    def in_flight(self) -> bool:
        with self._lock:
            return self._in_flight

    def _run(self) -> None:
        while not self._stop:
            self._event.wait(timeout=0.1)
            self._event.clear()
            while not self._stop:
                with self._lock:
                    job = self._pending
                    self._pending = None
                    if job is None:
                        break
                    self._in_flight = True
                frame, ts_ms, prompt = job
                res = self.ground_and_segment_sync(frame, ts_ms, prompt)
                with self._lock:
                    self._latest_result = res
                    self._in_flight = False

    def close(self) -> None:
        self._stop = True
        self._event.set()
        self._worker.join(timeout=2.0)
