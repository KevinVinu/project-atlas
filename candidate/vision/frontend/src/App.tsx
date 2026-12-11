import React, { useCallback, useEffect, useRef, useState } from 'react';
import {
  Activity,
  AlertTriangle,
  Camera,
  Cpu,
  Crosshair,
  Mic,
  MicOff,
  Radio,
  RefreshCw,
  RotateCcw,
  Send,
  Sparkles,
  Square,
  Target,
} from 'lucide-react';
import type { BackendMeta, ServerMessage, VisionResultMessage } from './types';

// Distinct glowing neon palette for multi-object segmentation masks
const OBJECT_COLORS = [
  { hex: '#ff2a3c', fill: 'rgba(255, 42, 60, 0.30)', glow: 'rgba(255, 42, 60, 0.85)' },
  { hex: '#00e5ff', fill: 'rgba(0, 229, 255, 0.26)', glow: 'rgba(0, 229, 255, 0.85)' },
  { hex: '#ffb020', fill: 'rgba(255, 176, 32, 0.28)', glow: 'rgba(255, 176, 32, 0.85)' },
  { hex: '#a855f7', fill: 'rgba(168, 85, 247, 0.28)', glow: 'rgba(168, 85, 247, 0.85)' },
  { hex: '#22c55e', fill: 'rgba(34, 197, 94, 0.26)', glow: 'rgba(34, 197, 94, 0.85)' },
];

const PRESET_PROMPTS = [
  'Find the red bottle',
  'Track the person wearing a black shirt',
  'Locate all laptops',
  'Find the coffee mug',
  'Track the smartphone',
];

function getWsUrl(): string {
  const envUrl = import.meta.env.VITE_VISION_WS_URL as string | undefined;
  if (envUrl) return envUrl;
  const proto = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
  return `${proto}//${window.location.host}/ws/vision`;
}

// Browser Web Speech API typing
interface SpeechRecognitionEventLike {
  results: {
    length: number;
    [index: number]: {
      isFinal: boolean;
      [index: number]: { transcript: string };
    };
  };
}

interface SpeechRecognitionLike {
  continuous: boolean;
  interimResults: boolean;
  lang: string;
  onresult: ((e: SpeechRecognitionEventLike) => void) | null;
  onerror: ((e: { error: string }) => void) | null;
  onend: (() => void) | null;
  start: () => void;
  stop: () => void;
}

export default function App() {
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const overlayRef = useRef<HTMLCanvasElement | null>(null);
  const captureCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const wsRef = useRef<WebSocket | null>(null);
  const recognitionRef = useRef<SpeechRecognitionLike | null>(null);

  const inFlightRef = useRef(false);
  const lastSendTimeRef = useRef(0);
  const rafRef = useRef<number | null>(null);
  const activePromptRef = useRef('');

  const [cameraActive, setCameraActive] = useState(false);
  const [wsState, setWsState] = useState<'connecting' | 'connected' | 'disconnected'>('disconnected');
  const [backendMeta, setBackendMeta] = useState<BackendMeta>({
    provider: 'gdino',
    device: 'auto',
    gpuName: 'Detecting...',
    samModel: 'sam2.1_t.pt',
    apiKeyConfigured: false,
    modelState: 'disconnected',
  });

  const [promptInput, setPromptInput] = useState('Find the red bottle');
  const [activePrompt, setActivePrompt] = useState('');
  const [multiObject, setMultiObject] = useState(true);
  const [boxThreshold, setBoxThreshold] = useState(0.42);
  const [listening, setListening] = useState(false);
  const [voiceTranscript, setVoiceTranscript] = useState('');
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [result, setResult] = useState<VisionResultMessage | null>(null);
  const [streamFps, setStreamFps] = useState(0);

  const fpsCounterRef = useRef({ count: 0, lastTs: performance.now() });

  useEffect(() => {
    activePromptRef.current = activePrompt;
  }, [activePrompt]);

  // Draw glowing SAM segmentation masks, bounding boxes, OBBs, centroids & orientation arrows
  const renderOverlay = useCallback((res: VisionResultMessage | null) => {
    const canvas = overlayRef.current;
    const video = videoRef.current;
    if (!canvas || !video) return;

    const rect = canvas.getBoundingClientRect();
    const dpr = window.devicePixelRatio || 1;
    const cw = Math.max(1, Math.round(rect.width * dpr));
    const ch = Math.max(1, Math.round(rect.height * dpr));
    if (canvas.width !== cw || canvas.height !== ch) {
      canvas.width = cw;
      canvas.height = ch;
    }

    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, rect.width, rect.height);

    if (!res || !res.objects.length || !video.videoWidth || !video.videoHeight) return;

    // Compute exact letterboxed video draw box inside object-fit: contain viewport
    const vRatio = video.videoWidth / video.videoHeight;
    const cRatio = rect.width / rect.height;
    let drawW = rect.width;
    let drawH = rect.height;
    let offX = 0;
    let offY = 0;
    if (vRatio > cRatio) {
      drawH = rect.width / vRatio;
      offY = (rect.height - drawH) * 0.5;
    } else {
      drawW = rect.height * vRatio;
      offX = (rect.width - drawW) * 0.5;
    }

    const [fw, fh] = res.frame_size || [640, 480];
    const sx = drawW / Math.max(1, fw);
    const sy = drawH / Math.max(1, fh);

    for (const obj of res.objects) {
      const palette = OBJECT_COLORS[(obj.track_id - 1) % OBJECT_COLORS.length];

      // 1. Pixel-level glowing SAM segmentation mask polygons
      const polys = res.mask_contours?.[String(obj.track_id)] || [];
      if (polys.length > 0) {
        ctx.save();
        ctx.fillStyle = palette.fill;
        ctx.strokeStyle = palette.hex;
        ctx.lineWidth = 2;
        ctx.shadowColor = palette.glow;
        ctx.shadowBlur = 14;

        for (const poly of polys) {
          if (poly.length < 3) continue;
          ctx.beginPath();
          ctx.moveTo(offX + poly[0][0] * sx, offY + poly[0][1] * sy);
          for (let i = 1; i < poly.length; i++) {
            ctx.lineTo(offX + poly[i][0] * sx, offY + poly[i][1] * sy);
          }
          ctx.closePath();
          ctx.fill();
          ctx.stroke();
        }
        ctx.restore();
      }

      // 2. Axis-aligned bounding box with futuristic corner ticks
      const [bx, by, bw, bh] = obj.bbox;
      const x1 = offX + bx * sx;
      const y1 = offY + by * sy;
      const w = bw * sx;
      const h = bh * sy;

      ctx.save();
      ctx.strokeStyle = palette.hex;
      ctx.lineWidth = 1.5;
      ctx.setLineDash([6, 4]);
      ctx.strokeRect(x1, y1, w, h);
      ctx.setLineDash([]);

      // Solid corner brackets
      const corner = Math.min(14, w * 0.25, h * 0.25);
      ctx.lineWidth = 2.5;
      ctx.shadowColor = palette.glow;
      ctx.shadowBlur = 10;
      ctx.beginPath();
      ctx.moveTo(x1, y1 + corner); ctx.lineTo(x1, y1); ctx.lineTo(x1 + corner, y1);
      ctx.moveTo(x1 + w - corner, y1); ctx.lineTo(x1 + w, y1); ctx.lineTo(x1 + w, y1 + corner);
      ctx.moveTo(x1, y1 + h - corner); ctx.lineTo(x1, y1 + h); ctx.lineTo(x1 + corner, y1 + h);
      ctx.moveTo(x1 + w - corner, y1 + h); ctx.lineTo(x1 + w, y1 + h); ctx.lineTo(x1 + w, y1 + h - corner);
      ctx.stroke();
      ctx.restore();

      // 3. Oriented Bounding Box (OBB)
      if (obj.obb_corners && obj.obb_corners.length === 4) {
        ctx.save();
        ctx.strokeStyle = 'rgba(255, 255, 255, 0.35)';
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.moveTo(offX + obj.obb_corners[0][0] * sx, offY + obj.obb_corners[0][1] * sy);
        for (let i = 1; i < 4; i++) {
          ctx.lineTo(offX + obj.obb_corners[i][0] * sx, offY + obj.obb_corners[i][1] * sy);
        }
        ctx.closePath();
        ctx.stroke();
        ctx.restore();
      }

      // 4. Centroid crosshair + principal-axis orientation vector
      const cx = offX + obj.centroid_px[0] * sx;
      const cy = offY + obj.centroid_px[1] * sy;
      const rad = (obj.orientation_deg * Math.PI) / 180;
      const arrowLen = Math.max(24, Math.min(54, Math.max(w, h) * 0.35));

      ctx.save();
      ctx.strokeStyle = '#ffffff';
      ctx.lineWidth = 1.6;
      ctx.beginPath();
      ctx.moveTo(cx - 7, cy); ctx.lineTo(cx + 7, cy);
      ctx.moveTo(cx, cy - 7); ctx.lineTo(cx, cy + 7);
      ctx.stroke();

      ctx.strokeStyle = palette.hex;
      ctx.lineWidth = 2.2;
      ctx.shadowColor = palette.glow;
      ctx.shadowBlur = 8;
      ctx.beginPath();
      ctx.moveTo(cx, cy);
      ctx.lineTo(cx + Math.cos(rad) * arrowLen, cy + Math.sin(rad) * arrowLen);
      ctx.stroke();
      ctx.restore();

      // 5. Floating ID + label + confidence badge
      const tag = `#${obj.track_id}  ${obj.label}  ${Math.round(obj.confidence * 100)}%`;
      ctx.save();
      ctx.font = '600 11.5px "JetBrains Mono", monospace';
      const tw = ctx.measureText(tag).width + 14;
      const ty = Math.max(offY + 4, y1 - 24);
      ctx.fillStyle = 'rgba(5, 5, 8, 0.86)';
      ctx.strokeStyle = palette.hex;
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.roundRect(x1, ty, tw, 20, 5);
      ctx.fill();
      ctx.stroke();
      ctx.fillStyle = '#f8fafc';
      ctx.fillText(tag, x1 + 7, ty + 13.5);
      ctx.restore();
    }
  }, []);

  // Connect to FastAPI WebSocket
  const connectWebSocket = useCallback(() => {
    if (wsRef.current && (wsRef.current.readyState === WebSocket.OPEN || wsRef.current.readyState === WebSocket.CONNECTING)) {
      return;
    }
    setWsState('connecting');
    setErrorMsg(null);

    const ws = new WebSocket(getWsUrl());
    wsRef.current = ws;

    ws.onopen = () => {
      setWsState('connected');
      inFlightRef.current = false;
      ws.send(
        JSON.stringify({
          type: 'config',
          prompt: activePromptRef.current,
          multi: multiObject,
          box_threshold: boxThreshold,
        })
      );
    };

    ws.onmessage = (evt) => {
      try {
        const msg = JSON.parse(evt.data) as ServerMessage;
        if (msg.type === 'status') {
          setBackendMeta((prev) => ({
            provider: msg.provider ?? prev.provider,
            device: msg.device ?? prev.device,
            gpuName: msg.gpu_name ?? prev.gpuName,
            samModel: msg.sam_model ?? prev.samModel,
            apiKeyConfigured: msg.api_key_configured ?? prev.apiKeyConfigured,
            modelState: msg.state === 'loading_models' ? 'loading_models' : 'ready',
          }));
          if (msg.state === 'reset') {
            setResult(null);
            renderOverlay(null);
          }
        } else if (msg.type === 'error') {
          inFlightRef.current = false;
          setErrorMsg(msg.message);
        } else if (msg.type === 'result') {
          inFlightRef.current = false;
          setResult(msg);
          renderOverlay(msg);
          const now = performance.now();
          fpsCounterRef.current.count += 1;
          if (now - fpsCounterRef.current.lastTs >= 600) {
            const fps = (fpsCounterRef.current.count * 1000) / (now - fpsCounterRef.current.lastTs);
            setStreamFps(Number(fps.toFixed(1)));
            fpsCounterRef.current = { count: 0, lastTs: now };
          }
        }
      } catch {
        inFlightRef.current = false;
      }
    };

    ws.onerror = () => {
      setErrorMsg('WebSocket connection failed. Ensure the FastAPI backend is running on port 8000.');
    };

    ws.onclose = () => {
      setWsState('disconnected');
      inFlightRef.current = false;
      setBackendMeta((prev) => ({ ...prev, modelState: 'disconnected' }));
    };
  }, [boxThreshold, multiObject, renderOverlay]);

  useEffect(() => {
    connectWebSocket();
    return () => {
      wsRef.current?.close();
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  // Push config updates to backend
  const sendConfig = useCallback((prompt: string, multi: boolean, thr: number) => {
    setActivePrompt(prompt);
    activePromptRef.current = prompt;
    setErrorMsg(null);
    if (wsRef.current?.readyState === WebSocket.OPEN) {
      wsRef.current.send(
        JSON.stringify({
          type: 'config',
          prompt,
          multi,
          box_threshold: thr,
        })
      );
    }
  }, []);

  // Frame streaming loop with smooth backpressure
  useEffect(() => {
    if (!cameraActive) {
      if (rafRef.current) cancelAnimationFrame(rafRef.current);
      return;
    }

    if (!captureCanvasRef.current) {
      captureCanvasRef.current = document.createElement('canvas');
    }

    const tick = () => {
      const video = videoRef.current;
      const ws = wsRef.current;
      const now = performance.now();

      // Send frame if WS is ready, camera has pixels, and no previous frame is stuck in flight
      const timedOut = now - lastSendTimeRef.current > 2500;
      if (
        video &&
        video.readyState >= 2 &&
        ws &&
        ws.readyState === WebSocket.OPEN &&
        backendMeta.modelState === 'ready' &&
        (!inFlightRef.current || timedOut) &&
        now - lastSendTimeRef.current >= 40
      ) {
        const targetW = Math.min(640, video.videoWidth || 640);
        const targetH = Math.round(targetW * ((video.videoHeight || 480) / Math.max(1, video.videoWidth || 640)));
        const cap = captureCanvasRef.current!;
        if (cap.width !== targetW || cap.height !== targetH) {
          cap.width = targetW;
          cap.height = targetH;
        }
        const cctx = cap.getContext('2d');
        if (cctx) {
          cctx.drawImage(video, 0, 0, targetW, targetH);
          const dataUrl = cap.toDataURL('image/jpeg', 0.72);
          inFlightRef.current = true;
          lastSendTimeRef.current = now;
          ws.send(
            JSON.stringify({
              type: 'frame',
              image: dataUrl,
              timestamp_ms: now,
              prompt: activePromptRef.current,
            })
          );
        }
      }

      rafRef.current = requestAnimationFrame(tick);
    };

    rafRef.current = requestAnimationFrame(tick);
    return () => {
      if (rafRef.current) cancelAnimationFrame(rafRef.current);
    };
  }, [cameraActive, backendMeta.modelState]);

  // Start webcam + request permissions cleanly
  const startCamera = async () => {
    setErrorMsg(null);
    if (!navigator.mediaDevices?.getUserMedia) {
      setErrorMsg('Browser camera API is unavailable. Use localhost or HTTPS.');
      return;
    }
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { width: { ideal: 1280 }, height: { ideal: 720 }, facingMode: 'user' },
        audio: false,
      });
      streamRef.current = stream;
      if (videoRef.current) {
        videoRef.current.srcObject = stream;
        await videoRef.current.play();
      }
      setCameraActive(true);
      if (wsState === 'disconnected') connectWebSocket();
      if (!activePromptRef.current && promptInput.trim()) {
        sendConfig(promptInput.trim(), multiObject, boxThreshold);
      }
    } catch (err) {
      const msg = err instanceof Error ? err.message : 'Camera permission denied.';
      setErrorMsg(`Camera access error: ${msg}`);
    }
  };

  const stopCamera = () => {
    streamRef.current?.getTracks().forEach((t) => t.stop());
    streamRef.current = null;
    if (videoRef.current) videoRef.current.srcObject = null;
    setCameraActive(false);
    setStreamFps(0);
    setResult(null);
    renderOverlay(null);
  };

  const handleReset = () => {
    setResult(null);
    renderOverlay(null);
    inFlightRef.current = false;
    if (wsRef.current?.readyState === WebSocket.OPEN) {
      wsRef.current.send(JSON.stringify({ type: 'reset' }));
    }
  };

  const handleSubmitPrompt = (e?: React.FormEvent) => {
    e?.preventDefault();
    const cleaned = promptInput.trim();
    if (!cleaned) return;
    sendConfig(cleaned, multiObject, boxThreshold);
  };

  // Voice Command (Web Speech API -> text -> WebSocket backend)
  const toggleVoiceCommand = async () => {
    if (listening) {
      recognitionRef.current?.stop();
      setListening(false);
      return;
    }

    setErrorMsg(null);
    const SpeechRec =
      (window as unknown as { SpeechRecognition?: new () => SpeechRecognitionLike }).SpeechRecognition ||
      (window as unknown as { webkitSpeechRecognition?: new () => SpeechRecognitionLike }).webkitSpeechRecognition;

    if (!SpeechRec) {
      setErrorMsg('Voice recognition requires Chrome or Edge (Web Speech API not supported in this browser).');
      return;
    }

    // Request mic permission explicitly for clean user prompt
    try {
      const micStream = await navigator.mediaDevices.getUserMedia({ audio: true });
      micStream.getTracks().forEach((t) => t.stop());
    } catch {
      setErrorMsg('Microphone permission denied. Allow microphone access to use voice commands.');
      return;
    }

    const rec = new SpeechRec();
    rec.continuous = false;
    rec.interimResults = true;
    rec.lang = 'en-US';
    recognitionRef.current = rec;

    rec.onresult = (event) => {
      let interim = '';
      let finalText = '';
      for (let i = 0; i < event.results.length; i++) {
        const resItem = event.results[i];
        const text = resItem[0]?.transcript || '';
        if (resItem.isFinal) finalText += text;
        else interim += text;
      }
      const display = (finalText || interim).trim();
      setVoiceTranscript(display);
      if (display) setPromptInput(display);
      if (finalText.trim()) {
        sendConfig(finalText.trim(), multiObject, boxThreshold);
      }
    };

    rec.onerror = (ev) => {
      setListening(false);
      if (ev.error !== 'no-speech' && ev.error !== 'aborted') {
        setErrorMsg(`Voice recognition error: ${ev.error}`);
      }
    };

    rec.onend = () => {
      setListening(false);
      setVoiceTranscript('');
    };

    setListening(true);
    rec.start();
  };

  const statusLower = (result?.status || 'IDLE').toLowerCase();

  return (
    <div className="app-shell">
      {/* Top Futuristic Command Bar */}
      <header className="topbar">
        <div className="brand">
          <div className="brand-mark">
            <Crosshair size={18} strokeWidth={2.4} />
          </div>
          <div>
            <div className="brand-title">
              PROJECT ATLAS <span className="badge-red">LIVE VISION AI</span>
            </div>
            <div className="brand-sub">Grounding DINO + SAM 2.1 Real-Time Prompt Segmentation</div>
          </div>
        </div>

        <div className="header-pills">
          <div className={`status-chip ${wsState === 'connected' ? 'live' : wsState === 'connecting' ? 'warn' : 'err'}`}>
            <span className={`pulse-dot ${wsState === 'connected' ? 'animate' : ''}`} />
            WS: {wsState === 'connected' ? 'Connected' : wsState === 'connecting' ? 'Connecting...' : 'Disconnected'}
          </div>

          <div className={`status-chip ${backendMeta.modelState === 'ready' ? 'live' : 'warn'}`}>
            <Cpu size={13} />
            {backendMeta.modelState === 'loading_models'
              ? 'Loading Models...'
              : `${backendMeta.device.toUpperCase()} · ${backendMeta.samModel}`}
          </div>

          <div className="status-chip">
            <Radio size={13} />
            API Key: {backendMeta.apiKeyConfigured ? 'Configured' : 'Local Neural'}
          </div>
        </div>
      </header>

      {/* Main Workspace */}
      <main className="workspace">
        {/* Left: Live Camera Viewport + Prompt Console */}
        <section className="stage-col">
          {errorMsg && (
            <div className="alert-banner">
              <AlertTriangle size={16} />
              <span>{errorMsg}</span>
            </div>
          )}

          <div className={`viewport-card ${cameraActive ? 'active' : ''}`}>
            <span className="reticle tl" />
            <span className="reticle tr" />
            <span className="reticle bl" />
            <span className="reticle br" />

            <video ref={videoRef} className="video-feed" playsInline muted />
            <canvas ref={overlayRef} className="overlay-canvas" />

            {cameraActive && (
              <div className="hud-top">
                <div className={`hud-pill mono ${statusLower}`}>
                  <span className={`pulse-dot ${result?.status === 'TRACKING' ? 'animate' : ''}`} />
                  {result?.status || 'READY'}
                  {activePrompt ? ` · "${activePrompt}"` : ''}
                </div>
                <div className="hud-pill mono">
                  {streamFps.toFixed(1)} FPS · {result ? `${result.proc_ms.toFixed(1)}ms` : '--'}
                </div>
              </div>
            )}

            {!cameraActive && (
              <div className="empty-stage">
                <div className="empty-icon">
                  <Camera size={28} />
                </div>
                <h2>ATLAS Optical Feed Standby</h2>
                <p>
                  Start your webcam and type or speak any plain-English command to run live Grounding DINO detection
                  and SAM 2.1 pixel-level segmentation.
                </p>
                <button className="btn btn-primary" onClick={startCamera}>
                  <Camera size={16} />
                  Start Camera Feed
                </button>
              </div>
            )}
          </div>

          {/* Prompt + Voice + Controls Console */}
          <div className="console-card">
            <form className="prompt-row" onSubmit={handleSubmitPrompt}>
              <div className="prompt-input-wrap">
                <Sparkles size={16} className="prompt-icon" />
                <input
                  className="prompt-input"
                  value={promptInput}
                  onChange={(e) => setPromptInput(e.target.value)}
                  placeholder='Describe target in plain English, e.g. "Find the red bottle" or "Locate all laptops"...'
                />
              </div>

              <button
                type="button"
                className={`btn btn-mic ${listening ? 'listening' : ''}`}
                onClick={toggleVoiceCommand}
                title={listening ? 'Stop listening' : 'Voice Command (Microphone)'}
              >
                {listening ? <MicOff size={18} /> : <Mic size={18} />}
              </button>

              <button type="submit" className="btn btn-primary" style={{ height: 44 }} disabled={!promptInput.trim()}>
                <Send size={15} />
                Track Target
              </button>
            </form>

            {listening && (
              <div className="mono" style={{ fontSize: 12, color: '#ff4d5e' }}>
                ● Listening for voice command... {voiceTranscript ? `"${voiceTranscript}"` : 'Speak now'}
              </div>
            )}

            <div className="presets-row">
              <span style={{ fontSize: 11, color: '#64748b', marginRight: 2 }}>PRESETS:</span>
              {PRESET_PROMPTS.map((preset) => (
                <button
                  key={preset}
                  type="button"
                  className={`preset-chip ${activePrompt === preset ? 'active' : ''}`}
                  onClick={() => {
                    setPromptInput(preset);
                    sendConfig(preset, multiObject, boxThreshold);
                  }}
                >
                  {preset}
                </button>
              ))}
            </div>

            <div className="controls-bar">
              <div className="controls-group">
                {!cameraActive ? (
                  <button type="button" className="btn btn-primary" onClick={startCamera}>
                    <Camera size={15} />
                    Start Camera
                  </button>
                ) : (
                  <button type="button" className="btn" onClick={stopCamera}>
                    <Square size={14} />
                    Stop Camera
                  </button>
                )}

                <button type="button" className="btn" onClick={handleReset} disabled={wsState !== 'connected'}>
                  <RotateCcw size={15} />
                  Reset Tracker
                </button>

                {wsState === 'disconnected' && (
                  <button type="button" className="btn" onClick={connectWebSocket}>
                    <RefreshCw size={15} />
                    Reconnect WS
                  </button>
                )}
              </div>

              <div className="controls-group">
                <label className="toggle-label">
                  <input
                    type="checkbox"
                    checked={multiObject}
                    onChange={(e) => {
                      setMultiObject(e.target.checked);
                      sendConfig(activePrompt || promptInput.trim(), e.target.checked, boxThreshold);
                    }}
                  />
                  Multi-Object
                </label>

                <div className="slider-wrap mono">
                  <span>Conf {Math.round(boxThreshold * 100)}%</span>
                  <input
                    type="range"
                    min={0.2}
                    max={0.75}
                    step={0.05}
                    value={boxThreshold}
                    onChange={(e) => {
                      const val = Number(e.target.value);
                      setBoxThreshold(val);
                      sendConfig(activePrompt || promptInput.trim(), multiObject, val);
                    }}
                  />
                </div>
              </div>
            </div>
          </div>
        </section>

        {/* Right: Telemetry & Detected Objects Side Panel */}
        <aside className="side-col">
          <div className="panel-card">
            <div className="panel-header">
              <div className="panel-title">
                <Activity size={14} color="#ff2a3c" />
                Live Telemetry
              </div>
              <span className="mono" style={{ fontSize: 11, color: '#64748b' }}>
                Frame #{result?.frame_idx ?? 0}
              </span>
            </div>

            <div className="kpi-grid">
              <div className="kpi-tile">
                <div className="kpi-tile-val crimson mono">{streamFps.toFixed(1)}</div>
                <div className="kpi-tile-lbl">Stream FPS</div>
              </div>
              <div className="kpi-tile">
                <div className="kpi-tile-val mono">{result ? `${result.proc_ms.toFixed(1)}ms` : '--'}</div>
                <div className="kpi-tile-lbl">Frame Latency</div>
              </div>
              <div className="kpi-tile">
                <div className="kpi-tile-val mono">{result?.objects.length ?? 0}</div>
                <div className="kpi-tile-lbl">Active Masks</div>
              </div>
              <div className="kpi-tile">
                <div className="kpi-tile-val mono">
                  {result?.vlm_sync_age_ms != null ? `${Math.round(result.vlm_sync_age_ms)}ms` : '--'}
                </div>
                <div className="kpi-tile-lbl">Neural Sync Age</div>
              </div>
            </div>
          </div>

          <div className="panel-card">
            <div className="panel-header">
              <div className="panel-title">
                <Target size={14} color="#ff2a3c" />
                Detected Objects
              </div>
              <span className="mono" style={{ fontSize: 11, color: '#94a3b8' }}>
                {result?.status || 'IDLE'}
              </span>
            </div>

            {result && result.objects.length > 0 ? (
              <div className="objects-list">
                {result.objects.map((obj) => {
                  const col = OBJECT_COLORS[(obj.track_id - 1) % OBJECT_COLORS.length];
                  return (
                    <div key={obj.track_id} className="obj-card" style={{ borderLeftColor: col.hex }}>
                      <div className="obj-head">
                        <div className="obj-name">
                          <span className="pulse-dot" style={{ color: col.hex }} />
                          <span>
                            #{obj.track_id} {obj.label}
                          </span>
                        </div>
                        <span className="obj-conf mono">{Math.round(obj.confidence * 100)}%</span>
                      </div>
                      <div className="obj-metrics mono">
                        <div>
                          XY: ({obj.centroid_px[0].toFixed(0)}, {obj.centroid_px[1].toFixed(0)})
                        </div>
                        <div>
                          Norm: ({obj.centroid_norm[0].toFixed(2)}, {obj.centroid_norm[1].toFixed(2)})
                        </div>
                        <div>
                          Area: {obj.area_px}px ({obj.area_pct.toFixed(1)}%)
                        </div>
                        <div>Angle: {obj.orientation_deg.toFixed(1)}°</div>
                      </div>
                    </div>
                  );
                })}
              </div>
            ) : (
              <div className="empty-objs">
                {cameraActive
                  ? activePrompt
                    ? `Scanning for "${activePrompt}"...`
                    : 'Enter or speak a prompt to begin segmentation.'
                  : 'Start the camera to detect and segment objects in real time.'}
              </div>
            )}
          </div>

          <div className="panel-card">
            <div className="panel-header">
              <div className="panel-title">
                <Cpu size={14} color="#ff2a3c" />
                Engine Status
              </div>
            </div>
            <div className="meta-list mono">
              <div className="meta-row">
                <span>Grounder</span>
                <strong>{backendMeta.provider}</strong>
              </div>
              <div className="meta-row">
                <span>Segmenter</span>
                <strong>{backendMeta.samModel}</strong>
              </div>
              <div className="meta-row">
                <span>Hardware</span>
                <strong>{backendMeta.gpuName}</strong>
              </div>
              <div className="meta-row">
                <span>Velocity</span>
                <strong>
                  {result ? `(${result.velocity_px_s[0].toFixed(0)}, ${result.velocity_px_s[1].toFixed(0)}) px/s` : '--'}
                </strong>
              </div>
            </div>
          </div>
        </aside>
      </main>
    </div>
  );
}
