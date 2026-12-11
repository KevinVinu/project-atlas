export type TrackingStatus = 'IDLE' | 'TRACKING' | 'REACQUIRING' | 'LOST';

export interface DetectedObject {
  track_id: number;
  label: string;
  confidence: number;
  status: TrackingStatus;
  centroid_px: [number, number];
  centroid_norm: [number, number];
  bbox: [number, number, number, number]; // [x, y, w, h]
  obb_corners: [number, number][];
  orientation_deg: number;
  area_px: number;
  area_pct: number;
}

export interface VisionResultMessage {
  type: 'result';
  frame_idx: number;
  timestamp_ms: number;
  status: TrackingStatus;
  centroid_px: [number, number] | null;
  centroid_norm: [number, number] | null;
  bbox: [number, number, number, number] | null;
  obb_corners: [number, number][] | null;
  orientation_deg: number | null;
  area_px: number;
  area_pct: number;
  displacement_px: [number, number];
  velocity_px_s: [number, number];
  fps_instant: number;
  vlm_sync_age_ms: number | null;
  objects: DetectedObject[];
  frame_size: [number, number]; // [w, h]
  mask_contours: Record<string, [number, number][][]>; // track_id -> list of polygons
  proc_ms: number;
}

export interface VisionStatusMessage {
  type: 'status';
  state: 'loading_models' | 'ready' | 'reset';
  provider?: string;
  device?: string;
  gpu_name?: string;
  sam_model?: string;
  api_key_configured?: boolean;
  multi_object?: boolean;
  box_threshold?: number;
  prompt?: string;
}

export interface VisionErrorMessage {
  type: 'error';
  message: string;
}

export type ServerMessage = VisionResultMessage | VisionStatusMessage | VisionErrorMessage;

export interface BackendMeta {
  provider: string;
  device: string;
  gpuName: string;
  samModel: string;
  apiKeyConfigured: boolean;
  modelState: 'disconnected' | 'loading_models' | 'ready';
}
