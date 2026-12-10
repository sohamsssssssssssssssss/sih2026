import type {
  AnalysisResponse, ExecutionMode, KosiSarChange, ResolutionReport, SarReport, SceneCatalog, SceneUploadMetadata,
  SceneUploadResponse, UploadedScene,
} from "./types";
import {
  GOLDEN_SCENE, analysisFailure, describeFailure, parseFailureDetail, validateAnalysis, type FailureDetail,
} from "./workspace-contract";

export const API_URL = process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";

export function getSceneImageUrl(sceneId: string) {
  return `${API_URL}/api/scenes/${encodeURIComponent(sceneId)}/image`;
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(`${API_URL}${path}`, {
    ...init,
    headers: init?.body instanceof FormData ? init.headers : { "Content-Type": "application/json", ...init?.headers },
    cache: "no-store",
  });
  if (!response.ok) {
    const body = await response.json().catch(() => null);
    throw new Error(typeof body?.detail === "string" ? body.detail : `Request failed (${response.status})`);
  }
  return response.json() as Promise<T>;
}

export class AnalysisError extends Error {
  readonly status: number;
  readonly detail: FailureDetail;
  constructor(status: number, detail: FailureDetail) {
    super(describeFailure(detail));
    this.name = "AnalysisError";
    this.status = status;
    this.detail = detail;
  }
}

export interface AnalyzeRequest {
  sceneId: string;
  question: string;
  sceneId2?: string | null;
  /** Always sent explicitly. Cached replay is only ever a deliberate user choice. */
  executionMode: ExecutionMode;
  sensor?: string | null;
  capability?: string | null;
  signal?: AbortSignal;
}

export async function analyze({ sceneId, question, sceneId2, executionMode, sensor, capability, signal }: AnalyzeRequest): Promise<AnalysisResponse> {
  const trimmed = question.trim();
  const body: Record<string, string> = { scene_id: sceneId, question: trimmed, execution_mode: executionMode };
  if (sceneId2) body.scene_id_2 = sceneId2;
  if (sensor) body.sensor = sensor;
  if (capability) body.capability = capability;
  let response: Response;
  try {
    response = await fetch(`${API_URL}/api/analyze`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      cache: "no-store",
      signal,
      body: JSON.stringify(body),
    });
  } catch {
    throw new AnalysisError(0, { kind: "message", message: signal?.aborted ? "Analysis request stopped or timed out. No answer was displayed." : analysisFailure(0) });
  }
  if (!response.ok) {
    const payload: unknown = await response.json().catch(() => null);
    throw new AnalysisError(response.status, parseFailureDetail(response.status, payload));
  }
  const payload: unknown = await response.json().catch(() => null);
  return validateAnalysis(payload, trimmed, { sceneId, sceneId2 });
}

/** The pinned golden scene. Live by default; cached replay must be requested explicitly. */
export function analyzeGolden(question: string, signal?: AbortSignal, executionMode: ExecutionMode = "live"): Promise<AnalysisResponse> {
  return analyze({ sceneId: GOLDEN_SCENE.id, question, executionMode, sensor: "Unknown", signal });
}

export async function getScenes(): Promise<SceneCatalog> {
  const body = await request<Partial<SceneCatalog>>("/api/scenes");
  return {
    version: typeof body.version === "string" ? body.version : "unknown",
    scenes: Array.isArray(body.scenes) ? body.scenes : [],
    // Older backends predate the uploads listing; treat it as empty rather than failing.
    uploads: Array.isArray(body.uploads) ? body.uploads : [],
  };
}

export function getUploadedScene(sceneId: string) {
  return request<UploadedScene>(`/api/scenes/uploads/${encodeURIComponent(sceneId)}`);
}

export const MAX_UPLOAD_BYTES = 20 * 1024 * 1024;

export class UploadError extends Error {
  readonly status: number;
  constructor(status: number, message: string) {
    super(message);
    this.name = "UploadError";
    this.status = status;
  }
}

export async function uploadScene(file: File, metadata: SceneUploadMetadata = {}, signal?: AbortSignal): Promise<SceneUploadResponse> {
  const form = new FormData();
  form.append("file", file, file.name);
  for (const [key, value] of Object.entries(metadata)) {
    if (typeof value === "string" && value.trim()) form.append(key, value.trim());
  }
  let response: Response;
  try {
    // No Content-Type header: the browser must set the multipart boundary itself.
    response = await fetch(`${API_URL}/api/scenes`, { method: "POST", body: form, cache: "no-store", signal });
  } catch {
    throw new UploadError(0, signal?.aborted ? "Upload cancelled." : "Could not reach the SatQuery API. The scene was not uploaded.");
  }
  if (!response.ok) {
    const payload = (await response.json().catch(() => null)) as { detail?: unknown } | null;
    const detail = typeof payload?.detail === "string" && payload.detail.trim() ? payload.detail.trim() : null;
    if (response.status === 413) throw new UploadError(413, detail ?? "The uploaded image exceeds the 20 MiB limit.");
    if (detail && (response.status === 422 || response.status === 500)) throw new UploadError(response.status, detail);
    throw new UploadError(response.status, `Upload failed (${response.status}). The scene was not stored.`);
  }
  return response.json() as Promise<SceneUploadResponse>;
}

export function getResolution() {
  return request<ResolutionReport>("/api/resolution");
}

export function getSar(scene = "mumbai-coastal") {
  return request<SarReport>(`/api/sar/${scene}`);
}

export type HealthStatus = "ready" | "degraded" | "unavailable";

export interface HealthResponse {
  status: HealthStatus;
  mode: string;
  checks?: {
    trace: { ok: boolean; detail: string | null };
    capabilities: Record<string, { available: boolean; reason_code: string | null }>;
  };
}

// A 503 from /api/health still carries a HealthResponse body (trace unusable),
// so read it instead of reporting the backend as unreachable.
export async function getHealth(): Promise<HealthResponse> {
  const response = await fetch(`${API_URL}/api/health`, { cache: "no-store" });
  const body = (await response.json().catch(() => null)) as HealthResponse | null;
  if (body && typeof body.status === "string") return body;
  throw new Error(`Request failed (${response.status})`);
}

export async function getKosiSarChange(): Promise<KosiSarChange> {
  const result = await request<KosiSarChange>("/api/sar/change/kosi-2024");
  if (result?.artifact_id !== "kosi-2024-sar-change"
    || result.scientific_result_type !== "sar_backscatter_change"
    || result.flood_interpretation_validated !== false
    || result.scientific_label !== "Measured SAR backscatter change; flood interpretation unvalidated."
    || result.raster_download_url !== "/api/sar/change/kosi-2024/raster"
    || ![result.grid?.width, result.grid?.height, result.grid?.resolution_m,
      result.coverage?.valid_pixels, result.coverage?.total_pixels, result.coverage?.valid_fraction,
      ...(["VV_change_dB", "VH_change_dB"] as const).flatMap(band =>
        (["count", "mean", "std", "min", "max"] as const).map(key => result.statistics?.[band]?.[key]))]
      .every(value => typeof value === "number" && Number.isFinite(value))
    || ![result.grid?.crs, result.input_archives?.before?.product_id, result.input_archives?.after?.product_id,
      result.input_archives?.before?.sha256, result.input_archives?.after?.sha256,
      result.output_artifact_hashes?.["sar_change.tif"], result.output_artifact_hashes?.["sar_change.json"]]
      .every(value => typeof value === "string" && value.length > 0)
    || result.input_archives?.before?.acquisition_date !== "2024-09-24T12:21:46Z"
    || result.input_archives?.after?.acquisition_date !== "2024-10-06T12:21:47Z"
    || !Array.isArray(result.provenance_caveats) || !result.provenance_caveats.every(value => typeof value === "string")) {
    throw new Error("SAR change metadata is invalid. No verified result was displayed.");
  }
  return result;
}

export function getKosiSarRasterUrl(path: KosiSarChange["raster_download_url"]) {
  return `${API_URL}${path}`;
}


export type AskSceneRef = string | { pack_id: string; patch_id: string };
type AskEvidence = { kind: string; needs_sensor: string[]; summary: Record<string, unknown> };

export interface AskAnswer {
  status: "answered" | "low_confidence" | "abstained_low_confidence" | "checks_not_run" | "refused";
  text: string;
  confidence: number | null;
  refusal_reason: string | null;
  primary: { tool: string; tool_version?: string; value: Record<string, unknown> } | null;
  evidence: AskEvidence[];
  trace_id: string;
  // Only with SATQUERY_COMPARE=1 and ?compare=1: plain base model, display-only.
  compare_plain?: { outcome: "answered" | "not_run"; text?: string; reason?: string };
}

export function askScene(question: string, scene_ref: AskSceneRef, second_scene_ref?: AskSceneRef, compare = false) {
  return request<AskAnswer>(compare ? "/ask?compare=1" : "/ask", {
    method: "POST", body: JSON.stringify({ question, scene_ref, second_scene_ref }),
  });
}

export type FreshSceneInput = ({ place: string } | { lat: number; lon: number }) & {
  sensor: "S1" | "S2"; start_date: string; end_date?: string;
};

export interface ScenePreview {
  image: string;
  preview_kind: string;
  scene: { sensor: string; source: string; acquired: string | null; cloud_pct: number | null };
  provenance: {
    source: string; item_id: string; acquisition_datetime: string; collection: string;
    mode: "live" | "cached"; label: string; cloud_pct_label?: string;
  } | null;
}
export type FreshScene = ScenePreview & {
  scene_ref: AskSceneRef; fallback_reason: string | null; backup_place?: string;
};

export function fetchAskScene(input: FreshSceneInput) {
  return request<FreshScene | { refusal: AskAnswer }>("/scenes/fetch", {
    method: "POST", body: JSON.stringify(input),
  });
}

export function getAskPreview(scene_ref: AskSceneRef) {
  return request<ScenePreview>("/scenes/preview", {
    method: "POST", body: JSON.stringify({ scene_ref }),
  });
}

export function uploadAskScene(file: File, modality = "unknown") {
  const body = new FormData();
  body.append("file", file);
  body.append("modality", modality);
  return request<{ upload_id: string; scene: { sensor: string; cloud_pct: number | null } }>("/scenes", {
    method: "POST", body,
  });
}

export function getAskTrace(id?: string) {
  return request<{ events: Record<string, unknown>[]; verified: boolean; message: string }>(
    id ? `/trace/${encodeURIComponent(id)}` : "/trace",
  );
}

export function getAskCapabilities() {
  return request<{
    domain_rules?: string;
    capabilities: { capability: string; tool: string; available: boolean; reason?: string }[];
    tools: { name: string; status: "validated" | "experimental_unvalidated" | "disabled" }[];
  }>("/capabilities");
}

export function getAskHealth() {
  return request<{
    status: HealthStatus;
    unavailable_on_host: Record<string, string>;
    disabled_by_decision: Record<string, string>;
    capability_checks: Record<string, { available: boolean; reason_code: string | null }>;
    compare?: boolean;
  }>("/health");
}
