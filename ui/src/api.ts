// Cliente da API local do Tesseract 3D Studio.

export type View = "front" | "left" | "back" | "right";
export type MeshType = "original" | "lowpoly" | "quads" | "voxel" | "stylized";
export type Device = "auto" | "gpu" | "hybrid" | "cpu";
export type JobStatus = "queued" | "running" | "processing" | "done" | "error" | "cancelled" | "interrupted";
export type TextureKind = "none" | "projection" | "paint";
export type ModelKind = "shape" | "texture" | "image";

export interface PostProcess {
  mesh_type: MeshType;
  target_faces?: number;
  voxel_resolution?: number;
  palette_size?: number;
  remove_floaters?: boolean;
  texture?: TextureKind;
  texture_size?: number;
  /** tirar luz e sombra da foto (só na pintura por IA) */
  delight?: boolean;
}

export interface Stats {
  vertices: number;
  faces: number;
  triangles: number;
  quads: number;
  size: number[];
  has_color: boolean;
  mesh_type: MeshType;
  label: string;
  edges?: number;
  /** faces da prévia simplificada que o visualizador mostra (só em malhas enormes) */
  preview_faces?: number;
  /** textura pedida; com has_texture falso, a cor ficou nos vértices (malha densa, voxel ou estilizado) */
  texture?: TextureKind;
  has_texture?: boolean;
  texture_size?: number | null;
}

export interface Variant {
  id: string;
  postprocess: PostProcess;
  stats: Stats;
  files: { preview: string; edges: string; mesh: string };
  created_at: number;
}

export interface Job {
  id: string;
  name: string;
  status: JobStatus;
  progress: number;
  stage: string;
  message: string;
  error: string | null;
  /** algo pedido que não deu certo, sem impedir o resultado (por exemplo, a textura) */
  warning: string | null;
  image_seed: number | null;
  created_at: number;
  started_at: number | null;
  finished_at: number | null;
  device_used: string | null;
  seed: number | null;
  vram_peak_gb: number | null;
  timings: Record<string, number>;
  thumbnail_url: string | null;
  input_urls: Record<string, string>;
  variants: Variant[];
  exports: string[];
  spec: {
    engine: string;
    images: Record<string, string>;
    device: Device;
    params: Record<string, unknown>;
    remove_bg: boolean;
    postprocess: Partial<PostProcess>;
    preset: string | null;
    name: string | null;
    batch_id: string | null;
    export: { formats: string[]; dir: string; print_height_mm: number | null } | null;
    prompt: string | null;
    image_model: string | null;
  };
}

export interface ParamSpec {
  key: string;
  label: string;
  kind: "int" | "float" | "bool" | "choice";
  default: number | boolean | string;
  min: number | null;
  max: number | null;
  step: number | null;
  choices: (number | string)[];
  help: string;
  advanced: boolean;
}

export interface Download {
  engine: string;
  status: "running" | "done" | "error";
  done: number;
  total: number;
  file: string;
  error: string | null;
}

export interface Engine {
  id: string;
  /** shape: gera a forma 3D; texture: pinta a textura; image: cria a imagem a partir do texto */
  kind: ModelKind;
  name: string;
  description: string;
  input_modes: ("single" | "multi" | "text")[];
  views: View[];
  devices: Exclude<Device, "auto">[];
  outputs_color: boolean;
  min_vram_gb: number;
  license_name: string;
  license_url: string;
  license_note: string;
  download_size_bytes: number;
  params: ParamSpec[];
  quality: Record<string, Record<string, unknown>>;
  hidden: boolean;
  /** motores de texto direto: dica embaixo da descrição (idioma, o que escrever) */
  prompt_hint: string;
  status: { installed: boolean; missing: string[]; size_bytes: number; present_bytes: number };
  download: Download | null;
}

export interface Preset {
  id: string;
  label: string;
  description: string;
  quality: string;
  postprocess: PostProcess;
}

export interface SystemInfo {
  app: { name: string; version: string; author: string; author_url: string };
  cpu_name: string;
  cpu_threads: number;
  ram_gb: number;
  ram_free_gb: number;
  gpus: { name: string; vram_total_gb: number; vram_free_gb: number; driver: string }[];
  worker: { engine: string; device: string } | null;
  data_dir: string;
}

export interface Upload {
  id: string;
  name: string;
  url: string;
  path: string;
  width: number;
  height: number;
  has_alpha: boolean;
  /** só nas imagens criadas a partir de texto */
  prompt?: string;
  seed?: number;
}

export interface SheetView {
  label: View | "ignore";
  box: number[];
  upload_id: string;
  url: string;
  path: string;
}

export interface BatchItem {
  name: string;
  mode: "single" | "multi" | "text";
  views: Record<string, string>;
  source: string;
  thumb_url: string | null;
  /** item feito de uma descrição em vez de imagens */
  prompt?: string;
}

export interface PrintReport {
  watertight: boolean;
  repaired: boolean;
  volume_cm3: number | null;
  size_mm: number[];
  faces: number;
}

export interface AssistantSettings {
  provider: "anthropic" | "openai";
  model: string;
  base_url: string;
  api_key: string;
  effort: string;
  has_api_key: boolean;
  key_hint: string;
}

export interface ChatEvent {
  type: "conversation" | "user" | "text" | "tool_call" | "tool_result" | "notice" | "error" | "done";
  id?: string;
  text?: string;
  name?: string;
  input?: Record<string, unknown>;
  ok?: boolean;
  attachments?: string[];
}

export interface Integrations {
  api_url: string;
  docs_url: string;
  mcp_http_url: string;
  mcp_stdio: { command: string; args: string[] };
  claude_code: string;
  claude_desktop: unknown;
  tools?: { name: string; description: string }[];
}

export class ApiError extends Error {}

async function request<T>(method: string, url: string, body?: unknown): Promise<T> {
  const init: RequestInit = { method, headers: {} };
  if (body instanceof FormData) {
    init.body = body;
  } else if (body !== undefined) {
    init.body = JSON.stringify(body);
    (init.headers as Record<string, string>)["Content-Type"] = "application/json";
  }
  let response: Response;
  try {
    response = await fetch(url, init);
  } catch {
    throw new ApiError("Sem conexão com o servidor do programa.");
  }
  if (!response.ok) {
    let detail = `Erro ${response.status}`;
    try {
      const data = await response.json();
      if (typeof data.detail === "string") detail = data.detail;
      else if (Array.isArray(data.detail)) detail = data.detail.map((d: { msg: string }) => d.msg).join("; ");
    } catch {
      /* resposta sem JSON */
    }
    throw new ApiError(detail);
  }
  return (await response.json()) as T;
}

const q = (params: Record<string, string | number | boolean | undefined>) =>
  new URLSearchParams(
    Object.entries(params)
      .filter(([, v]) => v !== undefined)
      .map(([k, v]) => [k, String(v)]),
  ).toString();

export const api = {
  system: () => request<SystemInfo>("GET", "/api/system"),
  engines: () => request<Engine[]>("GET", "/api/engines"),
  presets: () => request<Preset[]>("GET", "/api/presets"),
  presetSettings: (preset: string, engine: string) =>
    request<{ params: Record<string, unknown>; postprocess: PostProcess }>(
      "GET",
      `/api/presets/${preset}/settings?${q({ engine })}`,
    ),
  upload: (file: File) => {
    const form = new FormData();
    form.append("file", file);
    return request<Upload>("POST", "/api/uploads", form);
  },
  generateImage: (prompt: string, seed = -1, model?: string) =>
    request<Upload>("POST", "/api/images/generate", { prompt, seed, model }),
  splitSheet: (uploadId: string, mode: "auto" | "grid", columns?: number, rows?: number) =>
    request<SheetView[]>("POST", "/api/sheets/split", { upload_id: uploadId, mode, columns, rows: rows ?? 1 }),
  createJob: (body: Record<string, unknown>) => request<Job>("POST", "/api/jobs", body),
  jobs: () => request<Job[]>("GET", "/api/jobs"),
  job: (id: string) => request<Job>("GET", `/api/jobs/${id}`),
  cancelJob: (id: string) => request<Job>("POST", `/api/jobs/${id}/cancel`),
  deleteJob: (id: string) => request<{ ok: boolean }>("DELETE", `/api/jobs/${id}`),
  addVariant: (id: string, post: Partial<PostProcess>) => request<Variant>("POST", `/api/jobs/${id}/variants`, post),
  deleteVariant: (id: string, vid: string) => request<{ ok: boolean }>("DELETE", `/api/jobs/${id}/variants/${vid}`),
  saveVariant: (id: string, vid: string, path: string, format: string, printHeight?: number) =>
    request<{ files: string[] }>("POST", `/api/jobs/${id}/variants/${vid}/save`, {
      path,
      format,
      print_height_mm: printHeight ?? null,
    }),
  exportUrl: (id: string, vid: string, format: string, printHeight?: number) =>
    `/api/jobs/${id}/variants/${vid}/export?${q({ format, print: printHeight ? 1 : undefined, height_mm: printHeight })}`,
  printCheck: (id: string, vid: string, heightMm: number) =>
    request<PrintReport>("GET", `/api/jobs/${id}/variants/${vid}/print-check?${q({ height_mm: heightMm })}`),
  scanBatch: (files: File[], opts: { pdf_mode: string; gif_mode: string; images_as_sheets: boolean }) => {
    const form = new FormData();
    files.forEach((f) => form.append("files", f));
    form.append("pdf_mode", opts.pdf_mode);
    form.append("gif_mode", opts.gif_mode);
    form.append("images_as_sheets", String(opts.images_as_sheets));
    return request<{ batch_id: string; items: BatchItem[]; skipped: string[] }>("POST", "/api/batches/scan", form);
  },
  scanPaths: (paths: string[], opts: { pdf_mode: string; gif_mode: string; images_as_sheets: boolean }) =>
    request<{ batch_id: string; items: BatchItem[]; skipped: string[] }>("POST", "/api/batches/scan-paths", {
      paths,
      ...opts,
    }),
  createBatch: (body: Record<string, unknown>) =>
    request<{ batch_id: string; job_ids: string[]; export_dir: string }>("POST", "/api/batches", body),
  downloadEngine: (id: string) => request<Download>("POST", `/api/engines/${id}/download`, { accept_license: true }),
  removeEngine: (id: string) => request<{ ok: boolean }>("DELETE", `/api/engines/${id}/files`),
  unloadWorker: () => request<{ ok: boolean }>("POST", "/api/worker/unload"),
  integrations: () => request<Integrations>("GET", "/api/integrations"),
  assistantSettings: () => request<AssistantSettings>("GET", "/api/assistant/settings"),
  saveAssistantSettings: (body: Omit<Partial<AssistantSettings>, "api_key"> & { api_key?: string | null }) =>
    request<AssistantSettings>("PUT", "/api/assistant/settings", body),
  assistantModels: () => request<{ models: string[] }>("GET", "/api/assistant/models"),
  conversations: () =>
    request<{ id: string; title: string; provider: string; model: string; updated_at: number }[]>(
      "GET",
      "/api/assistant/conversations",
    ),
  conversation: (id: string) =>
    request<{ id: string; title: string; display: ChatEvent[] }>("GET", `/api/assistant/conversations/${id}`),
  deleteConversation: (id: string) => request<{ ok: boolean }>("DELETE", `/api/assistant/conversations/${id}`),

  async chat(body: { text: string; conversation_id?: string; attachments: string[] }, onEvent: (e: ChatEvent) => void) {
    const response = await fetch("/api/assistant/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    if (!response.ok || !response.body) {
      let detail = `Erro ${response.status}`;
      try {
        detail = (await response.json()).detail ?? detail;
      } catch {
        /* sem JSON */
      }
      throw new ApiError(detail);
    }
    const reader = response.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      let nl: number;
      while ((nl = buffer.indexOf("\n")) >= 0) {
        const line = buffer.slice(0, nl).trim();
        buffer = buffer.slice(nl + 1);
        if (line) onEvent(JSON.parse(line) as ChatEvent);
      }
    }
  },
};

// Funções do Windows quando a interface roda dentro da janela do programa (pywebview).
export interface DesktopBridge {
  save_file(name: string, format: string): Promise<string | null>;
  pick_folder(): Promise<string | null>;
  pick_files(): Promise<string[]>;
  show_in_folder(path: string): Promise<boolean>;
  open_url(url: string): Promise<boolean>;
}

export function bridge(): DesktopBridge | undefined {
  return (window as unknown as { pywebview?: { api?: DesktopBridge } }).pywebview?.api;
}

export function openExternal(url: string) {
  const b = bridge();
  if (b) void b.open_url(url);
  else window.open(url, "_blank", "noopener,noreferrer");
}
