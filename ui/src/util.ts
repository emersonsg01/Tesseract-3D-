import type { Device, Engine, JobStatus, MeshType, TextureKind, View } from "./api";

export const VIEW_LABELS: Record<View, string> = { front: "Frente", left: "Esquerda", back: "Costas", right: "Direita" };
export const VIEWS: View[] = ["front", "left", "back", "right"];

export const MESH_LABELS: Record<MeshType, string> = {
  original: "Original",
  lowpoly: "Low poly",
  quads: "Quads",
  voxel: "Voxel",
  stylized: "Estilizado",
};

export const MESH_HINTS: Record<MeshType, string> = {
  original: "Malha densa da IA, só com limpeza. Para impressão e renders.",
  lowpoly: "Triângulos reduzidos mantendo a forma. Leve para jogos.",
  quads: "Polígonos de quatro lados, fáceis de editar e animar.",
  voxel: "Cubos, como nos jogos de blocos.",
  stylized: "Poucas faces com cores chapadas, visual facetado.",
};

/** Motor que cria a forma direto da descrição, sem a imagem no meio (e por isso sem foto para a textura). */
export function isTextEngine(e: Engine | null | undefined): boolean {
  return !!e && e.input_modes.includes("text");
}

/** O modelo de texto → imagem a usar: o Z-Image instalado, outro instalado ou, sem nenhum, o Z-Image para baixar. */
export function pickImageModel(engines: Engine[]): Engine | null {
  const images = engines.filter((e) => e.kind === "image");
  return (
    images.find((e) => e.id === "z-image-turbo" && e.status.installed) ??
    images.find((e) => e.status.installed) ??
    images.find((e) => e.id === "z-image-turbo") ??
    images[0] ??
    null
  );
}

export const TEXTURE_LABELS: Record<TextureKind, string> = {
  none: "Nenhuma",
  projection: "Projeção da foto",
  paint: "Pintura por IA",
};

export const TEXTURE_HINTS: Record<TextureKind, string> = {
  none: "O modelo sai com a cor que o motor der, ou cinza.",
  projection: "A foto é projetada sobre o modelo. Rápido. Os lados e as costas repetem o que a foto mostra.",
  paint: "Uma IA pinta o modelo inteiro a partir da foto, inclusive as costas. Leva um ou dois minutos.",
};

export const DEVICE_LABELS: Record<Device, string> = {
  auto: "Automático",
  gpu: "Placa de vídeo",
  hybrid: "Vídeo + RAM",
  cpu: "Processador",
};

export const STATUS_LABELS: Record<JobStatus, string> = {
  queued: "Na fila",
  running: "Gerando",
  processing: "Preparando",
  done: "Pronto",
  error: "Erro",
  cancelled: "Cancelado",
  interrupted: "Interrompido",
};

export function statusClass(status: JobStatus) {
  if (status === "done") return "ok";
  if (status === "error") return "err";
  if (status === "cancelled" || status === "interrupted") return "warn";
  return "info";
}

const nf = new Intl.NumberFormat("pt-BR");
export const fmt = (n: number | null | undefined) => (n === null || n === undefined ? "—" : nf.format(n));
export const fmt1 = (n: number) => n.toLocaleString("pt-BR", { maximumFractionDigits: 1 });

export function gb(bytes: number) {
  return `${(bytes / 1e9).toLocaleString("pt-BR", { maximumFractionDigits: 1 })} GB`;
}

export function when(ts: number) {
  const d = new Date(ts * 1000);
  return d.toLocaleString("pt-BR", { day: "2-digit", month: "short", hour: "2-digit", minute: "2-digit" });
}

export function seconds(s: number | undefined) {
  if (s === undefined) return "—";
  return s < 60 ? `${s.toFixed(1).replace(".", ",")} s` : `${Math.floor(s / 60)} min ${Math.round(s % 60)} s`;
}

export const prefersReducedMotion = () =>
  typeof window !== "undefined" && window.matchMedia("(prefers-reduced-motion: reduce)").matches;
