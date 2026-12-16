// Estado do formulário da tela Gerar. Fica guardado ao trocar de tela.
import { create } from "zustand";
import type { Device, PostProcess, SheetView, Upload, View } from "./api";

export type InputMode = "single" | "multi" | "sheet" | "text";
export type ViewMode = "color" | "solid" | "wire";

interface Draft {
  inputMode: InputMode;
  images: Partial<Record<View, Upload>>;
  sheet: Upload | null;
  sheetViews: SheetView[];
  /** modo Texto: a descrição e a imagem criada a partir dela */
  prompt: string;
  promptImage: Upload | null;
  engineId: string | null;
  presetId: string | null;
  device: Device;
  removeBg: boolean;
  post: PostProcess;
  params: Record<string, unknown>;
  name: string;
  viewMode: ViewMode;
  printHeight: number;
  exportFormat: string;
  set: (patch: Partial<Draft>) => void;
  setImage: (view: View, upload: Upload | null) => void;
}

export const DEFAULT_POST: PostProcess = {
  mesh_type: "original",
  target_faces: 20000,
  voxel_resolution: 40,
  palette_size: 10,
  remove_floaters: true,
  texture: "none",
  texture_size: 2048,
  delight: true,
};

/** Campos da textura: escolha da pessoa, que a troca de estilo não apaga. */
export const TEXTURE_KEYS = ["texture", "texture_size", "delight"] as const;

export const useDraft = create<Draft>((set) => ({
  inputMode: "single",
  images: {},
  sheet: null,
  sheetViews: [],
  prompt: "",
  promptImage: null,
  engineId: null,
  presetId: "ultra",
  device: "auto",
  removeBg: true,
  post: { ...DEFAULT_POST },
  params: {},
  name: "",
  viewMode: "color",
  printHeight: 100,
  exportFormat: "glb",
  set: (patch) => set(patch),
  setImage: (view, upload) =>
    set((s) => {
      const images = { ...s.images };
      if (upload) images[view] = upload;
      else delete images[view];
      return { images };
    }),
}));

/** Vistas que vão para o motor, conforme o modo de entrada. */
export function draftViews(d: Pick<Draft, "inputMode" | "images" | "sheetViews" | "promptImage">): Record<string, string> {
  if (d.inputMode === "single") return d.images.front ? { front: d.images.front.id } : {};
  if (d.inputMode === "text") return d.promptImage ? { front: d.promptImage.id } : {};
  if (d.inputMode === "multi") {
    return Object.fromEntries(Object.entries(d.images).map(([view, up]) => [view, (up as Upload).id]));
  }
  const out: Record<string, string> = {};
  for (const v of d.sheetViews) if (v.label !== "ignore") out[v.label] = v.upload_id;
  return out;
}
