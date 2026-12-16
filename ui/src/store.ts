import { create } from "zustand";
import { api, type Download, type Engine, type Job, type Preset, type SystemInfo } from "./api";

export type Screen = "generate" | "batch" | "history" | "models" | "assistant" | "integrations" | "about";

export interface Toast {
  id: number;
  text: string;
  kind?: "err";
  action?: { label: string; run: () => void };
}

interface State {
  screen: Screen;
  system: SystemInfo | null;
  engines: Engine[];
  presets: Preset[];
  jobs: Record<string, Job>;
  currentJobId: string | null;
  currentVariantId: string | null;
  toasts: Toast[];
  connected: boolean;
  /** progresso de uma imagem criada a partir de texto ou de uma textura em andamento */
  activity: Record<string, { progress: number; message: string }>;
  go: (screen: Screen) => void;
  openJob: (id: string | null, variantId?: string | null) => void;
  selectVariant: (id: string) => void;
  upsertJob: (job: Job) => void;
  removeJob: (id: string) => void;
  setDownload: (d: Download) => void;
  refreshEngines: () => Promise<void>;
  refreshSystem: () => Promise<void>;
  loadAll: () => Promise<void>;
  toast: (text: string, opts?: Omit<Toast, "id" | "text">) => void;
  dismiss: (id: number) => void;
}

let toastSeq = 0;

export const useStore = create<State>((set, get) => ({
  screen: "generate",
  system: null,
  engines: [],
  presets: [],
  jobs: {},
  currentJobId: null,
  currentVariantId: null,
  toasts: [],
  connected: false,
  activity: {},
  go: (screen) => set({ screen }),
  openJob: (id, variantId = null) => set({ currentJobId: id, currentVariantId: variantId, screen: "generate" }),
  selectVariant: (id) => set({ currentVariantId: id }),
  upsertJob: (job) =>
    set((s) => {
      const prev = s.jobs[job.id];
      const patch: Partial<State> = { jobs: { ...s.jobs, [job.id]: job } };
      // nova variante do trabalho aberto: mostra a mais recente
      if (s.currentJobId === job.id && prev && job.variants.length > prev.variants.length) {
        patch.currentVariantId = job.variants[job.variants.length - 1].id;
      }
      return patch;
    }),
  removeJob: (id) =>
    set((s) => {
      const jobs = { ...s.jobs };
      delete jobs[id];
      return s.currentJobId === id ? { jobs, currentJobId: null, currentVariantId: null } : { jobs };
    }),
  setDownload: (d) =>
    set((s) => ({ engines: s.engines.map((e) => (e.id === d.engine ? { ...e, download: d } : e)) })),
  refreshEngines: async () => set({ engines: await api.engines() }),
  refreshSystem: async () => set({ system: await api.system() }),
  loadAll: async () => {
    const [system, engines, presets, jobs] = await Promise.all([api.system(), api.engines(), api.presets(), api.jobs()]);
    set({ system, engines, presets, jobs: Object.fromEntries(jobs.map((j) => [j.id, j])) });
  },
  toast: (text, opts = {}) => {
    const id = ++toastSeq;
    set((s) => ({ toasts: [...s.toasts, { id, text, ...opts }] }));
    setTimeout(() => get().dismiss(id), opts.action ? 9000 : 5000);
  },
  dismiss: (id) => set((s) => ({ toasts: s.toasts.filter((t) => t.id !== id) })),
}));

export function connectEvents() {
  let source: EventSource | null = null;
  let downloadsDone = new Set<string>();
  const open = () => {
    source = new EventSource("/api/events");
    source.onopen = () => useStore.setState({ connected: true });
    source.onerror = () => useStore.setState({ connected: false });
    source.onmessage = (msg) => {
      const event = JSON.parse(msg.data);
      const store = useStore.getState();
      if (event.type === "job") store.upsertJob(event.job as Job);
      else if (event.type === "job_deleted") store.removeJob(event.id);
      else if (event.type === "image" || event.type === "texture") {
        const key = event.type === "image" ? "image" : `texture:${event.job_id}`;
        useStore.setState((s) => ({ activity: { ...s.activity, [key]: { progress: event.progress, message: event.message } } }));
      }
      else if (event.type === "download") {
        const d = event.download as Download;
        store.setDownload(d);
        if (d.status !== "running" && !downloadsDone.has(`${d.engine}:${d.status}`)) {
          downloadsDone.add(`${d.engine}:${d.status}`);
          void store.refreshEngines();
          if (d.status === "done") store.toast("Download concluído. O motor já pode ser usado.");
          if (d.status === "error") store.toast(d.error ?? "Falha no download.", { kind: "err" });
        }
        if (d.status === "running") downloadsDone = new Set([...downloadsDone].filter((k) => !k.startsWith(d.engine)));
      }
    };
  };
  open();
  return () => source?.close();
}
