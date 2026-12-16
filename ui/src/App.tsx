import { useEffect, useState } from "react";
import { connectEvents, useStore, type Screen } from "./store";
import { fmt1 } from "./util";
import { Icon, TesseractMark } from "./components/ui";
import { Generate } from "./views/Generate";
import { Batch } from "./views/Batch";
import { History } from "./views/History";
import { Models } from "./views/Models";
import { Assistant } from "./views/Assistant";
import { Integrations } from "./views/Integrations";
import { About, SignatureLink } from "./views/About";

const SCREENS: { id: Screen; label: string }[] = [
  { id: "generate", label: "Gerar" },
  { id: "batch", label: "Lote" },
  { id: "history", label: "Histórico" },
  { id: "models", label: "Modelos" },
  { id: "assistant", label: "Assistente" },
  { id: "integrations", label: "Integrações" },
  { id: "about", label: "Sobre" },
];

type Theme = "light" | "dark";

function useTheme(): [Theme, () => void] {
  const system = () => (window.matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light");
  const [theme, setTheme] = useState<Theme>(() => (localStorage.getItem("tema") as Theme | null) ?? system());
  useEffect(() => {
    if (localStorage.getItem("tema")) document.documentElement.dataset.theme = theme;
  }, [theme]);
  const toggle = () => {
    const next = theme === "dark" ? "light" : "dark";
    localStorage.setItem("tema", next);
    document.documentElement.dataset.theme = next;
    setTheme(next);
  };
  return [theme, toggle];
}

function Toasts() {
  const toasts = useStore((s) => s.toasts);
  const dismiss = useStore((s) => s.dismiss);
  return (
    <div className="toasts" role="status" aria-live="polite">
      {toasts.map((t) => (
        <div key={t.id} className={`toast ${t.kind ?? ""}`}>
          <span style={{ flex: 1 }}>{t.text}</span>
          {t.action && (
            <button
              type="button"
              onClick={() => {
                t.action!.run();
                dismiss(t.id);
              }}
            >
              {t.action.label}
            </button>
          )}
          <button type="button" aria-label="Fechar aviso" onClick={() => dismiss(t.id)} style={{ textDecoration: "none" }}>
            <Icon name="x" />
          </button>
        </div>
      ))}
    </div>
  );
}

export function App() {
  const screen = useStore((s) => s.screen);
  const go = useStore((s) => s.go);
  const system = useStore((s) => s.system);
  const engines = useStore((s) => s.engines);
  const connected = useStore((s) => s.connected);
  const jobs = useStore((s) => s.jobs);
  const loadAll = useStore((s) => s.loadAll);
  const refreshSystem = useStore((s) => s.refreshSystem);
  const toast = useStore((s) => s.toast);
  const [theme, toggleTheme] = useTheme();

  useEffect(() => {
    loadAll().catch(() => toast("Não consegui falar com o servidor do programa.", { kind: "err" }));
    const stop = connectEvents();
    const timer = setInterval(() => void refreshSystem().catch(() => undefined), 8000);
    return () => {
      stop();
      clearInterval(timer);
    };
  }, [loadAll, refreshSystem, toast]);

  // ao reconectar, recarrega tudo (o servidor pode ter reiniciado)
  useEffect(() => {
    if (connected) void loadAll().catch(() => undefined);
  }, [connected, loadAll]);

  const active = Object.values(jobs).filter((j) => ["queued", "running", "processing"].includes(j.status));
  const gpu = system?.gpus[0];
  const worker = system?.worker;
  const workerName = worker ? (engines.find((e) => e.id === worker.engine)?.name ?? worker.engine) : null;

  return (
    <div className="app">
      <header className="topbar">
        <div className="brand">
          <TesseractMark />
          <span className="brand-name">
            Tesseract 3D <span>Studio</span>
          </span>
        </div>
        <nav className="nav" aria-label="Telas">
          {SCREENS.map((s) => (
            <button key={s.id} type="button" aria-current={screen === s.id ? "page" : undefined} onClick={() => go(s.id)}>
              {s.label}
              {s.id === "history" && active.length > 0 && <span className="badge info">{active.length}</span>}
            </button>
          ))}
        </nav>
        <div className="topbar-end">
          {gpu && (
            <span className="chip" title={gpu.name}>
              Vídeo livre <strong className="num">{`${fmt1(gpu.vram_free_gb)} GB`}</strong>
            </span>
          )}
          <button
            type="button"
            className="btn btn-ghost btn-icon"
            style={{ border: 0 }}
            onClick={toggleTheme}
            aria-label={theme === "dark" ? "Usar tema claro" : "Usar tema escuro"}
            title={theme === "dark" ? "Tema claro" : "Tema escuro"}
          >
            <Icon name={theme === "dark" ? "sun" : "moon"} />
          </button>
        </div>
      </header>

      <main className="view">
        {screen === "generate" && <Generate />}
        {screen === "batch" && <Batch />}
        {screen === "history" && <History />}
        {screen === "models" && <Models />}
        {screen === "assistant" && <Assistant />}
        {screen === "integrations" && <Integrations />}
        {screen === "about" && <About />}
      </main>

      <footer className="statusbar">
        <span className="row-gap" style={{ gap: 6 }}>
          <span className={`dot ${connected ? "on" : ""}`} aria-hidden="true" />
          {connected ? "Servidor local ativo" : "Sem conexão com o servidor"}
        </span>
        {active.length > 0 && <span>{`${active.length} na fila`}</span>}
        {workerName && <span>{`Na memória: ${workerName}`}</span>}
        <span className="signature">
          {`© ${new Date().getFullYear()} `}
          <SignatureLink />
        </span>
      </footer>
      <Toasts />
    </div>
  );
}
