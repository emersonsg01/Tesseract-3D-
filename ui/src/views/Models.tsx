import { useState } from "react";
import { api, ApiError, openExternal, type Engine, type ModelKind } from "../api";
import { useStore } from "../store";
import { DEVICE_LABELS, fmt1, gb } from "../util";
import { Dialog, Icon, Progress } from "../components/ui";

const errText = (e: unknown) => (e instanceof ApiError || e instanceof Error ? e.message : "Algo deu errado.");

const GROUPS: { kind: ModelKind; title: string; text: string }[] = [
  { kind: "shape", title: "Motores 3D", text: "Transformam a imagem na forma 3D. Você precisa de pelo menos um." },
  { kind: "texture", title: "Texturas", text: "Pintam o modelo pronto a partir da foto. A projeção da foto não precisa de download." },
  { kind: "image", title: "Texto → imagem", text: "Criam a imagem do objeto a partir de uma descrição, para depois virar 3D." },
];

function inputText(e: Engine) {
  if (e.kind === "texture") return "o modelo 3D e a foto";
  if (e.kind === "image") return "uma descrição em texto";
  if (e.input_modes.includes("multi")) return e.input_modes.includes("single") ? "uma ou várias vistas" : "várias vistas";
  return "uma imagem";
}

function outputText(e: Engine) {
  if (e.kind === "texture") return "textura de até 4096 px";
  if (e.kind === "image") return "imagem de 1024 px";
  return e.outputs_color ? "forma e cor" : "só a forma";
}

function LicenseDialog({ engine, onClose }: { engine: Engine; onClose: () => void }) {
  const [accepted, setAccepted] = useState(false);
  const toast = useStore((s) => s.toast);
  const setDownload = useStore((s) => s.setDownload);

  async function start() {
    try {
      setDownload(await api.downloadEngine(engine.id));
      onClose();
    } catch (e) {
      toast(errText(e), { kind: "err" });
    }
  }

  return (
    <Dialog title={`Baixar ${engine.name}`} onClose={onClose}>
      <p style={{ margin: 0 }}>
        {`São ${gb(engine.download_size_bytes)} vindos do Hugging Face, salvos na pasta de dados do programa. Depois disso, tudo roda sem internet.`}
      </p>
      <div className="callout info">
        Licença: <strong>{engine.license_name}</strong>.{" "}
        <a
          href={engine.license_url}
          onClick={(e) => {
            e.preventDefault();
            openExternal(engine.license_url);
          }}
        >
          Ler a licença
        </a>
        {engine.license_note && <div style={{ marginTop: 6 }}>{engine.license_note}</div>}
      </div>
      <label className="toggle">
        <input type="checkbox" checked={accepted} onChange={(e) => setAccepted(e.target.checked)} style={{ position: "static", opacity: 1, pointerEvents: "auto", accentColor: "var(--color-primary)" }} />
        <span>Li e aceito a licença deste modelo</span>
      </label>
      <div className="actions">
        <button type="button" className="btn btn-ghost" onClick={onClose}>
          Agora não
        </button>
        <button type="button" className="btn btn-primary" disabled={!accepted} onClick={start}>
          <Icon name="download" />
          Baixar
        </button>
      </div>
    </Dialog>
  );
}

function ModelCard({ e, onDownload, onRemove }: { e: Engine; onDownload: () => void; onRemove: () => void }) {
  const d = e.download;
  const downloading = d?.status === "running";
  return (
    <article className="card card-pad engine-card">
      <div className="head">
        <div style={{ flex: 1 }}>
          <div className="row-gap">
            <h3>{e.name}</h3>
            {e.status.installed ? <span className="badge ok">Instalado</span> : downloading ? <span className="badge info">Baixando</span> : <span className="badge">Não baixado</span>}
          </div>
          <p className="muted" style={{ margin: "6px 0 0", maxWidth: "70ch" }}>
            {e.description}
          </p>
        </div>
        <div className="row-gap">
          {!e.status.installed && !downloading && (
            <button type="button" className="btn btn-secondary" onClick={onDownload}>
              <Icon name="download" />
              {e.status.present_bytes > 0 ? "Continuar download" : `Baixar (${gb(e.download_size_bytes)})`}
            </button>
          )}
          {(e.status.installed || (e.status.present_bytes > 0 && !downloading)) && (
            <button type="button" className="btn btn-danger" onClick={onRemove}>
              <Icon name="trash" />
              Apagar arquivos
            </button>
          )}
        </div>
      </div>
      <div className="facts">
        <span>
          Entrada: <strong>{inputText(e)}</strong>
        </span>
        <span>
          Resultado: <strong>{outputText(e)}</strong>
        </span>
        <span>
          Roda em: <strong>{e.devices.map((x) => DEVICE_LABELS[x].toLowerCase()).join(", ")}</strong>
        </span>
        <span>
          Vídeo recomendado: <strong>{`${fmt1(e.min_vram_gb)} GB`}</strong>
        </span>
        <span>
          Download: <strong>{gb(e.download_size_bytes)}</strong>
        </span>
        <span>
          Licença:{" "}
          <a
            href={e.license_url}
            onClick={(ev) => {
              ev.preventDefault();
              openExternal(e.license_url);
            }}
          >
            {e.license_name}
          </a>
        </span>
      </div>
      {downloading && d && (
        <div className="stack" style={{ gap: 6 }}>
          <Progress value={d.total ? d.done / d.total : 0} />
          <span className="small muted num">{`${gb(d.done)} de ${gb(d.total)}${d.file ? `: ${d.file.split("/").pop()}` : ""}`}</span>
        </div>
      )}
      {e.license_note && (
        <p className="small muted" style={{ margin: 0 }}>
          {e.license_note}
        </p>
      )}
      {d?.status === "error" && <div className="callout err">{d.error}</div>}
    </article>
  );
}

export function Models() {
  const engines = useStore((s) => s.engines);
  const system = useStore((s) => s.system);
  const refreshEngines = useStore((s) => s.refreshEngines);
  const refreshSystem = useStore((s) => s.refreshSystem);
  const toast = useStore((s) => s.toast);
  const [licenseFor, setLicenseFor] = useState<Engine | null>(null);
  const [removing, setRemoving] = useState<Engine | null>(null);

  async function remove() {
    if (!removing) return;
    try {
      await api.removeEngine(removing.id);
      await refreshEngines();
      toast(`Arquivos do ${removing.name} apagados.`);
    } catch (e) {
      toast(errText(e), { kind: "err" });
    }
    setRemoving(null);
  }

  async function unload() {
    try {
      await api.unloadWorker();
      await refreshSystem();
      toast("Memória liberada. O próximo modelo demora um pouco mais para começar.");
    } catch (e) {
      toast(errText(e), { kind: "err" });
    }
  }

  const gpu = system?.gpus[0];
  const installedBytes = engines.reduce((sum, e) => sum + e.status.present_bytes, 0);

  return (
    <div className="page">
      <div className="page-head">
        <div>
          <h1>Modelos de IA</h1>
          <p>Os modelos que criam a forma 3D, a textura e a imagem a partir de texto. Baixe uma vez e use sem internet e sem limite.</p>
        </div>
      </div>

      {system && (
        <section className="card card-pad" style={{ marginBottom: 16 }}>
          <div className="facts" style={{ fontSize: 14 }}>
            <span>
              Placa de vídeo: <strong>{gpu ? `${gpu.name}, ${fmt1(gpu.vram_free_gb)} GB livres de ${fmt1(gpu.vram_total_gb)} GB` : "nenhuma NVIDIA encontrada"}</strong>
            </span>
            <span>
              Processador: <strong>{`${system.cpu_name} (${system.cpu_threads} threads)`}</strong>
            </span>
            <span>
              Memória RAM: <strong>{`${fmt1(system.ram_free_gb)} GB livres de ${fmt1(system.ram_gb)} GB`}</strong>
            </span>
            <span>
              Modelos no disco: <strong>{gb(installedBytes)}</strong>
            </span>
          </div>
          {system.worker && (
            <div className="row-gap" style={{ marginTop: 12 }}>
              <span className="small muted">
                {`Na memória agora: ${engines.find((e) => e.id === system.worker!.engine)?.name ?? system.worker.engine} (${DEVICE_LABELS[system.worker.device as keyof typeof DEVICE_LABELS] ?? system.worker.device}).`}
              </span>
              <button type="button" className="btn btn-ghost" onClick={unload}>
                Liberar memória
              </button>
            </div>
          )}
        </section>
      )}

      {GROUPS.map((g) => {
        const items = engines.filter((e) => e.kind === g.kind);
        if (!items.length) return null;
        return (
          <section key={g.kind} className="model-group" aria-labelledby={`grupo-${g.kind}`}>
            <header>
              <h2 id={`grupo-${g.kind}`}>{g.title}</h2>
              <p>{g.text}</p>
            </header>
            {items.map((e) => (
              <ModelCard key={e.id} e={e} onDownload={() => setLicenseFor(e)} onRemove={() => setRemoving(e)} />
            ))}
          </section>
        );
      })}

      {licenseFor && <LicenseDialog engine={licenseFor} onClose={() => setLicenseFor(null)} />}
      {removing && (
        <Dialog title={`Apagar o ${removing.name}?`} onClose={() => setRemoving(null)}>
          <p style={{ margin: 0 }}>{`Libera ${gb(removing.status.present_bytes)} no disco. Para usar de novo, será preciso baixar outra vez.`}</p>
          <div className="actions">
            <button type="button" className="btn btn-ghost" onClick={() => setRemoving(null)} autoFocus>
              Manter
            </button>
            <button type="button" className="btn btn-danger" onClick={remove}>
              Apagar arquivos
            </button>
          </div>
        </Dialog>
      )}
    </div>
  );
}
