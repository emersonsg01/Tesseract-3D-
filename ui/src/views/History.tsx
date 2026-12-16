import { useMemo, useState } from "react";
import { api, ApiError, type Job } from "../api";
import { useStore } from "../store";
import { fmt, MESH_LABELS, STATUS_LABELS, statusClass, when } from "../util";
import { Dialog, Icon, Progress } from "../components/ui";

type Filter = "all" | "done" | "active" | "failed";

export function History() {
  const jobs = useStore((s) => s.jobs);
  const engines = useStore((s) => s.engines);
  const openJob = useStore((s) => s.openJob);
  const removeJob = useStore((s) => s.removeJob);
  const toast = useStore((s) => s.toast);
  const go = useStore((s) => s.go);
  const [filter, setFilter] = useState<Filter>("all");
  const [query, setQuery] = useState("");
  const [deleting, setDeleting] = useState<Job | null>(null);

  const list = useMemo(() => {
    const q = query.trim().toLowerCase();
    return Object.values(jobs)
      .filter((j) => {
        if (filter === "done") return j.status === "done";
        if (filter === "active") return ["queued", "running", "processing"].includes(j.status);
        if (filter === "failed") return ["error", "cancelled", "interrupted"].includes(j.status);
        return true;
      })
      .filter((j) => !q || j.name.toLowerCase().includes(q))
      .sort((a, b) => b.created_at - a.created_at);
  }, [jobs, filter, query]);

  async function confirmDelete() {
    if (!deleting) return;
    try {
      await api.deleteJob(deleting.id);
      removeJob(deleting.id);
    } catch (e) {
      toast(e instanceof ApiError ? e.message : "Não consegui apagar.", { kind: "err" });
    }
    setDeleting(null);
  }

  const total = Object.keys(jobs).length;

  return (
    <div className="page">
      <div className="page-head">
        <div>
          <h1>Histórico</h1>
          <p>Todos os modelos que você gerou ficam aqui, com as variantes de malha. Clique para abrir no visualizador.</p>
        </div>
      </div>

      {total > 0 && (
        <div className="row-gap" style={{ marginBottom: 16 }}>
          <div className="seg" style={{ width: "auto" }} role="group" aria-label="Filtrar">
            {(
              [
                ["all", "Todos"],
                ["done", "Prontos"],
                ["active", "Em andamento"],
                ["failed", "Com erro"],
              ] as [Filter, string][]
            ).map(([value, label]) => (
              <button key={value} type="button" aria-pressed={filter === value} onClick={() => setFilter(value)}>
                {label}
              </button>
            ))}
          </div>
          <input className="input" style={{ width: 260, marginLeft: "auto" }} placeholder="Buscar pelo nome" aria-label="Buscar pelo nome" value={query} onChange={(e) => setQuery(e.target.value)} />
        </div>
      )}

      {total === 0 && (
        <div className="card card-pad stack" style={{ justifyItems: "start" }}>
          <h2 style={{ fontSize: 18 }}>Nenhum modelo ainda</h2>
          <p className="muted" style={{ margin: 0 }}>
            Gere o primeiro a partir de uma imagem. Ele aparece aqui assim que entrar na fila.
          </p>
          <button type="button" className="btn btn-primary" onClick={() => go("generate")}>
            Ir para Gerar
          </button>
        </div>
      )}

      {total > 0 && list.length === 0 && <p className="muted">Nada com esse filtro.</p>}

      <div className="grid-cards">
        {list.map((j) => {
          const last = j.variants[j.variants.length - 1];
          const engineName = engines.find((e) => e.id === j.spec.engine)?.name ?? j.spec.engine;
          const active = ["queued", "running", "processing"].includes(j.status);
          return (
            <article key={j.id} className="card job-card">
              <button type="button" className="thumb checker" style={{ border: 0, padding: 0, cursor: "pointer" }} onClick={() => openJob(j.id)} aria-label={`Abrir ${j.name}`}>
                {(j.thumbnail_url ?? Object.values(j.input_urls)[0]) ? <img src={j.thumbnail_url ?? Object.values(j.input_urls)[0]} alt="" /> : <Icon name="upload" />}
              </button>
              <div className="body">
                <div className="row">
                  <span className="name" title={j.name}>
                    {j.name}
                  </span>
                  <span className={`badge ${statusClass(j.status)}`}>{STATUS_LABELS[j.status]}</span>
                </div>
                {active ? (
                  <Progress value={j.progress} />
                ) : (
                  <span className="small muted clamp-2" title={last ? undefined : j.error ?? undefined}>
                    {last ? `${MESH_LABELS[last.postprocess.mesh_type]}, ${fmt(last.stats.faces)} faces` : j.error ?? "Sem malha"}
                  </span>
                )}
                <div className="row small muted">
                  <span style={{ flex: 1 }}>
                    {engineName}, {when(j.created_at)}
                  </span>
                  <button type="button" className="btn btn-ghost btn-icon" style={{ height: 28, width: 28 }} aria-label={`Apagar ${j.name}`} title="Apagar" onClick={() => setDeleting(j)}>
                    <Icon name="trash" />
                  </button>
                </div>
              </div>
            </article>
          );
        })}
      </div>

      {deleting && (
        <Dialog title="Apagar este modelo?" onClose={() => setDeleting(null)}>
          <p style={{ margin: 0 }}>
            {`"${deleting.name}" e todas as variantes saem do histórico e do disco. Arquivos que você já salvou em outras pastas continuam lá.`}
          </p>
          <div className="actions">
            <button type="button" className="btn btn-ghost" onClick={() => setDeleting(null)} autoFocus>
              Manter
            </button>
            <button type="button" className="btn btn-danger" onClick={confirmDelete}>
              Apagar modelo
            </button>
          </div>
        </Dialog>
      )}
    </div>
  );
}
