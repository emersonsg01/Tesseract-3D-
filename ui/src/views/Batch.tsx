import { useEffect, useMemo, useState } from "react";
import { api, ApiError, bridge, type BatchItem, type Device, type TextureKind } from "../api";
import { useStore } from "../store";
import { DEVICE_LABELS, isTextEngine, pickImageModel, STATUS_LABELS, statusClass, TEXTURE_LABELS, VIEW_LABELS } from "../util";
import { DropZone, Icon, Progress, Segmented, Toggle } from "../components/ui";

const errText = (e: unknown) => (e instanceof ApiError || e instanceof Error ? e.message : "Algo deu errado.");
const FORMATS = [
  { id: "glb", label: "GLB" },
  { id: "obj", label: "OBJ" },
  { id: "ply", label: "PLY" },
  { id: "stl", label: "STL" },
  { id: "3mf", label: "3MF" },
];

interface Scan {
  batch_id: string | null;
  items: BatchItem[];
  skipped: string[];
}

const PROMPT_MIN = 3;
const PROMPT_MAX = 1000;
const MAX_PROMPTS = 200;

/** Uma descrição por linha; linhas vazias e repetidas saem. */
function promptItems(text: string): BatchItem[] {
  const seen = new Set<string>();
  const items: BatchItem[] = [];
  for (const raw of text.split(/\r?\n/)) {
    const prompt = raw.trim();
    if (prompt.length < PROMPT_MIN || seen.has(prompt)) continue;
    seen.add(prompt);
    items.push({ name: prompt.slice(0, 60), mode: "text", views: {}, source: prompt.slice(0, PROMPT_MAX), thumb_url: null, prompt: prompt.slice(0, PROMPT_MAX) });
  }
  return items.slice(0, MAX_PROMPTS);
}

interface Running {
  batch_id: string;
  job_ids: string[];
  export_dir: string;
}

export function Batch() {
  const engines = useStore((s) => s.engines);
  const presets = useStore((s) => s.presets);
  const jobs = useStore((s) => s.jobs);
  const openJob = useStore((s) => s.openJob);
  const toast = useStore((s) => s.toast);
  const desktop = !!bridge();

  const [source, setSource] = useState<"files" | "text">("files");
  const [promptText, setPromptText] = useState("");
  const [texture, setTexture] = useState<TextureKind>("none");
  const [textureSize, setTextureSize] = useState(2048);
  const [pdfMode, setPdfMode] = useState<"pages" | "sheet">("pages");
  const [gifMode, setGifMode] = useState<"frames" | "turntable">("frames");
  const [sheets, setSheets] = useState(false);
  const [scan, setScan] = useState<Scan | null>(null);
  const [scanning, setScanning] = useState(false);
  const [engine, setEngine] = useState<string>("");
  const [preset, setPreset] = useState<string>("ultra");
  const [device, setDevice] = useState<Device>("auto");
  const [formats, setFormats] = useState<string[]>(["glb"]);
  const [outDir, setOutDir] = useState("");
  const [height, setHeight] = useState(100);
  const [removeBg, setRemoveBg] = useState(true);
  const [submitting, setSubmitting] = useState(false);
  const [running, setRunning] = useState<Running | null>(null);

  const opts = { pdf_mode: pdfMode, gif_mode: gifMode, images_as_sheets: sheets };

  async function scanFiles(files: File[]) {
    setScanning(true);
    try {
      setScan(await api.scanBatch(files, opts));
      setRunning(null);
    } catch (e) {
      toast(errText(e), { kind: "err" });
    } finally {
      setScanning(false);
    }
  }

  async function scanPaths(paths: string[]) {
    if (!paths.length) return;
    setScanning(true);
    try {
      setScan(await api.scanPaths(paths, opts));
      setRunning(null);
    } catch (e) {
      toast(errText(e), { kind: "err" });
    } finally {
      setScanning(false);
    }
  }

  async function pick(kind: "files" | "folder") {
    const b = bridge();
    if (!b) return;
    if (kind === "files") await scanPaths(await b.pick_files());
    else {
      const folder = await b.pick_folder();
      if (folder) await scanPaths([folder]);
    }
  }

  async function start() {
    if (!list) return;
    setSubmitting(true);
    try {
      const result = await api.createBatch({
        items: list.items.map((i) => (i.prompt ? { name: i.name, prompt: i.prompt } : i)),
        batch_id: list.batch_id,
        engine: engine || null,
        preset: preset || null,
        device,
        remove_bg: removeBg,
        postprocess: { texture, texture_size: textureSize },
        image_model: source === "text" && !direct ? textModel?.id ?? null : null,
        export: {
          formats,
          dir: outDir.trim() || null,
          print_height_mm: formats.some((f) => f === "stl" || f === "3mf") ? height : null,
        },
      });
      setRunning(result);
      result.job_ids.forEach((id) => api.job(id).then((j) => useStore.getState().upsertJob(j)).catch(() => undefined));
    } catch (e) {
      toast(errText(e), { kind: "err" });
    } finally {
      setSubmitting(false);
    }
  }

  const textList = useMemo<Scan | null>(() => {
    const items = promptItems(promptText);
    return items.length ? { batch_id: null, items, skipped: [] } : null;
  }, [promptText]);
  const list = source === "text" ? textList : scan;
  const textModel = pickImageModel(engines);
  const paint = engines.find((e) => e.id === "hunyuan3d-paint");
  const selected = engines.find((e) => e.id === engine) ?? null;
  const direct = source === "text" && isTextEngine(selected); // a descrição vai direto para o motor
  const textBlocked = source === "text" && !direct && !!textModel && !textModel.status.installed;
  const batchJobs = useMemo(() => (running ? running.job_ids.map((id) => jobs[id]).filter(Boolean) : []), [running, jobs]);
  const done = batchJobs.filter((j) => j.status === "done").length;
  const failed = batchJobs.filter((j) => ["error", "cancelled", "interrupted"].includes(j.status)).length;
  const finished = running && done + failed === running.job_ids.length;
  const multiItems = list?.items.filter((i) => Object.keys(i.views).length > 1).length ?? 0;
  const installed = engines.filter((e) => e.kind === "shape" && e.status.installed && (source === "text" || !isTextEngine(e)));

  // motores de texto só servem para descrições; sem foto, também não há projeção nem pintura
  useEffect(() => {
    if (source !== "text" && isTextEngine(selected)) setEngine("");
    if (direct && texture !== "none") setTexture("none");
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [source, direct]);

  return (
    <div className="page">
      <div className="page-head">
        <div>
          <h1>Geração em lote</h1>
          <p>Gere muitos modelos de uma vez a partir de imagens, pastas, PDFs, GIFs ou de uma lista de descrições. Cada item vira um modelo salvo na pasta que você escolher.</p>
        </div>
      </div>

      <div className="two-col" style={{ alignItems: "start" }}>
        <section className="card card-pad stack">
          <h2 style={{ fontSize: 17 }}>Fonte</h2>
          <Segmented
            label="Fonte do lote"
            value={source}
            onChange={(v) => {
              setSource(v);
              setRunning(null);
            }}
            options={[
              { value: "files", label: "Arquivos" },
              { value: "text", label: "Descrições" },
            ]}
          />
          {source === "files" && (
            <>
              <DropZone label="Adicionar arquivos ao lote" multiple accept="image/*,.pdf,.gif,.txt" onFiles={scanFiles}>
                <div>
                  <Icon name="upload" />
                  <div>
                    <strong>{scanning ? "Lendo os arquivos…" : "Solte imagens, PDFs ou GIFs"}</strong>
                  </div>
                  <div className="small">Arquivos com nomes de vista (frente, costas, lado…) na mesma pasta viram um modelo só. Um arquivo .txt vira um modelo por linha.</div>
                </div>
              </DropZone>
              {desktop && (
                <div className="row-gap">
                  <button type="button" className="btn btn-ghost" onClick={() => pick("files")} disabled={scanning}>
                    Escolher arquivos
                  </button>
                  <button type="button" className="btn btn-ghost" onClick={() => pick("folder")} disabled={scanning}>
                    <Icon name="folder" />
                    Escolher pasta
                  </button>
                </div>
              )}
              <div className="field">
                <span className="field-label">Cada página de PDF é</span>
                <Segmented
                  label="Páginas de PDF"
                  value={pdfMode}
                  onChange={setPdfMode}
                  options={[
                    { value: "pages", label: "Um modelo" },
                    { value: "sheet", label: "Uma folha de vistas" },
                  ]}
                />
              </div>
              <div className="field">
                <span className="field-label">Um GIF vira</span>
                <Segmented
                  label="GIFs"
                  value={gifMode}
                  onChange={setGifMode}
                  options={[
                    { value: "frames", label: "Um modelo por quadro" },
                    { value: "turntable", label: "Vistas de um giro" },
                  ]}
                />
                <span className="hint">Use "vistas de um giro" para GIFs que mostram o objeto girando 360°.</span>
              </div>
              <Toggle checked={sheets} onChange={setSheets}>
                Cada imagem é uma folha com várias vistas
              </Toggle>
              {scan && <p className="small muted" style={{ margin: 0 }}>Mudou alguma opção acima? Solte os arquivos de novo para reler.</p>}
            </>
          )}
          {source === "text" && (
            <>
              <label className="field">
                <span className="field-label">Descrições, uma por linha</span>
                <textarea
                  className="textarea"
                  rows={9}
                  value={promptText}
                  placeholder={"Uma cadeira de madeira escura com assento de couro verde\nUm vaso de cerâmica azul com alças\nUm robô de brinquedo vermelho"}
                  onChange={(e) => setPromptText(e.target.value)}
                />
                <span className="hint">
                  {direct
                    ? `Cada linha vai direto para o ${selected?.name} e vira um modelo 3D. ${selected?.prompt_hint ?? ""}`
                    : "Cada linha vira uma imagem e depois um modelo 3D."}
                  {` Até ${MAX_PROMPTS} linhas; repetidas e curtas demais ficam de fora.`}
                </span>
              </label>
              {!direct && textModel && !textModel.status.installed && (
                <div className="callout warn">{`Para gerar a partir de descrições, baixe o ${textModel.name} na tela Modelos.`}</div>
              )}
            </>
          )}
        </section>

        <section className="card card-pad stack">
          <h2 style={{ fontSize: 17 }}>Como gerar</h2>
          <label className="field">
            <span className="field-label">Motor</span>
            <select className="select" value={engine} onChange={(e) => setEngine(e.target.value)}>
              <option value="">Automático (o melhor instalado para cada item)</option>
              {installed.map((e) => (
                <option key={e.id} value={e.id}>
                  {e.name}
                </option>
              ))}
            </select>
          </label>
          <label className="field">
            <span className="field-label">Estilo</span>
            <select className="select" value={preset} onChange={(e) => setPreset(e.target.value)}>
              {presets.map((p) => (
                <option key={p.id} value={p.id}>
                  {p.label}
                </option>
              ))}
            </select>
          </label>
          <div className="field">
            <span className="field-label">Processar com</span>
            <Segmented
              label="Processar com"
              value={device}
              onChange={setDevice}
              options={(["auto", "gpu", "hybrid", "cpu"] as Device[]).map((d) => ({ value: d, label: DEVICE_LABELS[d] }))}
            />
          </div>
          <div className="field">
            <span className="field-label">Salvar como</span>
            <div className="row-gap">
              {FORMATS.map((f) => (
                <label key={f.id} className="toggle" style={{ gap: 6 }}>
                  <input
                    type="checkbox"
                    checked={formats.includes(f.id)}
                    onChange={(e) => setFormats((cur) => (e.target.checked ? [...cur, f.id] : cur.filter((x) => x !== f.id)))}
                    style={{ position: "static", opacity: 1, pointerEvents: "auto", accentColor: "var(--color-primary)" }}
                  />
                  {f.label}
                </label>
              ))}
            </div>
          </div>
          {formats.some((f) => f === "stl" || f === "3mf") && (
            <label className="field">
              <span className="field-label">Altura para impressão (mm)</span>
              <input className="input num" type="number" min={1} max={2000} value={height} onChange={(e) => setHeight(Math.max(1, Number(e.target.value) || 100))} style={{ width: 120 }} />
              <span className="hint">STL e 3MF saem fechados, de pé e nessa altura.</span>
            </label>
          )}
          <label className="field">
            <span className="field-label">Pasta de saída</span>
            <div className="row-gap" style={{ flexWrap: "nowrap" }}>
              <input className="input" placeholder="data/exportados/<lote>" value={outDir} onChange={(e) => setOutDir(e.target.value)} />
              {desktop && (
                <button
                  type="button"
                  className="btn btn-ghost"
                  onClick={async () => {
                    const folder = await bridge()!.pick_folder();
                    if (folder) setOutDir(folder);
                  }}
                >
                  Escolher
                </button>
              )}
            </div>
          </label>
          <div className="field">
            <span className="field-label">Textura</span>
            <Segmented<TextureKind>
              label="Textura"
              value={texture}
              onChange={setTexture}
              options={(Object.keys(TEXTURE_LABELS) as TextureKind[]).map((t) => ({
                value: t,
                label: TEXTURE_LABELS[t],
                disabled: (direct && t !== "none") || (t === "paint" && !paint?.status.installed),
                title: direct && t !== "none"
                  ? "Precisa de uma foto: o motor de texto já cria o modelo com cor"
                  : t === "paint" && !paint?.status.installed ? "Baixe o modelo de pintura na tela Modelos" : undefined,
              }))}
            />
            {texture !== "none" && (
              <select className="select" aria-label="Resolução da textura" value={textureSize} onChange={(e) => setTextureSize(Number(e.target.value))} style={{ width: 160 }}>
                {[1024, 2048, 4096].map((v) => (
                  <option key={v} value={v}>{`${v} px`}</option>
                ))}
              </select>
            )}
            <span className="hint">Com textura, o GLB e o OBJ levam a imagem da textura. O STL e o 3MF saem só com a forma.</span>
          </div>
          <Toggle checked={removeBg} onChange={setRemoveBg}>
            Remover o fundo das imagens
          </Toggle>
        </section>
      </div>

      {list && (
        <section className="card" style={{ marginTop: 16 }}>
          <div className="card-pad row-gap" style={{ borderBottom: "1px solid var(--color-border)" }}>
            <div>
              <h2 style={{ fontSize: 17 }}>{`${list.items.length} ${list.items.length === 1 ? "modelo" : "modelos"} para gerar`}</h2>
              <span className="small muted">
                {multiItems ? `${multiItems} com várias vistas. ` : ""}
                {list.skipped.length ? `${list.skipped.length} arquivo(s) ignorado(s) por formato não suportado.` : ""}
              </span>
            </div>
            <div style={{ marginLeft: "auto" }} className="row-gap">
              {!running && (
                <button type="button" className="btn btn-primary btn-lg" disabled={!list.items.length || !formats.length || submitting || textBlocked} onClick={start}>
                  {submitting ? "Enviando…" : `Gerar ${list.items.length} ${list.items.length === 1 ? "modelo" : "modelos"}`}
                </button>
              )}
              {running && desktop && (
                <button type="button" className="btn btn-secondary" onClick={() => bridge()!.show_in_folder(running.export_dir)}>
                  <Icon name="folder" />
                  Abrir pasta de saída
                </button>
              )}
            </div>
          </div>
          {running && (
            <div className="card-pad stack" style={{ borderBottom: "1px solid var(--color-border)" }}>
              <div className="row-gap">
                <strong className="num">{`${done} de ${running.job_ids.length} prontos`}</strong>
                {failed > 0 && <span className="badge err">{`${failed} com erro`}</span>}
                {finished && <span className="badge ok">Lote concluído</span>}
                <span className="small muted" style={{ marginLeft: "auto" }}>
                  {running.export_dir}
                </span>
              </div>
              <Progress value={(done + failed) / running.job_ids.length} />
            </div>
          )}
          <table className="table">
            <thead>
              <tr>
                <th style={{ width: 60 }}>
                  <span className="sr-only">Miniatura</span>
                </th>
                <th>Nome</th>
                <th>{source === "text" ? "Entrada" : "Vistas"}</th>
                <th>{source === "text" ? "Descrição" : "Origem"}</th>
                <th style={{ width: 150 }}>{running ? "Situação" : ""}</th>
              </tr>
            </thead>
            <tbody>
              {list.items.map((item, i) => {
                const job = running ? jobs[running.job_ids[i]] : undefined;
                return (
                  <tr key={`${item.name}-${i}`}>
                    <td>{item.thumb_url ? <img className="thumb-s checker" src={item.thumb_url} alt="" /> : null}</td>
                    <td style={{ fontWeight: 600 }}>{item.name}</td>
                    <td className="small muted">
                      {item.prompt
                        ? "Texto"
                        : Object.keys(item.views)
                            .map((v) => VIEW_LABELS[v as keyof typeof VIEW_LABELS] ?? v)
                            .join(", ")}
                    </td>
                    <td className="small muted" style={{ maxWidth: 320, overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }} title={item.source}>
                      {item.source}
                    </td>
                    <td>
                      {!running && (
                        <button
                          type="button"
                          className="btn btn-ghost btn-icon"
                          aria-label={`Tirar ${item.name} do lote`}
                          onClick={() =>
                            source === "text"
                              ? setPromptText(
                                  list.items
                                    .filter((_, j) => j !== i)
                                    .map((x) => x.prompt)
                                    .join("\n"),
                                )
                              : setScan({ ...list, items: list.items.filter((_, j) => j !== i) })
                          }
                        >
                          <Icon name="x" />
                        </button>
                      )}
                      {job && (
                        <button type="button" className={`badge ${statusClass(job.status)}`} style={{ border: 0, cursor: "pointer" }} onClick={() => openJob(job.id)} title="Abrir no visualizador">
                          {STATUS_LABELS[job.status]}
                          {["running", "processing"].includes(job.status) ? ` ${Math.round(job.progress * 100)}%` : ""}
                        </button>
                      )}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
          {list.skipped.length > 0 && (
            <details className="advanced card-pad">
              <summary>Arquivos ignorados</summary>
              <ul className="small muted" style={{ margin: 0 }}>
                {list.skipped.map((s) => (
                  <li key={s}>{s}</li>
                ))}
              </ul>
            </details>
          )}
        </section>
      )}
    </div>
  );
}
