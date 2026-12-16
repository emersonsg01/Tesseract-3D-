import { useEffect, useMemo, useState } from "react";
import { api, ApiError, bridge, type Engine, type Job, type MeshType, type ParamSpec, type PrintReport, type TextureKind, type View } from "../api";
import { DEFAULT_POST, draftViews, TEXTURE_KEYS, useDraft, type InputMode, type ViewMode } from "../draft";
import { useStore } from "../store";
import { DEVICE_LABELS, fmt, fmt1, isTextEngine, MESH_HINTS, MESH_LABELS, pickImageModel, seconds, TEXTURE_HINTS, TEXTURE_LABELS, VIEW_LABELS, VIEWS } from "../util";
import { Viewer } from "../components/Viewer";
import { DropZone, Icon, Progress, RangeField, Segmented, Toggle } from "../components/ui";

const errText = (e: unknown) => (e instanceof ApiError || e instanceof Error ? e.message : "Algo deu errado.");
const ACTIVE = new Set(["queued", "running", "processing"]);
const IMAGE_ACCEPT = "image/png,image/jpeg,image/webp,image/bmp";
const PAINT_MODEL = "hunyuan3d-paint";
const PROMPT_MIN = 3;
const PROMPT_MAX = 1000;

function ModelsLink({ children }: { children: string }) {
  const go = useStore((s) => s.go);
  return (
    <a href="#modelos" onClick={(ev) => { ev.preventDefault(); go("models"); }}>
      {children}
    </a>
  );
}

// ---------- imagens ----------

function ImageSlot({ view, label, big }: { view: View; label: string; big?: boolean }) {
  const image = useDraft((s) => s.images[view]);
  const setImage = useDraft((s) => s.setImage);
  const toast = useStore((s) => s.toast);
  const [busy, setBusy] = useState(false);

  async function put(file: File) {
    setBusy(true);
    try {
      setImage(view, await api.upload(file));
    } catch (e) {
      toast(errText(e), { kind: "err" });
    } finally {
      setBusy(false);
    }
  }

  return (
    <DropZone
      label={image ? `Trocar imagem: ${label}` : `Adicionar imagem: ${label}`}
      accept={IMAGE_ACCEPT}
      onFiles={(f) => put(f[0])}
      className={image ? "filled checker" : ""}
    >
      {image ? (
        <>
          <img src={image.url} alt={`${label}: ${image.name}`} style={{ aspectRatio: big ? "1" : undefined }} />
          <span className="tag">{label}</span>
          <button
            type="button"
            className="remove"
            aria-label={`Remover imagem: ${label}`}
            onClick={(e) => {
              e.stopPropagation();
              setImage(view, null);
            }}
          >
            <Icon name="x" />
          </button>
        </>
      ) : (
        <div>
          <Icon name="upload" />
          <div>
            <strong>{busy ? "Enviando…" : big ? "Solte uma imagem" : label}</strong>
          </div>
          {big && <div className="small">ou clique para escolher (PNG, JPG ou WEBP)</div>}
        </div>
      )}
    </DropZone>
  );
}

function SheetInput() {
  const { sheet, sheetViews, set } = useDraft();
  const toast = useStore((s) => s.toast);
  const [busy, setBusy] = useState(false);
  const [cols, setCols] = useState(4);
  const [rows, setRows] = useState(1);

  async function split(uploadId: string, mode: "auto" | "grid") {
    setBusy(true);
    try {
      set({ sheetViews: await api.splitSheet(uploadId, mode, mode === "grid" ? cols : undefined, rows) });
    } catch (e) {
      set({ sheetViews: [] });
      toast(errText(e), { kind: "err" });
    } finally {
      setBusy(false);
    }
  }

  async function put(file: File) {
    setBusy(true);
    try {
      const up = await api.upload(file);
      set({ sheet: up, sheetViews: [] });
      await split(up.id, "auto");
    } catch (e) {
      toast(errText(e), { kind: "err" });
      setBusy(false);
    }
  }

  const labels = sheetViews.map((v) => v.label).filter((l) => l !== "ignore");
  const duplicated = labels.length !== new Set(labels).size;

  return (
    <div className="stack">
      <DropZone label="Adicionar folha de vistas" accept={IMAGE_ACCEPT} onFiles={(f) => put(f[0])} className={sheet ? "filled checker" : ""}>
        {sheet ? (
          <img src={sheet.url} alt={`Folha de vistas: ${sheet.name}`} />
        ) : (
          <div>
            <Icon name="upload" />
            <div>
              <strong>{busy ? "Enviando…" : "Solte a folha de vistas"}</strong>
            </div>
            <div className="small">Uma imagem com frente, lados e costas lado a lado.</div>
          </div>
        )}
      </DropZone>
      {sheet && (
        <>
          {sheetViews.length > 0 && (
            <div className="views-grid">
              {sheetViews.map((v, i) => (
                <div key={v.upload_id} className="stack" style={{ gap: 6 }}>
                  <div className="drop filled checker" style={{ minHeight: 96, cursor: "default" }}>
                    <img src={v.url} alt={`Vista ${i + 1}`} />
                  </div>
                  <select
                    className="select"
                    aria-label={`O que é a vista ${i + 1}`}
                    value={v.label}
                    onChange={(e) =>
                      set({
                        sheetViews: sheetViews.map((x, j) => (j === i ? { ...x, label: e.target.value as View | "ignore" } : x)),
                      })
                    }
                  >
                    {VIEWS.map((view) => (
                      <option key={view} value={view}>
                        {VIEW_LABELS[view]}
                      </option>
                    ))}
                    <option value="ignore">Ignorar</option>
                  </select>
                </div>
              ))}
            </div>
          )}
          {duplicated && <div className="callout warn">Duas vistas têm o mesmo nome. Só a última será usada.</div>}
          <details className="advanced">
            <summary>Separou errado? Dividir em grade</summary>
            <div className="row-gap">
              <label className="field" style={{ width: 90 }}>
                <span className="field-label">Colunas</span>
                <input className="input" type="number" min={1} max={8} value={cols} onChange={(e) => setCols(Number(e.target.value))} />
              </label>
              <label className="field" style={{ width: 90 }}>
                <span className="field-label">Linhas</span>
                <input className="input" type="number" min={1} max={8} value={rows} onChange={(e) => setRows(Number(e.target.value))} />
              </label>
              <button type="button" className="btn btn-secondary" style={{ alignSelf: "end" }} disabled={busy} onClick={() => split(sheet.id, "grid")}>
                Dividir
              </button>
            </div>
          </details>
        </>
      )}
    </div>
  );
}

function TextInput() {
  const { prompt, promptImage, engineId, set } = useDraft();
  const model = useStore((s) => pickImageModel(s.engines));
  const engine = useStore((s) => s.engines.find((e) => e.id === engineId) ?? null);
  const activity = useStore((s) => s.activity.image);
  const toast = useStore((s) => s.toast);
  const [busy, setBusy] = useState(false);
  const length = prompt.trim().length;
  const ready = !!model?.status.installed;
  const direct = isTextEngine(engine);

  async function make() {
    setBusy(true);
    useStore.setState((s) => ({ activity: { ...s.activity, image: { progress: 0, message: "Preparando" } } }));
    try {
      set({ promptImage: await api.generateImage(prompt.trim(), -1, model?.id) });
    } catch (e) {
      toast(errText(e), { kind: "err" });
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="stack">
      <label className="field">
        <span className="field-label">Descrição do objeto</span>
        <textarea
          className="textarea"
          rows={4}
          maxLength={PROMPT_MAX}
          value={prompt}
          placeholder={direct ? "A dark wooden chair with a green leather seat" : "Uma cadeira de madeira escura com assento de couro verde"}
          onChange={(e) => set({ prompt: e.target.value })}
        />
        <span className="hint">
          {direct ? engine?.prompt_hint || "Um objeto só." : "Um objeto só, inteiro, de frente e sobre fundo liso. Português ou inglês."}
        </span>
      </label>
      {direct && (
        <p className="small muted" style={{ margin: 0 }}>
          O {engine?.name} cria o modelo direto do texto, sem imagem. Para ver uma imagem antes, escolha um motor de imagem.
        </p>
      )}
      {!direct && model && !ready && (
        <div className="callout warn">
          Para criar imagens a partir do texto, baixe o {model.name}. <ModelsLink>Baixar na tela Modelos</ModelsLink>
        </div>
      )}
      {!direct && promptImage && (
        <div className="drop filled checker" style={{ cursor: "default" }}>
          <img src={promptImage.url} alt={`Imagem criada a partir do texto: ${promptImage.prompt ?? prompt}`} style={{ aspectRatio: "1" }} />
          <span className="tag">Frente</span>
        </div>
      )}
      {!direct && (
        <button type="button" className="btn btn-secondary" disabled={!ready || busy || length < PROMPT_MIN} onClick={make}>
          {busy ? "Criando a imagem…" : promptImage ? "Gerar outra" : "Gerar imagem"}
        </button>
      )}
      {busy && activity && (
        <div className="stack" style={{ gap: 6 }} role="status" aria-live="polite">
          <Progress value={activity.progress} />
          <span className="small muted">{activity.message}</span>
        </div>
      )}
      {!direct && promptImage && !busy && (
        <p className="small muted" style={{ margin: 0 }}>
          Gostou? Gere o modelo 3D. Se não, ajuste o texto e gere outra imagem.
        </p>
      )}
    </div>
  );
}

function InputPanel() {
  const { inputMode, name, set } = useDraft();
  return (
    <aside className="panel panel-left" aria-label="Entrada">
      <div className="panel-scroll">
        <section className="section">
          <h2 className="section-title">Entrada</h2>
          <Segmented<InputMode>
            label="Tipo de entrada"
            layout="grid"
            value={inputMode}
            onChange={(v) => set({ inputMode: v })}
            options={[
              { value: "single", label: "Uma imagem" },
              { value: "multi", label: "Várias vistas" },
              { value: "sheet", label: "Folha" },
              { value: "text", label: "Texto" },
            ]}
          />
          {inputMode === "single" && <ImageSlot view="front" label="Frente" big />}
          {inputMode === "multi" && (
            <>
              <div className="views-grid">
                {VIEWS.map((v) => (
                  <ImageSlot key={v} view={v} label={VIEW_LABELS[v]} />
                ))}
              </div>
              <p className="small muted" style={{ margin: 0 }}>
                A frente é obrigatória. As outras vistas ajudam o motor a acertar os lados e as costas.
              </p>
            </>
          )}
          {inputMode === "sheet" && <SheetInput />}
          {inputMode === "text" && <TextInput />}
        </section>
        <section className="section">
          <label className="field">
            <span className="field-label">Nome do modelo</span>
            <input className="input" value={name} placeholder={inputMode === "text" ? "Usa o começo do texto" : "Usa o nome da imagem"} onChange={(e) => set({ name: e.target.value })} />
          </label>
        </section>
      </div>
    </aside>
  );
}

// ---------- ajustes ----------

const FACE_MIN = 200;
const FACE_MAX = 200000;
const toSlider = (faces: number) => (100 * Math.log(faces / FACE_MIN)) / Math.log(FACE_MAX / FACE_MIN);
function fromSlider(v: number) {
  const raw = FACE_MIN * Math.pow(FACE_MAX / FACE_MIN, v / 100);
  const mag = Math.pow(10, Math.floor(Math.log10(raw)) - 1);
  return Math.round(raw / mag) * mag;
}

function ParamField({ spec, value, onChange }: { spec: ParamSpec; value: unknown; onChange: (v: unknown) => void }) {
  const current = value ?? spec.default;
  if (spec.kind === "bool") {
    return (
      <Toggle checked={Boolean(current)} onChange={onChange}>
        {spec.label}
      </Toggle>
    );
  }
  if (spec.kind === "choice") {
    return (
      <label className="field">
        <span className="field-label">{spec.label}</span>
        <select
          className="select"
          value={String(current)}
          onChange={(e) => {
            const raw = e.target.value;
            onChange(typeof spec.default === "number" ? Number(raw) : raw);
          }}
        >
          {spec.choices.map((c) => (
            <option key={String(c)} value={String(c)}>
              {String(c)}
            </option>
          ))}
        </select>
        {spec.help && <span className="hint">{spec.help}</span>}
      </label>
    );
  }
  if (spec.key === "seed") {
    return (
      <label className="field">
        <span className="field-label">{spec.label}</span>
        <div className="row-gap" style={{ flexWrap: "nowrap" }}>
          <input
            className="input num"
            type="number"
            min={-1}
            value={Number(current)}
            onChange={(e) => onChange(e.target.value === "" ? -1 : Number(e.target.value))}
          />
          <button type="button" className="btn btn-ghost" onClick={() => onChange(-1)} disabled={Number(current) === -1}>
            Sortear
          </button>
        </div>
        <span className="hint">{spec.help}</span>
      </label>
    );
  }
  const min = spec.min ?? 0;
  const max = spec.max ?? 100;
  return (
    <RangeField
      label={spec.label}
      value={Number(current)}
      min={min}
      max={max}
      step={spec.step ?? (spec.kind === "int" ? 1 : 0.1)}
      onChange={onChange}
      format={(v) => (spec.kind === "int" ? fmt(v) : fmt1(v))}
      hint={spec.help}
    />
  );
}

function engineFits(e: Engine, mode: InputMode, nViews: number) {
  if (mode === "text") return isTextEngine(e) || e.input_modes.includes("single");
  if (isTextEngine(e)) return false;
  if (mode === "single") return e.input_modes.includes("single");
  if (nViews > 1) return e.input_modes.includes("multi");
  return true;
}

function engineNote(e: Engine, fits: boolean): string {
  if (!fits) return isTextEngine(e) ? "Só a partir de texto." : e.input_modes.includes("multi") ? "Para várias vistas." : "Usa uma imagem só.";
  if (isTextEngine(e)) return "Forma e cor direto do texto.";
  return e.outputs_color ? "Forma e cor." : "Só a forma, sem cor.";
}

function TextureSection() {
  const d = useDraft();
  const paint = useStore((s) => s.engines.find((e) => e.id === PAINT_MODEL) ?? null);
  const engine = useStore((s) => s.engines.find((e) => e.id === d.engineId) ?? null);
  const post = d.post;
  const texture: TextureKind = post.texture ?? "none";
  const paintReady = !!paint?.status.installed;
  const noPhoto = isTextEngine(engine); // o motor cria direto do texto: não há foto para projetar ou pintar
  const setPost = (patch: Partial<typeof post>) => d.set({ post: { ...post, ...patch } });

  useEffect(() => {
    if (noPhoto && texture !== "none") setPost({ texture: "none" });
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [noPhoto]);

  // a pintura foi escolhida e o modelo sumiu (apagado na tela Modelos): volta para a projeção
  useEffect(() => {
    if (texture === "paint" && paint && !paintReady) setPost({ texture: "projection" });
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [paintReady]);

  return (
    <section className="section">
      <h2 className="section-title">Textura</h2>
      <div className="option-list" role="radiogroup" aria-label="Textura">
        {(Object.keys(TEXTURE_LABELS) as TextureKind[]).map((t) => {
          const needsPhoto = noPhoto && t !== "none";
          const blocked = needsPhoto || (t === "paint" && !paintReady);
          return (
            <button
              key={t}
              type="button"
              role="radio"
              className="option"
              aria-checked={texture === t}
              disabled={blocked}
              onClick={() => setPost({ texture: t })}
            >
              <span className="radio" />
              <span className="title">
                {TEXTURE_LABELS[t]}
                {needsPhoto ? <span className="badge">Precisa de foto</span> : blocked && <span className="badge warn">Não baixado</span>}
              </span>
              <span className="desc">{TEXTURE_HINTS[t]}</span>
            </button>
          );
        })}
      </div>
      {noPhoto && (
        <p className="small muted" style={{ margin: 0 }}>
          O {engine?.name} já cria o modelo com cor. A projeção e a pintura por IA usam uma foto, que esse motor não tem.
        </p>
      )}
      {!noPhoto && paint && !paintReady && (
        <p className="small muted" style={{ margin: 0 }}>
          A pintura por IA precisa do {paint.name}. <ModelsLink>Baixar na tela Modelos</ModelsLink>
        </p>
      )}
      {texture !== "none" && (
        <>
          <div className="field">
            <span className="field-label">Resolução da textura</span>
            <Segmented<string>
              label="Resolução da textura"
              value={String(post.texture_size ?? 2048)}
              onChange={(v) => setPost({ texture_size: Number(v) })}
              options={["1024", "2048", "4096"].map((v) => ({ value: v, label: `${v} px` }))}
            />
          </div>
          {texture === "paint" && (
            <Toggle checked={post.delight ?? true} onChange={(v) => setPost({ delight: v })}>
              Tirar luz e sombra da foto
            </Toggle>
          )}
          {(post.mesh_type === "voxel" || post.mesh_type === "stylized") && (
            <p className="small muted" style={{ margin: 0 }}>
              Em {MESH_LABELS[post.mesh_type].toLowerCase()}, a cor da textura vai para os vértices, sem imagem separada.
            </p>
          )}
        </>
      )}
    </section>
  );
}

function SettingsPanel({ job }: { job: Job | null }) {
  const allModels = useStore((s) => s.engines);
  const engines = useMemo(() => allModels.filter((e) => e.kind === "shape"), [allModels]);
  const presets = useStore((s) => s.presets);
  const system = useStore((s) => s.system);
  const go = useStore((s) => s.go);
  const toast = useStore((s) => s.toast);
  const upsertJob = useStore((s) => s.upsertJob);
  const openJob = useStore((s) => s.openJob);
  const d = useDraft();
  const views = draftViews(d);
  const nViews = Object.keys(views).length;
  const engine = engines.find((e) => e.id === d.engineId) ?? null;
  const [submitting, setSubmitting] = useState(false);
  const [applying, setApplying] = useState(false);
  const [applied, setApplied] = useState<string>("");

  // escolhe um motor que sirva para a entrada atual
  useEffect(() => {
    if (!engines.length) return;
    if (engine && engineFits(engine, d.inputMode, nViews) && engine.status.installed) return;
    const fits = engines.filter((e) => engineFits(e, d.inputMode, nViews));
    const pick = fits.find((e) => e.status.installed) ?? fits[0] ?? null;
    if (pick && pick.id !== d.engineId) d.set({ engineId: pick.id });
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [engines, d.inputMode, nViews]);

  // aplica a predefinição (parâmetros do motor e, se mudou o estilo, o tipo de malha)
  useEffect(() => {
    if (!engine) return;
    const key = `${d.presetId}|${engine.id}`;
    if (key === applied) return;
    const presetChanged = !applied || applied.split("|")[0] !== String(d.presetId);
    setApplied(key);
    if (!d.presetId) {
      d.set({ params: Object.fromEntries(engine.params.map((p) => [p.key, p.default])) });
      return;
    }
    api
      .presetSettings(d.presetId, engine.id)
      .then((s) => {
        if (!presetChanged) return d.set({ params: s.params });
        const keep = Object.fromEntries(TEXTURE_KEYS.map((k) => [k, useDraft.getState().post[k]]));
        d.set({ params: s.params, post: { ...DEFAULT_POST, ...s.postprocess, ...keep } });
      })
      .catch((e) => toast(errText(e), { kind: "err" }));
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [engine?.id, d.presetId]);

  const gpu = system?.gpus[0];
  const devices = (["auto", "gpu", "hybrid", "cpu"] as const).map((v) => ({
    value: v,
    label: DEVICE_LABELS[v],
    disabled: v !== "auto" && !!engine && !engine.devices.includes(v),
    title: v === "hybrid" ? "Usa a placa de vídeo e guarda partes do modelo na memória RAM" : undefined,
  }));

  const running = !!job && ACTIVE.has(job.status);
  const direct = d.inputMode === "text" && isTextEngine(engine);
  const missing = direct
    ? d.prompt.trim().length < PROMPT_MIN ? "Escreva uma descrição do objeto." : !engine?.status.installed ? `O ${engine?.name} ainda não foi baixado.` : null
    : nViews === 0
      ? d.inputMode === "text" ? "Escreva uma descrição e gere a imagem." : "Adicione uma imagem para começar."
      : !engine ? "Nenhum motor disponível." : !engine.status.installed ? `O ${engine.name} ainda não foi baixado.` : null;

  async function generate() {
    if (!engine) return;
    setSubmitting(true);
    try {
      const firstName = d.inputMode === "text"
        ? d.prompt.trim().slice(0, 60) || "modelo"
        : d.images.front?.name ?? Object.values(d.images)[0]?.name ?? d.sheet?.name ?? "modelo";
      const created = await api.createJob({
        images: direct ? {} : views,
        prompt: direct ? d.prompt.trim() : undefined,
        engine: engine.id,
        preset: d.presetId,
        device: d.device,
        params: d.params,
        remove_bg: d.removeBg,
        postprocess: d.post,
        name: d.name.trim() || firstName,
      });
      upsertJob(created);
      openJob(created.id);
    } catch (e) {
      toast(errText(e), { kind: "err" });
    } finally {
      setSubmitting(false);
    }
  }

  async function applyToModel() {
    if (!job) return;
    setApplying(true);
    try {
      await api.addVariant(job.id, d.post);
      upsertJob(await api.job(job.id));
    } catch (e) {
      toast(errText(e), { kind: "err" });
    } finally {
      setApplying(false);
    }
  }

  const post = d.post;
  const setPost = (patch: Partial<typeof post>) => d.set({ post: { ...post, ...patch } });
  const textureActivity = useStore((s) => (job ? s.activity[`texture:${job.id}`] : undefined));
  const applyingText = post.texture && post.texture !== "none" && textureActivity ? textureActivity.message : "Refazendo a malha…";
  const basic = engine?.params.filter((p) => !p.advanced) ?? [];
  const advanced = engine?.params.filter((p) => p.advanced) ?? [];
  const setParam = (key: string, value: unknown) => d.set({ params: { ...d.params, [key]: value } });

  return (
    <aside className="panel panel-right" aria-label="Ajustes">
      <div className="panel-scroll">
        <section className="section">
          <h2 className="section-title">Motor</h2>
          <div className="option-list" role="radiogroup" aria-label="Motor">
            {engines.map((e) => {
              const fits = engineFits(e, d.inputMode, nViews);
              return (
                <button
                  key={e.id}
                  type="button"
                  role="radio"
                  className="option"
                  aria-checked={d.engineId === e.id}
                  disabled={!fits}
                  onClick={() => d.set({ engineId: e.id })}
                >
                  <span className="radio" />
                  <span className="title">
                    {e.name}
                    {!e.status.installed && <span className="badge warn">Não baixado</span>}
                  </span>
                  <span className="desc">{engineNote(e, fits)}</span>
                </button>
              );
            })}
          </div>
          {engine && !engine.status.installed && (
            <div className="callout warn">
              O {engine.name} ainda não está no seu computador.{" "}
              <a href="#modelos" onClick={(ev) => { ev.preventDefault(); go("models"); }}>
                Baixar na tela Modelos
              </a>
            </div>
          )}
        </section>

        <section className="section">
          <h2 className="section-title">Estilo</h2>
          <select className="select" aria-label="Estilo" value={d.presetId ?? ""} onChange={(e) => d.set({ presetId: e.target.value || null })}>
            {presets.map((p) => (
              <option key={p.id} value={p.id}>
                {p.label}
              </option>
            ))}
            <option value="">Personalizado</option>
          </select>
          <p className="small muted" style={{ margin: 0 }}>
            {presets.find((p) => p.id === d.presetId)?.description ?? "Os ajustes abaixo valem como estão."}
          </p>
        </section>

        <section className="section">
          <h2 className="section-title">Tipo de malha</h2>
          <Segmented<MeshType>
            label="Tipo de malha"
            value={post.mesh_type}
            onChange={(v) => setPost({ mesh_type: v })}
            options={(Object.keys(MESH_LABELS) as MeshType[]).map((m) => ({ value: m, label: MESH_LABELS[m] }))}
          />
          <p className="small muted" style={{ margin: 0 }}>
            {MESH_HINTS[post.mesh_type]}
          </p>
          {(post.mesh_type === "lowpoly" || post.mesh_type === "quads" || post.mesh_type === "stylized") && (
            <RangeField
              label="Faces"
              value={toSlider(post.target_faces ?? 20000)}
              min={0}
              max={100}
              step={0.5}
              onChange={(v) => setPost({ target_faces: fromSlider(v) })}
              format={() => fmt(post.target_faces ?? 20000)}
            />
          )}
          {post.mesh_type === "voxel" && (
            <RangeField
              label="Cubos na maior medida"
              value={post.voxel_resolution ?? 40}
              min={8}
              max={128}
              onChange={(v) => setPost({ voxel_resolution: v })}
            />
          )}
          {post.mesh_type === "stylized" && (
            <RangeField label="Cores" value={post.palette_size ?? 10} min={2} max={32} onChange={(v) => setPost({ palette_size: v })} />
          )}
        </section>

        <TextureSection />

        {job?.status === "done" && (
          <section className="section">
            <button type="button" className="btn btn-secondary" disabled={applying} onClick={applyToModel}>
              {applying ? applyingText : "Aplicar ao modelo aberto"}
            </button>
            <span className="small muted">Refaz a malha e a textura do modelo aberto como uma nova variante.</span>
          </section>
        )}

        <section className="section">
          <h2 className="section-title">Processar com</h2>
          <Segmented value={d.device} onChange={(v) => d.set({ device: v })} options={devices} label="Processar com" />
          {gpu && engine && (
            <p className="small muted" style={{ margin: 0 }}>
              {`${gpu.name}: ${fmt1(gpu.vram_free_gb)} GB livres de ${fmt1(gpu.vram_total_gb)} GB. Este motor pede ${fmt1(engine.min_vram_gb)} GB.`}
            </p>
          )}
          {!gpu && (
            <p className="small muted" style={{ margin: 0 }}>
              Nenhuma placa NVIDIA encontrada. A geração vai usar o processador e pode demorar vários minutos.
            </p>
          )}
        </section>

        <section className="section">
          <Toggle checked={d.removeBg} onChange={(v) => d.set({ removeBg: v })}>
            Remover o fundo da imagem
          </Toggle>
        </section>

        {engine && (
          <details className="advanced">
            <summary>Ajustes avançados</summary>
            <div className="stack" style={{ gap: 16 }}>
              {[...basic, ...advanced].map((p) => (
                <ParamField key={p.key} spec={p} value={d.params[p.key]} onChange={(v) => setParam(p.key, v)} />
              ))}
              <Toggle checked={post.remove_floaters ?? true} onChange={(v) => setPost({ remove_floaters: v })}>
                Remover pedaços soltos
              </Toggle>
            </div>
          </details>
        )}
      </div>
      <div className="panel-foot">
        <button type="button" className="btn btn-primary btn-lg btn-block" disabled={!!missing || submitting} onClick={generate}>
          {submitting ? "Enviando…" : running ? "Gerar outro" : "Gerar modelo 3D"}
        </button>
        {missing && <span className="small muted">{missing}</span>}
      </div>
    </aside>
  );
}

// ---------- palco ----------

function useNow(active: boolean) {
  const [now, setNow] = useState(Date.now() / 1000);
  useEffect(() => {
    if (!active) return;
    const t = setInterval(() => setNow(Date.now() / 1000), 1000);
    return () => clearInterval(t);
  }, [active]);
  return now;
}

function TitleBlock({ job, variantIndex }: { job: Job; variantIndex: number }) {
  const engines = useStore((s) => s.engines);
  const v = job.variants[variantIndex];
  if (!v) return null;
  const total = job.timings.total ?? Object.values(job.timings).reduce((a, b) => a + b, 0);
  const engineName = engines.find((e) => e.id === job.spec.engine)?.name ?? job.spec.engine;
  const s = v.stats;
  const mix = s.quads && s.triangles ? `${fmt(s.quads)} quads e ${fmt(s.triangles)} triângulos` : s.quads ? "Só quads" : "Só triângulos";
  const device = job.device_used ? DEVICE_LABELS[job.device_used as keyof typeof DEVICE_LABELS] ?? job.device_used : null;
  const texture = s.texture && s.texture !== "none" ? s.texture : null;
  return (
    <div className={`titleblock${texture ? " has-texture" : ""}`} aria-label="Ficha do modelo">
      <div className="tb-cell tb-name">
        <span className="l">Modelo</span>
        <span className="v">{job.name}</span>
      </div>
      <div className="tb-cell tb-big">
        <span className="l">Faces</span>
        <span className="v display num">{fmt(s.faces)}</span>
        {s.preview_faces ? <span className="s">Na tela: prévia com {fmt(s.preview_faces)}</span> : null}
      </div>
      <div className="tb-cell">
        <span className="l">Vértices</span>
        <span className="v num">{fmt(s.vertices)}</span>
      </div>
      <div className="tb-cell">
        <span className="l">Malha</span>
        <span className="v">{MESH_LABELS[s.mesh_type]}</span>
        <span className="s">{mix}</span>
      </div>
      <div className="tb-cell tb-wide">
        <span className="l">Motor</span>
        <span className="v">{engineName}</span>
      </div>
      <div className="tb-cell">
        <span className="l">Tempo</span>
        <span className="v num">{total ? seconds(total) : "—"}</span>
        {device && <span className="s">{device}</span>}
      </div>
      {texture && (
        <div className="tb-cell tb-texture">
          <span className="l">Textura</span>
          <span className="v num">{s.has_texture && s.texture_size ? `${s.texture_size} px` : "Cor nos vértices"}</span>
          <span className="s">{TEXTURE_LABELS[texture]}</span>
        </div>
      )}
    </div>
  );
}

function ExportBar({ job, variantId }: { job: Job; variantId: string }) {
  const { exportFormat, printHeight, set } = useDraft();
  const toast = useStore((s) => s.toast);
  const [busy, setBusy] = useState(false);
  const [report, setReport] = useState<PrintReport | null>(null);
  const forPrint = exportFormat === "stl" || exportFormat === "3mf";

  useEffect(() => setReport(null), [variantId, printHeight]);

  async function save() {
    const b = bridge();
    const height = forPrint ? printHeight : undefined;
    if (!b) {
      const a = document.createElement("a");
      a.href = api.exportUrl(job.id, variantId, exportFormat, height);
      a.download = "";
      a.click();
      return;
    }
    const path = await b.save_file(`${job.name}.${exportFormat}`, exportFormat);
    if (!path) return;
    setBusy(true);
    try {
      const { files } = await api.saveVariant(job.id, variantId, path, exportFormat, height);
      toast(`Salvo em ${files[0]}`, { action: { label: "Mostrar na pasta", run: () => void b.show_in_folder(files[0]) } });
    } catch (e) {
      toast(errText(e), { kind: "err" });
    } finally {
      setBusy(false);
    }
  }

  async function check() {
    setBusy(true);
    try {
      setReport(await api.printCheck(job.id, variantId, printHeight));
    } catch (e) {
      toast(errText(e), { kind: "err" });
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="export">
      {report && (
        <span className="print-report" role="status">
          <span className={`badge ${report.watertight ? "ok" : "warn"}`}>
            <Icon name={report.watertight ? "check" : "x"} />
            {report.watertight ? (report.repaired ? "Fechado após reparo" : "Fechado") : "Tem furos"}
          </span>
          <span className="num">{report.size_mm.map((n) => fmt1(n)).join(" × ")} mm</span>
          {report.volume_cm3 !== null && <span className="num">{fmt1(report.volume_cm3)} cm³</span>}
        </span>
      )}
      <select className="select" aria-label="Formato do arquivo" value={exportFormat} onChange={(e) => set({ exportFormat: e.target.value })}>
        <option value="glb">GLB (jogos e web)</option>
        <option value="obj">OBJ</option>
        <option value="ply">PLY</option>
        <option value="stl">STL (impressão)</option>
        <option value="3mf">3MF (impressão)</option>
      </select>
      {forPrint && (
        <label className="row-gap" style={{ flexWrap: "nowrap" }}>
          <span className="small muted">Altura</span>
          <input
            className="input num"
            type="number"
            min={1}
            max={2000}
            value={printHeight}
            aria-label="Altura de impressão em milímetros"
            onChange={(e) => set({ printHeight: Math.max(1, Number(e.target.value) || 100) })}
          />
          <span className="small muted">mm</span>
        </label>
      )}
      {forPrint && (
        <button type="button" className="btn btn-ghost" disabled={busy} onClick={check}>
          Verificar impressão
        </button>
      )}
      <button type="button" className="btn btn-secondary" disabled={busy} onClick={save}>
        <Icon name="download" />
        Salvar arquivo
      </button>
    </div>
  );
}

function Stage({ job }: { job: Job | null }) {
  const currentVariantId = useStore((s) => s.currentVariantId);
  const selectVariant = useStore((s) => s.selectVariant);
  const toast = useStore((s) => s.toast);
  const upsertJob = useStore((s) => s.upsertJob);
  const { viewMode, set, setImage, inputMode, images } = useDraft();
  const [frame, setFrame] = useState(0);
  const [modelState, setModelState] = useState<{ loading: boolean; error: string | null }>({ loading: false, error: null });
  const [dropOver, setDropOver] = useState(false);
  const running = !!job && ACTIVE.has(job.status);
  const now = useNow(running);

  const index = useMemo(() => {
    if (!job || !job.variants.length) return -1;
    const i = job.variants.findIndex((v) => v.id === currentVariantId);
    return i >= 0 ? i : job.variants.length - 1;
  }, [job, currentVariantId]);
  const variant = index >= 0 ? job!.variants[index] : null;

  async function dropImage(files: File[]) {
    const file = files.find((f) => f.type.startsWith("image/"));
    if (!file) return;
    try {
      const up = await api.upload(file);
      if (inputMode !== "single" && Object.keys(images).length) set({ inputMode: "multi" });
      else set({ inputMode: "single" });
      setImage("front", up);
    } catch (e) {
      toast(errText(e), { kind: "err" });
    }
  }

  async function removeVariant(id: string) {
    if (!job) return;
    try {
      await api.deleteVariant(job.id, id);
      upsertJob(await api.job(job.id));
    } catch (e) {
      toast(errText(e), { kind: "err" });
    }
  }

  return (
    <div className="stage">
      <div
        className={`viewport ${dropOver ? "drop-over" : ""}`}
        onDragOver={(e) => {
          e.preventDefault();
          setDropOver(true);
        }}
        onDragLeave={() => setDropOver(false)}
        onDrop={(e) => {
          e.preventDefault();
          setDropOver(false);
          void dropImage(Array.from(e.dataTransfer.files));
        }}
      >
        <Viewer
          previewUrl={variant?.files.preview ?? null}
          edgesUrl={variant?.files.edges ?? null}
          meshType={variant?.postprocess.mesh_type ?? null}
          mode={viewMode}
          frameKey={`${job?.id ?? "vazio"}:${frame}`}
          onState={setModelState}
        />

        {!job && (
          <div className="vp-empty">
            <h2>Da imagem ao modelo 3D</h2>
            <p>Solte aqui a foto de um objeto, personagem ou peça. Tudo roda no seu computador, sem limite de uso.</p>
          </div>
        )}

        {job && running && (
          <div className="vp-progress" role="status" aria-live="polite">
            <div className="row">
              <span className="msg">{job.message}</span>
              <span className="num small muted">{Math.round(job.progress * 100)}%</span>
            </div>
            <Progress value={job.progress} />
            <div className="row">
              <span className="small muted num">
                {job.started_at ? `${seconds(Math.max(0, now - job.started_at))} de geração` : "Aguardando a vez na fila"}
              </span>
              <button
                type="button"
                className="btn btn-ghost"
                style={{ marginLeft: "auto", height: 30 }}
                onClick={() => api.cancelJob(job.id).catch((e) => toast(errText(e), { kind: "err" }))}
              >
                Cancelar
              </button>
            </div>
          </div>
        )}

        {job && (job.status === "error" || job.status === "interrupted" || job.status === "cancelled") && !variant && (
          <div className="vp-error callout err" role="alert">
            {job.status === "error" ? job.error ?? "A geração falhou." : job.status === "cancelled" ? "Geração cancelada." : "A geração foi interrompida quando o programa fechou."}
          </div>
        )}

        {variant && job?.warning && !modelState.error && (
          <div className="vp-warning callout warn" role="status">
            {job.warning}
          </div>
        )}

        {modelState.loading && <div className="vp-loading small muted">Abrindo o modelo…</div>}
        {modelState.error && <div className="vp-error callout err">{modelState.error}</div>}

        {variant && (
          <>
            <div className="vp-tools">
              <Segmented<ViewMode>
                label="Modo de visualização"
                value={viewMode}
                onChange={(v) => set({ viewMode: v })}
                options={[
                  { value: "color", label: "Cor" },
                  { value: "solid", label: "Sólido" },
                  { value: "wire", label: "Arame" },
                ]}
              />
              <button type="button" className="btn btn-ghost btn-icon" title="Enquadrar o modelo" aria-label="Enquadrar o modelo" onClick={() => setFrame((n) => n + 1)}>
                <Icon name="frame" />
              </button>
            </div>
            <TitleBlock job={job!} variantIndex={index} />
          </>
        )}
      </div>

      {job && variant && (
        <div className="dock">
          <div className="variants" role="group" aria-label="Variantes">
            {job.variants.map((v) => (
              <span key={v.id} className="variant-wrap">
                <button type="button" className="variant" aria-pressed={v.id === variant.id} onClick={() => selectVariant(v.id)}>
                  <span className="t">{MESH_LABELS[v.postprocess.mesh_type]}</span>
                  <span className="s">{`${fmt(v.stats.faces)} faces${v.stats.has_texture ? ", textura" : ""}`}</span>
                </button>
                {job.variants.length > 1 && v.id === variant.id && (
                  <button type="button" className="variant-remove" aria-label={`Apagar a variante ${MESH_LABELS[v.postprocess.mesh_type]}`} onClick={() => removeVariant(v.id)}>
                    <Icon name="x" />
                  </button>
                )}
              </span>
            ))}
          </div>
          <ExportBar job={job} variantId={variant.id} />
        </div>
      )}
    </div>
  );
}

export function Generate() {
  const job = useStore((s) => (s.currentJobId ? s.jobs[s.currentJobId] ?? null : null));
  return (
    <div className="studio">
      <InputPanel />
      <Stage job={job} />
      <SettingsPanel job={job} />
    </div>
  );
}
