import { useEffect, useMemo, useRef, useState } from "react";
import { api, ApiError, type AssistantSettings, type ChatEvent, type Upload } from "../api";
import { useStore } from "../store";
import { when } from "../util";
import { Icon, Segmented } from "../components/ui";

const errText = (e: unknown) => (e instanceof ApiError || e instanceof Error ? e.message : "Algo deu errado.");
const CLAUDE_MODELS = ["claude-opus-5-5", "claude-sonnet-5-5", "claude-haiku-5-5", "claude-fable-5-2"];

type Item =
  | { kind: "user"; text: string; attachments: number }
  | { kind: "assistant"; text: string }
  | { kind: "tool"; id: string; name: string; input: Record<string, unknown>; result?: { ok: boolean; text: string } }
  | { kind: "notice"; text: string }
  | { kind: "error"; text: string };

function toItems(events: ChatEvent[]): Item[] {
  const items: Item[] = [];
  const tools = new Map<string, Extract<Item, { kind: "tool" }>>();
  for (const e of events) {
    if (e.type === "user") items.push({ kind: "user", text: e.text ?? "", attachments: e.attachments?.length ?? 0 });
    else if (e.type === "text") {
      const last = items[items.length - 1];
      if (last?.kind === "assistant") last.text += `\n\n${e.text ?? ""}`;
      else items.push({ kind: "assistant", text: e.text ?? "" });
    } else if (e.type === "tool_call") {
      const item = { kind: "tool" as const, id: e.id ?? String(items.length), name: e.name ?? "", input: e.input ?? {} };
      tools.set(item.id, item);
      items.push(item);
    } else if (e.type === "tool_result") {
      const call = e.id ? tools.get(e.id) : undefined;
      if (call) call.result = { ok: e.ok ?? true, text: e.text ?? "" };
    } else if (e.type === "notice") items.push({ kind: "notice", text: e.text ?? "" });
    else if (e.type === "error") items.push({ kind: "error", text: e.text ?? "" });
  }
  return items;
}

const toolLabel = (name: string) => {
  const s = name.replace(/_/g, " ");
  return s.charAt(0).toUpperCase() + s.slice(1);
};

function ToolItem({ item }: { item: Extract<Item, { kind: "tool" }> }) {
  const jobs = useStore((s) => s.jobs);
  const openJob = useStore((s) => s.openJob);
  const jobId = useMemo(() => {
    try {
      const data = JSON.parse(item.result?.text ?? "");
      return typeof data?.id === "string" && jobs[data.id] ? (data.id as string) : null;
    } catch {
      return null;
    }
  }, [item.result, jobs]);
  const status = !item.result ? "Usando…" : item.result.ok ? "Feito" : "Falhou";
  return (
    <details className="tool">
      <summary>
        <span className={`badge ${!item.result ? "info" : item.result.ok ? "ok" : "err"}`}>{status}</span>
        <span>{toolLabel(item.name)}</span>
        {jobId && (
          <button
            type="button"
            className="btn btn-ghost"
            style={{ height: 26, marginLeft: "auto" }}
            onClick={(e) => {
              e.preventDefault();
              openJob(jobId);
            }}
          >
            Abrir modelo
          </button>
        )}
      </summary>
      <pre>{JSON.stringify(item.input, null, 2)}</pre>
      {item.result && <pre>{item.result.text}</pre>}
    </details>
  );
}

function SettingsForm({ onSaved }: { onSaved: () => void }) {
  const toast = useStore((s) => s.toast);
  const [cfg, setCfg] = useState<AssistantSettings | null>(null);
  const [key, setKey] = useState("");
  const [models, setModels] = useState<string[]>([]);
  const [saving, setSaving] = useState(false);

  useEffect(() => {
    api.assistantSettings().then(setCfg).catch((e) => toast(errText(e), { kind: "err" }));
  }, [toast]);

  if (!cfg) return null;
  const claude = cfg.provider === "anthropic";
  const set = (patch: Partial<AssistantSettings>) => setCfg({ ...cfg, ...patch });

  async function save() {
    if (!cfg) return;
    setSaving(true);
    try {
      const saved = await api.saveAssistantSettings({
        provider: cfg.provider,
        model: cfg.model.trim(),
        base_url: cfg.base_url.trim(),
        effort: cfg.effort,
        api_key: key ? key.trim() : null,
      });
      setCfg(saved);
      setKey("");
      toast("Configuração salva.");
      onSaved();
    } catch (e) {
      toast(errText(e), { kind: "err" });
    } finally {
      setSaving(false);
    }
  }

  async function loadModels() {
    try {
      setModels((await api.assistantModels()).models);
    } catch (e) {
      toast(errText(e), { kind: "err" });
    }
  }

  return (
    <div className="stack" style={{ gap: 16 }}>
      <h2 className="section-title">Modelo de IA</h2>
      <Segmented<"anthropic" | "openai">
        label="Provedor"
        value={cfg.provider}
        onChange={(v) =>
          set(
            v === "anthropic"
              ? { provider: v, model: "claude-opus-5-5", base_url: "" }
              : { provider: v, model: "", base_url: "http://localhost:11434/v1" },
          )
        }
        options={[
          { value: "anthropic", label: "Claude" },
          { value: "openai", label: "Local" },
        ]}
      />
      {!claude && (
        <label className="field">
          <span className="field-label">Endereço do servidor</span>
          <input className="input" value={cfg.base_url} onChange={(e) => set({ base_url: e.target.value })} placeholder="http://localhost:11434/v1" />
          <span className="hint">Ollama usa a porta 11434 e o LM Studio a 1234. Qualquer servidor compatível com a API da OpenAI funciona.</span>
        </label>
      )}
      <label className="field">
        <span className="field-label">Modelo</span>
        <input className="input" list="assistant-models" value={cfg.model} onChange={(e) => set({ model: e.target.value })} placeholder={claude ? "claude-opus-5-5" : "qwen3:14b"} />
        <datalist id="assistant-models">
          {(models.length ? models : claude ? CLAUDE_MODELS : []).map((m) => (
            <option key={m} value={m} />
          ))}
        </datalist>
        <button type="button" className="btn btn-ghost" style={{ justifySelf: "start", height: 30 }} onClick={loadModels}>
          Ver modelos disponíveis
        </button>
        {!claude && <span className="hint">Use um modelo que saiba chamar ferramentas (tool calling), como Qwen 3 ou Llama 3.1.</span>}
      </label>
      {claude && (
        <div className="field">
          <span className="field-label">Esforço</span>
          <Segmented
            label="Esforço"
            value={cfg.effort}
            onChange={(v) => set({ effort: v })}
            options={[
              { value: "low", label: "Baixo" },
              { value: "medium", label: "Médio" },
              { value: "high", label: "Alto" },
            ]}
          />
          <span className="hint">Mais esforço pensa mais antes de agir e gasta mais.</span>
        </div>
      )}
      <label className="field">
        <span className="field-label">{claude ? "Chave da API" : "Chave (se o servidor pedir)"}</span>
        <input
          className="input"
          type="password"
          autoComplete="off"
          value={key}
          onChange={(e) => setKey(e.target.value)}
          placeholder={cfg.has_api_key ? `Chave salva ${cfg.key_hint}` : claude ? "Opcional" : ""}
        />
        {claude && (
          <span className="hint">
            Sem chave aqui, o programa usa a entrada feita com <code>ant auth login</code> no terminal ou a variável ANTHROPIC_API_KEY.
          </span>
        )}
      </label>
      <button type="button" className="btn btn-secondary" disabled={saving} onClick={save}>
        Salvar
      </button>
      {claude && (
        <p className="small muted" style={{ margin: 0 }}>
          Se o Claude recusar um pedido, a Anthropic pode responder com outro modelo Claude automaticamente. O uso é cobrado na sua conta da Anthropic.
        </p>
      )}
    </div>
  );
}

export function Assistant() {
  const toast = useStore((s) => s.toast);
  const [list, setList] = useState<{ id: string; title: string; updated_at: number }[]>([]);
  const [convId, setConvId] = useState<string | null>(null);
  const [events, setEvents] = useState<ChatEvent[]>([]);
  const [text, setText] = useState("");
  const [attachments, setAttachments] = useState<Upload[]>([]);
  const [sending, setSending] = useState(false);
  const scroller = useRef<HTMLDivElement>(null);
  const fileInput = useRef<HTMLInputElement>(null);

  const refresh = () => api.conversations().then(setList).catch(() => undefined);
  useEffect(() => {
    void refresh();
  }, []);
  useEffect(() => {
    scroller.current?.scrollTo({ top: scroller.current.scrollHeight });
  }, [events]);

  async function open(id: string) {
    try {
      const conv = await api.conversation(id);
      setConvId(conv.id);
      setEvents(conv.display);
    } catch (e) {
      toast(errText(e), { kind: "err" });
    }
  }

  function startNew() {
    setConvId(null);
    setEvents([]);
  }

  async function remove(id: string) {
    await api.deleteConversation(id).catch(() => undefined);
    if (id === convId) startNew();
    void refresh();
  }

  async function attach(files: File[]) {
    for (const f of files) {
      try {
        const up = await api.upload(f);
        setAttachments((cur) => [...cur, up]);
      } catch (e) {
        toast(errText(e), { kind: "err" });
      }
    }
  }

  async function send() {
    const message = text.trim();
    if (!message || sending) return;
    setSending(true);
    setText("");
    const files = attachments;
    setAttachments([]);
    setEvents((cur) => [...cur, { type: "user", text: message, attachments: files.map((f) => f.path) }]);
    try {
      await api.chat({ text: message, conversation_id: convId ?? undefined, attachments: files.map((f) => f.id) }, (e) => {
        if (e.type === "conversation") {
          if (e.id !== convId) setConvId(e.id ?? null);
        } else if (e.type !== "done") setEvents((cur) => [...cur, e]);
      });
    } catch (e) {
      setEvents((cur) => [...cur, { type: "error", text: errText(e) }]);
    } finally {
      setSending(false);
      void refresh();
    }
  }

  const items = toItems(events);

  return (
    <div className="chat">
      <aside className="chat-list" aria-label="Conversas">
        <div style={{ padding: 12, borderBottom: "1px solid var(--color-border)" }}>
          <button type="button" className="btn btn-ghost btn-block" onClick={startNew}>
            <Icon name="plus" />
            Nova conversa
          </button>
        </div>
        <div className="items">
          {list.map((c) => (
            <div key={c.id} className="row-gap" style={{ flexWrap: "nowrap", gap: 2 }}>
              <button type="button" className="item" style={{ flex: 1, minWidth: 0 }} aria-current={c.id === convId} onClick={() => open(c.id)}>
                <div style={{ fontWeight: 600, overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}>{c.title || "Conversa"}</div>
                <div className="small muted">{when(c.updated_at)}</div>
              </button>
              <button type="button" className="btn btn-ghost btn-icon" style={{ border: 0, height: 30, width: 30 }} aria-label={`Apagar a conversa ${c.title}`} onClick={() => remove(c.id)}>
                <Icon name="trash" />
              </button>
            </div>
          ))}
          {!list.length && <p className="small muted" style={{ padding: "4px 10px" }}>As conversas ficam guardadas aqui.</p>}
        </div>
      </aside>

      <section className="chat-main">
        <div className="messages" ref={scroller} aria-live="polite">
          {!items.length && (
            <div className="stack" style={{ marginTop: "12vh", maxWidth: 560 }}>
              <h1 style={{ fontSize: 30, fontStretch: "122%" }}>Peça em português</h1>
              <p className="muted" style={{ margin: 0 }}>
                O assistente usa o estúdio por você: gera modelos, cria variantes, exporta e prepara para impressão. Anexe uma imagem ou indique uma pasta.
              </p>
              <div className="stack" style={{ gap: 6 }}>
                {[
                  "Gere um modelo low poly para jogo mobile a partir desta imagem e salve em GLB.",
                  "Transforme todas as imagens da pasta C:\\Projetos\\pecas em STL de 80 mm.",
                  "Quais motores estão instalados e quanto de vídeo está livre?",
                ].map((s) => (
                  <button key={s} type="button" className="btn btn-ghost" style={{ justifyContent: "flex-start", height: "auto", padding: "8px 12px", whiteSpace: "normal", textAlign: "left", fontWeight: 500 }} onClick={() => setText(s)}>
                    {s}
                  </button>
                ))}
              </div>
            </div>
          )}
          {items.map((it, i) => {
            if (it.kind === "user")
              return (
                <div key={i} className="msg user">
                  {it.text}
                  {it.attachments > 0 && <div className="small" style={{ marginTop: 4 }}>{`${it.attachments} imagem(ns) anexada(s)`}</div>}
                </div>
              );
            if (it.kind === "assistant")
              return (
                <div key={i} className="msg assistant">
                  {it.text}
                </div>
              );
            if (it.kind === "tool") return <ToolItem key={i} item={it} />;
            if (it.kind === "notice")
              return (
                <div key={i} className="msg notice">
                  {it.text}
                </div>
              );
            return (
              <div key={i} className="callout err" style={{ justifySelf: "start", maxWidth: "72ch" }}>
                {it.text}
              </div>
            );
          })}
          {sending && <div className="msg notice">Pensando…</div>}
        </div>
        <div className="composer">
          {attachments.length > 0 && (
            <div className="attachments">
              {attachments.map((a) => (
                <img key={a.id} src={a.url} alt={a.name} className="checker" title={a.name} />
              ))}
            </div>
          )}
          <div className="composer-box">
            <button type="button" className="btn btn-ghost btn-icon" style={{ border: 0 }} aria-label="Anexar imagem" title="Anexar imagem" onClick={() => fileInput.current?.click()}>
              <Icon name="clip" />
            </button>
            <textarea
              rows={1}
              value={text}
              placeholder="Escreva o que quer fazer"
              aria-label="Mensagem para o assistente"
              onChange={(e) => setText(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === "Enter" && !e.shiftKey) {
                  e.preventDefault();
                  void send();
                }
              }}
            />
            <button type="button" className="btn btn-primary btn-icon" aria-label="Enviar" title="Enviar" disabled={!text.trim() || sending} onClick={send}>
              <Icon name="send" />
            </button>
            <input
              ref={fileInput}
              type="file"
              hidden
              multiple
              accept="image/png,image/jpeg,image/webp"
              onChange={(e) => {
                const files = Array.from(e.target.files ?? []);
                e.target.value = "";
                void attach(files);
              }}
            />
          </div>
          <span className="small muted">Enter envia. Shift+Enter quebra a linha.</span>
        </div>
      </section>

      <aside className="chat-settings" aria-label="Configuração do assistente">
        <SettingsForm onSaved={startNew} />
      </aside>
    </div>
  );
}
