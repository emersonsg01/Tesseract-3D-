import { useEffect, useState } from "react";
import { api, ApiError, openExternal, type Integrations as Info } from "../api";
import { useStore } from "../store";
import { CopyButton, Icon } from "../components/ui";

const toolLabel = (name: string) => {
  const s = name.replace(/_/g, " ");
  return s.charAt(0).toUpperCase() + s.slice(1);
};

export function Integrations() {
  const toast = useStore((s) => s.toast);
  const [info, setInfo] = useState<Info | null>(null);

  useEffect(() => {
    api
      .integrations()
      .then(setInfo)
      .catch((e) => toast(e instanceof ApiError ? e.message : "Não consegui ler as integrações.", { kind: "err" }));
  }, [toast]);

  if (!info) return null;
  const desktopJson = JSON.stringify(info.claude_desktop, null, 2);
  const stdio = [info.mcp_stdio.command, ...info.mcp_stdio.args].map((c) => (c.includes(" ") ? `"${c}"` : c)).join(" ");

  return (
    <div className="page">
      <div className="page-head">
        <div>
          <h1>Integrações</h1>
          <p>
            Agentes de IA podem usar o Tesseract 3D Studio pelo protocolo MCP, e scripts podem usar a API local. Tudo continua rodando no seu computador.
          </p>
        </div>
      </div>

      <div className="stack" style={{ gap: 16 }}>
        <section className="card card-pad stack">
          <h2 style={{ fontSize: 17 }}>Claude Code</h2>
          <p className="muted" style={{ margin: 0 }}>
            Rode este comando uma vez no terminal. Depois é só pedir, por exemplo: "gere um modelo 3D desta foto".
          </p>
          <code className="code">{info.claude_code}</code>
          <div>
            <CopyButton text={info.claude_code} label="Copiar comando" />
          </div>
        </section>

        <section className="card card-pad stack">
          <h2 style={{ fontSize: 17 }}>Claude Desktop</h2>
          <p className="muted" style={{ margin: 0 }}>
            Em Configurações, Desenvolvedor, Editar configuração, junte este trecho ao arquivo claude_desktop_config.json e reinicie o Claude Desktop.
          </p>
          <code className="code">{desktopJson}</code>
          <div>
            <CopyButton text={desktopJson} label="Copiar configuração" />
          </div>
        </section>

        <div className="two-col">
          <section className="card card-pad stack">
            <h2 style={{ fontSize: 17 }}>Outros clientes MCP</h2>
            <div className="field">
              <span className="field-label">Por stdio (abre o servidor sozinho)</span>
              <code className="code">{stdio}</code>
            </div>
            <div className="field">
              <span className="field-label">Por HTTP (enquanto o programa estiver aberto)</span>
              <code className="code">{info.mcp_http_url}</code>
            </div>
            <div className="row-gap">
              <CopyButton text={stdio} label="Copiar comando" />
              <CopyButton text={info.mcp_http_url} label="Copiar endereço" />
            </div>
          </section>

          <section className="card card-pad stack">
            <h2 style={{ fontSize: 17 }}>API local</h2>
            <p className="muted" style={{ margin: 0 }}>
              Para scripts e automações. A documentação interativa mostra cada rota com exemplos.
            </p>
            <code className="code">{info.api_url}</code>
            <div className="row-gap">
              <button type="button" className="btn btn-ghost" onClick={() => openExternal(info.docs_url)}>
                <Icon name="external" />
                Abrir documentação
              </button>
              <CopyButton text={info.api_url} label="Copiar endereço" />
            </div>
            <p className="small muted" style={{ margin: 0 }}>
              Só aceita conexões deste computador.
            </p>
          </section>
        </div>

        {info.tools && (
          <section className="card card-pad stack">
            <h2 style={{ fontSize: 17 }}>O que os agentes podem fazer</h2>
            <table className="table">
              <tbody>
                {info.tools.map((t) => (
                  <tr key={t.name}>
                    <td style={{ fontWeight: 600, whiteSpace: "nowrap", width: 220 }}>{toolLabel(t.name)}</td>
                    <td className="muted">{t.description}</td>
                  </tr>
                ))}
              </tbody>
            </table>
            <p className="small muted" style={{ margin: 0 }}>
              Baixar modelos de IA fica só na tela Modelos, porque pede que você aceite a licença.
            </p>
          </section>
        )}
      </div>
    </div>
  );
}
