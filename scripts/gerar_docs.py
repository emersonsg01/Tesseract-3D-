"""Gera a referência em docs/referencia a partir do código: motores, API local e ferramentas MCP.

Uso (na pasta do programa):  .venv\\Scripts\\python.exe scripts\\gerar_docs.py
Rode de novo sempre que mudar um motor, uma rota da API ou uma ferramenta MCP.
"""
from __future__ import annotations

import asyncio
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tesseract3d import __version__  # noqa: E402
from tesseract3d.engines import catalog  # noqa: E402

OUT = ROOT / "docs" / "referencia"
HEADER = "<!-- Gerado por scripts/gerar_docs.py: não edite à mão. -->\n\n"
KIND = {"shape": "Forma 3D", "texture": "Textura", "image": "Texto → imagem"}
INPUT = {"single": "1 imagem", "multi": "várias vistas", "text": "descrição"}
DEVICE = {"gpu": "placa de vídeo", "hybrid": "placa + RAM", "cpu": "processador"}


ROUTES = {
    ("GET", "/api/health"): "Diz se o servidor está no ar.",
    ("GET", "/api/system"): "Máquina: processador, RAM, placas de vídeo e o motor carregado.",
    ("GET", "/api/integrations"): "Endereços do MCP e da API e como ligar um agente.",
    ("POST", "/api/worker/unload"): "Tira o modelo carregado da memória.",
    ("GET", "/api/events"): "Fluxo de eventos (progresso dos trabalhos e downloads).",
    ("GET", "/api/engines"): "Motores e modelos, com o que está instalado.",
    ("POST", "/api/engines/{engine_id}/download"): "Baixa um modelo (exige aceitar a licença).",
    ("DELETE", "/api/engines/{engine_id}/files"): "Apaga os arquivos baixados de um modelo.",
    ("GET", "/api/presets"): "Predefinições, do ultra realista ao voxel.",
    ("GET", "/api/presets/{preset_id}/settings"): "Ajustes de uma predefinição para um motor.",
    ("POST", "/api/uploads"): "Envia uma imagem.",
    ("POST", "/api/sheets/split"): "Recorta uma folha de referência em vistas.",
    ("POST", "/api/jobs"): "Cria um trabalho de geração (imagens enviadas ou descrição).",
    ("GET", "/api/jobs"): "Lista os trabalhos.",
    ("GET", "/api/jobs/{job_id}"): "Mostra um trabalho.",
    ("DELETE", "/api/jobs/{job_id}"): "Apaga um trabalho e seus arquivos.",
    ("GET", "/api/jobs/{job_id}/wait"): "Espera um trabalho terminar.",
    ("POST", "/api/jobs/{job_id}/cancel"): "Cancela um trabalho.",
    ("POST", "/api/jobs/{job_id}/variants"): "Cria uma variante (outro tipo de malha ou textura) sem rodar a IA de novo.",
    ("DELETE", "/api/jobs/{job_id}/variants/{variant_id}"): "Apaga uma variante.",
    ("GET", "/api/jobs/{job_id}/variants/{variant_id}/export"): "Baixa a variante em GLB, OBJ, STL, 3MF ou PLY.",
    ("POST", "/api/jobs/{job_id}/variants/{variant_id}/save"): "Salva a variante numa pasta.",
    ("GET", "/api/jobs/{job_id}/variants/{variant_id}/print-check"): "Verifica se a malha está pronta para imprimir.",
    ("POST", "/api/batches/scan"): "Lê arquivos enviados e monta os itens de um lote.",
    ("POST", "/api/batches/scan-paths"): "Lê arquivos e pastas do computador e monta os itens de um lote.",
    ("POST", "/api/batches"): "Cria os trabalhos de um lote.",
    ("GET", "/api/assistant/settings"): "Configurações do assistente.",
    ("PUT", "/api/assistant/settings"): "Muda as configurações do assistente.",
    ("GET", "/api/assistant/models"): "Modelos de IA disponíveis para o assistente.",
    ("GET", "/api/assistant/conversations"): "Lista as conversas do assistente.",
    ("GET", "/api/assistant/conversations/{conv_id}"): "Mostra uma conversa.",
    ("DELETE", "/api/assistant/conversations/{conv_id}"): "Apaga uma conversa.",
    ("POST", "/api/assistant/chat"): "Manda uma mensagem ao assistente.",
}


def _gb(n: int) -> str:
    return f"{n / 1e9:.1f} GB".replace(".", ",")


def _cell(text) -> str:
    return str(text).replace("|", "\\|").replace("\n", " ")


def engines_md() -> str:
    lines = [HEADER, f"# Motores e modelos (versão {__version__})\n",
             "Lista tirada do catálogo do programa (`tesseract3d/engines/catalog.py`). Os modelos são baixados "
             "na tela **Modelos** ou com `tesseract3d models download <id> --accept-license`.\n",
             "| Id | Nome | Tipo | Entrada | Onde roda | Cor | Memória de vídeo mínima | Download | Licença |",
             "|---|---|---|---|---|---|---|---|---|"]
    models = catalog.list_models()
    for e in models:
        lines.append("| " + " | ".join([
            f"`{e.id}`", _cell(e.name), KIND.get(e.kind, e.kind), ", ".join(INPUT.get(m, m) for m in e.input_modes),
            ", ".join(DEVICE.get(d, d) for d in e.devices), "sim" if e.outputs_color else "não",
            f"{e.min_vram_gb:g} GB".replace(".", ","), _gb(e.download_size_bytes),
            f"[{_cell(e.license_name)}]({e.license_url})" if e.license_url else _cell(e.license_name),
        ]) + " |")
    for e in models:
        lines += ["", f"## {e.name} (`{e.id}`)", "", e.description]
        if e.license_note:
            lines += ["", f"**Licença:** {e.license_note}"]
        if e.prompt_hint:
            lines += ["", f"**Dica para a descrição:** {e.prompt_hint}"]
        if e.params:
            lines += ["", "| Parâmetro | Nome na tela | Tipo | Padrão | Mín. | Máx. | Opções | Ajuda |",
                      "|---|---|---|---|---|---|---|---|"]
            for p in e.params:
                lines.append("| " + " | ".join(_cell(x) for x in [
                    f"`{p.key}`", p.label, p.kind, p.default, "" if p.min is None else p.min,
                    "" if p.max is None else p.max, ", ".join(map(str, p.choices)), p.help]) + " |")
    return "\n".join(lines) + "\n"


def _schema_type(schema: dict, defs: dict) -> str:
    if "$ref" in schema:
        return schema["$ref"].rsplit("/", 1)[-1]
    if "anyOf" in schema:
        return " ou ".join(_schema_type(s, defs) for s in schema["anyOf"] if s.get("type") != "null")
    if "enum" in schema:
        return " \\| ".join(f"`{v}`" for v in schema["enum"])
    if schema.get("type") == "array":
        return f"lista de {_schema_type(schema.get('items', {}), defs)}"
    if "const" in schema:
        return f"`{schema['const']}`"
    return schema.get("type", "qualquer")


def api_md() -> str:
    from tesseract3d.api import create_app
    from tesseract3d.paths import AppPaths

    with tempfile.TemporaryDirectory() as tmp:
        app = create_app(AppPaths(Path(tmp) / "data"))
        try:
            spec = app.openapi()
        finally:
            app.state.studio.shutdown()
    (OUT / "openapi.json").write_text(json.dumps(spec, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    schemas = spec.get("components", {}).get("schemas", {})
    lines = [HEADER, f"# API local (versão {__version__})\n",
             "Com o programa aberto, a API responde em `http://127.0.0.1:8765` e a documentação interativa fica "
             "em `http://127.0.0.1:8765/docs`. A especificação completa está em [openapi.json](openapi.json).\n",
             "| Método | Caminho | O que faz |", "|---|---|---|"]
    routes = []
    for path, ops in spec["paths"].items():
        for method, op in ops.items():
            routes.append((path, method.upper(), op))
    for path, method, op in routes:
        text = ROUTES.get((method, path)) or (op.get("description") or op.get("summary", "")).split("\n")[0]
        lines.append(f"| {method} | `{path}` | {_cell(text)} |")
    used = set()
    for path, method, op in routes:
        ref = (op.get("requestBody", {}).get("content", {}).get("application/json", {})
               .get("schema", {}).get("$ref"))
        if ref:
            used.add(ref.rsplit("/", 1)[-1])
    for name in sorted(used):
        schema = schemas[name]
        lines += ["", f"## Corpo `{name}`", ""]
        if schema.get("description"):
            lines += [schema["description"], ""]
        lines += ["| Campo | Tipo | Obrigatório | Descrição |", "|---|---|---|---|"]
        required = set(schema.get("required", []))
        for field_name, field in schema.get("properties", {}).items():
            lines.append(f"| `{field_name}` | {_schema_type(field, schemas)} | {'sim' if field_name in required else 'não'} "
                         f"| {_cell(field.get('description', ''))} |")
    return "\n".join(lines) + "\n"


async def _tools() -> list:
    from mcp.client.client import Client

    from tesseract3d.agent_tools import build_mcp_server

    async with Client(build_mcp_server(lambda: None)) as client:
        return (await client.list_tools()).tools


def mcp_md() -> str:
    tools = asyncio.run(_tools())
    lines = [HEADER, f"# Ferramentas MCP (versão {__version__})\n",
             "O servidor MCP do programa responde por HTTP em `http://127.0.0.1:8765/mcp/` com o programa aberto. "
             "Os agentes leem estas mesmas descrições.\n"]
    for t in tools:
        lines += [f"## `{t.name}`", "", t.description or ""]
        props = t.input_schema.get("properties", {})
        if props:
            required = set(t.input_schema.get("required", []))
            defs = t.input_schema.get("$defs", {})
            lines += ["", "| Parâmetro | Tipo | Obrigatório | Padrão | Descrição |", "|---|---|---|---|---|"]
            for name, p in props.items():
                default = "" if "default" not in p else f"`{json.dumps(p['default'], ensure_ascii=False)}`"
                lines.append(f"| `{name}` | {_schema_type(p, defs)} | {'sim' if name in required else 'não'} "
                             f"| {default} | {_cell(p.get('description', ''))} |")
        lines.append("")
    return "\n".join(lines)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for name, build in (("motores.md", engines_md), ("api.md", api_md), ("ferramentas-mcp.md", mcp_md)):
        (OUT / name).write_text(build(), encoding="utf-8")
        print(f"docs/referencia/{name}")


if __name__ == "__main__":
    main()
