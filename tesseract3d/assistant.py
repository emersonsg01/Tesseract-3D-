"""Assistente dentro do programa: um modelo de IA que opera o estúdio com as ferramentas do MCP.

Provedores:
- anthropic: Claude pela API da Anthropic (SDK oficial). O laço de ferramentas roda aqui no programa,
  porque as ferramentas usam a placa de vídeo e os arquivos deste computador.
- openai: qualquer servidor compatível com /v1/chat/completions, como Ollama e LM Studio (locais).
"""
from __future__ import annotations

import base64
import io
import json
import re
import secrets
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import AsyncIterator, Awaitable, Callable

import httpx

SYSTEM_PROMPT = """\
Você é o assistente do Tesseract 3D Studio, um programa que roda no computador do usuário e gera \
modelos 3D a partir de imagens (uma imagem, várias vistas, folhas de referência, PDFs e GIFs), para \
impressão 3D e jogos.
Use as ferramentas para fazer o que o usuário pedir: gerar modelos, gerar em lote, criar variantes \
(low poly, quads, voxel, estilizado), exportar e conferir a impressão. Os caminhos de arquivo são do \
computador do usuário. Se não souber quais motores estão instalados, consulte listar_motores antes de \
gerar. Gerar leva de segundos a alguns minutos. Se faltar um motor, diga ao usuário que ele pode \
baixá-lo na tela Modelos, onde aceita a licença.
Responda em português do Brasil, em poucas frases: o que foi feito, o resultado e onde os arquivos \
foram salvos."""

ToolCaller = Callable[[str, dict], Awaitable[tuple[bool, str]]]

FALLBACK_MODELS = {"claude-fable-5-2", "claude-fable-5-1", "claude-opus-5-5", "claude-opus-5", "claude-sonnet-5-5"}
NO_EFFORT_PREFIXES = ("claude-3", "claude-haiku-4", "claude-sonnet-4-5", "claude-opus-4-1", "claude-opus-4-0")
_THINK = re.compile(r"<think>.*?</think>", re.S)


@dataclass
class AssistantConfig:
    provider: str = "anthropic"
    model: str = "claude-opus-5-5"
    base_url: str = ""
    api_key: str = ""
    effort: str = "medium"

    @classmethod
    def from_dict(cls, data: dict) -> "AssistantConfig":
        known = cls.__dataclass_fields__
        return cls(**{k: v for k, v in (data or {}).items() if k in known and v is not None})

    def public_dict(self) -> dict:
        data = asdict(self)
        data["api_key"] = ""
        data["has_api_key"] = bool(self.api_key)
        data["key_hint"] = f"…{self.api_key[-4:]}" if len(self.api_key) >= 8 else ""
        return data


@dataclass
class Conversation:
    id: str
    provider: str
    model: str
    messages: list = field(default_factory=list)  # no formato do provedor, nunca editado
    display: list = field(default_factory=list)  # eventos para a interface
    title: str = ""
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)

    @classmethod
    def new(cls, cfg: AssistantConfig) -> "Conversation":
        return cls(id=time.strftime("%Y%m%d-%H%M%S") + "-" + secrets.token_hex(3), provider=cfg.provider, model=cfg.model)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "Conversation":
        return cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})


class ConversationStore:
    def __init__(self, folder: Path) -> None:
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)

    def _path(self, conv_id: str) -> Path:
        if not re.fullmatch(r"[\w\-]+", conv_id):
            raise KeyError(conv_id)
        return self.folder / f"{conv_id}.json"

    def save(self, conv: Conversation) -> None:
        conv.updated_at = time.time()
        tmp = self._path(conv.id).with_suffix(".tmp")
        tmp.write_text(json.dumps(conv.to_dict(), ensure_ascii=False), encoding="utf-8")
        tmp.replace(self._path(conv.id))

    def load(self, conv_id: str) -> Conversation:
        path = self._path(conv_id)
        if not path.exists():
            raise KeyError(conv_id)
        return Conversation.from_dict(json.loads(path.read_text(encoding="utf-8")))

    def list(self) -> list[dict]:
        out = []
        for path in self.folder.glob("*.json"):
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            out.append({k: data.get(k) for k in ("id", "title", "provider", "model", "updated_at")})
        return sorted(out, key=lambda c: c["updated_at"] or 0, reverse=True)

    def delete(self, conv_id: str) -> None:
        self._path(conv_id).unlink(missing_ok=True)


def _short(text: str, limit: int = 1500) -> str:
    return text if len(text) <= limit else text[:limit] + "…"


async def _safe_call(call_tool: ToolCaller, name: str, args: dict) -> tuple[bool, str]:
    try:
        return await call_tool(name, args)
    except Exception as exc:  # noqa: BLE001 - o erro vira resultado da ferramenta
        return False, f"Erro: {exc}"


def image_block(path: str | Path, max_side: int = 1024) -> dict:
    from PIL import Image

    with Image.open(path) as img:
        img = img.convert("RGBA")
        img.thumbnail((max_side, max_side))
        buf = io.BytesIO()
        img.save(buf, format="PNG")
    return {"type": "image", "source": {"type": "base64", "media_type": "image/png",
                                        "data": base64.standard_b64encode(buf.getvalue()).decode("ascii")}}


async def run_turn(
    conv: Conversation,
    user_text: str,
    cfg: AssistantConfig,
    tools: list[dict],
    call_tool: ToolCaller,
    *,
    image_paths: list[str] | None = None,
    http_client: httpx.AsyncClient | None = None,
    anthropic_client=None,
    max_rounds: int = 30,
) -> AsyncIterator[dict]:
    """Roda uma vez da conversa e vai devolvendo eventos: text, tool_call, tool_result, notice, error, done."""
    if not conv.title:
        conv.title = user_text.strip().splitlines()[0][:80] if user_text.strip() else "Conversa"
    if cfg.provider == "anthropic":
        turn = _anthropic_turn(conv, user_text, cfg, tools, call_tool, image_paths or [], anthropic_client, max_rounds)
    else:
        turn = _openai_turn(conv, user_text, cfg, tools, call_tool, http_client, max_rounds)
    async for event in turn:
        yield event
    yield {"type": "done"}


async def _anthropic_turn(conv, user_text, cfg, tools, call_tool, image_paths, client, max_rounds):
    import anthropic

    own_client = client is None
    if own_client:
        try:
            client = anthropic.AsyncAnthropic(api_key=cfg.api_key or None, base_url=cfg.base_url or None)
        except anthropic.AnthropicError:
            yield {"type": "error", "text": "Falta a credencial da Anthropic. Entre com `ant auth login` "
                                            "ou cole uma chave de API nas configurações do assistente."}
            return

    content: list = [image_block(p) for p in image_paths]
    content.append({"type": "text", "text": user_text})
    conv.messages.append({"role": "user", "content": content})
    request: dict = {
        "model": cfg.model,
        "max_tokens": 16000,
        "system": SYSTEM_PROMPT,
        "tools": [{"name": t["name"], "description": t["description"], "input_schema": t["input_schema"]}
                  for t in tools],
    }
    if cfg.model in FALLBACK_MODELS:  # se o modelo recusar, a API tenta de novo com outro modelo
        request["betas"] = ["server-side-fallback-2026-07-01"]
        request["fallbacks"] = "default"
    if not cfg.model.startswith(NO_EFFORT_PREFIXES):
        request["output_config"] = {"effort": cfg.effort or "medium"}

    try:
        for _ in range(max_rounds):
            response = await client.beta.messages.create(messages=conv.messages, **request)
            conv.messages.append({"role": "assistant",
                                  "content": [b.model_dump(mode="json", exclude_none=True) for b in response.content]})
            for block in response.content:
                if block.type == "text" and block.text.strip():
                    yield {"type": "text", "text": block.text}
            if response.stop_reason == "refusal":
                yield {"type": "notice", "text": "O modelo recusou este pedido. Tente reformular."}
                return
            if response.stop_reason == "pause_turn":
                continue
            calls = [b for b in response.content if b.type == "tool_use"]
            if response.stop_reason != "tool_use" or not calls:
                if response.stop_reason == "max_tokens":
                    yield {"type": "notice", "text": "A resposta ficou longa demais e foi cortada."}
                return
            results = []
            for call in calls:
                args = call.input if isinstance(call.input, dict) else {}
                yield {"type": "tool_call", "id": call.id, "name": call.name, "input": args}
                ok, text = await _safe_call(call_tool, call.name, args)
                yield {"type": "tool_result", "id": call.id, "name": call.name, "ok": ok, "text": _short(text)}
                result = {"type": "tool_result", "tool_use_id": call.id, "content": text}
                if not ok:
                    result["is_error"] = True
                results.append(result)
            conv.messages.append({"role": "user", "content": results})
        yield {"type": "notice", "text": "Parei depois de muitas etapas seguidas. Peça para continuar se precisar."}
    except anthropic.AuthenticationError:
        yield {"type": "error", "text": "A Anthropic recusou a credencial. Confira a chave ou rode `ant auth login`."}
    except anthropic.NotFoundError:
        yield {"type": "error", "text": f"Modelo não encontrado na Anthropic: {cfg.model}"}
    except anthropic.RateLimitError:
        yield {"type": "error", "text": "Limite de uso da API da Anthropic atingido. Tente de novo em instantes."}
    except anthropic.APIStatusError as exc:
        yield {"type": "error", "text": f"A API da Anthropic respondeu com erro {exc.status_code}: {exc.message}"}
    except anthropic.APIConnectionError:
        yield {"type": "error", "text": "Sem conexão com a API da Anthropic. Confira a internet."}
    finally:
        if own_client:
            await client.close()


async def _openai_turn(conv, user_text, cfg, tools, call_tool, http, max_rounds):
    own_http = http is None
    if own_http:
        http = httpx.AsyncClient(timeout=httpx.Timeout(900, connect=10))
    base = (cfg.base_url or "http://localhost:11434/v1").rstrip("/")
    headers = {"Authorization": f"Bearer {cfg.api_key}"} if cfg.api_key else {}
    if not conv.messages:
        conv.messages.append({"role": "system", "content": SYSTEM_PROMPT})
    conv.messages.append({"role": "user", "content": user_text})
    tool_defs = [{"type": "function", "function": {"name": t["name"], "description": t["description"],
                                                   "parameters": t["input_schema"]}} for t in tools]
    try:
        for _ in range(max_rounds):
            response = await http.post(f"{base}/chat/completions", headers=headers,
                                       json={"model": cfg.model, "messages": conv.messages, "tools": tool_defs})
            if response.status_code >= 400:
                try:
                    detail = response.json().get("error", {})
                    detail = detail.get("message") if isinstance(detail, dict) else detail
                except ValueError:
                    detail = response.text
                yield {"type": "error", "text": f"O servidor do modelo respondeu com erro {response.status_code}: {detail}"}
                return
            message = response.json()["choices"][0]["message"]
            stored = {"role": "assistant", "content": message.get("content") or ""}
            if message.get("tool_calls"):
                stored["tool_calls"] = message["tool_calls"]
            conv.messages.append(stored)
            text = _THINK.sub("", message.get("content") or "").strip()
            if text:
                yield {"type": "text", "text": text}
            calls = message.get("tool_calls") or []
            if not calls:
                return
            for call in calls:
                fn = call.get("function", {})
                try:
                    args = json.loads(fn.get("arguments") or "{}")
                    if not isinstance(args, dict):
                        raise ValueError
                except ValueError:
                    args = None
                yield {"type": "tool_call", "id": call.get("id"), "name": fn.get("name"), "input": args or {}}
                if args is None:
                    ok, result = False, "Erro: os argumentos não são um JSON válido."
                else:
                    ok, result = await _safe_call(call_tool, fn.get("name", ""), args)
                yield {"type": "tool_result", "id": call.get("id"), "name": fn.get("name"), "ok": ok,
                       "text": _short(result)}
                conv.messages.append({"role": "tool", "tool_call_id": call.get("id"), "content": result})
        yield {"type": "notice", "text": "Parei depois de muitas etapas seguidas. Peça para continuar se precisar."}
    except httpx.ConnectError:
        yield {"type": "error", "text": f"Não consegui conectar em {base}. O Ollama ou o LM Studio está aberto?"}
    except httpx.HTTPError as exc:
        yield {"type": "error", "text": f"Falha ao falar com o modelo: {exc}"}
    finally:
        if own_http:
            await http.aclose()


async def list_models(cfg: AssistantConfig) -> list[str]:
    """Modelos disponíveis no provedor configurado (para a lista da interface)."""
    if cfg.provider == "anthropic":
        import anthropic

        async with anthropic.AsyncAnthropic(api_key=cfg.api_key or None, base_url=cfg.base_url or None) as client:
            return [m.id async for m in client.models.list()]
    base = (cfg.base_url or "http://localhost:11434/v1").rstrip("/")
    headers = {"Authorization": f"Bearer {cfg.api_key}"} if cfg.api_key else {}
    async with httpx.AsyncClient(timeout=10) as http:
        response = await http.get(f"{base}/models", headers=headers)
        response.raise_for_status()
        return sorted(m["id"] for m in response.json().get("data", []))
