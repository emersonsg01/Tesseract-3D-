"""Assistente de IA dentro do programa: o laço de ferramentas, com provedores simulados."""
from __future__ import annotations

import asyncio
import json

import anthropic
import httpx
import httpx2

from tesseract3d.assistant import AssistantConfig, Conversation, run_turn

TOOLS = [{
    "name": "listar_motores",
    "description": "Lista os motores de geração 3D.",
    "input_schema": {"type": "object", "properties": {}},
}]


class FakeTools:
    def __init__(self):
        self.calls = []

    async def __call__(self, name, args):
        self.calls.append((name, args))
        return True, json.dumps([{"id": "triposr", "instalado": True}])


def _collect(agen):
    async def main():
        return [ev async for ev in agen]

    return asyncio.run(main())


def test_openai_compatible_loop_runs_tools():
    sent = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        sent.append(body)
        if len(sent) == 1:
            return httpx.Response(200, json={"choices": [{"message": {
                "role": "assistant", "content": None,
                "tool_calls": [{"id": "c1", "type": "function",
                                "function": {"name": "listar_motores", "arguments": "{}"}}],
            }, "finish_reason": "tool_calls"}]})
        return httpx.Response(200, json={"choices": [{"message": {
            "role": "assistant", "content": "Você tem o TripoSR."}, "finish_reason": "stop"}]})

    cfg = AssistantConfig(provider="openai", base_url="http://local.test/v1", model="qwen3")
    conv = Conversation.new(cfg)
    tools = FakeTools()

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
            return [ev async for ev in run_turn(conv, "Quais motores eu tenho?", cfg, TOOLS, tools, http_client=http)]

    events = asyncio.run(run())
    assert tools.calls == [("listar_motores", {})]
    assert sent[0]["model"] == "qwen3"
    assert sent[0]["tools"][0]["function"]["name"] == "listar_motores"
    assert sent[1]["messages"][-1]["role"] == "tool"
    kinds = [e["type"] for e in events]
    assert "tool_call" in kinds and "tool_result" in kinds and kinds[-1] == "done"
    assert any(e["type"] == "text" and "TripoSR" in e["text"] for e in events)
    json.dumps(conv.to_dict())  # a conversa pode ser salva


def _anthropic_client(handler):
    return anthropic.AsyncAnthropic(
        api_key="chave-de-teste",
        base_url="http://anthropic.test",
        http_client=anthropic.DefaultAsyncHttpxClient(transport=httpx2.MockTransport(handler)),
        max_retries=0,
    )


def _message(content, stop_reason, **extra):
    return {"id": "msg_1", "type": "message", "role": "assistant", "model": "claude-opus-5-5",
            "content": content, "stop_reason": stop_reason, "stop_sequence": None,
            "usage": {"input_tokens": 10, "output_tokens": 5}, **extra}


def test_anthropic_loop_runs_tools_and_keeps_history():
    sent = []

    def handler(request):
        body = json.loads(request.content)
        sent.append(body)
        if len(sent) == 1:
            return httpx2.Response(200, json=_message([
                {"type": "text", "text": "Vou conferir."},
                {"type": "tool_use", "id": "tu_1", "name": "listar_motores", "input": {}},
            ], "tool_use"))
        return httpx2.Response(200, json=_message([{"type": "text", "text": "Você tem o TripoSR."}], "end_turn"))

    cfg = AssistantConfig(provider="anthropic", model="claude-opus-5-5", api_key="chave-de-teste")
    conv = Conversation.new(cfg)
    tools = FakeTools()
    events = _collect(run_turn(conv, "Quais motores eu tenho?", cfg, TOOLS, tools,
                               anthropic_client=_anthropic_client(handler)))
    assert tools.calls == [("listar_motores", {})]
    first = sent[0]
    assert first["model"] == "claude-opus-5-5"
    assert first["tools"][0]["input_schema"] == TOOLS[0]["input_schema"]
    assert first["fallbacks"] == "default"
    assert sent[1]["messages"][-1]["content"][0]["type"] == "tool_result"
    assert sent[1]["messages"][-1]["content"][0]["tool_use_id"] == "tu_1"
    assert any(e["type"] == "text" and "TripoSR" in e["text"] for e in events)
    # o histórico guarda a resposta inteira do modelo, sem editar nada
    assert conv.messages[1]["content"][1]["type"] == "tool_use"
    json.dumps(conv.to_dict())


def test_anthropic_refusal_stops_the_turn():
    def handler(request):
        return httpx2.Response(200, json=_message([], "refusal", stop_details={
            "type": "refusal", "category": None, "explanation": "não posso"}))

    cfg = AssistantConfig(provider="anthropic", model="claude-opus-5-5", api_key="chave-de-teste")
    tools = FakeTools()
    events = _collect(run_turn(Conversation.new(cfg), "oi", cfg, TOOLS, tools,
                               anthropic_client=_anthropic_client(handler)))
    assert tools.calls == []
    assert any(e["type"] == "notice" and "recus" in e["text"].lower() for e in events)
    assert events[-1]["type"] == "done"


def test_provider_errors_become_messages():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(404, json={"error": {"message": "model 'xyz' not found"}})

    cfg = AssistantConfig(provider="openai", base_url="http://local.test/v1", model="xyz")

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
            return [ev async for ev in run_turn(Conversation.new(cfg), "oi", cfg, TOOLS, FakeTools(), http_client=http)]

    events = asyncio.run(run())
    errors = [e for e in events if e["type"] == "error"]
    assert errors and "xyz" in errors[0]["text"]


def test_public_config_hides_the_key():
    cfg = AssistantConfig(provider="anthropic", model="claude-opus-5-5", api_key="sk-ant-segredo-123456")
    public = cfg.public_dict()
    assert "segredo" not in json.dumps(public)
    assert public["has_api_key"] is True
