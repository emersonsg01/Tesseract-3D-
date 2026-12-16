"""Ferramentas para agentes de IA (servidor MCP), chamando a API de verdade com o motor de teste."""
from __future__ import annotations

import asyncio
import json

import httpx
import pytest
from mcp.client.client import Client

from tesseract3d.agent_tools import StudioApi, build_mcp_server
from tesseract3d.api import create_app
from tesseract3d.paths import AppPaths


@pytest.fixture
def app(tmp_path):
    app = create_app(AppPaths(tmp_path / "data"), include_hidden_engines=True)
    yield app
    app.state.studio.shutdown()


def _call(app, steps):
    """Roda `steps(client)` com um cliente MCP em memória ligado à API pelo ASGI."""

    async def main():
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1", timeout=300) as http:
            server = build_mcp_server(lambda: StudioApi(http))
            async with Client(server) as client:
                return await steps(client)

    return asyncio.run(main())


def _data(result):
    assert result.content, "a ferramenta não devolveu conteúdo"
    return json.loads(result.content[0].text)


def test_tools_are_listed_with_schemas(app):
    result = _call(app, lambda c: c.list_tools())
    tools = {t.name: t for t in result.tools}
    expected = {
        "status_do_estudio", "listar_motores", "listar_predefinicoes", "gerar_modelo", "gerar_lote",
        "ver_trabalho", "aguardar_trabalho", "listar_trabalhos", "cancelar_trabalho",
        "criar_variante", "exportar_modelo", "verificar_impressao", "separar_folha",
    }
    assert expected <= set(tools)
    assert "imagens" in tools["gerar_modelo"].input_schema["properties"]
    assert all(t.description for t in result.tools)


def test_list_engines_shows_install_state(app):
    engines = _data(_call(app, lambda c: c.call_tool("listar_motores", {})))
    by_id = {e["id"]: e for e in engines}
    assert by_id["debug-sphere"]["instalado"] is True
    assert by_id["triposr"]["instalado"] is False


def test_generate_waits_and_exports(app, assets_dir, tmp_path):
    out = tmp_path / "saida"
    args = {
        "imagens": {"front": str(assets_dir / "chair.png")},
        "motor": "debug-sphere",
        "remover_fundo": False,
        "tipo_malha": "lowpoly",
        "faces_alvo": 300,
        "parametros": {"delay": 0.05},
        "formatos": ["glb", "stl"],
        "pasta_saida": str(out),
        "nome": "cadeira",
    }
    job = _data(_call(app, lambda c: c.call_tool("gerar_modelo", args)))
    assert job["status"] == "done", job
    assert job["variantes"][0]["faces"] <= 360
    assert sorted(p.name for p in out.iterdir()) == ["cadeira.glb", "cadeira.stl"]
    assert len(job["arquivos_exportados"]) == 2


def test_job_tools_roundtrip(app, assets_dir, tmp_path):
    async def steps(c):
        job = _data(await c.call_tool("gerar_modelo", {
            "imagem": str(assets_dir / "robot.png"), "motor": "debug-sphere", "remover_fundo": False,
            "parametros": {"delay": 0.05},
        }))
        seen = _data(await c.call_tool("ver_trabalho", {"id_trabalho": job["id"]}))
        variant = _data(await c.call_tool("criar_variante", {
            "id_trabalho": job["id"], "tipo_malha": "voxel", "resolucao_voxel": 12,
        }))
        exported = _data(await c.call_tool("exportar_modelo", {
            "id_trabalho": job["id"], "id_variante": variant["id"],
            "caminho": str(tmp_path / "robo.3mf"), "altura_impressao_mm": 50,
        }))
        check = _data(await c.call_tool("verificar_impressao", {
            "id_trabalho": job["id"], "id_variante": variant["id"], "altura_mm": 50,
        }))
        listed = _data(await c.call_tool("listar_trabalhos", {"limite": 5}))
        return job, seen, variant, exported, check, listed

    job, seen, variant, exported, check, listed = _call(app, steps)
    assert seen["id"] == job["id"] and seen["status"] == "done"
    assert variant["tipo"] == "voxel"
    assert exported["arquivos"] and (tmp_path / "robo.3mf").exists()
    assert check["size_mm"][2] == pytest.approx(50, abs=0.5)
    assert listed[0]["id"] == job["id"]


def test_tool_errors_explain_what_to_do(app, assets_dir):
    result = _call(app, lambda c: c.call_tool("gerar_modelo", {
        "imagem": str(assets_dir / "chair.png"), "motor": "triposr",
    }))
    assert result.is_error
    assert "baixe" in result.content[0].text.lower()


def test_missing_image_path_is_an_error(app, tmp_path):
    result = _call(app, lambda c: c.call_tool("gerar_modelo", {
        "imagem": str(tmp_path / "nao-existe.png"), "motor": "debug-sphere",
    }))
    assert result.is_error
    assert "não encontrad" in result.content[0].text.lower()


def test_batch_tool_generates_every_item(app, assets_dir, tmp_path):
    out = tmp_path / "lote"
    batch = _data(_call(app, lambda c: c.call_tool("gerar_lote", {
        "caminhos": [str(assets_dir / "chair.png"), str(assets_dir / "robot.png")],
        "motor": "debug-sphere", "remover_fundo": False, "parametros": {"delay": 0.05},
        "formatos": ["obj"], "pasta_saida": str(out), "aguardar": True,
    })))
    assert [j["status"] for j in batch["trabalhos"]] == ["done", "done"]
    assert sorted(p.name for p in out.iterdir() if p.suffix == ".obj") == ["chair.obj", "robot.obj"]


def test_split_sheet_tool(app, tmp_path):
    from PIL import Image, ImageDraw

    sheet = Image.new("RGB", (600, 200), "white")
    draw = ImageDraw.Draw(sheet)
    for i in range(3):
        draw.rectangle([i * 200 + 50, 40, i * 200 + 150, 160], fill="red")
    path = tmp_path / "folha.png"
    sheet.save(path)
    views = _data(_call(app, lambda c: c.call_tool("separar_folha", {"imagem": str(path)})))
    assert [v["vista"] for v in views] == ["front", "left", "back"]
    assert all(json.dumps(v) and v["caminho"].endswith(".png") for v in views)


def test_list_engines_shows_what_each_model_does(app):
    by_id = {e["id"]: e for e in _data(_call(app, lambda c: c.call_tool("listar_motores", {})))}
    assert by_id["debug-sphere"]["tipo"] == "shape"
    assert by_id["hunyuan3d-paint"]["tipo"] == "texture"
    assert by_id["debug-image"]["tipo"] == "image"


def test_generate_from_a_description_through_an_image(app):
    job = _data(_call(app, lambda c: c.call_tool("gerar_modelo", {
        "descricao": "a red chair", "motor": "debug-sphere", "modelo_imagem": "debug-image",
        "parametros": {"delay": 0.05},
    })))
    assert job["status"] == "done", job
    assert job["descricao"] == "a red chair"


def test_generate_from_a_description_with_a_text_engine(app):
    job = _data(_call(app, lambda c: c.call_tool("gerar_modelo", {
        "descricao": "a lamp", "motor": "debug-text", "parametros": {"delay": 0.05},
    })))
    assert job["status"] == "done", job


def test_generate_with_the_photo_projected_as_texture(app, assets_dir):
    job = _data(_call(app, lambda c: c.call_tool("gerar_modelo", {
        "imagem": str(assets_dir / "chair.png"), "motor": "debug-sphere", "remover_fundo": False,
        "parametros": {"delay": 0.05}, "tipo_malha": "lowpoly", "faces_alvo": 300,
        "textura": "projection", "tamanho_textura": 1024,
    })))
    assert job["status"] == "done", job
    assert job["variantes"][0]["textura"] == "projection"


def test_generate_needs_an_image_or_a_description(app):
    result = _call(app, lambda c: c.call_tool("gerar_modelo", {"motor": "debug-sphere"}))
    assert result.is_error and "descricao" in result.content[0].text


def test_batch_tool_takes_descriptions(app, tmp_path):
    out = tmp_path / "lote"
    batch = _data(_call(app, lambda c: c.call_tool("gerar_lote", {
        "descricoes": ["a cup", "a lamp"], "motor": "debug-text", "parametros": {"delay": 0.05},
        "formatos": ["obj"], "pasta_saida": str(out), "aguardar": True,
    })))
    assert [j["status"] for j in batch["trabalhos"]] == ["done", "done"]
    assert len([p for p in out.iterdir() if p.suffix == ".obj"]) == 2
