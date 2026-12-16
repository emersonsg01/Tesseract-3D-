"""MCP por stdio de ponta a ponta: o processo MCP abre o servidor em segundo plano e responde."""
from __future__ import annotations

import asyncio
import json
import os
import signal
import sys

from mcp.client.client import Client
from mcp.client.stdio import StdioServerParameters

from tesseract3d.paths import PROJECT_ROOT


def test_stdio_server_starts_backend_and_answers(tmp_path):
    data = tmp_path / "data"
    params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "tesseract3d", "--data", str(data), "mcp"],
        env={**os.environ, "PYTHONIOENCODING": "utf-8"},
        cwd=str(PROJECT_ROOT),
    )

    async def main():
        async with Client(params, read_timeout_seconds=120) as client:
            tools = await client.list_tools()
            engines = await client.call_tool("listar_motores", {})
            status = await client.call_tool("status_do_estudio", {})
            return tools, engines, status

    try:
        tools, engines, status = asyncio.run(main())
        assert "gerar_modelo" in {t.name for t in tools.tools}
        assert any(e["id"] == "triposr" for e in json.loads(engines.content[0].text))
        assert json.loads(status.content[0].text)["programa"]["name"] == "Tesseract 3D Studio"
        info = json.loads((data / "server.json").read_text(encoding="utf-8"))
        assert info["headless"] is True
    finally:
        # o servidor em segundo plano pode já ter fechado junto com o processo MCP
        server = data / "server.json"
        if server.exists():
            try:
                os.kill(json.loads(server.read_text(encoding="utf-8"))["pid"], signal.SIGTERM)
            except OSError:
                pass
