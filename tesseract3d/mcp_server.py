"""Servidor MCP por stdio, para Claude Code, Claude Desktop e outros agentes de IA.

Se o programa estiver aberto, usa o mesmo servidor (os trabalhos aparecem na janela). Se não,
abre o servidor em segundo plano, que se encerra sozinho depois de um tempo sem uso.
"""
from __future__ import annotations

import logging
import sys
import time

import httpx

from .agent_tools import StudioApi, build_mcp_server
from .backend import running_backend, start_headless
from .paths import AppPaths


class BackendLink:
    def __init__(self, paths: AppPaths) -> None:
        self.paths = paths
        self.url: str | None = None
        self.http: httpx.AsyncClient | None = None
        self.checked = 0.0

    def get_api(self) -> StudioApi:
        if self.url is None or time.time() - self.checked > 5:
            url = running_backend(self.paths) or start_headless(self.paths)
            if url != self.url or self.http is None:
                self.http = httpx.AsyncClient(base_url=url, timeout=httpx.Timeout(None, connect=10))
                self.url = url
            self.checked = time.time()
        return StudioApi(self.http)


def run_stdio(paths: AppPaths) -> None:
    logging.basicConfig(stream=sys.stderr, level=logging.WARNING)
    link = BackendLink(paths)
    build_mcp_server(link.get_api).run("stdio")
