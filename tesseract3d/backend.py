"""Servidor local: iniciar, descobrir o que já está rodando e encerrar quando ocioso.

Um só servidor por pasta de dados usa a placa de vídeo. A janela, o MCP e a linha de comando
procuram o servidor em data/server.json antes de abrir outro.
"""
from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

import httpx

from .paths import PROJECT_ROOT, AppPaths

DEFAULT_PORT = 8765


def server_file(paths: AppPaths) -> Path:
    return paths.root / "server.json"


def running_backend(paths: AppPaths) -> str | None:
    """URL do servidor que já está rodando para esta pasta de dados, se houver."""
    path = server_file(paths)
    if not path.exists():
        return None
    try:
        info = json.loads(path.read_text(encoding="utf-8"))
        response = httpx.get(f"{info['url']}/api/health", timeout=2)
        if response.status_code == 200 and response.json().get("pid") == info.get("pid"):
            return info["url"]
    except (OSError, ValueError, KeyError, httpx.HTTPError):
        pass
    return None


def free_port(preferred: int = DEFAULT_PORT) -> int:
    for port in [preferred] + [0]:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind(("127.0.0.1", port))
                return s.getsockname()[1]
            except OSError:
                continue
    raise RuntimeError("Nenhuma porta livre.")


def start_headless(paths: AppPaths, idle_exit: int = 900, wait: float = 90) -> str:
    """Abre o servidor em segundo plano (sem janela) e espera ele responder."""
    url = running_backend(paths)
    if url:
        return url
    cmd = [sys.executable, "-m", "tesseract3d", "--data", str(paths.root), "serve", "--idle-exit", str(idle_exit)]
    base_flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
    breakaway = getattr(subprocess, "CREATE_BREAKAWAY_FROM_JOB", 0)
    for flags in (base_flags | breakaway, base_flags):
        try:
            subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                             cwd=str(PROJECT_ROOT), creationflags=flags, close_fds=True)
            break
        except OSError:
            continue  # o processo pai não deixa sair do "job": tenta sem
    deadline = time.time() + wait
    while time.time() < deadline:
        url = running_backend(paths)
        if url:
            return url
        time.sleep(0.3)
    raise RuntimeError("O servidor do Tesseract 3D Studio não respondeu. Veja data/logs/server.log.")


class LocalServer:
    """Roda a API com uvicorn numa thread e registra em data/server.json."""

    def __init__(self, paths: AppPaths, port: int = DEFAULT_PORT, headless: bool = False) -> None:
        import uvicorn

        from .api import create_app

        self.paths = paths
        self.port = free_port(port)
        self.url = f"http://127.0.0.1:{self.port}"
        self.app = create_app(paths)
        self.studio = self.app.state.studio
        config = uvicorn.Config(self.app, host="127.0.0.1", port=self.port, log_level="warning",
                                access_log=False, timeout_graceful_shutdown=5)
        self.server = uvicorn.Server(config)
        self.headless = headless
        self.thread: threading.Thread | None = None

    def _register(self) -> None:
        server_file(self.paths).write_text(json.dumps({
            "url": self.url, "port": self.port, "pid": os.getpid(), "headless": self.headless,
            "started_at": time.time(),
        }), encoding="utf-8")

    def _unregister(self) -> None:
        path = server_file(self.paths)
        try:
            if json.loads(path.read_text(encoding="utf-8")).get("pid") == os.getpid():
                path.unlink()
        except (OSError, ValueError):
            pass

    def start(self) -> str:
        self.thread = threading.Thread(target=self.server.run, daemon=True, name="api")
        self.thread.start()
        deadline = time.time() + 30
        while not self.server.started and time.time() < deadline:
            time.sleep(0.05)
        if not self.server.started:
            raise RuntimeError("A API não iniciou.")
        self._register()
        return self.url

    def stop(self) -> None:
        self._unregister()
        self.server.should_exit = True
        if self.thread:
            self.thread.join(timeout=20)

    def run_forever(self, idle_exit: int = 0) -> None:
        """Roda até Ctrl+C ou, com idle_exit, até ficar esse tanto de segundos sem uso."""
        self.start()
        try:
            while self.thread and self.thread.is_alive():
                time.sleep(1)
                if idle_exit and not self.studio.busy() and time.time() - self.studio.last_activity > idle_exit:
                    break
        except KeyboardInterrupt:
            pass
        finally:
            self.stop()
