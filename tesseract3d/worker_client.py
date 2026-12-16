"""Lado do programa: inicia o worker, envia comandos e recebe o progresso."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
from typing import Callable

from .paths import PROJECT_ROOT, AppPaths


class WorkerError(RuntimeError):
    def __init__(self, message: str, details: str | None = None) -> None:
        super().__init__(message)
        self.details = details


class WorkerCancelled(RuntimeError):
    pass


class WorkerClient:
    def __init__(self, paths: AppPaths, python: str | None = None) -> None:
        self.paths = paths
        self.python = python or sys.executable
        self.proc: subprocess.Popen | None = None
        self._lock = threading.Lock()
        self._busy = threading.Lock()  # um comando por vez: gerar, texturizar ou criar imagem
        self._ready = threading.Event()
        self._ack = threading.Event()
        self._pending: dict | None = None
        self._killed = False
        self._cancelled: set[str] = set()
        self.loaded: dict | None = None  # {"engine": id, "device": ...}

    # ---------- processo ----------

    def alive(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def _start(self) -> None:
        env = os.environ.copy()
        env.update(self.paths.runtime_env())
        log = open(self.paths.logs_dir / "worker.log", "ab")
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        self._ready.clear()
        self._killed = False
        self.loaded = None
        self.proc = subprocess.Popen(
            [self.python, "-u", "-m", "tesseract3d.worker"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=log,
            env=env,
            cwd=str(PROJECT_ROOT),
            creationflags=flags,
        )
        log.close()
        threading.Thread(target=self._read_loop, args=(self.proc,), daemon=True, name="worker-leitor").start()
        if not self._ready.wait(120):
            self.kill()
            raise WorkerError("O processo de geração não respondeu ao iniciar.")

    def _send(self, msg: dict) -> None:
        assert self.proc and self.proc.stdin
        self.proc.stdin.write((json.dumps(msg, ensure_ascii=False) + "\n").encode("utf-8"))
        self.proc.stdin.flush()

    def _read_loop(self, proc: subprocess.Popen) -> None:
        assert proc.stdout
        for raw in proc.stdout:
            try:
                msg = json.loads(raw.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                continue
            kind = msg.get("type")
            pending = self._pending
            if kind == "ready":
                self._ready.set()
            elif kind == "progress":
                if pending and pending["job_id"] == msg.get("job_id"):
                    pending["on_progress"](msg)
            elif kind in ("result", "error"):
                if pending and pending["job_id"] == msg.get("job_id"):
                    pending["result"] = msg
                    pending["event"].set()
            elif kind in ("unloaded", "pong"):
                self._ack.set()
        # o processo terminou (fechado, cancelado ou travou)
        pending = self._pending
        if pending and not pending["event"].is_set():
            pending["result"] = {"type": "killed" if self._killed else "died"}
            pending["event"].set()

    # ---------- comandos ----------

    def run_generate(self, payload: dict, on_progress: Callable[[dict], None]) -> dict:
        return self.run_command("generate", payload, on_progress)

    def run_command(self, cmd: str, payload: dict, on_progress: Callable[[dict], None]) -> dict:
        """Envia um comando (generate, texture ou image) e espera o resultado; um comando por vez."""
        job_id = payload["job_id"]
        with self._busy:
            with self._lock:
                if job_id in self._cancelled:  # cancelado antes de começar
                    self._cancelled.discard(job_id)
                    raise WorkerCancelled()
                if not self.alive():
                    self._start()
                pending = {"job_id": job_id, "event": threading.Event(), "result": None,
                           "on_progress": on_progress}
                self._pending = pending
                if job_id in self._cancelled:  # cancelado enquanto o processo iniciava
                    self._cancelled.discard(job_id)
                    self._pending = None
                    raise WorkerCancelled()
                try:
                    self._send({"cmd": cmd, **payload})
                except OSError:
                    pending["result"] = {"type": "died"}
                    pending["event"].set()
            pending["event"].wait()
            self._pending = None
            self._cancelled.discard(job_id)
        result = pending["result"] or {"type": "died"}
        kind = result["type"]
        if kind in ("result", "error"):
            loaded = result.get("loaded")
            self.loaded = {"engine": loaded[0], "device": loaded[1]} if loaded else None
        if kind == "result":
            return result
        if kind == "error":
            raise WorkerError(result.get("message") or "Erro desconhecido.", result.get("traceback"))
        self.loaded = None
        if kind == "killed":
            raise WorkerCancelled()
        raise WorkerError(
            "O processo de geração parou inesperadamente. Detalhes em data/logs/worker.log."
        )

    def cancel_job(self, job_id: str) -> None:
        """Cancela o trabalho: se ele já está no worker, encerra o processo."""
        self._cancelled.add(job_id)
        pending = self._pending
        if pending and pending["job_id"] == job_id:
            self.kill()

    def unload(self) -> None:
        with self._lock:
            if not self.alive():
                return
            self._ack.clear()
            self._send({"cmd": "unload"})
        self._ack.wait(30)
        self.loaded = None

    def kill(self) -> None:
        proc = self.proc
        if proc is not None and proc.poll() is None:
            self._killed = True
            proc.kill()
            try:
                proc.wait(10)
            except subprocess.TimeoutExpired:
                pass
        self.loaded = None

    def shutdown(self) -> None:
        proc = self.proc
        if proc is None or proc.poll() is not None:
            return
        try:
            with self._lock:
                self._send({"cmd": "exit"})
            proc.wait(8)
        except (OSError, subprocess.TimeoutExpired):
            self.kill()
