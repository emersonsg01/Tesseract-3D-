"""Barramento de eventos: threads publicam, a interface recebe por SSE."""
from __future__ import annotations

import asyncio
import logging
import threading
from typing import AsyncIterator, Callable

log = logging.getLogger(__name__)


class EventBus:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._queues: list[tuple[asyncio.AbstractEventLoop, asyncio.Queue]] = []
        self._callbacks: list[Callable[[dict], None]] = []

    def publish(self, event: dict) -> None:
        with self._lock:
            queues = list(self._queues)
            callbacks = list(self._callbacks)
        for loop, queue in queues:
            try:
                loop.call_soon_threadsafe(_put_latest, queue, event)
            except RuntimeError:
                pass  # o loop já foi encerrado
        for cb in callbacks:
            try:
                cb(event)
            except Exception:  # um ouvinte com erro não derruba os outros
                log.exception("erro num ouvinte de eventos")

    def subscribe_callback(self, cb: Callable[[dict], None]) -> Callable[[], None]:
        with self._lock:
            self._callbacks.append(cb)

        def unsubscribe() -> None:
            with self._lock:
                if cb in self._callbacks:
                    self._callbacks.remove(cb)

        return unsubscribe

    def open_queue(self) -> tuple[asyncio.Queue, Callable[[], None]]:
        """Fila de eventos para quem precisa controlar a espera (SSE com sinal de vida)."""
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue = asyncio.Queue(maxsize=2000)
        entry = (loop, queue)
        with self._lock:
            self._queues.append(entry)

        def close() -> None:
            with self._lock:
                if entry in self._queues:
                    self._queues.remove(entry)

        return queue, close

    async def stream(self) -> AsyncIterator[dict]:
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue = asyncio.Queue(maxsize=2000)
        entry = (loop, queue)
        with self._lock:
            self._queues.append(entry)
        try:
            while True:
                yield await queue.get()
        finally:
            with self._lock:
                if entry in self._queues:
                    self._queues.remove(entry)


def _put_latest(queue: asyncio.Queue, event: dict) -> None:
    if queue.full():
        try:
            queue.get_nowait()
        except asyncio.QueueEmpty:
            pass
    queue.put_nowait(event)
