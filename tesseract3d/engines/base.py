"""Interface comum dos motores (usada só dentro do worker)."""
from __future__ import annotations

import random
from pathlib import Path
from typing import Callable

import numpy as np
from PIL import Image

from ..mesh.types import PolyMesh
from .catalog import EngineInfo

ProgressFn = Callable[[float, str], None]


class EngineError(RuntimeError):
    """Erro com mensagem pronta para mostrar ao usuário."""


class Engine:
    def __init__(self, info: EngineInfo, models_dir: Path) -> None:
        self.info = info
        self.models_dir = Path(models_dir)
        self.device: str | None = None
        self.last_seed: int | None = None

    def load(self, device: str, progress: ProgressFn) -> None:
        raise NotImplementedError

    def unload(self) -> None:
        pass

    def generate(self, images: dict[str, Image.Image], params: dict, progress: ProgressFn) -> PolyMesh:
        raise NotImplementedError

    def generate_from_text(self, prompt: str, params: dict, progress: ProgressFn) -> PolyMesh:
        """Motores com "text" em input_modes criam a forma direto da descrição, sem imagem."""
        raise EngineError(f"O {self.info.name} cria a partir de imagens, não de texto.")

    def param(self, params: dict, key: str):
        defaults = self.info.param_defaults()
        return params.get(key, defaults.get(key))


def seed_everything(seed: int | None) -> int:
    if seed is None or int(seed) < 0:
        seed = random.SystemRandom().randint(0, 2**31 - 1)
    seed = int(seed)
    random.seed(seed)
    np.random.seed(seed % (2**32))
    try:
        import torch

        torch.manual_seed(seed)
    except ImportError:
        pass
    return seed


MAX_MESSAGE = 300  # o resto do erro vai para data/logs/worker.log


def friendly_error(exc: BaseException) -> str:
    text = str(exc)
    name = type(exc).__name__
    if isinstance(exc, EngineError):
        return text
    if "out of memory" in text.lower() or name == "OutOfMemoryError":
        return (
            "Faltou memória de vídeo. Tente o modo Placa de vídeo + RAM, feche outros programas "
            "que usam a placa ou diminua a resolução da malha."
        )
    if isinstance(exc, FileNotFoundError):
        return f"Arquivo não encontrado: {exc.filename or text}"
    first = text.strip().splitlines()[0] if text.strip() else ""
    if "Error(s) in loading state_dict" in first:
        part = first.split(" for ", 1)[-1].rstrip(":")[:60]
        return (f"Os pesos do modelo não combinam com as bibliotecas instaladas ({part}). "
                "Rode scripts/setup.ps1 de novo. Detalhes em data/logs/worker.log.")
    message = f"{name}: {first}" if first else name
    if len(message) > MAX_MESSAGE:
        return message[: MAX_MESSAGE - 1].rstrip() + "…"
    if first != text.strip():
        message += " (detalhes em data/logs/worker.log)"
    return message[: MAX_MESSAGE - 1] + "…" if len(message) > MAX_MESSAGE else message
