"""Modelos de teste, sem IA: esfera colorida e imagem de um círculo (para testes e para verificar a instalação)."""
from __future__ import annotations

import time

import numpy as np

from ..mesh.types import PolyMesh
from .base import Engine, EngineError, seed_everything


class DebugEngine(Engine):
    def load(self, device, progress) -> None:
        self.device = "cpu"

    def generate(self, images, params, progress) -> PolyMesh:
        import trimesh

        self.last_seed = seed_everything(params.get("seed", -1))
        delay = float(self.param(params, "delay"))
        steps = 10
        for i in range(steps):
            time.sleep(delay / steps)
            progress((i + 1) / steps, f"Passo {i + 1} de {steps}")
        if self.param(params, "fail"):
            raise EngineError("Erro simulado pelo motor de teste.")
        sphere = trimesh.creation.icosphere(subdivisions=int(self.param(params, "subdivisions")), radius=0.5)
        verts = sphere.vertices * [1.0, 1.0 + 0.15 * (len(images) - 1), 1.0]
        first = next(iter(images.values()))
        rgba = np.asarray(first.convert("RGBA")).reshape(-1, 4)
        visible = rgba[rgba[:, 3] > 10]
        base = visible[:, :3].mean(0) if len(visible) else np.array([122, 150, 184])
        t = (verts[:, 1] - verts[:, 1].min()) / max(np.ptp(verts[:, 1]), 1e-9)
        colors = np.clip(base[None] * (0.55 + 0.45 * t[:, None]), 0, 255)
        return PolyMesh(verts, sphere.faces, vertex_colors=colors.astype(np.uint8))


def prompt_color(prompt: str) -> tuple[int, int, int]:
    """Cor do motor de teste de texto: sai do próprio texto, para o teste ver que ele chegou ao motor."""
    rng = np.random.default_rng(sum(prompt.encode("utf-8")))
    return tuple(int(c) for c in rng.integers(40, 220, 3))


class DebugText(Engine):
    """Texto → esfera com a cor tirada do texto, sem imagem no meio (como os motores de texto direto)."""

    def load(self, device, progress) -> None:
        self.device = "cpu"

    def generate_from_text(self, prompt: str, params: dict, progress) -> PolyMesh:
        import trimesh

        self.last_seed = seed_everything(params.get("seed", -1))
        delay = float(self.param(params, "delay"))
        for i in range(4):
            time.sleep(delay / 4)
            progress((i + 1) / 4, f"Passo {i + 1} de 4")
        sphere = trimesh.creation.icosphere(subdivisions=3, radius=0.5)
        colors = np.tile(np.array(prompt_color(prompt), dtype=np.uint8), (len(sphere.vertices), 1))
        return PolyMesh(sphere.vertices, sphere.faces, vertex_colors=colors)


class DebugImage(Engine):
    """Texto → imagem de teste: um círculo com a cor tirada do texto e da semente, sobre fundo branco."""

    def load(self, device, progress) -> None:
        self.device = "cpu"

    def generate_image(self, prompt: str, params: dict, progress):
        from PIL import Image, ImageDraw

        self.last_seed = seed_everything(params.get("seed", -1))
        delay = float(self.param(params, "delay"))
        for i in range(4):
            time.sleep(delay / 4)
            progress((i + 1) / 4, f"Passo {i + 1} de 4")
        width, height = int(params.get("width", 1024)), int(params.get("height", 1024))
        rng = np.random.default_rng(self.last_seed + sum(prompt.encode("utf-8")))
        color = tuple(int(c) for c in rng.integers(40, 220, 3))
        img = Image.new("RGB", (width, height), "white")
        r = min(width, height) * 0.3
        ImageDraw.Draw(img).ellipse((width / 2 - r, height / 2 - r, width / 2 + r, height / 2 + r), fill=color)
        return img
