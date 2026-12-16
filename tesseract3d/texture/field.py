"""Campo de cor: pontos coloridos sobre a superfície (vindos da projeção da foto ou da pintura por IA).

É calculado uma vez por trabalho e configuração de textura; cada variante só consulta o campo.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

QUERY_CHUNK = 1_000_000


class ColorField:
    def __init__(self, points: np.ndarray, colors: np.ndarray) -> None:
        self.points = np.ascontiguousarray(points, dtype=np.float32).reshape(-1, 3)
        self.colors = np.ascontiguousarray(colors, dtype=np.uint8).reshape(-1, 3)
        if len(self.points) != len(self.colors) or len(self.points) == 0:
            raise ValueError("O campo de cor precisa de pontos e cores na mesma quantidade.")
        self._tree = None

    def __len__(self) -> int:
        return len(self.points)

    def sample(self, points: np.ndarray, k: int = 4) -> np.ndarray:
        """Cor em cada ponto: média dos k vizinhos mais próximos, com peso 1/distância."""
        from scipy.spatial import cKDTree

        if self._tree is None:
            self._tree = cKDTree(self.points)
        pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
        k = max(1, min(int(k), len(self.points)))
        out = np.empty((len(pts), 3), dtype=np.uint8)
        for start in range(0, len(pts), QUERY_CHUNK):
            chunk = pts[start:start + QUERY_CHUNK]
            dist, idx = self._tree.query(chunk, k=k, workers=-1)
            if k == 1:
                out[start:start + len(chunk)] = self.colors[idx]
                continue
            w = 1.0 / np.maximum(dist, 1e-9)
            mix = (self.colors[idx].astype(np.float32) * w[..., None]).sum(axis=1) / w.sum(axis=1, keepdims=True)
            out[start:start + len(chunk)] = np.clip(np.round(mix), 0, 255).astype(np.uint8)
        return out

    def save(self, path: str | Path) -> None:
        np.savez(path, points=self.points, colors=self.colors)

    @classmethod
    def load(cls, path: str | Path) -> "ColorField":
        with np.load(path) as data:
            return cls(data["points"], data["colors"])


def cover(base: ColorField, top: ColorField, radius: float) -> ColorField:
    """Os pontos de top por cima de base: some de base o que fica a menos de radius de um ponto de top."""
    from scipy.spatial import cKDTree

    distance, _ = cKDTree(top.points).query(base.points, k=1, workers=-1)
    keep = distance > radius
    return ColorField(np.concatenate([base.points[keep], top.points]), np.concatenate([base.colors[keep], top.colors]))


def field_key(method: str, size: int, delight: bool) -> str:
    """Nome do campo salvo no trabalho; a remoção de luz só existe na pintura por IA."""
    key = f"{method}-{int(size)}"
    return key + "-delight" if method == "paint" and delight else key
