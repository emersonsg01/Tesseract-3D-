"""Leva a cor do campo para a malha: textura em UV nas malhas leves, cor por vértice nas densas."""
from __future__ import annotations

import numpy as np

from ..mesh.types import PolyMesh
from .field import ColorField
from .raster import rasterize_2d
from .uv import unwrap

UV_MAX_FACES = 200_000  # acima disso o desdobramento passa de ~10 s e a cor por vértice já guarda o detalhe
DILATE_PX = 8  # a cor das bordas das ilhas avança este tanto, para a costura não mostrar fundo


def _dilate(tex: np.ndarray, covered: np.ndarray, steps: int) -> np.ndarray:
    """Avança a cor das ilhas sobre o fundo, um pixel por passo (média dos vizinhos já preenchidos)."""
    import cv2

    col = tex.astype(np.float32)
    filled = covered.astype(np.float32)
    for _ in range(steps):
        num = cv2.blur(col * filled[..., None], (3, 3), borderType=cv2.BORDER_CONSTANT)
        den = cv2.blur(filled, (3, 3), borderType=cv2.BORDER_CONSTANT)
        grow = (filled == 0) & (den > 1e-6)
        if not grow.any():
            break
        col[grow] = num[grow] / den[grow][:, None]
        filled[grow] = 1.0
    out = np.clip(np.round(col), 0, 255).astype(np.uint8)
    if covered.any():
        # o resto do fundo recebe a cor média: nas miniaturas (mipmaps) a borda não escurece
        out[filled == 0] = tex[covered].mean(axis=0).astype(np.uint8)
    return out


def bake_texture(mesh_uv: PolyMesh, field: ColorField, size: int) -> np.ndarray:
    """Textura (size, size, 3): cada texel coberto recebe a cor do campo no ponto 3D correspondente."""
    tris, _ = mesh_uv.triangulate()
    uv = mesh_uv.uv.astype(np.float64)
    pixels = np.column_stack([uv[:, 0] * size, (1.0 - uv[:, 1]) * size])  # v para cima, linha 0 no topo
    face_id, bary = rasterize_2d(pixels, tris, size, size)
    covered = face_id >= 0
    tex = np.zeros((size, size, 3), dtype=np.uint8)
    if covered.any():
        corners = mesh_uv.vertices[tris[face_id[covered]]]  # (N, 3, 3)
        points = (corners * bary[covered][..., None]).sum(axis=1)
        tex[covered] = field.sample(points)
    return _dilate(tex, covered, DILATE_PX)


def apply_field(mesh: PolyMesh, field: ColorField, size: int, mesh_type: str) -> PolyMesh:
    """Low poly, quads e originais leves ganham UV e textura; malhas densas, cor por vértice."""
    if mesh_type in ("lowpoly", "quads", "original") and mesh.n_faces <= UV_MAX_FACES:
        out = unwrap(mesh, resolution=size, padding=4)
        out.texture = bake_texture(out, field, size)
    else:
        out = mesh.copy()
    rgba = np.full((out.n_vertices, 4), 255, dtype=np.uint8)
    rgba[:, :3] = field.sample(out.vertices)  # PLY e programas sem textura usam a cor por vértice
    out.vertex_colors = rgba
    out.face_colors = None
    return out
