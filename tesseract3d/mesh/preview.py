"""Miniatura de um modelo: vista de três quartos, com a cor da malha e uma luz simples, fundo transparente.

Serve de miniatura para os trabalhos que não têm foto (os motores que criam direto do texto).
"""
from __future__ import annotations

import numpy as np
from PIL import Image

from ..texture.raster import rasterize_2d
from .types import PolyMesh

GREY = np.array([200.0, 204.0, 210.0])
LIGHT = np.array([0.35, 0.55, 1.0]) / np.linalg.norm([0.35, 0.55, 1.0])


def _view(yaw_deg: float, elevation_deg: float) -> np.ndarray:
    """Gira em torno de Y (yaw) e depois inclina em torno de X: a câmera olha de +Z, um pouco de cima."""
    y, e = np.radians(yaw_deg), np.radians(elevation_deg)
    turn = np.array([[np.cos(y), 0, np.sin(y)], [0, 1, 0], [-np.sin(y), 0, np.cos(y)]])
    tilt = np.array([[1, 0, 0], [0, np.cos(e), -np.sin(e)], [0, np.sin(e), np.cos(e)]])
    return tilt @ turn


def _colors(mesh: PolyMesh, tri_face: np.ndarray, tris: np.ndarray, face_id: np.ndarray,
            bary: np.ndarray) -> np.ndarray:
    hit = face_id >= 0
    out = np.zeros((*face_id.shape, 3))
    if mesh.vertex_colors is not None:
        rgb = mesh.vertex_colors[:, :3].astype(np.float64)
        corners = rgb[tris[face_id[hit]]]  # (N, 3 cantos, 3 canais)
        out[hit] = np.einsum("nk,nkc->nc", bary[hit], corners)
    elif mesh.face_colors is not None:
        out[hit] = mesh.face_colors[tri_face[face_id[hit]], :3]
    else:
        out[hit] = GREY
    return out


def render_preview(mesh: PolyMesh, size: int = 256, yaw: float = -30.0, elevation: float = 20.0) -> Image.Image:
    """Imagem RGBA (size × size) do modelo visto de três quartos, ocupando 90% do quadro."""
    tris, tri_face = mesh.triangulate()
    rgba = np.zeros((size, size, 4), dtype=np.uint8)
    if len(tris) == 0:
        return Image.fromarray(rgba, "RGBA")
    v = mesh.vertices @ _view(yaw, elevation).T
    lo, hi = v[:, :2].min(0), v[:, :2].max(0)
    scale = 0.9 * size / max(float((hi - lo).max()), 1e-9)
    center = (lo + hi) / 2
    pts = np.empty((len(v), 2))
    pts[:, 0] = (v[:, 0] - center[0]) * scale + size / 2
    pts[:, 1] = size / 2 - (v[:, 1] - center[1]) * scale  # Y da imagem cresce para baixo
    # pintor: o rasterizador fica com o triângulo de menor índice, então o mais perto da câmera (+Z) vem antes
    order = np.argsort(-v[tris].mean(axis=1)[:, 2], kind="stable")
    tris, tri_face = tris[order], tri_face[order]
    face_id, bary = rasterize_2d(pts, tris, size, size)
    hit = face_id >= 0
    normals = np.cross(v[tris[:, 1]] - v[tris[:, 0]], v[tris[:, 2]] - v[tris[:, 0]])
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
    shade = 0.35 + 0.65 * np.abs(normals @ LIGHT)  # duas faces: a luz vale dos dois lados
    color = _colors(mesh, tri_face, tris, face_id, bary)
    color[hit] *= shade[face_id[hit], None]
    rgba[:, :, :3] = np.clip(color, 0, 255).astype(np.uint8)
    rgba[:, :, 3] = np.where(hit, 255, 0)
    return Image.fromarray(rgba, "RGBA")
