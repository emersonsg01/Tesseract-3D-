"""Textura por projeção: as fotos de entrada pintadas sobre a malha gerada.

Cada vista é uma câmera ortográfica alinhada pela caixa do recorte da foto (ou pela foto inteira, quando o
recorte está vazio ou não há transparência). Um ponto visível recebe a cor de cada vista com peso
max(0, n·d)²; um ponto que nenhuma vista vê recebe a cor atravessada da vista mais alinhada com a sua normal,
então as costas repetem a frente quando só há a foto da frente.
"""
from __future__ import annotations

import numpy as np
from PIL import Image

from ..mesh.types import PolyMesh
from .field import ColorField
from .frames import view_basis

DEPTH_RES = 1024     # lado do mapa de profundidade de cada vista
DEPTH_TOL = 0.005    # folga da visibilidade, em fração da maior dimensão da malha
ALPHA_MIN = 128      # a partir daqui o pixel é do objeto


def sample_surface(mesh: PolyMesh, count: int, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Pontos espalhados pela área da superfície e a normal (para fora) da face de cada um."""
    verts = np.asarray(mesh.vertices, dtype=np.float64)
    tris, _ = mesh.triangulate()
    a, b, c = verts[tris[:, 0]], verts[tris[:, 1]], verts[tris[:, 2]]
    cross = np.cross(b - a, c - a)
    double_area = np.linalg.norm(cross, axis=1)
    if double_area.sum() <= 0:
        raise ValueError("A malha não tem área para receber textura.")
    rng = np.random.default_rng(seed)
    cdf = np.cumsum(double_area)
    pick = np.minimum(np.searchsorted(cdf, rng.random(count) * cdf[-1], side="right"), len(tris) - 1)
    r1, r2 = rng.random((2, count))
    s = np.sqrt(r1)
    w0, w1, w2 = 1.0 - s, s * (1.0 - r2), s * r2
    points = a[pick] * w0[:, None] + b[pick] * w1[:, None] + c[pick] * w2[:, None]
    normals = cross[pick] / np.maximum(double_area[pick], 1e-20)[:, None]
    # volume com sinal negativo: as faces giram para dentro; a normal "para fora" é a oposta
    if np.einsum("ij,ij->i", a, np.cross(b, c)).sum() < 0:
        normals = -normals
    return points, normals


def _prepare(image: Image.Image) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    """RGB em float com o fundo preenchido pela cor do objeto mais próxima, e a caixa do recorte."""
    rgba = np.asarray(image.convert("RGBA"))
    rgb = rgba[..., :3].astype(np.float32)
    mask = rgba[..., 3] >= ALPHA_MIN
    height, width = mask.shape
    if not mask.any():
        return rgb, (0, 0, width, height)
    if not mask.all():
        from scipy import ndimage

        _, (iy, ix) = ndimage.distance_transform_edt(~mask, return_indices=True)
        rgb = rgb[iy, ix]
    rows = np.flatnonzero(mask.any(axis=1))
    cols = np.flatnonzero(mask.any(axis=0))
    return rgb, (int(cols[0]), int(rows[0]), int(cols[-1]) + 1, int(rows[-1]) + 1)


def _bilinear(rgb: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Cor em (x, y) em pixels, com o centro do pixel em +0,5."""
    height, width = rgb.shape[:2]
    fx = np.clip(x - 0.5, 0, width - 1)
    fy = np.clip(y - 0.5, 0, height - 1)
    x0 = np.floor(fx).astype(np.int64)
    y0 = np.floor(fy).astype(np.int64)
    x1 = np.minimum(x0 + 1, width - 1)
    y1 = np.minimum(y0 + 1, height - 1)
    wx = (fx - x0)[:, None].astype(np.float32)
    wy = (fy - y0)[:, None].astype(np.float32)
    top = rgb[y0, x0] * (1 - wx) + rgb[y0, x1] * wx
    bottom = rgb[y1, x0] * (1 - wx) + rgb[y1, x1] * wx
    return top * (1 - wy) + bottom * wy


def _visible(verts: np.ndarray, tris: np.ndarray, basis, points: np.ndarray, tol: float,
             device: str) -> np.ndarray:
    """Pontos que a câmera da vista enxerga: não ficam atrás da superfície mais próxima no mapa de profundidade."""
    import torch

    from .torch_raster import interpolate, rasterize

    right, up, toward = basis
    u, v, d = verts @ right, verts @ up, verts @ toward
    cu, cv = (u.min() + u.max()) / 2, (v.min() + v.max()) / 2
    half = max(u.max() - u.min(), v.max() - v.min()) / 2 * 1.01 + 1e-9
    dmid, dhalf = (d.min() + d.max()) / 2, (d.max() - d.min()) / 2 * 1.01 + 1e-9
    # mais perto da câmera = profundidade menor, que é a que o rasterizador guarda
    pos = np.stack([(u - cu) / half, (v - cv) / half, -(d - dmid) / dhalf, np.ones_like(u)], axis=1)
    pos_t = torch.from_numpy(pos.astype(np.float32)).to(device)
    tri_t = torch.from_numpy(tris.astype(np.int64)).to(device)
    with torch.no_grad():
        findices, bary = rasterize(pos_t, tri_t, (DEPTH_RES, DEPTH_RES))
        depth = interpolate(torch.from_numpy(d.astype(np.float32)).to(device).view(1, -1, 1), findices, bary, tri_t)
        depth = torch.where(findices > 0, depth[0, ..., 0], torch.full_like(depth[0, ..., 0], -np.inf))
        depth = depth.cpu().numpy()

    def pixel(value: np.ndarray) -> np.ndarray:
        return np.clip(np.floor((value * 0.5 + 0.5) * (DEPTH_RES - 1) + 0.5), 0, DEPTH_RES - 1).astype(np.int64)

    col = pixel((points @ right - cu) / half)
    row = pixel((points @ up - cv) / half)
    return points @ toward >= depth[row, col] - tol


def project_views(mesh: PolyMesh, images: dict[str, Image.Image], frame: str, n_points: int = 2_000_000,
                  device: str = "cpu", seen_only: bool = False) -> ColorField:
    """Campo de cor da malha a partir das fotos de cada vista ("front", "left", "back", "right"). Com seen_only,
    só os pontos que alguma foto vê (sem a cor de reserva dos escondidos)."""
    if not images:
        raise ValueError("A projeção precisa de pelo menos uma foto.")
    verts = np.asarray(mesh.vertices, dtype=np.float64)
    tris, _ = mesh.triangulate()
    points, normals = sample_surface(mesh, int(n_points))
    tol = DEPTH_TOL * float(np.ptp(verts, axis=0).max())
    acc = np.zeros((len(points), 3), dtype=np.float32)
    weight = np.zeros(len(points), dtype=np.float32)
    fallback = np.zeros((len(points), 3), dtype=np.float32)
    best = np.full(len(points), -np.inf, dtype=np.float32)
    for view, image in images.items():
        basis = view_basis(frame, view)
        right, up, toward = basis
        rgb, (x0, y0, x1, y1) = _prepare(image)
        u, v = verts @ right, verts @ up
        umin, vmax = u.min(), v.max()
        px = x0 + (points @ right - umin) / max(u.max() - umin, 1e-9) * (x1 - x0)
        py = y0 + (vmax - points @ up) / max(vmax - v.min(), 1e-9) * (y1 - y0)
        color = _bilinear(rgb, px, py)
        align = (normals @ toward).astype(np.float32)
        seen = _visible(verts, tris, basis, points, tol, device)
        w = np.where(seen, np.maximum(align, 0) ** 2, 0).astype(np.float32)
        acc += color * w[:, None]
        weight += w
        better = align > best
        fallback[better] = color[better]
        best[better] = align[better]
    colors = np.where(weight[:, None] > 0, acc / np.maximum(weight, 1e-12)[:, None], fallback)
    if seen_only:
        points, colors = points[weight > 0], colors[weight > 0]
    return ColorField(points.astype(np.float32), np.clip(np.round(colors), 0, 255).astype(np.uint8))
