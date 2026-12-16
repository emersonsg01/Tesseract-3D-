"""Rasterizador em PyTorch com a mesma interface do custom_rasterizer do Hunyuan3D-2 (roda no processador)."""
from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")


def _clip(ndc_xy, z, w):
    """Coordenadas de recorte (x, y, z, w) para um ponto que deve cair em ndc_xy, com profundidade z."""
    ndc_xy = np.asarray(ndc_xy, dtype=np.float64)
    out = np.zeros((len(ndc_xy), 4))
    out[:, 0] = ndc_xy[:, 0] * w
    out[:, 1] = ndc_xy[:, 1] * w
    out[:, 2] = np.asarray(z) * w
    out[:, 3] = w
    return torch.tensor(out, dtype=torch.float32)[None]


def _screen(ndc_xy, size):
    return (np.asarray(ndc_xy, dtype=np.float64) * 0.5 + 0.5) * (size - 1) + 0.5


def test_front_triangle_wins_and_ids_start_at_one():
    from tesseract3d.texture.torch_raster import rasterize

    # triângulo 0 atrás (z = 0,5), triângulo 1 na frente (z = -0,5), os dois cobrindo o centro
    tri_ndc = [[-0.9, -0.9], [0.9, -0.9], [0.0, 0.9]]
    pos = torch.cat([_clip(tri_ndc, [0.5] * 3, np.ones(3)), _clip(tri_ndc, [-0.5] * 3, np.ones(3))], dim=1)
    tri = torch.tensor([[0, 1, 2], [3, 4, 5]], dtype=torch.int32)
    findices, bary = rasterize(pos, tri, (32, 32))
    assert findices.shape == (32, 32) and findices.dtype == torch.int32
    assert bary.shape == (32, 32, 3) and bary.dtype == torch.float32
    assert int(findices[16, 16]) == 2  # índice começa em 1: a face 1 vira 2
    assert int(findices[0, 0]) == 0 and float(bary[0, 0].abs().sum()) == 0.0
    # sem a face da frente, a de trás aparece
    findices_back, _ = rasterize(pos[:, :3], tri[:1], (32, 32))
    assert int(findices_back[16, 16]) == 1
    # y da tela cresce com o y do recorte: a ponta de cima (y = 0,9) fica nas últimas linhas
    rows = torch.nonzero(findices > 0)[:, 0]
    top_row = int(rows.max())
    assert top_row >= int(_screen([0, 0.9], 32)[1]) - 1


def test_barycentrics_are_perspective_correct():
    from tesseract3d.texture.torch_raster import rasterize

    ndc = np.array([[-1.0, -1.0], [1.0, -1.0], [-1.0, 1.0]])
    w = np.array([1.0, 2.0, 4.0])
    pos = _clip(ndc, [0.1, 0.2, 0.3], w)
    findices, bary = rasterize(pos, torch.tensor([[0, 1, 2]], dtype=torch.int32), (16, 16))
    px, py = 3, 4
    p = np.array([px + 0.5, py + 0.5])
    a, b, c = (_screen(v, 16) for v in ndc)
    m = np.column_stack([b - a, c - a])
    beta, gamma = np.linalg.solve(m, p - a)
    screen = np.array([1 - beta - gamma, beta, gamma])
    expected = (screen / w) / (screen / w).sum()
    assert int(findices[py, px]) == 1
    assert np.allclose(bary[py, px].numpy(), expected, atol=1e-5)


def test_interpolate_matches_manual_mix():
    from tesseract3d.texture.torch_raster import interpolate, rasterize

    ndc = np.array([[-1.0, -1.0], [1.0, -1.0], [-1.0, 1.0]])
    pos = _clip(ndc, [0.0, 0.0, 0.0], np.ones(3))
    tri = torch.tensor([[0, 1, 2]], dtype=torch.int32)
    findices, bary = rasterize(pos, tri, (8, 8))
    col = torch.tensor([[[1.0, 0.0], [0.0, 1.0], [0.0, 0.0]]])
    out = interpolate(col, findices.float(), bary, tri)  # o Hunyuan passa os índices como float
    assert out.shape == (1, 8, 8, 2)
    inside = findices > 0
    assert torch.allclose(out[0][inside], bary[inside][:, :2], atol=1e-6)
    assert float(out[0][~inside].abs().sum()) == 0.0
