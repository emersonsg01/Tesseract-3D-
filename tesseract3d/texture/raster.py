"""Rasterizador 2D em numpy: diz que triângulo cobre cada pixel e com que pesos (baricêntricas).

Serve para cozer a textura no espaço UV. Não usa PyTorch: roda no processo principal.
"""
from __future__ import annotations

import numpy as np

EPS = 1e-6  # tolerância do teste "dentro do triângulo": pixels exatamente na aresta entram


def rasterize_2d(points: np.ndarray, faces: np.ndarray, height: int, width: int,
                 batch: int = 4_000_000) -> tuple[np.ndarray, np.ndarray]:
    """Rasteriza triângulos 2D (coordenadas em pixels, centro do pixel em x+0,5 e y+0,5).

    Devolve face_id (H, W) int32, com -1 no fundo, e bary (H, W, 3) float32. Onde dois triângulos
    cobrem o mesmo pixel, vence o de menor índice. Os pixels candidatos (a caixa de cada triângulo)
    são testados em lotes de no máximo `batch`, para a memória não crescer com a resolução.
    """
    pts = np.asarray(points, dtype=np.float64)
    tris = np.asarray(faces, dtype=np.int64).reshape(-1, 3)
    face_id = np.full(height * width, -1, dtype=np.int32)
    bary = np.zeros((height * width, 3), dtype=np.float32)
    if len(tris) == 0 or height <= 0 or width <= 0:
        return face_id.reshape(height, width), bary.reshape(height, width, 3)

    t = pts[tris]  # (F, 3, 2)
    a, b, c = t[:, 0], t[:, 1], t[:, 2]
    area2 = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])
    # primeiro e último pixel cujo centro cai dentro da caixa do triângulo
    lo = np.ceil(t.min(axis=1) - 0.5 - EPS).astype(np.int64)
    hi = np.floor(t.max(axis=1) - 0.5 + EPS).astype(np.int64)
    x0, y0 = np.maximum(lo[:, 0], 0), np.maximum(lo[:, 1], 0)
    x1, y1 = np.minimum(hi[:, 0], width - 1), np.minimum(hi[:, 1], height - 1)
    ok = (x1 >= x0) & (y1 >= y0) & (np.abs(area2) > 1e-12)
    fidx = np.nonzero(ok)[0]
    if len(fidx) == 0:
        return face_id.reshape(height, width), bary.reshape(height, width, 3)

    # triângulos grandes viram faixas de linhas, para cada pedaço caber num lote
    nx = (x1 - x0 + 1)[fidx]
    ny = (y1 - y0 + 1)[fidx]
    rows = np.maximum(1, batch // nx)
    pieces = -(-ny // rows)
    pf = np.repeat(fidx, pieces)
    k = np.arange(len(pf)) - np.repeat(np.cumsum(pieces) - pieces, pieces)
    prow = np.repeat(rows, pieces)
    py0 = np.repeat(y0[fidx], pieces) + k * prow
    py1 = np.minimum(py0 + prow - 1, np.repeat(y1[fidx], pieces))
    pnx = np.repeat(nx, pieces)
    count = pnx * (py1 - py0 + 1)

    start = 0
    total = np.cumsum(count)
    while start < len(pf):
        base = total[start - 1] if start else 0
        stop = int(np.searchsorted(total, base + batch, side="right"))
        stop = max(stop, start + 1)
        sl = slice(start, stop)
        cnt = count[sl]
        n = int(cnt.sum())
        f = np.repeat(pf[sl], cnt)
        local = np.arange(n, dtype=np.int64) - np.repeat(np.cumsum(cnt) - cnt, cnt)
        w = np.repeat(pnx[sl], cnt)
        px = np.repeat(x0[pf[sl]], cnt) + local % w
        py = np.repeat(py0[sl], cnt) + local // w
        del local, w
        cx, cy = px + 0.5, py + 0.5
        ax, ay = a[f, 0], a[f, 1]
        d = area2[f]
        w1 = ((cx - ax) * (c[f, 1] - ay) - (cy - ay) * (c[f, 0] - ax)) / d
        w2 = ((b[f, 0] - ax) * (cy - ay) - (b[f, 1] - ay) * (cx - ax)) / d
        w0 = 1.0 - w1 - w2
        inside = (w0 >= -EPS) & (w1 >= -EPS) & (w2 >= -EPS)
        lin = (py * width + px)[inside]
        # os candidatos vêm em ordem de face: a primeira ocorrência de cada pixel é a de menor índice
        uniq, first = np.unique(lin, return_index=True)
        free = face_id[uniq] < 0
        uniq, first = uniq[free], first[free]
        face_id[uniq] = f[inside][first]
        bary[uniq] = np.stack([w0[inside][first], w1[inside][first], w2[inside][first]], axis=1)
        start = stop
    return face_id.reshape(height, width), bary.reshape(height, width, 3)
