"""Rasterizador em PyTorch com a mesma interface e as mesmas contas do `custom_rasterizer` do Hunyuan3D-2.

O original é uma extensão CUDA compilada; esta versão roda na placa de vídeo ou no processador sem
compilar nada. Serve à pintura por IA (instalada como `sys.modules["custom_rasterizer"]`) e à
visibilidade da projeção da foto.

Contas (iguais às do kernel original):
- tela: x = (x/w · 0,5 + 0,5)·(W−1) + 0,5 e y = (y/w · 0,5 + 0,5)·(H−1) + 0,5, sem inverter y;
- centro do pixel em (px + 0,5; py + 0,5); dentro quando as três baricêntricas estão em [0, 1];
- profundidade z/w · 0,49999 + 0,5, quantizada em 2^18; vence a menor (empate: a menor face);
- índices de face começam em 1 (0 = fundo); baricêntricas com correção de perspectiva.
"""
from __future__ import annotations

import torch

MAXINT = 2147483647
_BACKGROUND = MAXINT * MAXINT + (MAXINT - 1)  # token do fundo: o resto por MAXINT dá MAXINT − 1
_DEPTH_STEPS = 2 << 17


def _screen(pos: torch.Tensor, height: int, width: int):
    w = pos[:, 3]
    x = (pos[:, 0] / w * 0.5 + 0.5) * (width - 1) + 0.5
    y = (0.5 + 0.5 * pos[:, 1] / w) * (height - 1) + 0.5
    z = pos[:, 2] / w * 0.49999 + 0.5
    return x, y, z, w


def _bary(cx, cy, x0, y0, x1, y1, x2, y2, area):
    beta = ((cx - x0) * (y2 - y0) - (cy - y0) * (x2 - x0)) / area
    gamma = ((x1 - x0) * (cy - y0) - (y1 - y0) * (cx - x0)) / area
    return 1.0 - beta - gamma, beta, gamma


def rasterize(pos: torch.Tensor, tri: torch.Tensor, resolution, clamp_depth=None, use_depth_prior: int = 0,
              batch: int = 4_000_000) -> tuple[torch.Tensor, torch.Tensor]:
    """pos (1, V, 4) ou (V, 4) em coordenadas de recorte; tri (F, 3); resolution = (H, W).

    Devolve findices (H, W) int32 e barycentric (H, W, 3) float32, no mesmo aparelho de `pos`.
    """
    if use_depth_prior:
        raise NotImplementedError("O rasterizador em PyTorch não usa profundidade prévia.")
    if pos.dim() == 3:
        pos = pos[0]
    height, width = int(resolution[0]), int(resolution[1])
    device = pos.device
    pos = pos.float()
    tri = tri.to(device).long()
    x, y, z, w = _screen(pos, height, width)
    zbuf = torch.full((height * width,), _BACKGROUND, dtype=torch.int64, device=device)

    if len(tri):
        tx, ty, tz = x[tri], y[tri], z[tri]  # (F, 3)
        area = (tx[:, 1] - tx[:, 0]) * (ty[:, 2] - ty[:, 0]) - (ty[:, 1] - ty[:, 0]) * (tx[:, 2] - tx[:, 0])
        xmin = torch.ceil(tx.min(1).values - 0.5).long().clamp(min=0)
        xmax = torch.floor(tx.max(1).values - 0.5).long().clamp(max=width - 1)
        ymin = torch.ceil(ty.min(1).values - 0.5).long().clamp(min=0)
        ymax = torch.floor(ty.max(1).values - 0.5).long().clamp(max=height - 1)
        ok = (xmax >= xmin) & (ymax >= ymin) & (area != 0) & torch.isfinite(area)
        fidx = torch.nonzero(ok).squeeze(1)
        if len(fidx):
            # triângulos grandes viram faixas de linhas para cada lote caber na memória
            nx = (xmax - xmin + 1)[fidx]
            ny = (ymax - ymin + 1)[fidx]
            rows = (batch // nx).clamp(min=1)
            pieces = (ny + rows - 1) // rows
            pf = fidx.repeat_interleave(pieces)
            k = torch.arange(len(pf), device=device) - (torch.cumsum(pieces, 0) - pieces).repeat_interleave(pieces)
            prow = rows.repeat_interleave(pieces)
            py0 = ymin[fidx].repeat_interleave(pieces) + k * prow
            py1 = torch.minimum(py0 + prow - 1, ymax[fidx].repeat_interleave(pieces))
            pnx = nx.repeat_interleave(pieces)
            count = pnx * (py1 - py0 + 1)
            total = torch.cumsum(count, 0).cpu()
            start, n_pieces = 0, len(pf)
            while start < n_pieces:
                base = int(total[start - 1]) if start else 0
                stop = max(int(torch.searchsorted(total, base + batch, right=True)), start + 1)
                cnt = count[start:stop]
                n = int(cnt.sum())
                f = pf[start:stop].repeat_interleave(cnt)
                local = torch.arange(n, device=device) - (torch.cumsum(cnt, 0) - cnt).repeat_interleave(cnt)
                wide = pnx[start:stop].repeat_interleave(cnt)
                px = xmin[pf[start:stop]].repeat_interleave(cnt) + local % wide
                py = py0[start:stop].repeat_interleave(cnt) + torch.div(local, wide, rounding_mode="floor")
                del local, wide
                alpha, beta, gamma = _bary(px.float() + 0.5, py.float() + 0.5, tx[f, 0], ty[f, 0],
                                           tx[f, 1], ty[f, 1], tx[f, 2], ty[f, 2], area[f])
                inside = ((alpha >= 0) & (alpha <= 1) & (beta >= 0) & (beta <= 1) & (gamma >= 0) & (gamma <= 1))
                depth = alpha * tz[f, 0] + beta * tz[f, 1] + gamma * tz[f, 2]
                token = (depth * _DEPTH_STEPS).to(torch.int64) * MAXINT + (f + 1)
                zbuf.scatter_reduce_(0, (py * width + px)[inside], token[inside], reduce="amin")
                start = stop

    face = torch.remainder(zbuf, MAXINT)
    background = face == MAXINT - 1
    findices = torch.where(background, torch.zeros_like(face), face).to(torch.int32)
    bary = torch.zeros((height * width, 3), dtype=torch.float32, device=device)
    pix = torch.nonzero(~background).squeeze(1)
    if len(pix):
        fv = tri[findices[pix].long() - 1]  # (N, 3) vértices da face vencedora
        cx = (pix % width).float() + 0.5
        cy = torch.div(pix, width, rounding_mode="floor").float() + 0.5
        area = (x[fv[:, 1]] - x[fv[:, 0]]) * (y[fv[:, 2]] - y[fv[:, 0]]) - \
            (y[fv[:, 1]] - y[fv[:, 0]]) * (x[fv[:, 2]] - x[fv[:, 0]])
        alpha, beta, gamma = _bary(cx, cy, x[fv[:, 0]], y[fv[:, 0]], x[fv[:, 1]], y[fv[:, 1]],
                                   x[fv[:, 2]], y[fv[:, 2]], area)
        b = torch.stack([alpha / w[fv[:, 0]], beta / w[fv[:, 1]], gamma / w[fv[:, 2]]], dim=1)
        bary[pix] = b / b.sum(dim=1, keepdim=True)
    return findices.view(height, width), bary.view(height, width, 3)


def interpolate(col: torch.Tensor, findices: torch.Tensor, barycentric: torch.Tensor,
                tri: torch.Tensor) -> torch.Tensor:
    """Mistura um atributo por vértice (1, V, C) com as baricêntricas; devolve (1, H, W, C)."""
    f = findices - 1 + (findices == 0)
    vcol = col[0, tri.long()[f.long()]]
    result = barycentric.view(*barycentric.shape, 1) * vcol
    result = torch.sum(result, dim=-2)
    return result.view(1, *result.shape)
