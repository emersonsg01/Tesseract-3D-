"""Extração da superfície em blocos, para resoluções altas (até 2048).

O campo (logits do Hunyuan3D, densidade do TripoSR) é amostrado de forma hierárquica:
uma grade grossa inteira e, a cada nível mais fino, só a faixa perto da superfície.
Os níveis até `dense_limit` cabem inteiros na memória; os mais finos são feitos em blocos
de `tile` células, cada um com a sua margem, e o marching cubes roda bloco a bloco.
Blocos vizinhos usam os mesmos valores na face que dividem, então a malha fecha sem frestas.
"""
from __future__ import annotations

from typing import Callable

import numpy as np
import torch
import torch.nn.functional as F

Field = Callable[[torch.Tensor], torch.Tensor]
Progress = Callable[[float, str], None]
HALO = 3  # margem, em amostras de cada nível, para o bloco enxergar os vizinhos


def levels_for(resolution: int, base_max: int = 64) -> list[int]:
    """Resolução de cada nível, da grade grossa até a final (cada uma o dobro da anterior)."""
    levels = [int(resolution)]
    while levels[-1] > base_max and levels[-1] % 2 == 0:
        levels.append(levels[-1] // 2)
    return levels[::-1]


def _near_surface(v: torch.Tensor, band: float | None) -> torch.Tensor:
    """Amostras com troca de sinal para algum vizinho, ou com |valor| < band."""
    inside = v > 0
    ns = torch.zeros_like(inside)
    for dim in range(3):
        n = inside.shape[dim]
        if n < 2:
            continue
        diff = inside.narrow(dim, 0, n - 1) != inside.narrow(dim, 1, n - 1)
        ns.narrow(dim, 0, n - 1).logical_or_(diff)
        ns.narrow(dim, 1, n - 1).logical_or_(diff)
    if band:
        ns.logical_or_((v < band) & (v > -band))
    return ns


def _dilate(mask: torch.Tensor, radius: int) -> torch.Tensor:
    """Dilatação por um cubo de raio `radius` (separável: um eixo por vez)."""
    out = mask.clone()
    for dim in range(3):
        src = out.clone()
        n = src.shape[dim]
        for s in range(1, min(radius, n - 1) + 1):
            out.narrow(dim, s, n - s).logical_or_(src.narrow(dim, 0, n - s))
            out.narrow(dim, 0, n - s).logical_or_(src.narrow(dim, s, n - s))
    return out


def _upsample(v: torch.Tensor) -> torch.Tensor:
    """Dobra a resolução: amostras pares = grossas, ímpares = interpolação linear."""
    size = tuple(2 * s - 1 for s in v.shape)
    return F.interpolate(v[None, None], size=size, mode="trilinear", align_corners=True)[0, 0]


class _Sampler:
    def __init__(self, field: Field, bounds: float, chunk: int, device: torch.device) -> None:
        self.field, self.bounds, self.chunk, self.device = field, float(bounds), max(1, int(chunk)), device

    def __call__(self, idx: torch.Tensor, n: int) -> torch.Tensor:
        step = 2.0 * self.bounds / n
        out = torch.empty(len(idx), dtype=torch.float32, device=self.device)
        for s in range(0, len(idx), self.chunk):
            pts = idx[s : s + self.chunk].to(torch.float32) * step - self.bounds
            out[s : s + self.chunk] = self.field(pts).reshape(-1).to(torch.float32)
        return out


def _refine(sample, v_c, ns_c, lo_c, n_f, lo_f, hi_f, final: bool) -> torch.Tensor:
    """Valores do nível fino (n_f células) na caixa [lo_f, hi_f] (índices globais, inclusive).

    v_c e ns_c são o nível grosso numa caixa que começa em lo_c e cobre a caixa fina. Perto da
    superfície o campo é consultado; longe, vale a interpolação do nível grosso (mesmo sinal)."""
    grow_coarse, grow_fine = (0, 2) if final else (1, 1)
    active = _dilate(ns_c, grow_coarse)
    mask = torch.zeros(tuple(2 * s - 1 for s in v_c.shape), dtype=torch.bool, device=v_c.device)
    mask[::2, ::2, ::2] = active
    mask = _dilate(mask, grow_fine)
    vals = _upsample(v_c)
    box = tuple(slice(lo_f[a] - 2 * lo_c[a], hi_f[a] - 2 * lo_c[a] + 1) for a in range(3))
    mask, vals = mask[box], vals[box].contiguous()
    idx = mask.nonzero()
    if len(idx):
        offset = torch.tensor(lo_f, dtype=idx.dtype, device=idx.device)
        vals[idx[:, 0], idx[:, 1], idx[:, 2]] = sample(idx + offset, n_f)
    return vals


def _tile_values(sample, v_d, ns_d, d: int, finer: list[int], lo, hi, band) -> torch.Tensor:
    """Valores do nível final num bloco, refinando a partir do nível denso d com margem."""
    boxes = [(lo, hi)]  # do nível final para o grosso
    for lv in reversed([d, *finer[:-1]]):
        flo, fhi = boxes[-1]
        boxes.append((
            tuple(max(0, x // 2 - HALO) for x in flo),
            tuple(min(lv, -(-x // 2) + HALO) for x in fhi),
        ))
    boxes.reverse()
    clo, chi = boxes[0]
    sl = tuple(slice(clo[a], chi[a] + 1) for a in range(3))
    vals, ns = v_d[sl], ns_d[sl]
    for k, lv in enumerate(finer):
        flo, fhi = boxes[k + 1]
        final = lv == finer[-1]
        vals = _refine(sample, vals, ns, boxes[k][0], lv, flo, fhi, final)
        if not final:
            ns = _near_surface(vals, band)
    return vals


def _face(arr: np.ndarray, axis: int, index: int) -> np.ndarray:
    sl = [slice(None)] * 3
    sl[axis] = index
    return arr[tuple(sl)]


def _weld(verts: np.ndarray, faces: np.ndarray, tile: int) -> tuple[np.ndarray, np.ndarray]:
    """Junta vértices com coordenadas idênticas e tira as faces que ficam com vértice repetido.

    Só dois casos põem vértices no mesmo lugar: o mesmo vértice visto pelos dois blocos de uma
    divisa, e vértices de arestas diferentes que caem exatamente sobre uma amostra de valor zero
    (vários do mesmo bloco). Juntar só os da divisa quebraria a malha nesses pontos."""
    suspect = (np.mod(verts, tile) == 0).any(axis=1) | (verts == np.round(verts)).all(axis=1)
    if suspect.any():
        keep = ~suspect
        kept = int(keep.sum())
        new = np.empty(len(verts), dtype=np.int64)
        new[keep] = np.arange(kept)
        uniq, inverse = np.unique(verts[suspect], axis=0, return_inverse=True)
        new[suspect] = kept + np.asarray(inverse).reshape(-1)
        verts, faces = np.concatenate([verts[keep], uniq]), new[faces]
    bad = (faces[:, 0] == faces[:, 1]) | (faces[:, 1] == faces[:, 2]) | (faces[:, 0] == faces[:, 2])
    if bad.any():
        faces = faces[~bad]
        used = np.zeros(len(verts), dtype=bool)
        used[faces.ravel()] = True
        verts, faces = verts[used], (np.cumsum(used) - 1)[faces]
    return verts, faces


def _signed_volume(verts: np.ndarray, faces: np.ndarray, chunk: int = 2_000_000) -> float:
    total = 0.0
    for s in range(0, len(faces), chunk):
        t = verts[faces[s : s + chunk]]
        total += float(np.einsum("ij,ij->i", t[:, 0], np.cross(t[:, 1], t[:, 2])).sum())
    return total / 6.0


def extract_surface(
    field: Field,
    resolution: int,
    *,
    bounds: float = 1.0,
    band: float | None = None,
    dense_limit: int = 512,
    tile: int = 128,
    chunk: int = 65536,
    device: str | torch.device = "cpu",
    progress: Progress | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Malha (vértices float32, faces int64) da superfície {campo = 0}, com as normais para fora.

    `field` recebe pontos (K, 3) em [-bounds, bounds]³ e devolve K valores; o sinal separa dentro
    de fora. `band` também marca como perto da superfície as amostras com |valor| < band, o que
    salva partes mais finas que a grade grossa."""
    from skimage.measure import marching_cubes

    report = progress or (lambda _f, _m: None)
    device = torch.device(device)
    levels = levels_for(resolution)
    n = levels[-1]
    sample = _Sampler(field, bounds, chunk, device)

    # 1) níveis densos: a grade inteira de cada nível fica na memória
    dense = [lv for lv in levels if lv <= dense_limit] or levels[:1]
    n0 = dense[0]
    idx = torch.stack(torch.meshgrid(*(torch.arange(n0 + 1, device=device),) * 3, indexing="ij"), -1)
    v = sample(idx.reshape(-1, 3), n0).reshape((n0 + 1,) * 3)
    del idx
    for k in range(1, len(dense)):
        report(0.1 * k / len(dense), "Amostrando a forma")
        full = (dense[k],) * 3
        v = _refine(sample, v, _near_surface(v, band), (0, 0, 0), dense[k], (0, 0, 0), full, dense[k] == n)
    d = dense[-1]
    finer = [lv for lv in levels if lv > d]
    ns_d = _near_surface(v, band) if finer else None

    # 2) blocos do nível final; os que não chegam perto da superfície ficam de fora
    f = n // d
    tile = min(n, max(f, (int(tile) // f) * f))
    count = -(-n // tile)
    near = _dilate(ns_d, HALO) if finer else None
    tiles = []
    for ti in range(count):
        for tj in range(count):
            for tk in range(count):
                lo = (ti * tile, tj * tile, tk * tile)
                hi = tuple(min(x + tile, n) for x in lo)
                if near is not None and not bool(near[tuple(slice(lo[a] // f, hi[a] // f + 1) for a in range(3))].any()):
                    continue
                tiles.append(((ti, tj, tk), lo, hi))
    del near

    verts_out, faces_out, total = [], [], 0
    shared: dict = {}  # faces "+" de cada bloco, para o vizinho usar os mesmos valores
    for i, (key, lo, hi) in enumerate(tiles):
        report(0.1 + 0.9 * i / len(tiles), f"Extraindo a superfície (bloco {i + 1} de {len(tiles)})")
        if finer:
            vals = _tile_values(sample, v, ns_d, d, finer, lo, hi, band)
        else:
            vals = v[lo[0] : hi[0] + 1, lo[1] : hi[1] + 1, lo[2] : hi[2] + 1]
        arr = vals.detach().to("cpu", torch.float32).numpy().copy()
        ti, tj, tk = key
        for axis, before in ((0, (ti - 1, tj, tk)), (1, (ti, tj - 1, tk)), (2, (ti, tj, tk - 1))):
            face = shared.pop((axis, before), None)
            if face is not None:
                _face(arr, axis, 0)[...] = face
        for axis in range(3):
            shared[(axis, key)] = _face(arr, axis, -1).copy()
        if not (arr.min() < 0.0 < arr.max()):
            continue
        verts, faces, _normals, _values = marching_cubes(arr, 0.0)
        verts_out.append(verts.astype(np.float64) + np.asarray(lo, dtype=np.float64))
        faces_out.append(faces.astype(np.int64) + total)
        total += len(verts)

    if not faces_out:
        raise ValueError("Nenhuma superfície encontrada no campo.")
    verts, faces = _weld(np.concatenate(verts_out), np.concatenate(faces_out), tile)
    if _signed_volume(verts - n / 2.0, faces) < 0:
        faces = np.ascontiguousarray(faces[:, ::-1])
    report(1.0, "Superfície pronta")
    world = (verts * (2.0 * bounds / n) - bounds).astype(np.float32)
    return world, faces
