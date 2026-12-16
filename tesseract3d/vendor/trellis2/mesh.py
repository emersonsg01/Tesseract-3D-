# Portado do TRELLIS.2 (Microsoft, MIT; commit 5565d24) pelo Tesseract 3D Studio em 2026-12-15.
# A malha da grade dual flexível (o-voxel/o_voxel/convert/flexible_dual_grid.py, flexible_dual_grid_to_mesh
# fora do treino) e a leitura trilinear de atributos dos voxels (a grid_sample_3d da FlexGEMM).
#
# Mudanças: as tabelas de hash da o-voxel e da FlexGEMM (extensões CUDA) viram uma busca ordenada
# (argsort + searchsorted) em PyTorch; a opção orient é nova: o original deixa cada eixo com um sentido fixo
# e a orientação para a limpeza da CuMesh.
from __future__ import annotations

import torch

__all__ = ['flexible_dual_grid_to_mesh', 'sample_voxel_attrs']

# Os quatro voxels em volta da aresta de cada eixo de um voxel (a do canto +1, +1 nos outros dois eixos).
EDGE_NEIGHBOR_VOXEL_OFFSET = (
    ((0, 0, 0), (0, 0, 1), (0, 1, 1), (0, 1, 0)),  # x
    ((0, 0, 0), (1, 0, 0), (1, 0, 1), (0, 0, 1)),  # y
    ((0, 0, 0), (0, 1, 0), (1, 1, 0), (1, 0, 0)),  # z
)
QUAD_SPLIT_1 = (0, 1, 2, 0, 2, 3)
QUAD_SPLIT_2 = (0, 1, 3, 3, 1, 2)


class _VoxelIndex:
    """Acha o índice de um voxel pelas coordenadas: chaves ordenadas e busca binária. Aceita de -1 a grid_size."""

    def __init__(self, coords: torch.Tensor, grid_size: int):
        self.grid_size = grid_size
        self.side = grid_size + 2
        keys = self._key(coords.long())
        self.order = torch.argsort(keys)
        self.keys = keys[self.order]

    def _key(self, c: torch.Tensor) -> torch.Tensor:
        c = c + 1
        return (c[..., 0] * self.side + c[..., 1]) * self.side + c[..., 2]

    def lookup(self, coords: torch.Tensor) -> torch.Tensor:
        """O índice de cada coordenada, ou -1 onde não há voxel."""
        coords = coords.long()
        inside = ((coords >= -1) & (coords <= self.grid_size)).all(dim=-1)
        key = self._key(coords.clamp(-1, self.grid_size))
        if self.keys.numel() == 0:
            return torch.full(key.shape, -1, dtype=torch.long, device=key.device)
        pos = torch.searchsorted(self.keys, key).clamp(max=self.keys.numel() - 1)
        found = (self.keys[pos] == key) & inside
        return torch.where(found, self.order[pos], torch.full_like(pos, -1))


def flexible_dual_grid_to_mesh(coords: torch.Tensor, dual_vertices: torch.Tensor, intersected_flag: torch.Tensor,
                               split_weight: torch.Tensor, grid_size: int, aabb=(-0.5, 0.5), orient: bool = False):
    """Um vértice por voxel, em (voxel + deslocamento) · tamanho do voxel + canto da caixa, e um quadrado por
    aresta cruzada (intersected_flag [voxels, 3]) com os quatro voxels em volta presentes, cortado em dois
    triângulos na diagonal de maior produto de split_weight. coords [voxels, 3], sem a coluna do lote.

    Como no original, a face de cada eixo sai virada para o lado negativo do eixo. Com orient, cada face fica
    virada para fora do objeto (ver _faces_backward)."""
    coords = coords.long()
    device = coords.device
    voxel = (aabb[1] - aabb[0]) / grid_size
    vertices = (coords.float() + dual_vertices.float()) * voxel + aabb[0]
    owner, axis = intersected_flag.bool().nonzero(as_tuple=True)  # a ordem da máscara [voxels, 3] do original
    if owner.numel() == 0:
        return vertices, torch.zeros(0, 3, dtype=torch.long, device=device)
    offsets = torch.tensor(EDGE_NEIGHBOR_VOXEL_OFFSET, dtype=torch.long, device=device)
    connected = coords[owner][:, None, :] + offsets[axis]  # [arestas, 4, 3]
    index = _VoxelIndex(coords, grid_size).lookup(connected.reshape(-1, 3)).reshape(-1, 4)
    valid = (index >= 0).all(dim=1)
    quads = index[valid]
    weight = split_weight.reshape(-1).float()[quads]
    first = (weight[:, 0] * weight[:, 2] > weight[:, 1] * weight[:, 3])[:, None]
    split_1 = torch.tensor(QUAD_SPLIT_1, dtype=torch.long, device=device)
    split_2 = torch.tensor(QUAD_SPLIT_2, dtype=torch.long, device=device)
    faces = torch.where(first, quads[:, split_1], quads[:, split_2]).reshape(-1, 2, 3)
    if orient:
        backward = _faces_backward(coords[owner], axis, grid_size)[valid]
        faces = torch.where(backward[:, None, None], faces[:, :, [0, 2, 1]], faces)
    return vertices, faces.reshape(-1, 3)


_OTHER_AXES = ((1, 2), (0, 2), (0, 1))


def _faces_backward(owner: torch.Tensor, axis: torch.Tensor, grid_size: int) -> torch.Tensor:
    """Quais faces precisam virar para ficar viradas para fora. A face de uma aresta cruzada está certa
    quando a aresta entra no objeto (do começo para o fim dela) e vira quando sai.

    Um canto da grade está dentro quando um raio que sai dele ao longo de um eixo cruza a superfície um número
    ímpar de vezes. Cada ponta da aresta recebe esses votos nos 6 raios dos três eixos, e a aresta entra quando
    o fim tem mais votos de dentro que o começo. Uma linha com número ímpar de cruzamentos (a rede deixou de
    marcar uma aresta) não vota, porque os dois raios dela discordam. No empate, vale a linha da própria
    aresta: a k-ésima a partir da ponta com menos cruzamentos entra se k é par."""
    side = grid_size + 2
    arange = torch.arange(axis.numel(), device=owner.device)
    other_axes = torch.tensor(_OTHER_AXES, dtype=torch.long, device=owner.device)
    across = owner.gather(1, other_axes[axis]) + 1  # a aresta fica no canto (+1, +1) do voxel nos outros eixos
    line = (axis * side + across[:, 0]) * side + across[:, 1]
    along = owner[arange, axis]
    keys, _ = torch.sort(line * side + along)

    def crossings(line_id, below):
        """Cruzamentos na linha antes da posição below e no total."""
        first = torch.searchsorted(keys, line_id * side)
        return torch.searchsorted(keys, line_id * side + below) - first, torch.searchsorted(keys, (line_id + 1) * side) - first

    rank, total = crossings(line, along)
    from_end = total - 1 - rank
    by_line = torch.where(rank <= from_end, rank % 2 == 1, from_end % 2 == 0)

    start = owner.clone()
    start.scatter_(1, other_axes[axis], across)
    end = start.clone()
    end[arange, axis] += 1
    score = torch.zeros_like(along)
    for k in range(3):
        kk = torch.full_like(along, k)
        for corner, sign in ((end, 1), (start, -1)):
            ends = corner.gather(1, other_axes[kk])
            below, count = crossings((kk * side + ends[:, 0]) * side + ends[:, 1], corner[:, k])
            score += sign * (below % 2 + (count - below) % 2)
    return torch.where(score == 0, by_line, score < 0)


_CORNERS = tuple((i, j, k) for i in (0, 1) for j in (0, 1) for k in (0, 1))


def sample_voxel_attrs(coords: torch.Tensor, attrs: torch.Tensor, points: torch.Tensor, grid_size: int,
                       aabb=(-0.5, 0.5), chunk: int = 1 << 20) -> torch.Tensor:
    """Atributos dos voxels (centros em (voxel + 0,5) · tamanho + canto) lidos nos pontos, com peso trilinear
    só entre os oito centros vizinhos que existem; sem nenhum vizinho, zero."""
    out = attrs.new_zeros(points.shape[0], attrs.shape[1])
    if coords.shape[0] == 0 or points.shape[0] == 0:
        return out
    index = _VoxelIndex(coords, grid_size)
    corners = torch.tensor(_CORNERS, dtype=torch.long, device=points.device)
    voxel = (aabb[1] - aabb[0]) / grid_size
    for start in range(0, points.shape[0], chunk):
        q = (points[start:start + chunk].float() - aabb[0]) / voxel
        neighbors = torch.floor(q - 0.5).long()[:, None, :] + corners[None]  # [pontos, 8, 3]
        weight = (1 - (neighbors.float() + 0.5 - q[:, None, :]).abs()).clamp_min(0).prod(dim=-1)
        found = index.lookup(neighbors)
        weight = weight * (found >= 0)
        total = weight.sum(dim=1, keepdim=True).clamp_min(1e-12)
        values = attrs[found.clamp_min(0)].float()  # [pontos, 8, canais]
        out[start:start + chunk] = ((weight[..., None] * values).sum(dim=1) / total).to(out.dtype)
    return out
