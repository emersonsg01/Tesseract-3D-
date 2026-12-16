# Novo (Tesseract 3D Studio, 2026-12-15): convolução esparsa 3D em PyTorch puro, no lugar do spconv.
# Os pesos têm o formato do spconv 2 ([saída, k, k, k, entrada]), então os arquivos do TRELLIS carregam
# sem conversão. A conta é a da nn.Conv3d nos voxels ocupados: out[p] = b + Σ_d W[d] · in[p + d − k//2],
# com zero onde o vizinho está vazio (a convolução "submanifold", que mantém os mesmos voxels).
import itertools
import math

import torch
import torch.nn as nn

from .basic import SparseTensor

__all__ = ['SparseConv3d', 'SparseInverseConv3d', 'submanifold_conv3d']

CHUNK_ELEMENTS = 1 << 26  # quantos valores (voxels × vizinhos × canais) são juntados de uma vez


class _Kernel(nn.Module):
    """Os pesos com os nomes do spconv (conv.weight, conv.bias)."""

    def __init__(self, in_channels, out_channels, kernel_size, bias):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.weight = nn.Parameter(torch.empty(out_channels, kernel_size, kernel_size, kernel_size, in_channels))
        self.bias = nn.Parameter(torch.zeros(out_channels)) if bias else None
        bound = 1 / math.sqrt(in_channels * kernel_size ** 3)
        nn.init.uniform_(self.weight, -bound, bound)


def neighbor_table(coords: torch.Tensor, kernel_size: int, dilation: int = 1) -> torch.Tensor:
    """[k³, T] int32: o índice do vizinho de cada voxel em cada deslocamento, ou −1 se ele está vazio.

    Os deslocamentos seguem a ordem dos pesos (x, depois y, depois z, de −k//2 a +k//2)."""
    c = coords.long()
    reach = (kernel_size // 2) * dilation
    span = int(c[:, 1:].max()) + 1 + 2 * reach

    def key(b, x, y, z):
        return ((b * span + x + reach) * span + y + reach) * span + z + reach

    sorted_keys, order = key(c[:, 0], c[:, 1], c[:, 2], c[:, 3]).sort()
    table = torch.empty(kernel_size ** 3, len(c), dtype=torch.int32, device=c.device)
    for i, offset in enumerate(itertools.product(range(kernel_size), repeat=3)):
        dx, dy, dz = [(o - kernel_size // 2) * dilation for o in offset]
        wanted = key(c[:, 0], c[:, 1] + dx, c[:, 2] + dy, c[:, 3] + dz)
        at = torch.searchsorted(sorted_keys, wanted).clamp(max=len(c) - 1)
        table[i] = torch.where(sorted_keys[at] == wanted, order[at], -1).int()
    return table


def submanifold_conv3d(x: SparseTensor, weight: torch.Tensor, bias, dilation: int = 1) -> SparseTensor:
    """out[p] = b + Σ_d W[d] · in[p + d − k//2] nos voxels de x; weight [saída, k, k, k, entrada].

    A tabela de vizinhos fica no cache espacial de x enquanto as coordenadas forem as mesmas."""
    cout, k, cin = weight.shape[0], weight.shape[1], weight.shape[-1]
    feats = x.feats
    if k == 1:
        out = feats @ weight.reshape(cout, cin).T
    else:
        key = f"subm_neighbors_{k}_{dilation}"
        cached = x.get_spatial_cache(key)
        if cached is not None and cached[0] is x.coords:
            table = cached[1]
        else:
            table = neighbor_table(x.coords, k, dilation)
            x.register_spatial_cache(key, (x.coords, table))
        count = feats.shape[0]
        padded = torch.cat([feats, feats.new_zeros(1, cin)])  # o vizinho vazio aponta para a linha de zeros
        flat = weight.reshape(cout, k ** 3 * cin).T
        out = feats.new_empty(count, cout)
        rows = max(1, CHUNK_ELEMENTS // (k ** 3 * cin))
        for start in range(0, count, rows):
            idx = table[:, start:start + rows].long()
            idx = torch.where(idx < 0, count, idx)
            cols = padded[idx.T]  # [r, k³, entrada]
            out[start:start + rows] = cols.reshape(cols.shape[0], -1) @ flat
    if bias is not None:
        out = out + bias
    return x.replace(out)


class SparseConv3d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, dilation=1, padding=None, bias=True, indice_key=None):
        super().__init__()
        stride = tuple(stride) if isinstance(stride, (list, tuple)) else (stride,) * 3
        if any(s != 1 for s in stride) or padding is not None:
            raise NotImplementedError("Só a convolução submanifold (passo 1, sem padding) está nesta cópia.")
        self.conv = _Kernel(in_channels, out_channels, kernel_size, bias)
        self.kernel_size = kernel_size
        self.dilation = dilation
        self.stride = stride

    def forward(self, x: SparseTensor) -> SparseTensor:
        return submanifold_conv3d(x, self.conv.weight, self.conv.bias, self.dilation)


class SparseInverseConv3d(nn.Module):
    """Não usada pelos modelos da geração por imagem; fica o nome para modules/utils.py."""

    def __init__(self, *args, **kwargs):
        raise NotImplementedError("A convolução inversa do TRELLIS não está nesta cópia.")
