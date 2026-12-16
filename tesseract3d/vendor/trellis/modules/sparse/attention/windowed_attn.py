# Modificado pelo Tesseract 3D Studio em 2026-12-15: a atenção dentro das janelas usa a
# scaled_dot_product_attention do PyTorch, com as janelas agrupadas por tamanho e completadas com
# máscara (o original usava flash-attn ou xformers). A partição em janelas é a do original.
from typing import *
import torch
import math
from torch.nn.functional import scaled_dot_product_attention as sdpa
from .. import SparseTensor
from .. import DEBUG


__all__ = [
    'sparse_windowed_scaled_dot_product_self_attention',
]

CHUNK_ELEMENTS = 1 << 27  # limite de janelas × cabeças × L × L numa chamada (memória se o PyTorch montar a matriz)


def calc_window_partition(
    tensor: SparseTensor,
    window_size: Union[int, Tuple[int, ...]],
    shift_window: Union[int, Tuple[int, ...]] = 0
) -> Tuple[torch.Tensor, torch.Tensor, List[int], List[int]]:
    """
    Calculate serialization and partitioning for a set of coordinates.

    Args:
        tensor (SparseTensor): The input tensor.
        window_size (int): The window size to use.
        shift_window (Tuple[int, ...]): The shift of serialized coordinates.

    Returns:
        (torch.Tensor): Forwards indices.
        (torch.Tensor): Backwards indices.
        (List[int]): Sequence lengths.
        (List[int]): Sequence batch indices.
    """
    DIM = tensor.coords.shape[1] - 1
    shift_window = (shift_window,) * DIM if isinstance(shift_window, int) else shift_window
    window_size = (window_size,) * DIM if isinstance(window_size, int) else window_size
    shifted_coords = tensor.coords.clone().detach()
    shifted_coords[:, 1:] += torch.tensor(shift_window, device=tensor.device, dtype=torch.int32).unsqueeze(0)

    MAX_COORDS = shifted_coords[:, 1:].max(dim=0).values.tolist()
    NUM_WINDOWS = [math.ceil((mc + 1) / ws) for mc, ws in zip(MAX_COORDS, window_size)]
    OFFSET = torch.cumprod(torch.tensor([1] + NUM_WINDOWS[::-1]), dim=0).tolist()[::-1]

    shifted_coords[:, 1:] //= torch.tensor(window_size, device=tensor.device, dtype=torch.int32).unsqueeze(0)
    shifted_indices = (shifted_coords * torch.tensor(OFFSET, device=tensor.device, dtype=torch.int32).unsqueeze(0)).sum(dim=1)
    fwd_indices = torch.argsort(shifted_indices)
    bwd_indices = torch.empty_like(fwd_indices)
    bwd_indices[fwd_indices] = torch.arange(fwd_indices.shape[0], device=tensor.device)
    seq_lens = torch.bincount(shifted_indices)
    seq_batch_indices = torch.arange(seq_lens.shape[0], device=tensor.device, dtype=torch.int32) // OFFSET[0]
    mask = seq_lens != 0
    seq_lens = seq_lens[mask].tolist()
    seq_batch_indices = seq_batch_indices[mask].tolist()

    return fwd_indices, bwd_indices, seq_lens, seq_batch_indices
    

def _windows_attention(qkv_feats: torch.Tensor, seq_lens: List[int]) -> torch.Tensor:
    """Atenção completa dentro de cada janela. qkv_feats [M, 3, H, C] em ordem de janela → [M, H, C]."""
    M, _, H, C = qkv_feats.shape
    device = qkv_feats.device
    lens = torch.tensor(seq_lens, device=device)
    starts = torch.cumsum(lens, 0) - lens
    order = torch.argsort(lens)
    sorted_lens = lens[order].tolist()
    out = qkv_feats.new_empty(M, H, C)
    i = 0
    while i < len(sorted_lens):
        j = i + 1
        while j < len(sorted_lens) and (j + 1 - i) * H * sorted_lens[j] ** 2 <= CHUNK_ELEMENTS:
            j += 1
        windows = order[i:j]
        length = -(-sorted_lens[j - 1] // 8) * 8  # múltiplo de 8 para os núcleos eficientes
        pos = torch.arange(length, device=device)
        valid = pos[None, :] < lens[windows][:, None]  # [b, L]
        idx = (starts[windows][:, None] + pos[None, :]).clamp(max=M - 1)
        q, k, v = qkv_feats[idx].unbind(2)  # [b, L, H, C]
        mask = None if bool(valid.all()) else valid[:, None, None, :]
        o = sdpa(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), attn_mask=mask).transpose(1, 2)
        out[idx[valid]] = o[valid]
        i = j
    return out


def sparse_windowed_scaled_dot_product_self_attention(
    qkv: SparseTensor,
    window_size: int,
    shift_window: Tuple[int, int, int] = (0, 0, 0)
) -> SparseTensor:
    """
    Apply windowed scaled dot product self attention to a sparse tensor.

    Args:
        qkv (SparseTensor): [N, *, 3, H, C] sparse tensor containing Qs, Ks, and Vs.
        window_size (int): The window size to use.
        shift_window (Tuple[int, int, int]): The shift of serialized coordinates.
    """
    assert len(qkv.shape) == 4 and qkv.shape[1] == 3, f"Invalid shape for qkv, got {qkv.shape}, expected [N, *, 3, H, C]"

    serialization_spatial_cache_name = f'window_partition_{window_size}_{shift_window}'
    serialization_spatial_cache = qkv.get_spatial_cache(serialization_spatial_cache_name)
    if serialization_spatial_cache is None:
        fwd_indices, bwd_indices, seq_lens, seq_batch_indices = calc_window_partition(qkv, window_size, shift_window)
        qkv.register_spatial_cache(serialization_spatial_cache_name, (fwd_indices, bwd_indices, seq_lens, seq_batch_indices))
    else:
        fwd_indices, bwd_indices, seq_lens, seq_batch_indices = serialization_spatial_cache

    out = _windows_attention(qkv.feats[fwd_indices], seq_lens)
    return qkv.replace(out[bwd_indices])
