# Reescrito pelo Tesseract 3D Studio em 2026-12-15: atenção pela scaled_dot_product_attention do
# PyTorch, um lote por vez. O original juntava os lotes de tamanhos diferentes numa só chamada do
# flash-attn ou do xformers. A interface é a mesma: qkv | q, kv | q, k, v, esparsos ou densos.
from typing import *
import torch
from torch.nn.functional import scaled_dot_product_attention as sdpa
from .. import SparseTensor

__all__ = [
    'sparse_scaled_dot_product_attention',
]


def _per_batch(x: Union[SparseTensor, torch.Tensor]) -> List[torch.Tensor]:
    if isinstance(x, SparseTensor):
        return [x.feats[part] for part in x.layout]
    return list(x.unbind(0))


def _attend(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """q [Lq, H, C], k [Lk, H, C], v [Lk, H, Co] → [Lq, H, Co]."""
    out = sdpa(q.transpose(0, 1)[None], k.transpose(0, 1)[None], v.transpose(0, 1)[None])
    return out[0].transpose(0, 1)


def sparse_scaled_dot_product_attention(*args, **kwargs):
    arg_names_dict = {
        1: ['qkv'],
        2: ['q', 'kv'],
        3: ['q', 'k', 'v']
    }
    num_all_args = len(args) + len(kwargs)
    assert num_all_args in arg_names_dict, f"Invalid number of arguments, got {num_all_args}, expected 1, 2, or 3"
    values = dict(zip(arg_names_dict[num_all_args], args))
    values.update(kwargs)
    for key in arg_names_dict[num_all_args]:
        assert key in values, f"Missing argument {key}"

    if num_all_args == 1:
        qkv = values['qkv']
        assert isinstance(qkv, SparseTensor), f"qkv must be a SparseTensor, got {type(qkv)}"
        assert len(qkv.shape) == 4 and qkv.shape[1] == 3, f"Invalid shape for qkv, got {qkv.shape}, expected [N, *, 3, H, C]"
        s = qkv
        outs = [_attend(*part.unbind(1)) for part in _per_batch(qkv)]
    elif num_all_args == 2:
        q, kv = values['q'], values['kv']
        assert isinstance(q, SparseTensor) or isinstance(kv, SparseTensor), f"Invalid types, got {type(q)} and {type(kv)}"
        assert q.shape[0] == kv.shape[0], f"Batch size mismatch, got {q.shape[0]} and {kv.shape[0]}"
        s = q if isinstance(q, SparseTensor) else None
        outs = [_attend(qb, *kvb.unbind(1)) for qb, kvb in zip(_per_batch(q), _per_batch(kv))]
    else:
        q, k, v = values['q'], values['k'], values['v']
        assert q.shape[0] == k.shape[0] == v.shape[0], f"Batch size mismatch, got {q.shape[0]}, {k.shape[0]}, and {v.shape[0]}"
        s = q if isinstance(q, SparseTensor) else None
        outs = [_attend(qb, kb, vb) for qb, kb, vb in zip(_per_batch(q), _per_batch(k), _per_batch(v))]

    if s is not None:
        return s.replace(torch.cat(outs, dim=0))
    return torch.stack(outs, dim=0)
