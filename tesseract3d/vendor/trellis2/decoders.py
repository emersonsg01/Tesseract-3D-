# Portado do TRELLIS.2 (Microsoft, MIT; commit 5565d24) pelo Tesseract 3D Studio em 2026-12-15.
# Os decodificadores de forma e de textura: models/sc_vaes/sparse_unet_vae.py (SparseConvNeXtBlock3d,
# SparseResBlockC2S3d, SparseUnetVaeDecoder), models/sc_vaes/fdg_vae.py (FlexiDualGridVaeDecoder),
# modules/sparse/spatial/spatial2channel.py (SparseChannel2Spatial) e a convolução esparsa de
# modules/sparse/conv/conv_flex_gemm.py. Os nomes dos pesos são os do original.
#
# Mudanças: a convolução submanifold é a de vendor/trellis (PyTorch puro, mesma conta da FlexGEMM: peso
# [saída, x, y, z, entrada], deslocamento (ix − 1, iy − 1, iz − 1)), no lugar da extensão FlexGEMM; a
# subdivisão vai de um decodificador ao outro como os logits [voxels, 8] de cada nível; o
# FlexiDualGridVaeDecoder devolve a saída crua (sete canais) e a malha sai de to_mesh, em mesh.py; só o
# que a inferência usa ficou (sem codificadores, sem treino, sem upsample).
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..trellis.modules.sparse import SparseTensor
from ..trellis.modules.sparse.conv import submanifold_conv3d
from .flows import LayerNorm32
from .mesh import flexible_dual_grid_to_mesh

__all__ = ['SparseConv3d', 'channel_to_space', 'SparseUnetVaeDecoder', 'FlexiDualGridVaeDecoder', 'load_decoder']


class SparseConv3d(nn.Module):
    """Convolução submanifold com os pesos direto no módulo, como a do TRELLIS.2."""

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, bias: bool = True):
        super().__init__()
        self.in_channels, self.out_channels, self.kernel_size = in_channels, out_channels, kernel_size
        self.weight = nn.Parameter(torch.empty(out_channels, kernel_size, kernel_size, kernel_size, in_channels))
        self.bias = nn.Parameter(torch.zeros(out_channels)) if bias else None
        bound = 1 / math.sqrt(in_channels * kernel_size ** 3)
        nn.init.uniform_(self.weight, -bound, bound)

    def forward(self, x: SparseTensor) -> SparseTensor:
        return submanifold_conv3d(x, self.weight, self.bias)


def channel_to_space(x: SparseTensor, subdivision: torch.Tensor) -> SparseTensor:
    """Cada voxel vira os filhos marcados em subdivision [voxels, 8]: o filho s fica em 2·pai +
    (s % 2, s // 2 % 2, s // 4 % 2) e leva o s-ésimo grupo de canais. Os filhos saem na ordem dos pais."""
    leaves = subdivision.sum(dim=-1)
    child = subdivision.nonzero()[:, -1]
    coords = x.coords.clone()
    coords[:, 1:] *= 2
    coords = torch.repeat_interleave(coords, leaves, dim=0, output_size=child.shape[0])
    for i in range(3):
        coords[:, i + 1] += (child // 2 ** i % 2).to(coords.dtype)
    parent = torch.repeat_interleave(torch.arange(x.coords.shape[0], device=x.feats.device), leaves, dim=0,
                                     output_size=child.shape[0])
    feats = x.feats.reshape(x.feats.shape[0] * 8, -1)[parent * 8 + child]
    return SparseTensor(feats=feats, coords=coords)


class SparseConvNeXtBlock3d(nn.Module):
    def __init__(self, channels: int, mlp_ratio: float = 4.0, use_checkpoint: bool = False):
        super().__init__()
        self.norm = LayerNorm32(channels, elementwise_affine=True, eps=1e-6)
        self.conv = SparseConv3d(channels, channels, 3)
        self.mlp = nn.Sequential(
            nn.Linear(channels, int(channels * mlp_ratio)),
            nn.SiLU(),
            nn.Linear(int(channels * mlp_ratio), channels),
        )

    def forward(self, x: SparseTensor) -> SparseTensor:
        h = self.conv(x)
        h = h.replace(self.mlp(self.norm(h.feats)))
        return h + x


class SparseResBlockC2S3d(nn.Module):
    """Sobe um nível: conv para 8× os canais, cada voxel vira até 8 filhos (canal para espaço), conv."""

    def __init__(self, channels: int, out_channels: Optional[int] = None, use_checkpoint: bool = False,
                 pred_subdiv: bool = True):
        super().__init__()
        self.channels = channels
        self.out_channels = out_channels or channels
        self.pred_subdiv = pred_subdiv
        self.norm1 = LayerNorm32(channels, elementwise_affine=True, eps=1e-6)
        self.norm2 = LayerNorm32(self.out_channels, elementwise_affine=False, eps=1e-6)
        self.conv1 = SparseConv3d(channels, self.out_channels * 8, 3)
        self.conv2 = SparseConv3d(self.out_channels, self.out_channels, 3)
        if pred_subdiv:
            self.to_subdiv = nn.Linear(channels, 8)

    def forward(self, x: SparseTensor, subdiv: Optional[torch.Tensor] = None):
        if self.pred_subdiv:
            subdiv = self.to_subdiv(x.feats)
        if subdiv is None:
            raise ValueError("Este decodificador precisa da subdivisão do decodificador de forma.")
        h = self.conv1(x.replace(F.silu(self.norm1(x.feats))))
        marked = subdiv > 0
        h = channel_to_space(h, marked)
        x = channel_to_space(x, marked)
        h = self.conv2(h.replace(F.silu(self.norm2(h.feats))))
        h = h + x.replace(x.feats.repeat_interleave(self.out_channels // (self.channels // 8), dim=1))
        return (h, subdiv) if self.pred_subdiv else h


BLOCKS = {"SparseConvNeXtBlock3d": SparseConvNeXtBlock3d}
UP_BLOCKS = {"SparseResBlockC2S3d": SparseResBlockC2S3d}


class SparseUnetVaeDecoder(nn.Module):
    def __init__(self, out_channels: int, model_channels: List[int], latent_channels: int, num_blocks: List[int],
                 block_type: List[str], up_block_type: List[str], block_args: List[dict], use_fp16: bool = False,
                 pred_subdiv: bool = True):
        super().__init__()
        unknown = sorted({*block_type, *up_block_type} - set(BLOCKS) - set(UP_BLOCKS))
        if unknown:
            raise NotImplementedError(f"Blocos que esta cópia do TRELLIS.2 não tem: {unknown}")
        self.pred_subdiv = pred_subdiv
        self.dtype = torch.float16 if use_fp16 else torch.float32
        self.output_layer = nn.Linear(model_channels[-1], out_channels)
        self.from_latent = nn.Linear(latent_channels, model_channels[0])
        self.blocks = nn.ModuleList()
        for i, count in enumerate(num_blocks):
            level = nn.ModuleList([BLOCKS[block_type[i]](model_channels[i], **block_args[i]) for _ in range(count)])
            if i < len(num_blocks) - 1:
                level.append(UP_BLOCKS[up_block_type[i]](model_channels[i], model_channels[i + 1],
                                                         pred_subdiv=pred_subdiv, **block_args[i]))
            self.blocks.append(level)
        if use_fp16:  # como o convert_module_to_f16 do original: só as lineares e as convoluções dos blocos
            for module in self.blocks.modules():
                if isinstance(module, (nn.Linear, SparseConv3d)):
                    for p in module.parameters():
                        p.data = p.data.half()

    def forward(self, x: SparseTensor, guide_subs: Optional[List[torch.Tensor]] = None, return_subs: bool = False):
        h = x.replace(self.from_latent(x.feats)).type(self.dtype)
        subs = []
        for i, level in enumerate(self.blocks):
            for j, block in enumerate(level):
                if i < len(self.blocks) - 1 and j == len(level) - 1:
                    if self.pred_subdiv:
                        h, sub = block(h)
                        subs.append(sub)
                    else:
                        h = block(h, subdiv=guide_subs[i] if guide_subs is not None else None)
                else:
                    h = block(h)
        h = h.type(x.feats.dtype)
        h = h.replace(self.output_layer(F.layer_norm(h.feats, h.feats.shape[-1:])))
        return (h, subs) if return_subs else h


class FlexiDualGridVaeDecoder(SparseUnetVaeDecoder):
    """O decodificador de forma: sete canais por voxel (vértice dual, cruzamentos em x, y, z e o peso do corte)."""

    def __init__(self, resolution: int, model_channels: List[int], latent_channels: int, num_blocks: List[int],
                 block_type: List[str], up_block_type: List[str], block_args: List[dict], voxel_margin: float = 0.5,
                 use_fp16: bool = False):
        super().__init__(7, model_channels, latent_channels, num_blocks, block_type, up_block_type, block_args,
                         use_fp16)
        self.resolution = resolution
        self.voxel_margin = voxel_margin

    def to_mesh(self, h: SparseTensor, resolution: Optional[int] = None, orient: bool = False):
        """Vértices em [-0,5, 0,5]³ (um por voxel) e triângulos, como o forward do original fora do treino;
        com orient, as faces ficam viradas para fora (o original deixa isso para a limpeza da CuMesh)."""
        feats = h.feats.float()
        dual = (1 + 2 * self.voxel_margin) * torch.sigmoid(feats[:, 0:3]) - self.voxel_margin
        return flexible_dual_grid_to_mesh(h.coords[:, 1:], dual, feats[:, 3:6] > 0, F.softplus(feats[:, 6:7]),
                                          grid_size=resolution or self.resolution, orient=orient)


DECODER_CLASSES = {"SparseUnetVaeDecoder": SparseUnetVaeDecoder, "FlexiDualGridVaeDecoder": FlexiDualGridVaeDecoder}


def load_decoder(path, expected: str) -> nn.Module:
    """Monta o decodificador de path.json com os pesos de path.safetensors, sem alocar pesos à toa.
    Recusa outra classe que não expected e pesos a mais ou a menos."""
    from safetensors.torch import load_file

    path = Path(path)
    config = json.loads(Path(f"{path}.json").read_text(encoding="utf-8"))
    name = config.get("name")
    if name != expected or name not in DECODER_CLASSES:
        raise ValueError(f"{path.name}.json pede a classe {name!r}; esperado {expected!r}")
    with torch.device("meta"):
        model = DECODER_CLASSES[name](**config["args"])
    expected_state = model.state_dict()
    state = load_file(f"{path}.safetensors")
    missing, unexpected = sorted(set(expected_state) - set(state)), sorted(set(state) - set(expected_state))
    if missing or unexpected:
        raise ValueError(f"{path.name}: faltam {missing[:3]} ({len(missing)}), sobram {unexpected[:3]} ({len(unexpected)})")
    model.load_state_dict({k: v.to(expected_state[k].dtype) for k, v in state.items()}, strict=True, assign=True)
    return model.eval().requires_grad_(False)
