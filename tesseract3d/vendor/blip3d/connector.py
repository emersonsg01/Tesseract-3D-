# Portado do BLIP-3D (Salesforce, CC BY-NC 4.0; commit a9a4fa5) pelo Tesseract 3D Studio em 2026-12-15.
# Uso não comercial. De blip3d/cond/connector.py e do caminho do texto de blip3d/cond/assemble.py.
#
# Mudanças: os códigos de segmento e de posição (seg_code, patch_code) começam zerados, porque vêm do
# arquivo de pesos (o original os calcula em cond/stamp.py antes de ler os pesos); cond_uncond trata só o
# texto, que não usa o código de posição nem os códigos de vista.
from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn as nn


class _Block(nn.Module):
    def __init__(self, dim: int, n_heads: int = 8, mlp_ratio: float = 4.0):
        super().__init__()
        self.n_heads, self.head_dim = n_heads, dim // n_heads
        self.norm1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim)
        self.q_norm = nn.LayerNorm(self.head_dim)
        self.k_norm = nn.LayerNorm(self.head_dim)
        self.proj = nn.Linear(dim, dim)
        self.norm2 = nn.LayerNorm(dim)
        hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(approximate="tanh"), nn.Linear(hidden, dim))

    def forward(self, x: torch.Tensor, attn_mask: Optional[torch.Tensor]) -> torch.Tensor:
        B, T, C = x.shape
        qkv = self.qkv(self.norm1(x)).reshape(B, T, 3, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = self.q_norm(qkv[0]), self.k_norm(qkv[1]), qkv[2]
        o = torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        x = x + self.proj(o.transpose(1, 2).reshape(B, T, C))
        return x + self.mlp(self.norm2(x))


class Connector(nn.Module):
    """Leva os estados do Qwen (2048) ao espaço da condição dos fluxos (1024): projeção e dois blocos de atenção."""

    def __init__(self, in_dim: int = 2048, dim: int = 1024, n_blocks: int = 2, n_heads: int = 8,
                 mlp_ratio: float = 4.0, patch_lattice: int = 32):
        super().__init__()
        self.in_proj = nn.Linear(in_dim, dim)
        self.blocks = nn.ModuleList([_Block(dim, n_heads, mlp_ratio) for _ in range(n_blocks)])
        self.out_norm = nn.LayerNorm(dim)
        self.register_buffer("seg_code", torch.zeros(2, dim), persistent=True)
        self.register_buffer("patch_code", torch.zeros(patch_lattice * patch_lattice, dim), persistent=True)

    def forward(self, hidden: torch.Tensor, key_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        x = self.in_proj(hidden)
        m = None if key_mask is None else key_mask[:, None, None, :].to(torch.bool)
        for blk in self.blocks:
            x = blk(x, m)
        return self.out_norm(x)


@torch.no_grad()
def cond_uncond(connector: Connector, hidden: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """A condição do texto e a negativa (o mesmo texto zerado), em fp32 como o BLIP-3D avaliou, cada uma com o
    código do segmento de texto (seg_code[1])."""
    q = hidden.float()[None]
    segment = connector.seg_code[1].float()
    return connector(q) + segment, connector(torch.zeros_like(q)) + segment


def load_connector(state: dict) -> Connector:
    """O conector com os pesos do arquivo, em fp32; recusa pesos a mais ou a menos."""
    with torch.device("meta"):
        connector = Connector()
    expected = connector.state_dict()
    missing, unexpected = sorted(set(expected) - set(state)), sorted(set(state) - set(expected))
    if missing or unexpected:
        raise KeyError(f"pesos do conector: faltam {missing[:3]}, sobram {unexpected[:3]}")
    for name, value in state.items():
        if tuple(value.shape) != tuple(expected[name].shape):
            raise KeyError(f"pesos do conector: {name} tem {tuple(value.shape)}, esperado {tuple(expected[name].shape)}")
    connector.load_state_dict({k: v.float() for k, v in state.items()}, strict=True, assign=True)
    return connector.eval().requires_grad_(False)
