# Portado do TRELLIS.2 (Microsoft, MIT; commit 5565d24) pelo Tesseract 3D Studio em 2026-12-15.
# Junta, em PyTorch puro, o que os dois fluxos do TRELLIS.2 usam: models/sparse_structure_flow.py,
# models/structured_latent_flow.py, modules/transformer/modulated.py, modules/sparse/transformer/modulated.py,
# modules/attention/modules.py, modules/attention/rope.py, modules/sparse/attention/rope.py, modules/norm.py e
# o FlowEulerGuidanceIntervalSampler (pipelines/samplers). Os nomes dos pesos são os do original.
#
# Mudanças: a atenção é a scaled_dot_product_attention do PyTorch (o original usa flash-attn ou xformers);
# o fluxo esparso trata um objeto por vez, então os voxels viram uma sequência só; só o modo usado pelos
# modelos lançados (RoPE e modulação compartilhada, share_mod) está aqui; a inicialização de treino saiu.
from __future__ import annotations

from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..trellis.modules.sparse import SparseTensor

__all__ = [
    'SparseStructureFlowModel', 'SLatFlowModel', 'rope_phases', 'apply_rope', 'load_flow', 'sample_guided',
]

SIGMA_MIN = 1e-5


def manual_cast(tensor: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """Converte só fora do autocast (o original roda o fluxo da estrutura dentro de um autocast bf16)."""
    if not torch.is_autocast_enabled():
        return tensor.type(dtype)
    return tensor


class LayerNorm32(nn.LayerNorm):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        return manual_cast(super().forward(manual_cast(x, torch.float32)), dtype)


class MultiHeadRMSNorm(nn.Module):
    def __init__(self, dim: int, heads: int):
        super().__init__()
        self.scale = dim ** 0.5
        self.gamma = nn.Parameter(torch.ones(heads, dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (F.normalize(x.float(), dim=-1) * self.gamma * self.scale).to(x.dtype)


def rope_phases(coords: torch.Tensor, head_dim: int, rope_freq: Tuple[float, float] = (1.0, 10000.0)) -> torch.Tensor:
    """[L, head_dim/2] complexos: para cada eixo, head_dim // 2 // 3 frequências; o que sobra não gira."""
    axes = coords.shape[-1]
    freq_dim = head_dim // 2 // axes
    freqs = rope_freq[0] / (rope_freq[1] ** (torch.arange(freq_dim, dtype=torch.float32, device=coords.device) / freq_dim))
    angles = torch.outer(coords.reshape(-1).float(), freqs)
    phases = torch.polar(torch.ones_like(angles), angles).reshape(*coords.shape[:-1], -1)
    pad = head_dim // 2 - phases.shape[-1]
    if pad > 0:
        ones = torch.ones(*phases.shape[:-1], pad, device=phases.device)
        phases = torch.cat([phases, torch.polar(ones, torch.zeros_like(ones))], dim=-1)
    return phases


def apply_rope(x: torch.Tensor, phases: torch.Tensor) -> torch.Tensor:
    """x [B, L, cabeças, D] girado pelas fases [L, D/2] (pares de canais como números complexos)."""
    rotated = torch.view_as_complex(x.float().reshape(*x.shape[:-1], -1, 2)) * phases.unsqueeze(-2)
    return torch.view_as_real(rotated).reshape(*rotated.shape[:-1], -1).to(x.dtype)


class MultiHeadAttention(nn.Module):
    def __init__(self, channels: int, num_heads: int, ctx_channels: Optional[int] = None, type: str = "self",
                 qkv_bias: bool = True, use_rope: bool = False, qk_rms_norm: bool = False):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = channels // num_heads
        self._type = type
        self.use_rope = use_rope
        self.qk_rms_norm = qk_rms_norm
        if type == "self":
            self.to_qkv = nn.Linear(channels, channels * 3, bias=qkv_bias)
        else:
            self.to_q = nn.Linear(channels, channels, bias=qkv_bias)
            self.to_kv = nn.Linear(ctx_channels or channels, channels * 2, bias=qkv_bias)
        if qk_rms_norm:
            self.q_rms_norm = MultiHeadRMSNorm(self.head_dim, num_heads)
            self.k_rms_norm = MultiHeadRMSNorm(self.head_dim, num_heads)
        self.to_out = nn.Linear(channels, channels)

    def forward(self, x: torch.Tensor, context: Optional[torch.Tensor] = None,
                phases: Optional[torch.Tensor] = None) -> torch.Tensor:
        B, L, _ = x.shape
        if self._type == "self":
            q, k, v = self.to_qkv(x).reshape(B, L, 3, self.num_heads, -1).unbind(dim=2)
        else:
            q = self.to_q(x).reshape(B, L, self.num_heads, -1)
            k, v = self.to_kv(context).reshape(B, context.shape[1], 2, self.num_heads, -1).unbind(dim=2)
        if self.qk_rms_norm:
            q, k = self.q_rms_norm(q), self.k_rms_norm(k)
        if self.use_rope:
            q, k = apply_rope(q, phases), apply_rope(k, phases)
        h = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2))
        return self.to_out(h.transpose(1, 2).reshape(B, L, -1))


class FeedForwardNet(nn.Module):
    def __init__(self, channels: int, mlp_ratio: float = 4.0):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(channels, int(channels * mlp_ratio)),
            nn.GELU(approximate="tanh"),
            nn.Linear(int(channels * mlp_ratio), channels),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.mlp(x)


class ModulatedTransformerCrossBlock(nn.Module):
    """Atenção própria (com RoPE), atenção à condição e MLP, moduladas pelo tempo (share_mod)."""

    def __init__(self, channels: int, ctx_channels: int, num_heads: int, mlp_ratio: float = 4.0,
                 use_rope: bool = False, qk_rms_norm: bool = False, qk_rms_norm_cross: bool = False,
                 qkv_bias: bool = True):
        super().__init__()
        self.norm1 = LayerNorm32(channels, elementwise_affine=False, eps=1e-6)
        self.norm2 = LayerNorm32(channels, elementwise_affine=True, eps=1e-6)
        self.norm3 = LayerNorm32(channels, elementwise_affine=False, eps=1e-6)
        self.self_attn = MultiHeadAttention(channels, num_heads, type="self", qkv_bias=qkv_bias, use_rope=use_rope,
                                            qk_rms_norm=qk_rms_norm)
        self.cross_attn = MultiHeadAttention(channels, num_heads, ctx_channels=ctx_channels, type="cross",
                                             qkv_bias=qkv_bias, qk_rms_norm=qk_rms_norm_cross)
        self.mlp = FeedForwardNet(channels, mlp_ratio=mlp_ratio)
        self.modulation = nn.Parameter(torch.randn(6 * channels) / channels ** 0.5)

    def forward(self, x: torch.Tensor, mod: torch.Tensor, context: torch.Tensor,
                phases: Optional[torch.Tensor] = None) -> torch.Tensor:
        chunks = (self.modulation + mod).type(mod.dtype).chunk(6, dim=1)
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (c.unsqueeze(1) for c in chunks)
        h = self.norm1(x) * (1 + scale_msa) + shift_msa
        x = x + self.self_attn(h, phases=phases) * gate_msa
        x = x + self.cross_attn(self.norm2(x), context)
        h = self.norm3(x) * (1 + scale_mlp) + shift_mlp
        return x + self.mlp(h) * gate_mlp


class TimestepEmbedder(nn.Module):
    def __init__(self, hidden_size: int, frequency_embedding_size: int = 256):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(frequency_embedding_size, hidden_size, bias=True),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size, bias=True),
        )
        self.frequency_embedding_size = frequency_embedding_size

    @staticmethod
    def timestep_embedding(t: torch.Tensor, dim: int, max_period: int = 10000) -> torch.Tensor:
        half = dim // 2
        freqs = torch.exp(-np.log(max_period) * torch.arange(start=0, end=half, dtype=torch.float32) / half).to(t.device)
        args = t[:, None].float() * freqs[None]
        embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if dim % 2:
            embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
        return embedding

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        return self.mlp(self.timestep_embedding(t, self.frequency_embedding_size))


def _str_to_dtype(name: str) -> torch.dtype:
    return {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}[name]


class _FlowBase(nn.Module):
    """O que os dois fluxos têm em comum. Como no original, só as camadas lineares dos blocos mudam de tipo."""

    def __init__(self, resolution: int, in_channels: int, model_channels: int, cond_channels: int, out_channels: int,
                 num_blocks: int, num_heads: Optional[int] = None, num_head_channels: Optional[int] = 64,
                 mlp_ratio: float = 4, pe_mode: str = "ape", rope_freq: Tuple[float, float] = (1.0, 10000.0),
                 dtype: str = "float32", use_checkpoint: bool = False, share_mod: bool = False,
                 initialization: str = "vanilla", qk_rms_norm: bool = False, qk_rms_norm_cross: bool = False,
                 **kwargs):
        super().__init__()
        if pe_mode != "rope" or not share_mod:
            raise NotImplementedError("Esta cópia do TRELLIS.2 só tem o modo dos modelos lançados (RoPE, share_mod).")
        self.resolution = resolution
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.num_heads = num_heads or model_channels // num_head_channels
        self.head_dim = model_channels // self.num_heads
        self.rope_freq = tuple(rope_freq)
        self.dtype = _str_to_dtype(dtype)
        self.t_embedder = TimestepEmbedder(model_channels)
        self.adaLN_modulation = nn.Sequential(nn.SiLU(), nn.Linear(model_channels, 6 * model_channels, bias=True))
        self.input_layer = nn.Linear(in_channels, model_channels)
        self.blocks = nn.ModuleList([
            ModulatedTransformerCrossBlock(model_channels, cond_channels, num_heads=self.num_heads, mlp_ratio=mlp_ratio,
                                           use_rope=True, qk_rms_norm=qk_rms_norm, qk_rms_norm_cross=qk_rms_norm_cross)
            for _ in range(num_blocks)
        ])
        self.out_layer = nn.Linear(model_channels, out_channels)
        for module in self.blocks.modules():
            if isinstance(module, nn.Linear):
                for p in module.parameters():
                    p.data = p.data.to(self.dtype)

    def _run_blocks(self, h: torch.Tensor, t: torch.Tensor, cond: torch.Tensor, phases: torch.Tensor,
                    out_dtype: torch.dtype) -> torch.Tensor:
        t_emb = manual_cast(self.adaLN_modulation(self.t_embedder(t)), self.dtype)
        h = manual_cast(h, self.dtype)
        cond = manual_cast(cond, self.dtype)
        for block in self.blocks:
            h = block(h, t_emb, cond, phases)
        h = manual_cast(h, out_dtype)
        return self.out_layer(F.layer_norm(h, h.shape[-1:]))


def grid_phases(resolution: int, head_dim: int, rope_freq=(1.0, 10000.0), device=None) -> torch.Tensor:
    cells = torch.meshgrid(*[torch.arange(resolution, device=device)] * 3, indexing="ij")
    return rope_phases(torch.stack(cells, dim=-1).reshape(-1, 3), head_dim, rope_freq)


class SparseStructureFlowModel(_FlowBase):
    """O fluxo da estrutura: uma grade densa resolution³ de in_channels."""

    def __init__(self, resolution: int, *args, **kwargs):
        super().__init__(resolution, *args, **kwargs)
        self.register_buffer("rope_phases", grid_phases(resolution, self.head_dim, self.rope_freq))

    def forward(self, x: torch.Tensor, t: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        h = self.input_layer(x.view(*x.shape[:2], -1).permute(0, 2, 1).contiguous())
        h = self._run_blocks(h, t, cond, self.rope_phases, x.dtype)
        return h.permute(0, 2, 1).view(h.shape[0], h.shape[2], *[self.resolution] * 3).contiguous()


class SLatFlowModel(_FlowBase):
    """O fluxo da latente esparsa (forma ou textura) de um objeto: os voxels são uma sequência só."""

    def forward(self, x: SparseTensor, t: torch.Tensor, cond: torch.Tensor) -> SparseTensor:
        if x.shape[0] != 1:
            raise ValueError("O fluxo esparso desta cópia trata um objeto por vez.")
        phases = rope_phases(x.coords[:, 1:], self.head_dim, self.rope_freq)
        h = self._run_blocks(self.input_layer(x.feats)[None], t, cond, phases, x.feats.dtype)
        return x.replace(h[0])


FLOW_CLASSES = {"SparseStructureFlowModel": SparseStructureFlowModel, "SLatFlowModel": SLatFlowModel}


def load_flow(config: dict, state: dict) -> nn.Module:
    """Monta o fluxo de config ({"name", "args"}) sem alocar pesos e põe os de state, cada um no tipo que o
    original usa. A tabela do RoPE da grade é calculada quando o arquivo não a traz. Recusa pesos a mais ou a menos."""
    cls = FLOW_CLASSES.get(config.get("name"))
    if cls is None:
        raise KeyError(f"Fluxo desconhecido: {config.get('name')!r}")
    with torch.device("meta"):
        model = cls(**config["args"])
    expected = model.state_dict()
    state = dict(state)
    if "rope_phases" in expected and "rope_phases" not in state:
        state["rope_phases"] = grid_phases(model.resolution, model.head_dim, model.rope_freq)
    missing, unexpected = sorted(set(expected) - set(state)), sorted(set(state) - set(expected))
    if missing or unexpected:
        raise KeyError(f"pesos do fluxo: faltam {missing[:3]} ({len(missing)}), sobram {unexpected[:3]} ({len(unexpected)})")
    for name, value in state.items():
        if tuple(value.shape) != tuple(expected[name].shape):
            raise KeyError(f"pesos do fluxo: {name} tem {tuple(value.shape)}, esperado {tuple(expected[name].shape)}")
    model.load_state_dict({k: v.to(expected[k].dtype) for k, v in state.items()}, strict=True, assign=True)
    return model.eval().requires_grad_(False)


@torch.no_grad()
def sample_guided(model, noise: torch.Tensor, cond, uncond, *, steps: int, cfg: float, rescale: float,
                  interval: Tuple[float, float], rescale_t: float, on_step=None) -> torch.Tensor:
    """O FlowEulerGuidanceIntervalSampler do TRELLIS.2 para um objeto: Euler de t = 1 a 0 com o tempo deformado
    por rescale_t; dentro do intervalo, a guia cfg contra uncond, com o "CFG rescale" (a previsão de x0 guiada
    volta ao desvio da previsão só com a condição, na proporção rescale). model(x, t·1000, cond) dá a velocidade."""
    t_seq = np.linspace(1, 0, steps + 1)
    t_seq = (rescale_t * t_seq / (1 + (rescale_t - 1) * t_seq)).tolist()
    x = noise
    for i in range(steps):
        t, t_prev = float(t_seq[i]), float(t_seq[i + 1])
        t_in = torch.tensor([1000 * t], device=x.device, dtype=torch.float32)
        v = model(x, t_in, cond)
        if cfg != 1 and interval[0] <= t <= interval[1]:
            pred = cfg * v + (1 - cfg) * model(x, t_in, uncond)
            if rescale > 0:
                x0_pos = (1 - SIGMA_MIN) * x - (SIGMA_MIN + (1 - SIGMA_MIN) * t) * v
                x0_cfg = (1 - SIGMA_MIN) * x - (SIGMA_MIN + (1 - SIGMA_MIN) * t) * pred
                ratio = x0_pos.std(unbiased=False) / x0_cfg.std(unbiased=False)
                x0 = rescale * (x0_cfg * ratio) + (1 - rescale) * x0_cfg
                pred = ((1 - SIGMA_MIN) * x - x0) / (SIGMA_MIN + (1 - SIGMA_MIN) * t)
            v = pred
        x = x - (t - t_prev) * v
        if on_step is not None:
            on_step(i)
    return x
