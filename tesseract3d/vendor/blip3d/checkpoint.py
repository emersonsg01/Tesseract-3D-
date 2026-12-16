# Portado do BLIP-3D (Salesforce, CC BY-NC 4.0; commit a9a4fa5) pelo Tesseract 3D Studio em 2026-12-15.
# Uso não comercial. Os nomes dos pesos lançados (from_v12 em blip3d/train/ckpt.py) e a configuração das três
# torres (configs/ do BLIP-3D: os fluxos do TRELLIS.2-4B com condição de 1024 canais).
#
# Mudanças: lê do arquivo só os pesos do fluxo e do conector (os de shape_ema e tex_ema trazem 6 GB de cópias
# dos decodificadores e de outras torres que o texto não usa).
from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple

import torch

TOWER_PREFIX = {"ss": "ss_flow.", "shape": "shape_slat_512.", "tex": "tex_slat_512."}
CONNECTOR_PREFIX = "diffusion_connector."
CONNECTOR_KEY_MAP = {"cond_seg_embed": "seg_code", "cond_patch_pos": "patch_code"}
# pesos de treino e de outras torres, que a geração por texto não lê
SKIPPED_PREFIXES = ("trellis_decoders.", "repa_projector.")
SKIPPED_KEYS = ("dino_view_embed", "_road_step")

_COMMON = dict(model_channels=1536, cond_channels=1024, num_blocks=30, num_heads=12, mlp_ratio=5.3334,
               pe_mode="rope", share_mod=True, initialization="scaled", qk_rms_norm=True, qk_rms_norm_cross=True,
               dtype="bfloat16")
FLOW_CONFIGS = {
    "ss": {"name": "SparseStructureFlowModel",
           "args": dict(_COMMON, resolution=16, in_channels=8, out_channels=8)},
    "shape": {"name": "SLatFlowModel", "args": dict(_COMMON, resolution=32, in_channels=32, out_channels=32)},
    "tex": {"name": "SLatFlowModel", "args": dict(_COMMON, resolution=32, in_channels=64, out_channels=32)},
}


def read_tower(path, tower: str) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
    """Os pesos do fluxo e do conector de uma torre ("ss", "shape" ou "tex"), com os nomes dos módulos daqui.
    Um nome que não é de nenhuma parte conhecida dá KeyError: o arquivo não é o esperado."""
    from safetensors import safe_open

    prefix = TOWER_PREFIX[tower]
    others = tuple(p for t, p in TOWER_PREFIX.items() if t != tower)
    flow, connector = {}, {}
    with safe_open(str(Path(path)), framework="pt") as f:
        for key in f.keys():
            if key.startswith(prefix):
                name = key[len(prefix):]
                flow[name[len("_orig_mod."):] if name.startswith("_orig_mod.") else name] = f.get_tensor(key)
            elif key.startswith(CONNECTOR_PREFIX):
                name = key[len(CONNECTOR_PREFIX):]
                connector[CONNECTOR_KEY_MAP.get(name, name)] = f.get_tensor(key)
            elif key.startswith(SKIPPED_PREFIXES + others) or key in SKIPPED_KEYS:
                continue
            else:
                raise KeyError(f"{Path(path).name}: peso desconhecido {key!r}")
    if not flow or not connector:
        raise KeyError(f"{Path(path).name}: sem os pesos da torre {tower!r}")
    return flow, connector
