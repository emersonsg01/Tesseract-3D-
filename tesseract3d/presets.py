"""Predefinições: do ultra realista ao low poly."""
from __future__ import annotations

import copy

from .engines.catalog import get_engine_info

PRESETS: list[dict] = [
    {
        "id": "ultra",
        "label": "Ultra realista / impressão",
        "description": "Malha densa, só com limpeza. Para impressão 3D e renders.",
        "quality": "high",
        "postprocess": {"mesh_type": "original"},
    },
    {
        "id": "game_realistic",
        "label": "Jogo realista",
        "description": "Cerca de 25 mil polígonos em quads, fáceis de editar e animar.",
        "quality": "standard",
        "postprocess": {"mesh_type": "quads", "target_faces": 25000},
    },
    {
        "id": "game_mobile",
        "label": "Jogo mobile",
        "description": "Cerca de 4 mil triângulos, leve para celular.",
        "quality": "standard",
        "postprocess": {"mesh_type": "lowpoly", "target_faces": 4000},
    },
    {
        "id": "lowpoly_stylized",
        "label": "Low poly estilizado",
        "description": "Poucas faces, facetado e com cores chapadas.",
        "quality": "draft",
        "postprocess": {"mesh_type": "stylized", "target_faces": 800, "palette_size": 10},
    },
    {
        "id": "voxel",
        "label": "Voxel",
        "description": "Blocos, como nos jogos de cubos.",
        "quality": "draft",
        "postprocess": {"mesh_type": "voxel", "voxel_resolution": 40},
    },
]


def list_presets() -> list[dict]:
    return copy.deepcopy(PRESETS)


def get_preset(preset_id: str) -> dict:
    for p in PRESETS:
        if p["id"] == preset_id:
            return copy.deepcopy(p)
    raise KeyError(f"Predefinição desconhecida: {preset_id}")


def build_settings(preset_id: str, engine_id: str) -> dict:
    """Parâmetros do motor (padrões + qualidade da predefinição) e o pós-processamento."""
    preset = get_preset(preset_id)
    info = get_engine_info(engine_id)
    params = info.param_defaults()
    params.update(info.quality.get(preset["quality"], {}))
    return {"params": params, "postprocess": preset["postprocess"]}
