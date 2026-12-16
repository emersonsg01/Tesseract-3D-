# Portado do BLIP-3D (Salesforce, CC BY-NC 4.0; commit a9a4fa5) pelo Tesseract 3D Studio em 2026-12-15.
# Uso não comercial. De blip3d/infer/presets.py: só as predefinições do texto.
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Dict, Tuple


@dataclass(frozen=True)
class StageParams:
    steps: int
    cfg: float
    rescale: float
    interval: Tuple[float, float]
    rescale_t: float


RELEASED_SS = StageParams(12, 7.5, 0.7, (0.6, 1.0), 5.0)
RELEASED_SHAPE = StageParams(12, 7.5, 0.5, (0.6, 1.0), 3.0)
TEXT_SS = replace(RELEASED_SS, steps=24, cfg=10.0)
TEXT_SHAPE = replace(RELEASED_SHAPE, steps=24)
TEXT_TEX = StageParams(24, 3.0, 0.7, (0.9, 1.0), 5.0)


def text_preset(steps: int | None = None) -> Dict[str, StageParams]:
    """As três etapas do texto (estrutura, forma, cor); steps troca o número de passos de todas."""
    preset = {"ss": TEXT_SS, "shape": TEXT_SHAPE, "tex": TEXT_TEX}
    if steps is None:
        return preset
    return {stage: replace(p, steps=int(steps)) for stage, p in preset.items()}
