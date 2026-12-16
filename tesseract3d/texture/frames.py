"""Referenciais dos motores: para que lado cada um vira a frente do modelo.

Todos usam Y para cima (depois de ops.normalize). A câmera da vista da frente fica na direção FRONTS[frame];
a direita da foto é up × frente. As vistas "left", "back" e "right" do multivista são a frente girada 90°,
180° e 270° em torno de Y: a vista "left" mostra o lado esquerdo do próprio objeto.

Calibrado na placa em 2026-12-15 com uma caneca (alça à direita da foto), uma cadeira (encosto atrás) e uma
peça em L vista de lado:
- Hunyuan3D-2 mini, completo e multivista: frente +Z, direita da foto em +X; a vista "left" é a câmera em +X.
- TripoSR: frente −Z, direita da foto em −X.
- TripoSG (calibrado depois, no mesmo dia, com a caneca e a cadeira): frente +Z, direita da foto em +X.
"""
from __future__ import annotations

import numpy as np

FRONTS = {
    "hunyuan": (0.0, 0.0, 1.0),
    "triposr": (0.0, 0.0, -1.0),
    "triposg": (0.0, 0.0, 1.0),
}
VIEW_ANGLES = {"front": 0.0, "left": 90.0, "back": 180.0, "right": 270.0}
UP = np.array([0.0, 1.0, 0.0])


def _rot_y(degrees: float) -> np.ndarray:
    a = np.radians(degrees)
    c, s = np.cos(a), np.sin(a)
    return np.round(np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]]), 12)


def _front(frame: str) -> np.ndarray:
    if frame not in FRONTS:
        raise ValueError(f"Referencial desconhecido: {frame}")
    return np.array(FRONTS[frame], dtype=np.float64)


def view_basis(frame: str, view: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(direita da foto, cima, direção da malha para a câmera) da vista, no referencial do motor."""
    if view not in VIEW_ANGLES:
        raise ValueError(f"Vista desconhecida: {view}")
    toward = _rot_y(VIEW_ANGLES[view]) @ _front(frame)
    return np.cross(UP, toward), UP.copy(), toward


def to_hunyuan(frame: str) -> np.ndarray:
    """Rotação em torno de Y que leva a frente do referencial para +Z, a frente do Hunyuan."""
    front = _front(frame)
    return _rot_y(-np.degrees(np.arctan2(front[0], front[2])))
