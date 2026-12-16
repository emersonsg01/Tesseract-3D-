from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import trimesh

from tesseract3d.mesh.types import PolyMesh

ASSETS = Path(__file__).parent / "assets"


def _two_tone(vertices: np.ndarray) -> np.ndarray:
    """Vermelho em cima (y > 0), azul embaixo."""
    colors = np.zeros((len(vertices), 4), dtype=np.uint8)
    colors[:, 3] = 255
    top = vertices[:, 1] > 0
    colors[top, 0] = 220
    colors[~top, 2] = 220
    return colors


@pytest.fixture
def colored_sphere() -> PolyMesh:
    tm = trimesh.creation.icosphere(subdivisions=5, radius=0.5)
    return PolyMesh(tm.vertices, tm.faces, vertex_colors=_two_tone(tm.vertices))


@pytest.fixture
def unit_box() -> PolyMesh:
    tm = trimesh.creation.box(extents=(1.0, 1.0, 1.0))
    return PolyMesh(tm.vertices, tm.faces)


@pytest.fixture
def quad_and_tri() -> PolyMesh:
    # um quadrado (quad) e um triângulo encostado nele
    vertices = np.array(
        [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [2, 0, 0]], dtype=float
    )
    faces = np.array([[0, 1, 2, 3], [1, 4, 2, -1]])
    return PolyMesh(vertices, faces)


@pytest.fixture
def assets_dir() -> Path:
    return ASSETS
