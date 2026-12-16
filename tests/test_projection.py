"""Textura por projeção da foto: referenciais dos motores, visibilidade e cor atravessada."""
from __future__ import annotations

import numpy as np
import pytest
import trimesh
from PIL import Image

from tesseract3d.mesh import ops
from tesseract3d.mesh.types import PolyMesh

pytest.importorskip("torch")


def _sphere() -> PolyMesh:
    tm = trimesh.creation.icosphere(subdivisions=4, radius=0.5)
    return ops.normalize(PolyMesh(tm.vertices, tm.faces))


def _photo(alpha: int | None = None) -> Image.Image:
    """Disco no meio da foto: metade esquerda vermelha, metade direita azul."""
    size = 256
    yy, xx = np.mgrid[0:size, 0:size]
    disk = (xx - 128) ** 2 + (yy - 128) ** 2 <= 100 ** 2
    img = np.zeros((size, size, 4), np.uint8)
    img[..., 0] = np.where(xx < 128, 220, 20)
    img[..., 2] = np.where(xx < 128, 20, 220)
    img[..., 3] = (disk * 255) if alpha is None else alpha
    return Image.fromarray(img, "RGBA")


@pytest.mark.parametrize("frame,right_sign", [("hunyuan", 1), ("triposr", -1)])
def test_front_half_colors_land_on_the_right_side(frame, right_sign):
    from tesseract3d.texture.projection import project_views

    sphere = _sphere()
    field = project_views(sphere, {"front": _photo()}, frame, n_points=60_000)
    p, c = field.points, field.colors.astype(int)
    toward = 1 if frame == "hunyuan" else -1  # a câmera da frente fica em +Z (Hunyuan) ou −Z (TripoSR)
    front = p[:, 2] * toward > 0.2
    on_right = front & (p[:, 0] * right_sign > 0.08)
    on_left = front & (p[:, 0] * right_sign < -0.08)
    assert (c[on_right, 2] > c[on_right, 0] + 100).mean() > 0.97
    assert (c[on_left, 0] > c[on_left, 2] + 100).mean() > 0.97


def test_back_points_get_through_projection():
    from tesseract3d.texture.projection import project_views

    field = project_views(_sphere(), {"front": _photo()}, "hunyuan", n_points=60_000)
    p, c = field.points, field.colors.astype(int)
    back_right = (p[:, 2] < -0.2) & (p[:, 0] > 0.08)
    back_left = (p[:, 2] < -0.2) & (p[:, 0] < -0.08)
    assert back_right.sum() > 100 and back_left.sum() > 100
    assert (c[back_right, 2] > c[back_right, 0] + 100).mean() > 0.95
    assert (c[back_left, 0] > c[back_left, 2] + 100).mean() > 0.95


def test_side_views_follow_the_multiview_convention():
    """Vista 'left' = câmera em +X no referencial Hunyuan (lado esquerdo do próprio objeto)."""
    from tesseract3d.texture.frames import view_basis

    right, up, toward = view_basis("hunyuan", "left")
    assert np.allclose(toward, [1, 0, 0]) and np.allclose(up, [0, 1, 0]) and np.allclose(right, [0, 0, -1])
    assert np.allclose(view_basis("hunyuan", "front")[2], [0, 0, 1])
    assert np.allclose(view_basis("hunyuan", "back")[2], [0, 0, -1])
    assert np.allclose(view_basis("triposr", "front")[2], [0, 0, -1])
    assert np.allclose(view_basis("triposr", "front")[0], [-1, 0, 0])


def test_empty_mask_uses_whole_image():
    from tesseract3d.texture.projection import project_views

    for alpha in (0, 255):  # recorte vazio ou sem transparência nenhuma
        field = project_views(_sphere(), {"front": _photo(alpha=alpha)}, "hunyuan", n_points=20_000)
        p, c = field.points, field.colors.astype(int)
        right = (p[:, 2] > 0.2) & (p[:, 0] > 0.15)
        assert len(field) == 20_000 and (c[right, 2] > c[right, 0]).mean() > 0.9


def test_hunyuan_rotation_takes_each_frame_front_to_plus_z():
    from tesseract3d.texture.frames import to_hunyuan, view_basis

    for frame in ("hunyuan", "triposr"):
        rot = to_hunyuan(frame)
        assert np.allclose(rot @ view_basis(frame, "front")[2], [0, 0, 1])
        assert np.allclose(rot @ rot.T, np.eye(3)) and np.isclose(np.linalg.det(rot), 1)


def test_every_visible_engine_has_a_calibrated_frame():
    from tesseract3d.engines.catalog import list_engines
    from tesseract3d.texture.frames import FRONTS

    missing = {e.id: e.frame for e in list_engines() if e.frame not in FRONTS}
    assert missing == {}
