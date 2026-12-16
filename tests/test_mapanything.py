"""MapAnything sem os pesos: preparo das fotos, normais, troca de referencial, malha a partir dos pontos e o
adaptador com um modelo falso que devolve uma esfera vista pela câmera."""
from __future__ import annotations

import numpy as np
import pytest
import torch
from PIL import Image

from tesseract3d.engines import catalog
from tesseract3d.engines.base import EngineError
from tesseract3d.engines.mapanything import (
    SIZE,
    MapAnythingEngine,
    grid_normals,
    opencv_to_engine,
    points_to_mesh,
    prepare_view,
    view_pose,
)


def _cutout(w, h, box, color):
    img = np.zeros((h, w, 4), np.uint8)
    x0, y0, x1, y1 = box
    img[y0:y1, x0:x1] = (*color, 255)
    return Image.fromarray(img, "RGBA")


def test_prepare_view_pads_to_square_and_keeps_the_object_mask():
    rgb, mask = prepare_view(_cutout(200, 100, (50, 25, 150, 75), (200, 30, 30)))
    assert rgb.shape == (SIZE, SIZE, 3) and rgb.dtype == np.uint8
    assert mask.shape == (SIZE, SIZE) and mask.dtype == bool
    ys, xs = np.nonzero(mask)
    # o objeto tem o dobro da largura na altura; o quadrado não deforma
    assert (xs.max() - xs.min()) / (ys.max() - ys.min()) == pytest.approx(2.0, rel=0.05)
    assert tuple(rgb[ys.mean().astype(int), xs.mean().astype(int)]) == pytest.approx((200, 30, 30), abs=3)
    assert tuple(rgb[0, 0]) == (255, 255, 255)  # fora do objeto, branco


def test_prepare_view_refuses_a_photo_without_object():
    with pytest.raises(EngineError):
        prepare_view(Image.new("RGBA", (64, 64), (0, 0, 0, 0)))


def test_grid_normals_point_back_to_the_camera():
    ys, xs = np.mgrid[0:8, 0:8].astype(np.float64)
    pts = np.stack([xs * 0.1, ys * 0.1, np.full_like(xs, 2.0)], -1)  # plano z = 2 visto da origem
    normals = grid_normals(pts, np.zeros(3))
    assert normals.shape == pts.shape
    np.testing.assert_allclose(normals[2:6, 2:6], np.broadcast_to([0, 0, -1], (4, 4, 3)), atol=1e-6)


def test_opencv_to_engine_puts_the_photo_right_up_and_toward_the_camera():
    # câmera da frente do OpenCV: x à direita, y para baixo, z para dentro da cena
    right, up, near, far = opencv_to_engine(np.array([[1.0, 0, 2], [0, -1.0, 2], [0, 0, 1.0], [0, 0, 3.0]]))
    assert right[0] > 0 and up[1] > 0
    assert near[2] > far[2]  # a frente do objeto (perto da câmera) fica em +Z, como no Hunyuan


def test_view_pose_puts_each_camera_around_the_object_looking_at_it():
    np.testing.assert_allclose(view_pose("front"), np.eye(4), atol=1e-9)
    left = view_pose("left")
    # câmera da frente (OpenCV): o objeto fica em z = 1; a da esquerda fica à direita da foto, na altura dele
    np.testing.assert_allclose(left[:3, 3], [1, 0, 1], atol=1e-9)
    np.testing.assert_allclose(left[:3, 2], [-1, 0, 0], atol=1e-9)  # olhando para o objeto
    back = view_pose("back")
    np.testing.assert_allclose(back[:3, 3], [0, 0, 2], atol=1e-9)
    np.testing.assert_allclose(back[:3, 2], [0, 0, -1], atol=1e-9)
    for name in ("left", "back", "right"):
        r = view_pose(name)[:3, :3]
        np.testing.assert_allclose(r @ r.T, np.eye(3), atol=1e-9)
        assert np.linalg.det(r) == pytest.approx(1.0)


def _sphere_points(n=4000, seed=0):
    rng = np.random.default_rng(seed)
    p = rng.normal(size=(n, 3))
    p /= np.linalg.norm(p, axis=1, keepdims=True)
    colors = np.where(p[:, 1:2] > 0, [[220, 20, 20]], [[20, 20, 220]]).astype(np.uint8)
    return p, p.copy(), colors


def test_points_to_mesh_closes_a_colored_sphere():
    pts, normals, colors = _sphere_points()
    mesh = points_to_mesh(pts, normals, colors, depth=6)
    assert mesh.n_faces > 500
    radius = np.linalg.norm(mesh.vertices, axis=1)
    assert np.median(radius) == pytest.approx(1.0, rel=0.05)
    top = mesh.vertex_colors[np.argmax(mesh.vertices[:, 1])]
    bottom = mesh.vertex_colors[np.argmin(mesh.vertices[:, 1])]
    assert top[0] > 150 and top[2] < 80 and bottom[2] > 150 and bottom[0] < 80


def test_points_to_mesh_does_not_stretch_a_sheet_past_the_points():
    # só uma calota da esfera foi vista (como numa foto só): a Poisson tende a fechar com uma lâmina larga
    pts, normals, colors = _sphere_points(6000)
    cap = pts[:, 2] > 0.5
    mesh = points_to_mesh(pts[cap], normals[cap], colors[cap], depth=7)
    from scipy.spatial import cKDTree

    dist, _ = cKDTree(pts[cap]).query(mesh.vertices)
    assert mesh.n_faces > 100
    assert dist.max() < 0.12


class FakeMapAnything:
    """Toda vista vê, da origem, uma esfera de raio 1 em (0, 0, 3); a cor sai da própria foto."""

    def __init__(self):
        self.calls = []

    def infer(self, views, **kwargs):
        self.calls.append((views, kwargs))
        out = []
        for view in views:
            _, _, h, w = view["img"].shape
            v, u = np.mgrid[0:h, 0:w].astype(np.float64)
            f = 0.6 * w
            d = np.stack([(u - w / 2) / f, (v - h / 2) / f, np.ones_like(u)], -1)
            d /= np.linalg.norm(d, axis=-1, keepdims=True)
            c = np.array([0.0, 0.0, 3.0])
            b = d @ c
            disc = b ** 2 - (c @ c - 1.0)
            t = b - np.sqrt(np.clip(disc, 0, None))
            pts = d * t[..., None]
            hit = disc > 0
            pts[~hit] = d[~hit] * 10.0  # fundo: longe
            out.append({
                "pts3d": torch.tensor(pts, dtype=torch.float32)[None],
                "mask": torch.tensor(hit)[None, ..., None],
                "camera_poses": torch.eye(4)[None],
            })
        return out


def _engine():
    engine = MapAnythingEngine(catalog.get_engine_info("mapanything"), models_dir=".")
    engine.model = FakeMapAnything()
    engine.device = "cpu"
    return engine


def test_engine_turns_the_points_into_a_colored_mesh_with_the_front_first():
    engine = _engine()
    full = (0, 0, 256, 256)
    images = {"back": _cutout(256, 256, full, (20, 20, 220)), "front": _cutout(256, 256, full, (220, 20, 20))}
    mesh = engine.generate(images, {"detail": 6}, lambda f, m: None)
    views, kwargs = engine.model.calls[0]
    assert len(views) == 2
    first = views[0]["img"][0].mean(dim=(1, 2))
    assert first[0] > first[2]  # a primeira vista é a frente (vermelha): o mundo do MapAnything é a câmera dela
    assert all(v["data_norm_type"] == ["dinov2"] for v in views)
    assert kwargs["apply_mask"] is True
    assert mesh.n_faces > 200
    assert mesh.vertex_colors is not None
    # a esfera (centro a 3 da câmera, raio 1) fica em z negativo; o ponto mais perto da câmera, em z = -2
    assert mesh.vertices[:, 2].max() == pytest.approx(-2.0, abs=0.15)
    assert -3.2 < np.median(mesh.vertices[:, 2]) < -1.9
    assert engine.last_seed is None


def test_engine_tells_the_model_where_each_photo_was_taken():
    engine = _engine()
    full = (0, 0, 64, 64)
    images = {n: _cutout(64, 64, full, (90, 90, 90)) for n in ("front", "left", "back")}
    engine.generate(images, {"detail": 6}, lambda f, m: None)
    views, _ = engine.model.calls[0]
    for view, name in zip(views, ("front", "left", "back")):
        np.testing.assert_allclose(view["camera_poses"][0].numpy(), view_pose(name), atol=1e-6)
        assert view["is_metric_scale"].tolist() == [False]


def test_engine_can_let_the_model_find_the_cameras():
    engine = _engine()
    full = (0, 0, 64, 64)
    images = {n: _cutout(64, 64, full, (90, 90, 90)) for n in ("front", "back")}
    engine.generate(images, {"detail": 6, "known_sides": False}, lambda f, m: None)
    engine.generate({"front": images["front"]}, {"detail": 6}, lambda f, m: None)
    assert all("camera_poses" not in v for call in engine.model.calls for v in call[0])


def test_engine_drops_points_outside_the_cutout():
    engine = _engine()
    # só a metade de cima da foto tem objeto: a malha não pode descer até a parte de baixo da esfera
    images = {"front": _cutout(256, 256, (0, 0, 256, 128), (200, 200, 200))}
    mesh = engine.generate(images, {"detail": 6}, lambda f, m: None)
    assert mesh.n_faces > 0
    # y do programa para cima: os pontos vistos ficam todos em y >= ~0 (a metade de cima da foto)
    assert np.percentile(mesh.vertices[:, 1], 5) > -0.4


def test_catalog_lists_mapanything_as_a_multi_photo_engine():
    info = catalog.get_engine_info("mapanything")
    assert "multi" in info.input_modes and "single" in info.input_modes
    assert info.views == ("front", "left", "back", "right")
    assert info.license_name == "Apache 2.0" and not info.license_note
    assert info.adapter == "tesseract3d.engines.mapanything:MapAnythingEngine"
    files = {f.filename: f.size_bytes for f in info.downloads}
    assert files["model.safetensors"] == 4_914_062_480
    assert "config.json" in files
