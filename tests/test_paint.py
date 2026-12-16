"""Pintura por IA (Hunyuan3D-Paint 2.0): o que fica em volta do pipeline, testado com um pintor falso."""
from __future__ import annotations

import sys

import numpy as np
import pytest
from PIL import Image

from tesseract3d.engines import catalog
from tesseract3d.engines.base import EngineError
from tesseract3d.mesh.types import PolyMesh
from tesseract3d.texture import paint
from tesseract3d.texture.frames import to_hunyuan
from tesseract3d.texture.projection import sample_surface


class FakeRunner:
    """Recebe a malha já no referencial do Hunyuan e devolve pontos coloridos nas coordenadas dela."""

    def __init__(self, color=(255, 0, 0), dense: int = 0):
        self.color, self.dense, self.calls = color, dense, []

    def __call__(self, mesh, image, *, delight, seed, size, progress):
        self.calls.append(dict(vertices=np.array(mesh.vertices), image=image, delight=delight, seed=seed, size=size))
        if self.dense:
            points, _ = sample_surface(PolyMesh(mesh.vertices, mesh.faces), self.dense)
        else:
            points = np.array(mesh.vertices)
        colors = np.tile(np.array(self.color, np.uint8), (len(points), 1))
        if not self.dense:
            colors[:, 1] = np.arange(len(points)) * 10  # cada vértice com uma cor
        return points, colors


def _painter(runner):
    engine = paint.HunyuanPaint(catalog.get_engine_info("hunyuan3d-paint"), "unused")
    engine.runner = runner
    return engine


def _wedge():
    vertices = np.array([[0, 0, 0], [1, 0, 0], [0, 2, 0], [0, 0, 3], [0.5, 0.5, 0.5]], float)
    faces = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 4], [2, 3, 4], [3, 1, 4]])
    return PolyMesh(vertices, faces)


def _solid(color):
    return Image.new("RGBA", (64, 64), (*color, 255))


def test_the_rasterizer_shim_stands_in_for_the_compiled_custom_rasterizer():
    paint.install_rasterizer_shim()
    import custom_rasterizer

    from tesseract3d.texture import torch_raster

    assert sys.modules["custom_rasterizer"] is torch_raster and custom_rasterizer.rasterize is torch_raster.rasterize


def test_the_mesh_reaches_the_painter_turned_to_the_hunyuan_front_and_the_field_comes_back():
    runner = FakeRunner()
    mesh = _wedge()
    field = _painter(runner).paint(mesh, {"front": _solid((0, 0, 255))}, frame="triposr", size=1024,
                                   delight=True, seed=3, progress=lambda f, m: None)
    turn = to_hunyuan("triposr")
    assert not np.allclose(turn, np.eye(3))
    assert np.allclose(runner.calls[0]["vertices"], mesh.vertices @ turn.T)
    # a cor que o pintor pôs num ponto volta para o mesmo ponto da malha original
    assert np.allclose(field.points, mesh.vertices, atol=1e-6)
    assert field.colors[:, 1].tolist() == [0, 10, 20, 30, 40]


def test_the_front_photo_delight_seed_and_texture_size_reach_the_painter():
    runner = FakeRunner()
    front, back = _solid((0, 0, 255)), _solid((0, 255, 0))
    _painter(runner).paint(_wedge(), {"back": back, "front": front}, frame="hunyuan", size=2048, delight=False,
                           seed=7, progress=lambda f, m: None)
    call = runner.calls[0]
    assert call["image"] is front and call["delight"] is False and call["seed"] == 7 and call["size"] == 2048


def test_a_big_mesh_is_painted_from_a_lighter_copy():
    runner = FakeRunner()
    import trimesh

    sphere = trimesh.creation.icosphere(subdivisions=6)  # 81.920 faces
    _painter(runner).paint(PolyMesh(sphere.vertices, sphere.faces), {"front": _solid((9, 9, 9))}, frame="hunyuan",
                           size=1024, delight=True, seed=1, progress=lambda f, m: None)
    assert len(runner.calls[0]["vertices"]) < len(sphere.vertices) / 1.5


def test_with_more_photos_the_real_photos_cover_the_paint_where_they_see_the_surface():
    import trimesh

    box = trimesh.creation.box(extents=(1, 1, 1))
    mesh = PolyMesh(box.vertices, box.faces)
    field = _painter(FakeRunner(dense=40_000)).paint(
        mesh, {"front": _solid((0, 255, 0)), "back": _solid((0, 0, 255))}, frame="hunyuan", size=1024,
        delight=True, seed=1, progress=lambda f, m: None)
    front, back, side = field.sample(np.array([[0, 0, 0.5], [0, 0, -0.5], [0.5, 0, 0]]))
    assert front.tolist() == [0, 255, 0] and back.tolist() == [0, 0, 255] and side.tolist() == [255, 0, 0]


def test_covered_texels_become_points_with_their_texture_color():
    feature = np.zeros((2, 2, 4), np.float32)
    feature[0, 0] = [1, 2, 3, 1]
    feature[1, 1] = [4, 5, 6, 1]
    texture = np.array([[[10, 20, 30], [99, 99, 99]], [[99, 99, 99], [40, 50, 60]]], np.uint8)
    points, colors = paint.covered_texels(feature, texture, limit=10, seed=0)
    assert sorted(map(tuple, points.tolist())) == [(1, 2, 3), (4, 5, 6)]
    assert {tuple(p): tuple(c) for p, c in zip(points.tolist(), colors.tolist())} == {
        (1, 2, 3): (10, 20, 30), (4, 5, 6): (40, 50, 60)}
    assert len(paint.covered_texels(np.ones((10, 10, 4), np.float32), np.zeros((10, 10, 3), np.uint8),
                                    limit=7, seed=0)[0]) == 7


def test_the_unet_file_may_carry_only_the_known_unused_image_adapter_weights():
    want = {"unet.conv_in.weight"}
    extra = {"unet.image_proj_model.norm.bias", "unet.mid_block.attentions.0.transformer_blocks.0.transformer"
             ".attn2.to_k_ip.weight", "unet.up_blocks.1.attentions.0.transformer_blocks.0.transformer.attn2"
             ".to_v_ip.weight"}
    paint.check_unet_keys(want, want | extra)
    with pytest.raises(EngineError):
        paint.check_unet_keys(want, extra)
    with pytest.raises(EngineError):
        paint.check_unet_keys(want, want | {"unet.something_else.weight"})
