"""InstantMesh sem os pesos: a consulta da forma em partes e o adaptador com peças falsas."""
from __future__ import annotations

import torch

from tesseract3d.vendor.instantmesh.src.models.renderer.synthesizer_mesh import OSGDecoder


def test_geometry_query_in_chunks_matches_the_one_shot_query():
    torch.manual_seed(0)
    decoder = OSGDecoder(n_features=4).eval()
    features = torch.randn(1, 3, 50, 4)  # 3 planos, 50 pontos
    cubes = torch.randint(0, 50, (37, 8))  # 37 cubos de 8 cantos
    with torch.no_grad():
        whole = decoder.get_geometry_prediction(features, cubes, chunk=10_000)
        parts = decoder.get_geometry_prediction(features, cubes, chunk=5)
    for a, b in zip(whole, parts):
        torch.testing.assert_close(a, b)
    assert parts[2].shape[:2] == (1, 37)


import numpy as np
import pytest
from PIL import Image

from tesseract3d.engines import catalog
from tesseract3d.engines.base import EngineError
from tesseract3d.engines.instantmesh import InstantMeshEngine, load_weights, prepare_input, to_engine_frame


def _cutout(w, h, box, color=(200, 40, 40)):
    img = np.zeros((h, w, 4), np.uint8)
    x0, y0, x1, y1 = box
    img[y0:y1, x0:x1] = (*color, 255)
    return Image.fromarray(img, "RGBA")


def test_prepare_input_centers_the_object_filling_85_percent():
    out = prepare_input(_cutout(400, 300, (10, 20, 110, 220)))
    assert out.mode == "RGBA" and out.width == out.height
    alpha = np.asarray(out)[:, :, 3] > 127
    ys, xs = np.nonzero(alpha)
    assert (ys.max() - ys.min() + 1) / out.height == pytest.approx(0.85, abs=0.02)
    assert (xs.min() + xs.max()) / 2 == pytest.approx(out.width / 2, abs=2)


def test_prepare_input_refuses_a_photo_without_object():
    with pytest.raises(EngineError):
        prepare_input(Image.new("RGBA", (32, 32), (0, 0, 0, 0)))


def test_to_engine_frame_turns_z_up_front_x_into_y_up_front_z():
    front, up, right = to_engine_frame(np.array([[1.0, 0, 0], [0, 0, 1.0], [0, 1.0, 0]]))
    np.testing.assert_allclose(front, [0, 0, 1])  # a câmera da foto (em +X) vira a frente do Hunyuan
    np.testing.assert_allclose(up, [0, 1, 0])
    np.testing.assert_allclose(right, [1, 0, 0])  # a direita da foto


class NotAWeight:
    """Objeto qualquer: abrir exigiria executar código do arquivo."""


def test_load_weights_reads_only_tensors(tmp_path):
    path = tmp_path / "w.ckpt"
    torch.save({"state_dict": {"a": torch.ones(2)}}, path)
    assert torch.equal(load_weights(path)["state_dict"]["a"], torch.ones(2))
    torch.save({"x": NotAWeight()}, tmp_path / "bad.ckpt")
    with pytest.raises(EngineError):
        load_weights(tmp_path / "bad.ckpt")


class FakePipe:
    def __init__(self):
        self.calls = []

    def to(self, device):
        return self

    def __call__(self, image, num_inference_steps, generator):
        self.calls.append((image, num_inference_steps, generator.initial_seed()))

        class R:
            images = [Image.new("RGB", (640, 960), (90, 90, 90))]
        return R()


class FakeModel:
    def __init__(self):
        self.images = None

    def to(self, device):
        return self

    def forward_planes(self, images, cameras):
        self.images, self.cameras = images, cameras
        return torch.zeros(1, 3, 80, 64, 64)

    def extract_mesh(self, planes, use_texture_map):
        assert use_texture_map is False
        v = np.array([[1.0, 0, 0], [0, 1.0, 0], [0, 0, 1.0], [0, 0, 0]])
        f = np.array([[0, 1, 2], [0, 2, 3], [0, 3, 1], [1, 3, 2]])
        return v, f, np.full((4, 3), 200, np.uint8)


def test_engine_generates_six_views_then_rebuilds_them():
    engine = InstantMeshEngine(catalog.get_engine_info("instantmesh"), models_dir=".")
    engine.pipe, engine.model, engine.device = FakePipe(), FakeModel(), "cpu"
    mesh = engine.generate({"front": _cutout(64, 64, (8, 8, 56, 56))}, {"steps": 30, "seed": 7}, lambda f, m: None)
    image, steps, seed = engine.pipe.calls[0]
    assert steps == 30 and seed == 7 and engine.last_seed == 7
    assert image.mode == "RGBA"
    assert tuple(engine.model.images.shape) == (1, 6, 3, 320, 320)
    assert tuple(engine.model.cameras.shape[:2]) == (1, 6)
    np.testing.assert_allclose(mesh.vertices[0], [0, 0, 1])  # (1, 0, 0) do InstantMesh é a frente, +Z
    assert mesh.vertex_colors[0, 0] == 200 and mesh.n_faces == 4


def test_catalog_lists_instantmesh_with_its_noncommercial_note():
    info = catalog.get_engine_info("instantmesh")
    assert info.input_modes == ("single",) and info.devices == ("gpu",)
    assert info.adapter == "tesseract3d.engines.instantmesh:InstantMeshEngine"
    assert "fins não comerciais" in info.license_note
    files = {(f.repo_id, f.filename): f.size_bytes for f in info.downloads}
    assert files[("TencentARC/InstantMesh", "instant_mesh_large.ckpt")] == 1_514_818_077
    assert files[("TencentARC/InstantMesh", "diffusion_pytorch_model.bin")] == 1_732_056_502
    # a UNet original do Zero123++ não é baixada: o InstantMesh traz a sua
    assert ("sudo-ai/zero123plus-v1.2", "unet/diffusion_pytorch_model.safetensors") not in files
    assert ("sudo-ai/zero123plus-v1.2", "unet/config.json") in files
