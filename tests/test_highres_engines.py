"""Resoluções acima de 512: os motores usam a extração em blocos (testado com motores falsos)."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import torch
import trimesh
from PIL import Image

from tesseract3d.engines import catalog
from tesseract3d.engines.hunyuan import HunyuanMiniEngine
from tesseract3d.engines.base import EngineError
from tesseract3d.engines.hunyuan21 import Hunyuan21Engine, checked_config
from tesseract3d.engines.triposr import TripoSREngine
from tesseract3d.engines.triposg import TripoSGEngine


def _sphere(points, radius):
    return radius - points.float().norm(dim=-1)


class FakeGeoDecoder:
    def __init__(self):
        self.attention = SimpleNamespace(attn_processor="original")
        self.cross_attn_decoder = SimpleNamespace(attn=SimpleNamespace(attention=self.attention))
        self.processors, self.query_dtypes, self.processor_modules = set(), set(), set()

    def __call__(self, queries=None, latents=None):
        self.processors.add(type(self.attention.attn_processor).__name__)
        self.processor_modules.add(type(self.attention.attn_processor).__module__)
        self.query_dtypes.add(queries.dtype)
        return 200 * _sphere(queries, 0.6)[..., None]  # íngreme como os logits de verdade


class FakeVae:
    scale_factor = 1.0

    def __init__(self):
        self.geo_decoder = FakeGeoDecoder()

    def __call__(self, latents):
        return latents

    def to(self, *args, **kwargs):
        return self


class FakePipe:
    def __init__(self):
        self.vae = FakeVae()
        self.calls = []

    def __call__(self, **kwargs):
        self.calls.append(kwargs)
        if kwargs["output_type"] == "latent":
            return torch.zeros(1, 4, 8)
        return [trimesh.creation.icosphere(subdivisions=2)]


@pytest.fixture
def hunyuan(tmp_path):
    engine = HunyuanMiniEngine(catalog.get_engine_info("hunyuan3d-2mini-turbo"), tmp_path)
    engine.pipe = FakePipe()
    engine.device = "cpu"
    return engine


def _image():
    return {"front": Image.new("RGBA", (64, 64), (200, 40, 40, 255))}


def test_hunyuan_above_512_decodes_in_tiles(hunyuan):
    stages = []
    mesh = hunyuan.generate(_image(), {"octree_resolution": 768, "steps": 1, "seed": 1},
                            lambda f, m: stages.append(m))
    assert hunyuan.pipe.calls[-1]["output_type"] == "latent"
    tm = trimesh.Trimesh(mesh.vertices, mesh.faces, process=False)
    assert tm.is_watertight and tm.volume > 0
    assert np.abs(np.linalg.norm(mesh.vertices, axis=1) - 0.6).max() < 0.01
    geo = hunyuan.pipe.vae.geo_decoder
    assert geo.processors == {"CrossAttentionProcessor"}  # atenção completa
    assert geo.query_dtypes == {torch.float32}  # coordenadas sem arredondar para float16
    assert geo.attention.attn_processor == "original"  # devolvido no fim
    assert any("bloco" in s for s in stages)


def test_hunyuan_up_to_512_keeps_the_original_decoder(hunyuan):
    hunyuan.generate(_image(), {"octree_resolution": 512, "steps": 1, "seed": 1}, lambda f, m: None)
    assert hunyuan.pipe.calls[-1]["output_type"] == "trimesh"


def test_hunyuan21_above_512_decodes_in_tiles_with_its_own_code(tmp_path):
    engine = Hunyuan21Engine(catalog.get_engine_info("hunyuan3d-21"), tmp_path)
    engine.pipe, engine.device = FakePipe(), "gpu"
    mesh = engine.generate(_image(), {"octree_resolution": 768, "steps": 1, "seed": 1}, lambda f, m: None)
    assert engine.pipe.calls[-1]["output_type"] == "latent"
    tm = trimesh.Trimesh(mesh.vertices, mesh.faces, process=False)
    assert tm.is_watertight and tm.volume > 0
    geo = engine.pipe.vae.geo_decoder
    assert geo.processors == {"CrossAttentionProcessor"}
    assert geo.processor_modules == {"tesseract3d.vendor.hy3dshape.models.autoencoders.attention_processors"}
    assert geo.query_dtypes == {torch.float32}
    assert geo.attention.attn_processor == "original"


def _hy21_config():
    dino = {"type": "DinoImageEncoder", "kwargs": {"config": {"hidden_size": 8}, "image_size": 518}}
    return {
        "model": {"target": "hy3dshape.models.denoisers.hunyuandit.HunYuanDiTPlain", "params": {"depth": 2}},
        "vae": {"target": "hy3dshape.models.autoencoders.ShapeVAE", "params": {"width": 8}},
        "conditioner": {"target": "hy3dshape.models.conditioner.SingleImageEncoder",
                        "params": {"main_image_encoder": dino}},
        "scheduler": {"target": "hy3dshape.schedulers.FlowMatchEulerDiscreteScheduler", "params": {}},
        "image_processor": {"target": "hy3dshape.preprocessors.ImageProcessorV2", "params": {"size": 512}},
        "pipeline": {"target": "hy3dshape.pipelines.Hunyuan3DDiTFlowMatchingPipeline"},
    }


def test_hunyuan21_config_points_to_the_copied_code():
    config = checked_config(_hy21_config())
    assert config["vae"] == {"target": "tesseract3d.vendor.hy3dshape.models.autoencoders.ShapeVAE",
                             "params": {"width": 8}}
    assert config["model"]["target"] == "tesseract3d.vendor.hy3dshape.models.denoisers.hunyuandit.HunYuanDiTPlain"


def test_hunyuan21_config_refuses_unexpected_classes():
    config = _hy21_config()
    config["scheduler"] = {"target": "os.system", "params": {"command": "calc"}}
    with pytest.raises(EngineError, match="inesperada"):
        checked_config(config)


def test_hunyuan21_config_refuses_downloading_the_image_encoder():
    config = _hy21_config()
    config["conditioner"]["params"]["main_image_encoder"]["kwargs"] = {"version": "facebook/dinov2-large"}
    with pytest.raises(EngineError, match="baixar"):
        checked_config(config)


class FakeRenderer:
    cfg = SimpleNamespace(radius=0.87)

    def query_triplane(self, decoder, positions, scene_code):
        density = _sphere(positions, 0.5) * 5000 + 25  # limiar 25 na superfície
        return {"density_act": density[..., None], "color": torch.full((len(positions), 3), 0.5)}

    def set_chunk_size(self, size):
        pass


class FakeTSR:
    def __init__(self):
        self.renderer, self.decoder, self.dense_calls = FakeRenderer(), object(), []

    def __call__(self, images, device):
        return torch.zeros(1, 3)

    def extract_mesh(self, scene_codes, has_vertex_color, resolution, threshold):
        self.dense_calls.append(resolution)
        return [trimesh.creation.icosphere(subdivisions=2)]


def test_triposr_above_512_decodes_in_tiles_with_colors(tmp_path):
    engine = TripoSREngine(catalog.get_engine_info("triposr"), tmp_path)
    engine.model, engine.torch_device, engine.device = FakeTSR(), "cpu", "cpu"
    mesh = engine.generate(_image(), {"mc_resolution": 768}, lambda f, m: None)
    assert engine.model.dense_calls == []
    assert mesh.to_trimesh().is_watertight
    assert mesh.vertex_colors is not None
    assert np.abs(np.linalg.norm(mesh.vertices, axis=1) - 0.5).max() < 0.01


class FakeTripoDecoder:
    """Decodificador do VAE do TripoSG: blocos de autoatenção e, por último, a atenção cruzada."""

    def __init__(self):
        self.self_attention_runs = 0
        self.blocks = [self._self_attention] * 3 + [None]

    def _self_attention(self, hidden):
        self.self_attention_runs += 1
        return hidden

    def __call__(self, sample, queries, kv_cache=None):
        assert kv_cache is not None, "a autoatenção deve rodar uma vez só, antes das amostras"
        return -200 * _sphere(queries, 0.6)[..., None], kv_cache  # como o de verdade: positivo fora


class FakeTripoVae:
    dtype = torch.float32

    def __init__(self):
        self.decoder = FakeTripoDecoder()
        self.embedded_dtypes = set()

    def post_quant(self, z):
        return z

    def embedder(self, points):
        self.embedded_dtypes.add(points.dtype)
        return points


class FakeTripoPipe:
    def __init__(self):
        self.vae = FakeTripoVae()
        self.calls = []

    def __call__(self, image, num_inference_steps=50, guidance_scale=7.0, generator=None,
                 callback_on_step_end=None):  # os argumentos que o pipeline de verdade aceita
        kwargs = dict(image=image, num_inference_steps=num_inference_steps, guidance_scale=guidance_scale,
                      generator=generator, callback_on_step_end=callback_on_step_end)
        self.calls.append(kwargs)
        for i in range(num_inference_steps):
            kwargs["callback_on_step_end"](self, i, 1000 - i, {"latents": None})
        return torch.zeros(1, 4, 8)


@pytest.fixture
def triposg(tmp_path):
    engine = TripoSGEngine(catalog.get_engine_info("triposg"), tmp_path)
    engine.pipe = FakeTripoPipe()
    engine.device = "gpu"
    return engine


def test_triposg_above_512_decodes_in_tiles(triposg):
    stages = []
    mesh = triposg.generate(_image(), {"resolution": 768, "steps": 3, "guidance": 5.5, "seed": 7},
                            lambda f, m: stages.append(m))
    call = triposg.pipe.calls[-1]
    assert call["num_inference_steps"] == 3
    assert call["guidance_scale"] == 5.5
    assert call["generator"].initial_seed() == 7 and triposg.last_seed == 7
    tm = trimesh.Trimesh(mesh.vertices, mesh.faces, process=False)
    assert tm.is_watertight and tm.volume > 0
    assert np.abs(np.linalg.norm(mesh.vertices, axis=1) - 0.6).max() < 0.01
    vae = triposg.pipe.vae
    assert vae.decoder.self_attention_runs == 3  # uma vez por bloco, não uma vez por lote de amostras
    assert vae.embedded_dtypes == {torch.float32}  # coordenadas sem arredondar para float16
    assert any("bloco" in s for s in stages)
    assert "Passo 3 de 3" in stages


def test_triposg_image_is_centered_on_white_with_a_margin(triposg):
    photo = Image.new("RGBA", (200, 100), (0, 0, 0, 0))
    photo.paste((200, 40, 40, 255), (50, 20, 150, 80))  # objeto 100 × 60
    triposg.generate({"front": photo}, {"resolution": 256, "steps": 1, "seed": 1}, lambda f, m: None)
    image = triposg.pipe.calls[-1]["image"]
    arr = np.asarray(image)
    assert image.mode == "RGB" and image.size[0] == image.size[1]
    assert tuple(arr[0, 0]) == (255, 255, 255)
    ys, xs = np.nonzero((arr != 255).any(axis=-1))
    assert abs(image.size[0] / (xs.max() - xs.min() + 1) - 1.2) < 0.03  # 10% de margem de cada lado
    assert abs((xs.min() + xs.max()) / 2 - image.size[0] / 2) <= 1
    assert abs((ys.min() + ys.max()) / 2 - image.size[1] / 2) <= 1


@pytest.mark.parametrize("engine_id,key", [
    ("hunyuan3d-2mini-turbo", "octree_resolution"),
    ("hunyuan3d-2mv-turbo", "octree_resolution"),
    ("triposr", "mc_resolution"),
    ("triposg", "resolution"),
    ("hunyuan3d-21", "octree_resolution"),
    ("hunyuan3d-2-turbo", "octree_resolution"),
])
def test_mesh_resolution_options_go_up_to_2048(engine_id, key):
    info = catalog.get_engine_info(engine_id)
    spec = next(p for p in info.params if p.key == key)
    assert spec.kind == "choice"
    assert max(spec.choices) == 2048
    assert spec.default in spec.choices
    for quality in info.quality.values():
        assert quality.get(key, spec.default) in spec.choices
