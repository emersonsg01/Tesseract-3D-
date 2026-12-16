"""Pintura por IA com o Hunyuan3D-Paint 2.0 Turbo (pacote hy3dgen, código da Tencent).

O pipeline original (Hunyuan3DPaintPipeline) gera seis vistas da malha a partir da foto e as cozinha numa
textura em UV. Aqui:
- o rasterizador compilado `custom_rasterizer` é trocado pelo de PyTorch (texture/torch_raster.py);
- as peças do pipeline são montadas à mão em vez de `DiffusionPipeline.from_pretrained(custom_pipeline=...)`,
  que procuraria código na pasta do modelo e leria a rede principal do `.bin`; ela vem do `.safetensors`;
- os modelos ficam na memória do PC e vão para a placa um de cada vez (enable_model_cpu_offload);
- a malha pintada é uma cópia leve (PAINT_FACES), girada para a frente do Hunyuan (+Z);
- a textura volta como campo de cor: cada texel coberto vira um ponto 3D com a sua cor, no referencial do motor.
"""
from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path

import numpy as np

from ..engines.base import Engine, EngineError, seed_everything
from .field import ColorField, cover
from .frames import to_hunyuan

REPO = "tencent/Hunyuan3D-2"
PAINT = "hunyuan3d-paint-v2-0-turbo"
DELIGHT = "hunyuan3d-delight-v2-0"
PAINT_FACES = 40_000
RENDER_SIZE = 2048
VIEW_SIZE = 512
MULTIVIEW_STEPS = 30
# a rede publicada traz pesos de um adaptador de imagem que esta versão do código não usa
UNUSED_UNET_KEY = re.compile(r"^unet\.image_proj_model\.|\.to_[kv]_ip\.weight$")


def install_rasterizer_shim() -> None:
    """O MeshRender do hy3dgen faz `import custom_rasterizer`; o de PyTorch tem as mesmas funções."""
    from . import torch_raster

    sys.modules["custom_rasterizer"] = torch_raster


def check_unet_keys(expected: set[str], found: set[str]) -> None:
    missing = sorted(expected - found)
    unknown = sorted(k for k in found - expected if not UNUSED_UNET_KEY.search(k))
    if missing or unknown:
        raise EngineError(f"Os pesos da pintura não são os esperados (faltam {missing[:3]}, sobram {unknown[:3]}).")


def covered_texels(feature: np.ndarray, texture: np.ndarray, limit: int, seed: int):
    """Pontos 3D (canais 0–2 de feature) e cores dos texels cobertos (canal 3 > 0,5), no máximo limit."""
    covered = feature[..., 3] > 0.5
    points = feature[..., :3][covered]
    colors = texture[..., :3][covered]
    if len(points) > limit:
        pick = np.random.default_rng(seed).choice(len(points), size=limit, replace=False)
        points, colors = points[pick], colors[pick]
    return points.astype(np.float32), colors.astype(np.uint8)


def _load_unet(folder: Path):
    import torch
    from diffusers import UNet2DConditionModel
    from hy3dgen.texgen.hunyuanpaint.unet.modules import UNet2p5DConditionModel
    from safetensors.torch import load_file

    config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    config = {k: v for k, v in config.items() if not k.startswith("_")}
    unet = UNet2p5DConditionModel(UNet2DConditionModel(**config))
    state = load_file(str(folder / "diffusion_pytorch_model.safetensors"))
    expected = set(unet.state_dict())
    check_unet_keys(expected, set(state))
    unet.load_state_dict({k: v for k, v in state.items() if k in expected}, strict=True)
    return unet.to(torch.float16).eval()


class _PaintRunner:
    """As peças pesadas: remoção de luz, vistas geradas, cozimento e preenchimento da textura."""

    def __init__(self, root: Path, device: str, progress) -> None:
        import torch
        from diffusers import (AutoencoderKL, DDIMScheduler, EulerAncestralDiscreteScheduler, LCMScheduler,
                               StableDiffusionInstructPix2PixPipeline)
        from transformers import CLIPImageProcessor, CLIPTextModel, CLIPTokenizer

        install_rasterizer_shim()
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        from hy3dgen.texgen.differentiable_renderer.mesh_render import MeshRender
        from hy3dgen.texgen.hunyuanpaint.pipeline import HunyuanPaintPipeline
        from hy3dgen.texgen.pipelines import Hunyuan3DPaintPipeline, Hunyuan3DTexGenConfig
        from hy3dgen.texgen.utils.dehighlight_utils import Light_Shadow_Remover

        fp16 = torch.float16
        self.device = device
        progress(0.1, "Lendo o removedor de luz")
        delight = StableDiffusionInstructPix2PixPipeline.from_pretrained(
            root / DELIGHT, torch_dtype=fp16, safety_checker=None, local_files_only=True)
        delight.scheduler = EulerAncestralDiscreteScheduler.from_config(delight.scheduler.config)
        delight.set_progress_bar_config(disable=True)
        delight.enable_model_cpu_offload(device=device)
        self.delight = Light_Shadow_Remover.__new__(Light_Shadow_Remover)
        self.delight.device, self.delight.cfg_image, self.delight.cfg_text = device, 1.5, 1.0
        self.delight.pipeline = delight

        progress(0.45, "Lendo o pintor")
        folder = root / PAINT
        pipe = HunyuanPaintPipeline(
            vae=AutoencoderKL.from_pretrained(folder / "vae", torch_dtype=fp16, local_files_only=True),
            text_encoder=CLIPTextModel.from_pretrained(folder / "text_encoder", torch_dtype=fp16,
                                                       local_files_only=True),
            tokenizer=CLIPTokenizer.from_pretrained(folder / "tokenizer", local_files_only=True),
            unet=_load_unet(folder / "unet"),
            scheduler=DDIMScheduler.from_pretrained(folder / "scheduler", local_files_only=True),
            feature_extractor=CLIPImageProcessor.from_pretrained(folder / "feature_extractor",
                                                                 local_files_only=True),
        )
        pipe.scheduler = LCMScheduler.from_config(pipe.scheduler.config, timestep_spacing="trailing")
        pipe.set_turbo(True)
        pipe.set_progress_bar_config(disable=True)
        pipe.enable_model_cpu_offload(device=device)
        self.multiview = pipe

        config = Hunyuan3DTexGenConfig(str(root / DELIGHT), str(folder), PAINT)
        config.device = device
        self.paint = Hunyuan3DPaintPipeline.__new__(Hunyuan3DPaintPipeline)
        self.paint.config = config
        self.paint.models = {"delight_model": self.delight}
        self.paint.render = MeshRender(default_resolution=config.render_size, texture_size=config.texture_size)
        self._mesh_render = MeshRender

    def _views(self, image, normal_maps, position_maps, camera_info, seed: int):
        """Como o Multiview_Diffusion_Net do original, com a semente do trabalho no lugar da fixa."""
        import torch

        image = image.resize((VIEW_SIZE, VIEW_SIZE))
        controls = [c.resize((VIEW_SIZE, VIEW_SIZE)) for c in normal_maps + position_maps]
        n = len(normal_maps)
        return self.multiview(
            [image], num_inference_steps=MULTIVIEW_STEPS, generator=torch.Generator("cpu").manual_seed(seed),
            width=VIEW_SIZE, height=VIEW_SIZE, num_in_batch=n, camera_info_gen=[camera_info],
            camera_info_ref=[[0]], normal_imgs=[controls[:n]], position_imgs=[controls[n:]]).images

    def __call__(self, mesh, image, *, delight: bool, seed: int, size: int, progress):
        import torch
        from hy3dgen.texgen.utils.uv_warp_utils import mesh_uv_wrap

        cfg, paint = self.paint.config, self.paint
        image = paint.recenter_image(image)
        if delight:
            progress(0.05, "Tirando luz e sombra da foto")
            image = self.delight(image)
        else:
            image = _on_white(image)
        progress(0.2, "Desdobrando a malha")
        mesh = mesh_uv_wrap(mesh)
        positions = np.asarray(mesh.vertices, dtype=np.float32)
        paint.render = self._mesh_render(default_resolution=cfg.render_size, texture_size=int(size))
        paint.render.load_mesh(mesh)
        elevs, azims, weights = cfg.candidate_camera_elevs, cfg.candidate_camera_azims, cfg.candidate_view_weights
        normals = paint.render_normal_multiview(elevs, azims, use_abs_coor=True)
        position_maps = paint.render_position_multiview(elevs, azims)
        camera_info = [(((azim // 30) + 9) % 12) // {-20: 1, 0: 1, 20: 1, -90: 3, 90: 3}[elev]
                       + {-20: 0, 0: 12, 20: 24, -90: 36, 90: 40}[elev] for azim, elev in zip(azims, elevs)]
        progress(0.3, "Pintando as vistas")
        with torch.no_grad():
            views = self._views(image, normals, position_maps, camera_info, seed)
        views = [v.resize((cfg.render_size, cfg.render_size)) for v in views]
        progress(0.8, "Juntando as vistas na textura")
        texture, mask = paint.bake_from_multiview(views, elevs, azims, weights, method=cfg.merge_method)
        texture = paint.texture_inpaint(texture, (mask.squeeze(-1).cpu().numpy() * 255).astype(np.uint8))
        progress(0.95, "Levando a textura para a malha")
        vertex = torch.from_numpy(np.concatenate([positions, np.ones((len(positions), 1), np.float32)], 1))
        feature = paint.render.uv_feature_map(vertex.to(paint.render.device)).cpu().numpy()
        texture_u8 = np.clip(np.round(texture.cpu().numpy() * 255), 0, 255).astype(np.uint8)
        return covered_texels(feature, texture_u8, limit=int(size) * 1000, seed=seed)


def _on_white(image):
    """A foto sem remoção de luz, como o removedor a entregaria: RGB 512, fundo branco."""
    from PIL import Image

    image = image.resize((512, 512))
    if image.mode == "RGBA":
        white = Image.new("RGBA", image.size, (255, 255, 255, 255))
        image = Image.alpha_composite(white, image)
    return image.convert("RGB")


class HunyuanPaint(Engine):
    runner = None

    def load(self, device: str, progress) -> None:
        if device != "gpu":
            raise EngineError("A pintura por IA só roda na placa de vídeo.")
        import torch

        if not torch.cuda.is_available():
            raise EngineError("A pintura por IA precisa de uma placa de vídeo NVIDIA.")
        self.runner = _PaintRunner(self.models_dir / REPO, "cuda", progress)
        self.device = device
        progress(1.0, "Pintor pronto")

    def unload(self) -> None:
        self.runner = None
        try:
            import torch

            torch.cuda.empty_cache()
        except ImportError:
            pass

    def paint(self, mesh, images: dict, frame: str, size: int, delight: bool, seed, progress) -> ColorField:
        import trimesh

        from ..mesh.ops import decimate
        from .projection import project_views

        if self.runner is None:
            raise EngineError("O pintor não está carregado.")
        seed = seed_everything(seed)
        self.last_seed = seed
        front = images.get("front") or next(iter(images.values()))
        light = decimate(mesh, PAINT_FACES)
        turn = to_hunyuan(frame)
        copy = trimesh.Trimesh(light.vertices @ turn.T, light.triangulate()[0], process=False)
        points, colors = self.runner(copy, front, delight=delight, seed=seed, size=int(size),
                                     progress=lambda f, m: progress(0.9 * f, m))
        field = ColorField(np.asarray(points, np.float64) @ turn, colors)
        if len(images) > 1:
            progress(0.92, "Pondo as fotos por cima da pintura")
            try:
                photos = project_views(mesh, images, frame, n_points=int(size) * 1000, seen_only=True)
            except ValueError:  # nenhuma foto vê a superfície: fica só a pintura
                photos = None
            if photos is not None:
                field = cover(field, photos, radius=_spacing(mesh, len(photos)) * 1.5)
        progress(1.0, "Textura pintada")
        return field


def _spacing(mesh, count: int) -> float:
    """Distância típica entre count pontos espalhados pela superfície."""
    tris, _ = mesh.triangulate()
    v = np.asarray(mesh.vertices, dtype=np.float64)
    area = np.linalg.norm(np.cross(v[tris[:, 1]] - v[tris[:, 0]], v[tris[:, 2]] - v[tris[:, 0]]), axis=1).sum() / 2
    return float(np.sqrt(area / max(count, 1)))
