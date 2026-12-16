"""Adaptador do InstantMesh (Tencent ARC, código Apache 2.0): de uma foto, o Zero123++ desenha 6 vistas do objeto
em volta dele, e a reconstrução do InstantMesh junta as 6 numa malha com cor por vértice.

O código está em tesseract3d/vendor/instantmesh, sem o nvdiffrast e o xatlas (só serviam ao desenho e ao mapa
de textura) e com o DINO montado localmente. A UNet do Zero123++ é montada pela configuração e recebe os pesos
do InstantMesh (a versão de fundo branco que ele treinou); a UNet original não é baixada.

Os dois arquivos do InstantMesh vêm no formato do PyTorch (pickle): são lidos com weights_only=True, que só
aceita tensores e recusa qualquer outro objeto.

O Zero123++ e a reconstrução não cabem juntos numa placa de 12 GB: o Zero123++ vai à placa só para as vistas.
A malha sai com Z para cima e a câmera da foto em +X; o adaptador gira para Y para cima e a frente em +Z.
"""
from __future__ import annotations

import numpy as np
from PIL import Image

from ..mesh.types import PolyMesh
from .base import Engine, EngineError, seed_everything

REPO = "TencentARC/InstantMesh"
ZERO123 = "sudo-ai/zero123plus-v1.2"
FILL = 0.85  # como o resize_foreground(…, 0.85) do run.py original
VIEW_SIZE = 320
MODEL_KWARGS = dict(  # configs/instant-mesh-large.yaml
    encoder_feat_dim=768, encoder_freeze=False, encoder_model_name="facebook/dino-vitb16", transformer_dim=1024,
    transformer_layers=16, transformer_heads=16, triplane_low_res=32, triplane_high_res=64, triplane_dim=80,
    rendering_samples_per_ray=128, grid_res=128, grid_scale=2.1,
)
# InstantMesh (Z para cima, câmera da foto em +X, direita da foto em +Y) → programa (Y para cima, frente +Z)
INSTANTMESH_TO_ENGINE = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]])


def prepare_input(img: Image.Image) -> Image.Image:
    """Recorte quadrado com o objeto no meio, ocupando 85% do lado maior; fundo transparente."""
    img = img.convert("RGBA")
    found = np.argwhere(np.asarray(img)[:, :, 3] > 127)
    if len(found) == 0:
        raise EngineError("A foto não tem um objeto recortado. Use outra foto ou ligue a remoção de fundo.")
    (y0, x0), (y1, x1) = found.min(0), found.max(0) + 1
    obj = img.crop((x0, y0, x1, y1))
    side = int(round(max(obj.size) / FILL))
    out = Image.new("RGBA", (side, side), (0, 0, 0, 0))
    out.paste(obj, ((side - obj.width) // 2, (side - obj.height) // 2))
    return out


def to_engine_frame(points: np.ndarray) -> np.ndarray:
    return np.asarray(points, np.float64) @ INSTANTMESH_TO_ENGINE.T


def load_weights(path):
    """Lê um arquivo do PyTorch aceitando só tensores (weights_only=True)."""
    import pickle

    import torch

    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except pickle.UnpicklingError as exc:
        raise EngineError(f"O arquivo {path} tem conteúdo além de pesos e não foi aberto.") from exc


class InstantMeshEngine(Engine):
    pipe = None
    model = None

    def load(self, device, progress):
        if device == "cpu":
            raise EngineError("O InstantMesh precisa de placa de vídeo.")
        import torch
        from diffusers import AutoencoderKL, EulerAncestralDiscreteScheduler, UNet2DConditionModel
        from transformers import CLIPImageProcessor, CLIPTextModel, CLIPTokenizer, CLIPVisionModelWithProjection

        from ..vendor.instantmesh.src.models.lrm_mesh import InstantMesh
        from ..vendor.instantmesh.zero123plus.pipeline import Zero123PlusPipeline

        z = self.models_dir / ZERO123
        im = self.models_dir / REPO
        for path in (z / "model_index.json", im / "instant_mesh_large.ckpt", im / "diffusion_pytorch_model.bin"):
            if not path.exists():
                raise EngineError("Os arquivos do InstantMesh não foram baixados. Baixe o modelo no gerenciador.")
        progress(0.05, "Lendo o Zero123++")
        fp16 = torch.float16
        unet = UNet2DConditionModel.from_config(UNet2DConditionModel.load_config(str(z / "unet")))
        unet.load_state_dict(load_weights(im / "diffusion_pytorch_model.bin"), strict=True)
        import json

        ramping = json.loads((z / "model_index.json").read_text(encoding="utf-8"))["ramping_coefficients"]
        pipe = Zero123PlusPipeline(
            vae=AutoencoderKL.from_pretrained(str(z / "vae"), torch_dtype=fp16, local_files_only=True),
            text_encoder=CLIPTextModel.from_pretrained(str(z / "text_encoder"), torch_dtype=fp16,
                                                       local_files_only=True),
            tokenizer=CLIPTokenizer.from_pretrained(str(z / "tokenizer"), local_files_only=True),
            unet=unet.to(fp16),
            scheduler=EulerAncestralDiscreteScheduler.from_pretrained(str(z / "scheduler"), local_files_only=True),
            vision_encoder=CLIPVisionModelWithProjection.from_pretrained(str(z / "vision_encoder"), torch_dtype=fp16,
                                                                         local_files_only=True),
            feature_extractor_clip=CLIPImageProcessor.from_pretrained(str(z / "feature_extractor_clip"),
                                                                      local_files_only=True),
            feature_extractor_vae=CLIPImageProcessor.from_pretrained(str(z / "feature_extractor_vae"),
                                                                     local_files_only=True),
            ramping_coefficients=ramping,
        )
        # como o run.py original: Euler ancestral com os passos espalhados até o fim
        pipe.scheduler = EulerAncestralDiscreteScheduler.from_config(pipe.scheduler.config, timestep_spacing="trailing")
        pipe.set_progress_bar_config(disable=True)
        self.pipe = pipe

        progress(0.6, "Lendo a reconstrução do InstantMesh")
        model = InstantMesh(**MODEL_KWARGS)
        state = load_weights(im / "instant_mesh_large.ckpt")["state_dict"]
        model.load_state_dict({k[len("lrm_generator."):]: v for k, v in state.items()
                               if k.startswith("lrm_generator.")}, strict=True)
        cuda = torch.device("cuda")
        model = model.to(cuda)
        model.init_flexicubes_geometry(cuda, fovy=30.0)
        self.model = model.eval()
        self.device = device
        progress(1.0, "InstantMesh pronto")

    def unload(self):
        self.pipe = None
        self.model = None
        try:
            import torch

            torch.cuda.empty_cache()
        except Exception:  # noqa: BLE001
            pass

    def generate(self, images, params, progress):
        import torch
        from einops import rearrange
        from torchvision.transforms import v2

        from ..vendor.instantmesh.src.utils.camera_util import get_zero123plus_input_cameras

        if self.pipe is None or self.model is None:
            raise EngineError("O InstantMesh não foi carregado.")
        photo = images.get("front") or next(iter(images.values()))
        image = prepare_input(photo)
        seed = seed_everything(self.param(params, "seed"))
        self.last_seed = seed
        steps = int(self.param(params, "steps"))
        gpu = self.device not in (None, "cpu")
        device = torch.device("cuda" if gpu else "cpu")

        progress(0.05, f"Desenhando 6 vistas ({steps} passos)")
        self.pipe.to(device)
        try:
            views = self.pipe(image, num_inference_steps=steps,
                              generator=torch.Generator("cpu").manual_seed(seed)).images[0]
        finally:
            if gpu:
                from diffusers.utils import logging as diffusers_logging

                # o diffusers avisa que fp16 não roda no processador; aqui ele só espera lá até a próxima foto
                level = diffusers_logging.get_verbosity()
                diffusers_logging.set_verbosity_error()
                try:
                    self.pipe.to("cpu")
                finally:
                    diffusers_logging.set_verbosity(level)
                torch.cuda.empty_cache()

        progress(0.7, "Juntando as vistas numa malha")
        arr = torch.from_numpy(np.asarray(views.convert("RGB"), dtype=np.float32) / 255).permute(2, 0, 1)
        batch = rearrange(arr, "c (n h) (m w) -> (n m) c h w", n=3, m=2)[None].to(device)
        batch = v2.functional.resize(batch, VIEW_SIZE, interpolation=3, antialias=True).clamp(0, 1)
        cameras = get_zero123plus_input_cameras(batch_size=1, radius=4.0).to(device)
        with torch.no_grad():
            planes = self.model.forward_planes(batch, cameras)
            vertices, faces, colors = self.model.extract_mesh(planes, use_texture_map=False)
        if len(faces) == 0:
            raise EngineError("O InstantMesh devolveu uma malha vazia. Tente outra foto ou outra semente.")
        rgba = np.concatenate([np.asarray(colors, np.uint8), np.full((len(colors), 1), 255, np.uint8)], axis=1)
        progress(1.0, "Pronto")
        return PolyMesh(vertices=to_engine_frame(vertices), faces=np.asarray(faces), vertex_colors=rgba)
