"""Adaptador do TripoSG (VAST-AI): forma de alta fidelidade a partir de uma imagem.

O código de inferência está em tesseract3d/vendor/triposg. O pipeline devolve os latentes e a superfície
sai do extrator em blocos (engines/surface.py) em todas as resoluções, porque o extrator original precisa
do diso, que é compilado.
"""
from __future__ import annotations

import gc

from PIL import Image

from ..images import crop_to_content
from ..mesh.types import PolyMesh
from .base import Engine, EngineError, seed_everything

REPO = "VAST-AI/TripoSG"
MARGIN = 0.1  # margem do original: 10% do lado maior em cada lado
MAX_SIDE = 1024  # o codificador de imagem reduz para 256 de qualquer forma
BOUNDS = 1.01
BAND = 0.95  # |campo| < BAND também conta como perto da superfície, como no extrator original
CHUNK = 50_000  # amostras por chamada do decodificador


def _free_cuda() -> None:
    import torch

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def prepare_image(img: Image.Image) -> Image.Image:
    """Como o original: objeto recortado, quadrado, centralizado, com margem e fundo branco."""
    square = crop_to_content(img, ratio=1.0 / (1.0 + 2 * MARGIN))
    if square.width > MAX_SIDE:
        square = square.resize((MAX_SIDE, MAX_SIDE), Image.LANCZOS)
    canvas = Image.new("RGBA", square.size, (255, 255, 255, 255))
    canvas.alpha_composite(square)
    return canvas.convert("RGB")


class TripoSGEngine(Engine):
    pipe = None

    def load(self, device, progress) -> None:
        import torch
        from transformers import BitImageProcessor, Dinov2Model

        from ..vendor.triposg.models.autoencoders import TripoSGVAEModel
        from ..vendor.triposg.models.transformers import TripoSGDiTModel
        from ..vendor.triposg.pipelines.pipeline_triposg import TripoSGPipeline
        from ..vendor.triposg.schedulers import RectifiedFlowScheduler

        if not torch.cuda.is_available():
            raise EngineError("O TripoSG precisa de uma placa de vídeo NVIDIA.")
        root = self.models_dir / REPO
        dtype = torch.float16
        progress(0.1, "Lendo os pesos do TripoSG")
        transformer = TripoSGDiTModel.from_pretrained(root, subfolder="transformer", torch_dtype=dtype)
        progress(0.6, "Lendo o decodificador e o codificador de imagem")
        vae = TripoSGVAEModel.from_pretrained(root, subfolder="vae", torch_dtype=dtype)
        encoder = Dinov2Model.from_pretrained(root / "image_encoder_dinov2", dtype=dtype)
        extractor = BitImageProcessor.from_pretrained(root / "feature_extractor_dinov2")
        scheduler = RectifiedFlowScheduler.from_pretrained(root, subfolder="scheduler")
        pipe = TripoSGPipeline(vae=vae, transformer=transformer, scheduler=scheduler,
                               image_encoder_dinov2=encoder, feature_extractor_dinov2=extractor)
        progress(0.85, "Levando o modelo para a placa de vídeo")
        pipe.to("cuda")  # os pesos já vêm em float16
        self.pipe = pipe
        self.device = device

    def unload(self) -> None:
        self.pipe = None
        _free_cuda()

    def _extract(self, latents, resolution: int, progress):
        import torch

        from .surface import extract_surface

        vae = self.pipe.vae
        with torch.inference_mode():
            z = vae.post_quant(latents)
            kv = z
            for block in vae.decoder.blocks[:-1]:  # autoatenção: uma vez só, como o kv_cache do original
                kv = block(kv)

            def field(points):
                # posições em float32 até a codificação: em 2048 o float16 arredondaria as amostras
                queries = vae.embedder(points[None].to(torch.float32)).to(vae.dtype)
                logits, _ = vae.decoder(z, queries, kv_cache=kv)
                # o decodificador dá positivo fora (+12 nos cantos da caixa); o extrator espera positivo dentro
                return -logits[0, :, 0]

            return extract_surface(
                field, resolution, bounds=BOUNDS, band=BAND, chunk=CHUNK, device=latents.device,
                progress=lambda f, m: progress(0.7 + 0.3 * f, m),
            )

    def generate(self, images, params, progress) -> PolyMesh:
        import torch

        seed = seed_everything(self.param(params, "seed"))
        self.last_seed = seed
        steps = int(self.param(params, "steps"))
        resolution = int(self.param(params, "resolution"))
        generator = torch.Generator(device="cpu").manual_seed(seed)

        def on_step(_pipe, i, _t, _kwargs):
            progress(0.05 + 0.65 * (i + 1) / steps, f"Passo {i + 1} de {steps}")
            return {}

        progress(0.02, "Lendo a imagem")
        latents = self.pipe(
            image=prepare_image(images["front"]),
            num_inference_steps=steps,
            guidance_scale=float(self.param(params, "guidance")),
            generator=generator,
            callback_on_step_end=on_step,
        )  # a cópia em vendor/triposg devolve os latentes
        try:
            vertices, faces = self._extract(latents, resolution, progress)
        except ValueError as exc:
            raise EngineError("O modelo não encontrou uma superfície. Tente outra imagem ou outra semente.") from exc
        progress(1.0, "Malha pronta")
        return PolyMesh(vertices, faces)
