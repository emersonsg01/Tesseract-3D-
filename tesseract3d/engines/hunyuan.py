"""Adaptadores do Hunyuan3D-2 (Tencent): mini e completo (imagem única) e multivista.

Modos:
- gpu: tudo na placa de vídeo, com o decodificador rápido (FlashVDM).
- hybrid: os pesos ficam na RAM; cada bloco (codificador de imagem, rede principal,
  decodificador) sobe para a placa só enquanto roda. Usa bem menos VRAM.
- cpu: tudo no processador, em float32, com o decodificador padrão.
"""
from __future__ import annotations

import gc
import os

from ..mesh.types import PolyMesh
from .base import Engine, EngineError, seed_everything

HIGH_RES = 512  # acima disso, a superfície sai do extrator em blocos (engines/surface.py)


def _free_cuda() -> None:
    import torch

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


class _HunyuanEngine(Engine):
    REPO = ""
    SUBFOLDER = ""
    pipe = None

    def load(self, device, progress) -> None:
        import torch

        os.environ["HY3DGEN_MODELS"] = str(self.models_dir)
        from hy3dgen.shapegen import Hunyuan3DDiTFlowMatchingPipeline

        on_gpu = device in ("gpu", "hybrid")
        dtype = torch.float16 if on_gpu else torch.float32
        progress(0.2, "Lendo os pesos do Hunyuan3D")
        pipe = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained(
            self.REPO,
            subfolder=self.SUBFOLDER,
            use_safetensors=True,
            variant="fp16",
            device="cuda" if device == "gpu" else "cpu",
            dtype=dtype,
        )
        if on_gpu:
            progress(0.7, "Ativando o decodificador rápido")
            pipe.enable_flashvdm(mc_algo="mc")
            pipe.to(dtype=dtype)
        else:
            pipe.to("cpu", dtype)
        if device == "hybrid":
            self._install_hybrid(pipe)
        self.pipe = pipe
        self.device = device

    @staticmethod
    def _install_hybrid(pipe) -> None:
        """Deixa os pesos na RAM e sobe um bloco por vez para a placa de vídeo."""
        import torch

        pipe.to("cpu")
        _free_cuda()
        pipe.device = torch.device("cuda")  # onde os cálculos acontecem
        original_encode = pipe.encode_cond
        original_export = pipe._export

        def encode_cond(*args, **kwargs):
            pipe.conditioner.to("cuda")
            try:
                return original_encode(*args, **kwargs)
            finally:
                pipe.conditioner.to("cpu")
                _free_cuda()
                pipe.model.to("cuda")

        def export(*args, **kwargs):
            pipe.model.to("cpu")
            _free_cuda()
            pipe.vae.to("cuda")
            try:
                return original_export(*args, **kwargs)
            finally:
                pipe.vae.to("cpu")
                _free_cuda()

        pipe.encode_cond = encode_cond
        pipe._export = export

    def unload(self) -> None:
        self.pipe = None
        _free_cuda()

    def _full_attention(self):
        """Atenção completa, sem o top-k do FlashVDM, do pacote do próprio motor."""
        from hy3dgen.shapegen.models.autoencoders.attention_processors import CrossAttentionProcessor

        return CrossAttentionProcessor()

    def _decode_in_tiles(self, latents, resolution: int, chunk: int, progress):
        """Decodifica a forma em blocos: o decodificador original monta grades cheias do volume,
        que em 2048 passariam de 16 GB."""
        import torch

        from .surface import extract_surface

        vae = self.pipe.vae
        if self.device == "hybrid":
            self.pipe.model.to("cpu")
            _free_cuda()
            vae.to("cuda")
        attention = vae.geo_decoder.cross_attn_decoder.attn.attention
        previous = attention.attn_processor
        attention.attn_processor = self._full_attention()
        try:
            with torch.inference_mode():
                decoded = vae(latents / vae.scale_factor)

                def field(points):
                    # coordenadas em float32: em 2048 o float16 arredondaria a posição das amostras
                    return vae.geo_decoder(queries=points[None], latents=decoded)[0, :, 0]

                return extract_surface(
                    field, resolution, bounds=1.01, band=0.95, chunk=chunk, device=decoded.device,
                    progress=lambda f, m: progress(0.8 + 0.2 * f, m),
                )
        finally:
            attention.attn_processor = previous
            if self.device == "hybrid":
                vae.to("cpu")
                _free_cuda()

    def _image_input(self, images):
        raise NotImplementedError

    def generate(self, images, params, progress) -> PolyMesh:
        import torch

        seed = seed_everything(self.param(params, "seed"))
        self.last_seed = seed
        steps = int(self.param(params, "steps"))
        resolution = int(self.param(params, "octree_resolution"))
        chunk = int(self.param(params, "num_chunks"))
        high = resolution > HIGH_RES
        generator = torch.Generator(device="cpu").manual_seed(seed)

        def on_step(step_idx, _t, _outputs):
            done = step_idx + 1
            if done >= steps:
                progress(0.8, "Extraindo a superfície")
            else:
                progress(0.05 + 0.75 * done / steps, f"Passo {done} de {steps}")

        progress(0.02, "Lendo a imagem")
        result = self.pipe(
            image=self._image_input(images),
            num_inference_steps=steps,
            guidance_scale=float(self.param(params, "guidance")),
            generator=generator,
            octree_resolution=min(resolution, HIGH_RES),
            num_chunks=chunk,
            output_type="latent" if high else "trimesh",
            enable_pbar=False,
            callback=on_step,
            callback_steps=1,
        )
        if high:
            try:
                vertices, faces = self._decode_in_tiles(result, resolution, chunk, progress)
            except ValueError as exc:
                raise EngineError("O modelo não encontrou uma superfície. Tente outra imagem ou outra semente.") from exc
            progress(1.0, "Malha pronta")
            return PolyMesh(vertices, faces)
        mesh = result[0] if isinstance(result, (list, tuple)) else result
        if mesh is None:
            raise EngineError("O modelo não encontrou uma superfície. Tente outra imagem ou outra semente.")
        progress(1.0, "Malha pronta")
        return PolyMesh.from_trimesh(mesh)


class HunyuanMiniEngine(_HunyuanEngine):
    REPO = "tencent/Hunyuan3D-2mini"
    SUBFOLDER = "hunyuan3d-dit-v2-mini-turbo"

    def _image_input(self, images):
        return images["front"]


class HunyuanFullEngine(_HunyuanEngine):
    """O modelo completo do Hunyuan3D-2 no modo turbo. Usa o mesmo decodificador rápido do multivista."""

    REPO = "tencent/Hunyuan3D-2"
    SUBFOLDER = "hunyuan3d-dit-v2-0-turbo"

    def _image_input(self, images):
        return images["front"]


class HunyuanMultiViewEngine(_HunyuanEngine):
    REPO = "tencent/Hunyuan3D-2mv"
    SUBFOLDER = "hunyuan3d-dit-v2-mv-turbo"

    def _image_input(self, images):
        views = {k: v for k, v in images.items() if k in ("front", "left", "back", "right")}
        if "front" not in views:
            raise EngineError("O modo multivista precisa da vista de frente.")
        return views
