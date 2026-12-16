"""Adaptador do Hunyuan3D-2.1 (Tencent): forma a partir de uma imagem.

O código de inferência está em tesseract3d/vendor/hy3dshape. O pipeline tem a mesma interface do
Hunyuan3D-2, então os modos (gpu, hybrid) e a decodificação em blocos acima de 512 vêm de
_HunyuanEngine. O carregamento é próprio: lê os arquivos locais (nunca baixa nada) e só monta as
classes esperadas pelo config.yaml.
"""
from __future__ import annotations

from .base import EngineError
from .hunyuan import _HunyuanEngine

REPO = "tencent/Hunyuan3D-2.1"
SUBFOLDER = "hunyuan3d-dit-v2-1"
UPSTREAM = "hy3dshape."
VENDOR = "tesseract3d.vendor.hy3dshape."
# a única classe que cada parte do config.yaml baixado pode pedir
SECTIONS = {
    "model": "hy3dshape.models.denoisers.hunyuandit.HunYuanDiTPlain",
    "vae": "hy3dshape.models.autoencoders.ShapeVAE",
    "conditioner": "hy3dshape.models.conditioner.SingleImageEncoder",
    "scheduler": "hy3dshape.schedulers.FlowMatchEulerDiscreteScheduler",
    "image_processor": "hy3dshape.preprocessors.ImageProcessorV2",
}


def checked_config(config: dict) -> dict:
    """As partes do config.yaml com as classes trocadas pelas da cópia local.

    Recusa qualquer classe fora de SECTIONS e um codificador de imagem sem a configuração embutida
    (sem ela, o original baixaria o modelo da internet)."""
    out = {}
    for section, expected in SECTIONS.items():
        part = dict(config.get(section) or {})
        if part.get("target") != expected:
            raise EngineError(
                f"O config.yaml do Hunyuan3D-2.1 pede uma classe inesperada em '{section}': "
                f"{part.get('target')}. Baixe o modelo de novo na tela Modelos."
            )
        part["target"] = VENDOR + expected[len(UPSTREAM):]
        out[section] = part
    encoder = (out["conditioner"].get("params") or {}).get("main_image_encoder") or {}
    if not (encoder.get("kwargs") or {}).get("config"):
        raise EngineError(
            "O config.yaml do Hunyuan3D-2.1 pede para baixar o codificador de imagem, que devia vir junto "
            "do modelo. Baixe o modelo de novo na tela Modelos."
        )
    return out


class Hunyuan21Engine(_HunyuanEngine):
    REPO = REPO
    SUBFOLDER = SUBFOLDER

    def load(self, device, progress) -> None:
        import torch
        import yaml

        from ..vendor.hy3dshape.pipelines import Hunyuan3DDiTFlowMatchingPipeline, instantiate_from_config

        folder = self.models_dir / REPO / SUBFOLDER
        with open(folder / "config.yaml", encoding="utf-8") as fh:
            config = checked_config(yaml.safe_load(fh))
        progress(0.1, "Lendo os pesos do Hunyuan3D-2.1")
        ckpt = torch.load(folder / "model.fp16.ckpt", map_location="cpu", weights_only=True)
        progress(0.5, "Montando o modelo")
        model = instantiate_from_config(config["model"])
        model.load_state_dict(ckpt["model"])
        vae = instantiate_from_config(config["vae"])
        vae.load_state_dict(ckpt["vae"])  # o arquivo traz o VAE inteiro (as 410 chaves)
        conditioner = instantiate_from_config(config["conditioner"])
        conditioner.load_state_dict(ckpt["conditioner"])
        del ckpt
        on_gpu = device in ("gpu", "hybrid")
        progress(0.8, "Levando o modelo para a placa de vídeo" if on_gpu else "Preparando o modelo")
        pipe = Hunyuan3DDiTFlowMatchingPipeline(
            vae=vae,
            model=model,
            scheduler=instantiate_from_config(config["scheduler"]),
            conditioner=conditioner,
            image_processor=instantiate_from_config(config["image_processor"]),
            device="cuda" if device == "gpu" else "cpu",
            dtype=torch.float16 if on_gpu else torch.float32,
        )
        if on_gpu:
            pipe.vae.enable_flashvdm_decoder(enabled=True, adaptive_kv_selection=True, topk_mode="mean",
                                             mc_algo="mc")
        if device == "hybrid":
            self._install_hybrid(pipe)
        self.pipe = pipe
        self.device = device

    def _full_attention(self):
        from ..vendor.hy3dshape.models.autoencoders.attention_processors import CrossAttentionProcessor

        return CrossAttentionProcessor()

    def _image_input(self, images):
        return images["front"]
