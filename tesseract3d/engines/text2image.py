"""Texto → imagem com o Z-Image Turbo (Tongyi-MAI, Apache 2.0), para depois virar 3D.

A rede principal tem 6 bilhões de parâmetros (24,6 GB em fp32 no disco). Ela é lida em bf16 e guardada em fp8
camada por camada (enable_layerwise_casting: cada camada volta a bf16 só na hora da conta), e o leitor de texto
e a rede revezam a placa (enable_model_cpu_offload). Assim cabe numa placa de 12 GB.
"""
from __future__ import annotations

import math
import os

from .base import Engine, EngineError, seed_everything

REPO = "Tongyi-MAI/Z-Image-Turbo"
# o modelo lê inglês; o complemento pede o que o 3D precisa: o objeto inteiro, sozinho, sobre branco
OBJECT_SUFFIX = "whole object, centered, plain white background, studio lighting"
SIZE_STEP, MIN_SIZE, MAX_SIZE = 16, 256, 2048


def object_prompt(prompt: str) -> str:
    return f"{prompt.strip().rstrip('.').strip()}, {OBJECT_SUFFIX}"


def _size(value) -> int:
    return min(MAX_SIZE, max(MIN_SIZE, math.ceil(int(value) / SIZE_STEP) * SIZE_STEP))


class ZImageGenerator(Engine):
    pipe = None

    def load(self, device: str, progress) -> None:
        if device != "gpu":
            raise EngineError("O Z-Image só roda na placa de vídeo.")
        import torch

        if not torch.cuda.is_available():
            raise EngineError("O Z-Image precisa de uma placa de vídeo NVIDIA.")
        from diffusers import ZImagePipeline

        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        progress(0.05, "Lendo o Z-Image (a primeira vez demora)")
        pipe = ZImagePipeline.from_pretrained(self.models_dir / REPO, torch_dtype=torch.bfloat16,
                                              local_files_only=True)
        progress(0.85, "Preparando a rede em fp8")
        pipe.transformer.enable_layerwise_casting(storage_dtype=torch.float8_e4m3fn, compute_dtype=torch.bfloat16)
        pipe.enable_model_cpu_offload()
        pipe.set_progress_bar_config(disable=True)
        self.pipe, self.device = pipe, device
        progress(1.0, "Z-Image pronto")

    def unload(self) -> None:
        self.pipe = None
        try:
            import torch

            torch.cuda.empty_cache()
        except ImportError:
            pass

    def generate_image(self, prompt: str, params: dict, progress):
        import torch

        if self.pipe is None:
            raise EngineError("O Z-Image não está carregado.")
        self.last_seed = seed_everything(params.get("seed", -1))
        steps = int(self.param(params, "steps"))

        def on_step(pipe, step, timestep, kwargs):
            progress((step + 1) / steps, f"Passo {step + 1} de {steps}")
            return kwargs

        out = self.pipe(prompt=object_prompt(prompt), width=_size(params.get("width", 1024)),
                        height=_size(params.get("height", 1024)), num_inference_steps=steps, guidance_scale=0.0,
                        generator=torch.Generator("cpu").manual_seed(self.last_seed), callback_on_step_end=on_step)
        return out.images[0]
