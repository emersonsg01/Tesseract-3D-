"""Adaptador do BLIP-3D (Salesforce, CC BY-NC 4.0, só para uso não comercial): forma e cor de uma descrição.

O BLIP-3D treinou três fluxos (estrutura, forma e cor) sobre os decodificadores do TRELLIS.2-4B (Microsoft,
MIT), com o texto lido pelo Qwen3-VL-2B no lugar do CLIP. Aqui roda o caminho de 512 voxels da geração por
texto, com as predefinições do original: guia 10 na estrutura, 7,5 na forma e 3 na cor, cada uma no seu
intervalo e com o "CFG rescale". A condição negativa é o mesmo texto zerado antes do conector.

O Qwen e os três fluxos (perto de 12 GB) esperam na memória do PC e vão à placa um de cada vez; os
conectores e os decodificadores ficam na placa. A cor sai da cor-base do decodificador de textura, lida nos
vértices. O modelo sai na pose que o TRELLIS.2 aprendeu, com Z para cima trocado por Y para cima.
"""
from __future__ import annotations

import json
from dataclasses import asdict

import numpy as np

from ..mesh.types import PolyMesh
from .base import EngineError, seed_everything
from .trellis import Z_UP_TO_Y_UP, TrellisBase

BLIP_REPO = "weikaih/BLIP-3D"
TRELLIS2_REPO = "microsoft/TRELLIS.2-4B"
QWEN = "Qwen/Qwen3-VL-2B-Instruct"
SS_DECODER = "microsoft/TRELLIS-image-large/ckpts/ss_dec_conv3d_16l8_fp16"
SHAPE_DECODER = "ckpts/shape_dec_next_dc_f16c32_fp16"
TEX_DECODER = "ckpts/tex_dec_next_dc_f16c32_fp16"
RESOLUTION = 512
LATENT = 32
TOWERS = ("ss", "shape", "tex")
_STATS = {"shape": "shape_slat_normalization", "tex": "tex_slat_normalization"}


def latent_stats(path) -> dict:
    """Média e desvio das latentes de forma e de cor, do pipeline.json do TRELLIS.2 (só números são aceitos)."""
    import torch

    bad = EngineError("O pipeline.json do TRELLIS.2 não é o esperado. Baixe o modelo de novo na tela Modelos.")
    try:
        args = json.loads(path.read_text(encoding="utf-8"))["args"]
        stats = {}
        for name, key in _STATS.items():
            for part in ("mean", "std"):
                values = args[key][part]
                ok = isinstance(values, list) and len(values) == LATENT and all(
                    isinstance(v, (int, float)) and not isinstance(v, bool) for v in values)
                if not ok:
                    raise bad
                stats[f"{name}_{part}"] = torch.tensor([float(v) for v in values], dtype=torch.float32)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise bad from exc
    return stats


def occupied_coords(ss_decoder, z):
    """Os voxels de 32³ ocupados: o decodificador dá 64³, que vira 32³ pelo máximo de cada bloco 2×2×2.
    Devolve [voxels, 4] int32 (lote 0, x, y, z)."""
    import torch
    import torch.nn.functional as F

    occ64 = (ss_decoder(z) > 0)[0, 0]
    occ32 = F.max_pool3d(occ64.float()[None, None], 2, 2)[0, 0] > 0.5
    found = torch.argwhere(occ32).int()
    return torch.cat([torch.zeros(found.shape[0], 1, dtype=torch.int32, device=found.device), found], 1)


class Blip3dTextEngine(TrellisBase):
    staged = ("qwen", "ss_flow", "shape_flow", "tex_flow")
    stats: dict | None = None
    nothing_found = "O modelo não montou nenhuma forma com essa descrição. Tente outra descrição ou outra semente."

    def load(self, device, progress) -> None:
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor

        from ..vendor.blip3d.checkpoint import FLOW_CONFIGS, read_tower
        from ..vendor.blip3d.connector import load_connector
        from ..vendor.trellis.models import from_local
        from ..vendor.trellis2.decoders import load_decoder
        from ..vendor.trellis2.flows import load_flow

        if device != "gpu" or not torch.cuda.is_available():
            raise EngineError("O BLIP-3D só roda numa placa de vídeo NVIDIA com CUDA.")
        trellis2 = self.models_dir / TRELLIS2_REPO
        self.stats = latent_stats(trellis2 / "pipeline.json")
        models = {}
        try:
            for i, tower in enumerate(TOWERS):
                progress(0.05 + 0.13 * i, f"Lendo os pesos do BLIP-3D ({i + 1} de 3)")
                flow, connector = read_tower(self.models_dir / BLIP_REPO / f"{tower}_ema" / "model.safetensors", tower)
                models[f"{tower}_flow"] = load_flow(FLOW_CONFIGS[tower], flow)
                models[f"{tower}_connector"] = load_connector(connector)
                del flow, connector
            progress(0.45, "Lendo os decodificadores do TRELLIS.2")
            models["shape_decoder"] = load_decoder(trellis2 / SHAPE_DECODER, "FlexiDualGridVaeDecoder")
            models["tex_decoder"] = load_decoder(trellis2 / TEX_DECODER, "SparseUnetVaeDecoder")
            models["ss_decoder"] = from_local(self.models_dir / SS_DECODER, "SparseStructureDecoder").eval()
        except (KeyError, ValueError) as exc:
            raise EngineError(f"Um arquivo do BLIP-3D não é o esperado: {exc}. "
                              "Baixe o modelo de novo na tela Modelos.") from exc
        progress(0.6, "Lendo o Qwen3-VL")
        qwen = self.models_dir / QWEN
        models["processor"] = AutoProcessor.from_pretrained(qwen, local_files_only=True)
        models["qwen"] = AutoModelForImageTextToText.from_pretrained(
            qwen, dtype=torch.bfloat16, local_files_only=True).eval().requires_grad_(False)
        progress(0.85, "Levando os decodificadores para a placa de vídeo")
        self._place(models, stay_on_pc=("processor",))
        self.stats = {k: v.to("cuda") for k, v in self.stats.items()}

    def unload(self) -> None:
        self.stats = None
        super().unload()

    def generate(self, images, params, progress) -> PolyMesh:
        raise EngineError(f"O {self.info.name} cria o modelo só a partir de uma descrição, não de imagens.")

    def generate_from_text(self, prompt: str, params: dict, progress) -> PolyMesh:
        import torch

        from ..vendor.blip3d.connector import cond_uncond
        from ..vendor.blip3d.presets import text_preset
        from ..vendor.blip3d.prompts import encode_text
        from ..vendor.trellis.modules.sparse import SparseTensor
        from ..vendor.trellis2.flows import sample_guided

        seed = seed_everything(self.param(params, "seed"))
        self.last_seed = seed
        steps = int(self.param(params, "steps"))
        preset = text_preset(steps)
        device = self.torch_device
        stats = self.stats

        def report(start, label):
            return lambda i: progress(start + 0.25 * (i + 1) / steps, f"Passo {i + 1} de {steps} ({label})")

        def noise(*shape):  # cada etapa sorteia com um gerador novo, na semente pedida, como o original
            generator = torch.Generator(device=device).manual_seed(seed)
            return torch.randn(*shape, generator=generator, device=device, dtype=torch.float32)

        with torch.inference_mode():
            progress(0.02, "Lendo a descrição")
            with self._on_card("qwen") as qwen:
                hidden = encode_text(qwen, self.models["processor"], prompt, device)
            conds = {tower: cond_uncond(self.models[f"{tower}_connector"], hidden.to(device)) for tower in TOWERS}

            with self._on_card("ss_flow") as flow:
                reso = flow.resolution
                with torch.autocast(torch.device(device).type, dtype=torch.bfloat16):
                    z = sample_guided(flow, noise(1, flow.in_channels, reso, reso, reso), *conds["ss"],
                                      **asdict(preset["ss"]), on_step=report(0.05, "estrutura"))
            coords = occupied_coords(self.models["ss_decoder"], z)
            if len(coords) == 0:
                raise EngineError(self.nothing_found)

            with self._on_card("shape_flow") as flow:
                tokens = SparseTensor(feats=noise(len(coords), flow.in_channels), coords=coords)

                def shape_velocity(x, t, cond):
                    return flow(tokens.replace(x), t, cond).feats.float()

                shape = sample_guided(shape_velocity, tokens.feats, *conds["shape"], **asdict(preset["shape"]),
                                      on_step=report(0.3, "forma"))
            shape = shape * stats["shape_std"] + stats["shape_mean"]

            with self._on_card("tex_flow") as flow:
                shape_norm = (shape - stats["shape_mean"]) / stats["shape_std"]

                def tex_velocity(x, t, cond):
                    return flow(tokens.replace(torch.cat([x, shape_norm], 1)), t, cond).feats.float()

                tex = sample_guided(tex_velocity, noise(len(coords), LATENT), *conds["tex"], **asdict(preset["tex"]),
                                    on_step=report(0.55, "cor"))
            tex = tex * stats["tex_std"] + stats["tex_mean"]

            progress(0.82, f"Montando a malha ({len(coords)} voxels)")
            vertices, faces, colors = self._decode(coords, shape, tex, progress)
        return PolyMesh(vertices=vertices, faces=faces, vertex_colors=colors)

    def _decode(self, coords, shape, tex, progress):
        """Forma (malha da grade dual) e cor-base nos vértices, só com os vértices usados; Y para cima."""
        import torch

        from ..vendor.trellis.modules.sparse import SparseTensor
        from ..vendor.trellis2.mesh import sample_voxel_attrs

        h, subs = self.models["shape_decoder"](SparseTensor(feats=shape.float(), coords=coords), return_subs=True)
        vertices, faces = self.models["shape_decoder"].to_mesh(h, resolution=RESOLUTION, orient=True)
        if len(faces) == 0:
            raise EngineError("A malha saiu vazia. Tente outra semente.")
        progress(0.9, "Pintando a malha")
        attrs = self.models["tex_decoder"](SparseTensor(feats=tex.float(), coords=coords), guide_subs=subs)
        base_color = attrs.feats[:, :3].float() * 0.5 + 0.5
        used, faces = torch.unique(faces, return_inverse=True)
        vertices = vertices[used].float()
        colors = sample_voxel_attrs(attrs.coords[:, 1:], base_color, vertices, grid_size=RESOLUTION)
        vertices = vertices.cpu().numpy().astype(np.float64)
        return (vertices @ Z_UP_TO_Y_UP, faces.cpu().numpy().astype(np.int64),
                np.clip(colors.float().cpu().numpy(), 0.0, 1.0))
