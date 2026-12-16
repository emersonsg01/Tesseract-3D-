"""Adaptador do TRELLIS de texto (Microsoft, MIT): forma e cor direto de uma descrição, sem imagem.

Os decodificadores, a cor e a troca para Y para cima são os do TRELLIS de imagem (trellis.py); mudam os dois
fluxos, treinados com o texto lido pelo CLIP ViT-L/14, e a guia, que segue o pipeline.json do texto:
7,5 nas duas etapas, só entre t = 0,5 e 0,95. Como no original, a condição negativa é o texto vazio.

O CLIP só entende inglês. Ele roda no processador (é pequeno e lê 77 tokens uma vez por modelo); os dois
fluxos esperam na memória do PC e vão à placa um de cada vez. O modelo sai na pose que o TRELLIS aprendeu:
sem foto, não há frente para alinhar.
"""
from __future__ import annotations

import json
import re

from ..mesh.types import PolyMesh
from .base import EngineError, seed_everything
from .trellis import TrellisBase

CLIP = "openai/clip-vit-large-patch14"
TOKENS = 77
TEXT_CFG = 7.5
TEXT_CFG_INTERVAL = (0.5, 0.95)
_CHECKPOINT = re.compile(r"ckpts/[A-Za-z0-9_]+")
_FLOW_KEYS = {"ss_flow": "sparse_structure_flow_model", "slat_flow": "slat_flow_model"}


def text_flow_checkpoints(path) -> dict[str, str]:
    """Os dois fluxos que o pipeline.json do texto nomeia; só aceita nomes simples dentro de ckpts/."""
    try:
        models = json.loads(path.read_text(encoding="utf-8"))["args"]["models"]
        names = {key: models[name] for key, name in _FLOW_KEYS.items()}
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise EngineError("O pipeline.json do TRELLIS de texto não é o esperado. "
                          "Baixe o modelo de novo na tela Modelos.") from exc
    for name in names.values():
        if not isinstance(name, str) or not _CHECKPOINT.fullmatch(name):
            raise EngineError(f"O pipeline.json do TRELLIS de texto aponta para um arquivo inesperado: {name!r}. "
                              "Baixe o modelo de novo na tela Modelos.")
    return names


class TrellisTextEngine(TrellisBase):
    structure_cfg = TEXT_CFG
    latent_cfg = TEXT_CFG
    cfg_interval = TEXT_CFG_INTERVAL
    nothing_found = "O modelo não montou nenhuma forma com essa descrição. Tente outra descrição ou outra semente."

    def _repo(self) -> str:
        return next(f.repo_id for f in self.info.downloads if f.filename == "pipeline.json")

    def load(self, device, progress) -> None:
        from transformers import AutoTokenizer, CLIPTextModel

        root = self.models_dir / self._repo()
        models = self._load_trellis(device, root, text_flow_checkpoints(root / "pipeline.json"), progress)
        progress(0.7, "Lendo o CLIP")
        models["tokenizer"] = AutoTokenizer.from_pretrained(self.models_dir / CLIP, local_files_only=True)
        models["clip"] = CLIPTextModel.from_pretrained(self.models_dir / CLIP, local_files_only=True).eval()
        progress(0.85, "Levando os decodificadores para a placa de vídeo")
        self._place(models, stay_on_pc=("tokenizer", "clip"))

    def _encode(self, texts: list[str]):
        """Saída da última camada do CLIP de texto (já normalizada), como o encode_text do original."""
        tokens = self.models["tokenizer"](texts, max_length=TOKENS, padding="max_length", truncation=True,
                                          return_tensors="pt")
        hidden = self.models["clip"](input_ids=tokens["input_ids"]).last_hidden_state
        return hidden.float().to(self.torch_device)

    def generate(self, images, params, progress) -> PolyMesh:
        raise EngineError(f"O {self.info.name} cria o modelo só a partir de uma descrição, não de imagens.")

    def generate_from_text(self, prompt: str, params: dict, progress) -> PolyMesh:
        import torch

        seed = seed_everything(self.param(params, "seed"))
        self.last_seed = seed
        steps = int(self.param(params, "steps"))
        progress(0.02, "Lendo a descrição")
        with torch.inference_mode():
            cond = self._encode([prompt])
            neg = self._encode([""])
            generator = torch.Generator().manual_seed(seed)
            vertices, faces, colors = self._shape_and_color([cond], neg, steps, generator, progress)
        return PolyMesh(vertices=vertices, faces=faces, vertex_colors=colors)
