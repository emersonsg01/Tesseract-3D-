# Novo (Tesseract 3D Studio, 2026-12-15): só os cinco modelos da geração por imagem, lidos de arquivos
# locais. O original importava qualquer classe da lista pelo nome no .json e baixava do Hugging Face
# quando o arquivo não existia.
import importlib
import json
from pathlib import Path

CLASSES = {
    'SparseStructureFlowModel': 'sparse_structure_flow',
    'SparseStructureDecoder': 'sparse_structure_vae',
    'SLatFlowModel': 'structured_latent_flow',
    'SLatMeshDecoder': 'structured_latent_vae',
    'SLatGaussianDecoder': 'structured_latent_vae',
}


def from_local(path, expected: str):
    """Monta o modelo de path.json com os pesos de path.safetensors. Recusa outra classe que não expected."""
    from safetensors.torch import load_file

    path = Path(path)
    config = json.loads(Path(f"{path}.json").read_text(encoding="utf-8"))
    name = config.get('name')
    if name != expected or name not in CLASSES:
        raise ValueError(f"{path.name}.json pede a classe {name!r}; esperado {expected!r}")
    module = importlib.import_module(f".{CLASSES[name]}", __name__)
    model = getattr(module, name)(**config['args'])
    model.load_state_dict(load_file(f"{path}.safetensors"))
    return model
