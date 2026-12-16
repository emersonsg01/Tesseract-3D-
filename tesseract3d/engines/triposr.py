"""Adaptador do TripoSR (Tripo AI & Stability AI, MIT). Código em tesseract3d/vendor/tsr."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from PIL import Image

from ..images import crop_to_content
from ..mesh.types import PolyMesh
from .base import Engine

VENDOR = Path(__file__).resolve().parent.parent / "vendor"
HIGH_RES = 512  # acima disso, a superfície sai do extrator em blocos (engines/surface.py)


class TripoSREngine(Engine):
    model = None

    def load(self, device, progress) -> None:
        import torch
        from omegaconf import OmegaConf

        if str(VENDOR) not in sys.path:
            sys.path.insert(0, str(VENDOR))
        from tsr.system import TSR

        model_dir = self.models_dir / "stabilityai" / "TripoSR"
        cfg = OmegaConf.load(model_dir / "config.yaml")
        OmegaConf.resolve(cfg)
        cfg.image_tokenizer.pretrained_model_name_or_path = str(self.models_dir / "facebook" / "dino-vitb16")
        progress(0.3, "Lendo os pesos do TripoSR")
        model = TSR(cfg)
        state = torch.load(model_dir / "model.ckpt", map_location="cpu", weights_only=True)
        model.load_state_dict(state)
        self.torch_device = "cuda" if device == "gpu" else "cpu"
        model.to(self.torch_device)
        model.eval()
        self.model = model
        self.device = device

    def unload(self) -> None:
        self.model = None

    def _extract_in_tiles(self, scene_code, resolution: int, threshold: float, progress):
        """Superfície em blocos: a grade cheia de 2048³ amostras não cabe na memória."""
        import torch
        import trimesh

        from .base import EngineError
        from .surface import extract_surface

        renderer, decoder = self.model.renderer, self.model.decoder

        def field(points):
            return renderer.query_triplane(decoder, points, scene_code)["density_act"].reshape(-1) - threshold

        with torch.no_grad():
            try:
                vertices, faces = extract_surface(
                    field, resolution, bounds=float(renderer.cfg.radius), band=0.8 * threshold,
                    device=self.torch_device, progress=lambda f, m: progress(0.55 + 0.4 * f, m),
                )
            except ValueError as exc:
                raise EngineError("A superfície não foi encontrada. Tente outra imagem ou outro limiar.") from exc
            points = torch.from_numpy(vertices).to(self.torch_device)
            color = renderer.query_triplane(decoder, points, scene_code)["color"]
        return trimesh.Trimesh(vertices=vertices, faces=faces, vertex_colors=color.cpu().numpy(), process=False)

    def generate(self, images, params, progress) -> PolyMesh:
        import torch
        import trimesh

        self.last_seed = None  # o TripoSR é determinístico
        img = crop_to_content(images["front"], ratio=float(self.param(params, "foreground_ratio")))
        arr = np.asarray(img).astype(np.float32) / 255.0
        rgb = arr[..., :3] * arr[..., 3:4] + (1.0 - arr[..., 3:4]) * 0.5  # fundo cinza 50%
        pil = Image.fromarray((rgb * 255.0).astype(np.uint8))
        self.model.renderer.set_chunk_size(int(self.param(params, "chunk_size")))
        progress(0.1, "Lendo a imagem")
        with torch.no_grad():
            scene_codes = self.model([pil], device=self.torch_device)
        progress(0.55, "Extraindo a superfície")
        resolution = int(self.param(params, "mc_resolution"))
        threshold = float(self.param(params, "threshold"))
        if resolution > HIGH_RES:
            mesh = self._extract_in_tiles(scene_codes[0], resolution, threshold, progress)
        else:
            mesh = self.model.extract_mesh(scene_codes, True, resolution=resolution, threshold=threshold)[0]
        # mesma orientação que o TripoSR usa para visualização: Y para cima e frente para −Z (medido na placa)
        mesh.apply_transform(trimesh.transformations.rotation_matrix(-np.pi / 2, [1, 0, 0]))
        mesh.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, [0, 1, 0]))
        progress(1.0, "Malha pronta")
        return PolyMesh.from_trimesh(mesh)
