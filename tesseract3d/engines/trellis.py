"""Adaptador do TRELLIS (Microsoft, MIT): forma e cor a partir de uma ou várias fotos.

O código de inferência está em tesseract3d/vendor/trellis, com as extensões CUDA do original trocadas
por PyTorch puro. Com várias fotos, cada passo do fluxo usa uma delas (o modo "stochastic" do
original). A forma sai do decodificador de malha; a cor, do decodificador de Gaussianas (o mesmo
que o original usa para a textura do .glb), levada a cada vértice pelas Gaussianas em volta dele.
A cor do próprio decodificador de malha sai apagada e esverdeada.

O TRELLIS devolve o objeto na pose que aprendeu nos dados de treino, não virado para a câmera da foto
(a cadeira de teste saiu de frente para +Z; o robô, de costas). O resultado é girado em torno de Y
até a foto da frente bater com a vista de +Z, a frente do Hunyuan, que a textura usa.

O DINOv2 e os dois fluxos (3,4 dos 3,8 GB de pesos) esperam na memória do PC e vão à placa só na sua
etapa, um de cada vez; os decodificadores, pequenos, ficam na placa.
"""
from __future__ import annotations

import json
from contextlib import contextmanager

import numpy as np
from PIL import Image

from ..mesh.types import PolyMesh
from .base import Engine, EngineError, seed_everything

REPO = "microsoft/TRELLIS-image-large"
DINO = "facebook/dinov2-with-registers-large"
VIEW_ORDER = ("front", "left", "back", "right")
SIZE = 518
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
# como o example.py e o app.py oficiais: guia 7,5 na estrutura e 3 na latente
STRUCTURE_CFG = 7.5
LATENT_CFG = 3.0
CFG_INTERVAL = (0.5, 1.0)
RESCALE_T = 3.0
# decodificadores, os mesmos no TRELLIS de imagem e no de texto (o pipeline.json do texto aponta para eles)
DECODERS = {
    "ss_decoder": ("ckpts/ss_dec_conv3d_16l8_fp16", "SparseStructureDecoder"),
    "slat_decoder": ("ckpts/slat_dec_mesh_swin8_B_64l8m256c_fp16", "SLatMeshDecoder"),
    "gs_decoder": ("ckpts/slat_dec_gs_swin8_B_64l8gs32_fp16", "SLatGaussianDecoder"),
}
IMAGE_FLOWS = {
    "ss_flow": "ckpts/ss_flow_img_dit_L_16l8_fp16",
    "slat_flow": "ckpts/slat_flow_img_dit_L_64l8p2_fp16",
}
FLOW_CLASSES = {"ss_flow": "SparseStructureFlowModel", "slat_flow": "SLatFlowModel"}
SH_C0 = 0.28209479177387814  # cor = 0,5 + SH_C0 · termo de grau 0, como no rasterizador das Gaussianas
# o TRELLIS tem Z para cima; o programa usa Y para cima (a mesma troca do to_glb do original)
Z_UP_TO_Y_UP = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])


def prepare_image(img: Image.Image) -> Image.Image:
    """Como o preprocess_image do original com uma foto já recortada: quadrado em volta do objeto
    (lado maior × 1,2), 518 px e fundo preto (a cor multiplicada pela transparência)."""
    img = img.convert("RGBA")
    alpha = np.asarray(img)[:, :, 3]
    found = np.argwhere(alpha > 0.8 * 255)
    if len(found) == 0:
        found = np.argwhere(alpha > 0)
    if len(found) == 0:
        raise EngineError("A foto não tem um objeto recortado. Use outra foto ou ligue a remoção de fundo.")
    x0, y0, x1, y1 = found[:, 1].min(), found[:, 0].min(), found[:, 1].max(), found[:, 0].max()
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    size = max(int(max(x1 - x0, y1 - y0) * 1.2), 2)
    box = (cx - size // 2, cy - size // 2, cx + size // 2, cy + size // 2)
    out = img.crop(box).resize((SIZE, SIZE), Image.Resampling.LANCZOS)
    arr = np.asarray(out).astype(np.float32) / 255
    rgb = arr[:, :, :3] * arr[:, :, 3:4]
    return Image.fromarray((rgb * 255).astype(np.uint8))


def sample_flow(model, noise, conds, neg_cond, *, steps, cfg_strength, cfg_interval, rescale_t, on_step=None):
    """O Euler do FlowEulerGuidanceIntervalSampler do original. Com várias fotos, o passo i usa a foto
    i % n; a guia (cfg) só vale com t dentro de cfg_interval."""
    import torch

    t_seq = np.linspace(1, 0, steps + 1)
    t_seq = rescale_t * t_seq / (1 + (rescale_t - 1) * t_seq)
    x = noise
    for i in range(steps):
        t, t_prev = float(t_seq[i]), float(t_seq[i + 1])
        t_in = torch.full((x.shape[0],), 1000 * t, device=x.device, dtype=torch.float32)
        v = model(x, t_in, conds[i % len(conds)])
        if cfg_interval[0] <= t <= cfg_interval[1]:
            v = (1 + cfg_strength) * v - cfg_strength * model(x, t_in, neg_cond)
        x = x - (t - t_prev) * v
        if on_step is not None:
            on_step(i)
    return x


def gaussian_fields(gaussian):
    """Centros, cores, escalas, rotações (quatérnio w, x, y, z) e opacidades de um Gaussian do TRELLIS."""
    colors = (0.5 + SH_C0 * gaussian.get_features[:, 0].float()).clamp(0, 1)
    return (gaussian.get_xyz.float(), colors, gaussian.get_scaling.float(),
            gaussian.get_rotation.float(), gaussian.get_opacity.float().reshape(-1))


def _rotation_matrices(q):
    import torch

    r, x, y, z = q.unbind(-1)
    return torch.stack([
        1 - 2 * (y * y + z * z), 2 * (x * y - r * z), 2 * (x * z + r * y),
        2 * (x * y + r * z), 1 - 2 * (x * x + z * z), 2 * (y * z - r * x),
        2 * (x * z - r * y), 2 * (y * z + r * x), 1 - 2 * (x * x + y * y),
    ], -1).reshape(-1, 3, 3)


def gaussian_colors_at(points, centers, colors, scales, rotations, opacities, k: int = 24,
                       chunk: int = 1 << 16) -> np.ndarray:
    """Cor de cada ponto pelas k Gaussianas de centro mais próximo: média pesada pela opacidade e pela
    densidade de cada uma no ponto, com a forma girada. Longe de todas, vale a de maior densidade."""
    import torch
    import torch.nn.functional as F
    from scipy.spatial import cKDTree

    points = np.asarray(points, dtype=np.float64)
    k = min(k, len(centers))
    _, idx = cKDTree(centers.detach().cpu().numpy()).query(points, k=k, workers=-1)
    idx = np.asarray(idx).reshape(len(points), k)
    device = centers.device
    rot = _rotation_matrices(F.normalize(rotations.float(), dim=-1))
    log_opacity = torch.log(opacities.float().clamp_min(1e-12))
    out = np.empty((len(points), 3), dtype=np.float32)
    for start in range(0, len(points), chunk):
        near = torch.from_numpy(idx[start:start + chunk]).to(device)
        p = torch.from_numpy(points[start:start + chunk]).float().to(device)
        local = torch.einsum("nkji,nkj->nki", rot[near], p[:, None, :] - centers[near].float())
        local = local / scales[near].float()
        weights = torch.softmax(log_opacity[near] - 0.5 * (local ** 2).sum(-1), dim=1)
        out[start:start + chunk] = (weights[..., None] * colors[near].float()).sum(1).cpu().numpy()
    # a média passa de 1 por arredondamento, e o PolyMesh leria cores acima de 1 como 0–255
    return np.clip(out, 0.0, 1.0)


def rotation_y(degrees: float) -> np.ndarray:
    """Rotação em torno de Y (a mesma convenção de texture/frames.py)."""
    a = np.radians(degrees)
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def _photo_target(photo: Image.Image, size: int):
    """A foto enquadrada como as vistas renderizadas (quadrado em volta do objeto, lado × 1,2): cor e
    silhueta. None sem recorte, quando a silhueta não diz nada."""
    rgba = photo.convert("RGBA")
    alpha = np.asarray(rgba)[:, :, 3]
    ys, xs = np.nonzero(alpha > 127)
    if len(xs) == 0 or len(xs) > 0.95 * alpha.size:
        return None
    cx, cy = (xs.min() + xs.max() + 1) / 2, (ys.min() + ys.max() + 1) / 2
    half = max(xs.max() - xs.min() + 1, ys.max() - ys.min() + 1) * 0.6
    box = tuple(int(round(v)) for v in (cx - half, cy - half, cx + half, cy + half))
    arr = np.asarray(rgba.crop(box).resize((size, size), Image.Resampling.BILINEAR)).astype(np.float32) / 255
    return arr[:, :, :3], arr[:, :, 3] > 0.5


def _surface_samples(vertices, faces, colors, count: int, device):
    """Pontos sorteados na superfície (pela área dos triângulos), com a cor interpolada."""
    import torch

    v = torch.as_tensor(np.asarray(vertices), dtype=torch.float32, device=device)
    f = torch.as_tensor(np.asarray(faces), dtype=torch.long, device=device)
    c = torch.as_tensor(np.asarray(colors)[:, :3], dtype=torch.float32, device=device)
    tri = v[f]
    area = torch.linalg.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]).norm(dim=1)
    generator = torch.Generator().manual_seed(0)
    pick = torch.multinomial(area.cpu() + 1e-12, count, replacement=True, generator=generator).to(device)
    r1, r2 = torch.rand(count, generator=generator).sqrt(), torch.rand(count, generator=generator)
    bary = torch.stack([1 - r1, r1 * (1 - r2), r1 * r2], 1).to(device)[:, :, None]
    return (tri[pick] * bary).sum(1), (c[f][pick] * bary).sum(1)


def _splat(points, colors, size: int):
    """Vista ortográfica de +Z, enquadrada como _photo_target: cor da superfície mais perto em cada pixel."""
    import torch

    lo, hi = points[:, :2].min(0).values, points[:, :2].max(0).values
    center, side = (lo + hi) / 2, float((hi - lo).max()) * 1.2 + 1e-9
    px = ((points[:, 0] - center[0]) / side * size + size / 2).long().clamp(0, size - 1)
    py = ((center[1] - points[:, 1]) / side * size + size / 2).long().clamp(0, size - 1)
    pix = py * size + px
    depth = points[:, 2]
    nearest = torch.full((size * size,), float("-inf"), device=points.device).scatter_reduce(0, pix, depth, "amax")
    seen = depth >= nearest[pix] - 2 * side / size  # só a camada da frente (dois pixels de fundo)
    count = torch.zeros(size * size, device=points.device).index_add_(0, pix[seen], torch.ones_like(depth[seen]))
    rgb = torch.zeros(size * size, 3, device=points.device).index_add_(0, pix[seen], colors[seen])
    mask = count > 0
    rgb[mask] /= count[mask, None]
    return rgb.reshape(size, size, 3), mask.reshape(size, size)


def facing_yaw(vertices, faces, colors, photo: Image.Image, *, device="cpu", size: int = 96, step: int = 10,
               elevations=(0.0, 20.0, 40.0), samples: int = 200_000) -> float:
    """Ângulo (graus) que, com rotation_y, vira para +Z o lado do modelo que a foto mostra. Compara a foto
    com vistas do modelo colorido de 360 graus em volta (e de um pouco acima): sobreposição das
    silhuetas menos a diferença de cor onde as duas têm objeto. 0 se a foto não tem recorte."""
    import torch

    target = _photo_target(photo, size)
    if target is None or len(faces) == 0:
        return 0.0
    t_rgb = torch.from_numpy(target[0]).to(device)
    t_mask = torch.from_numpy(target[1]).to(device)
    points, point_colors = _surface_samples(vertices, faces, colors, samples, device)
    best, best_yaw = float("-inf"), 0.0
    for yaw in range(0, 360, step):
        turned = points @ torch.as_tensor(rotation_y(yaw).T, dtype=torch.float32, device=device)
        for elevation in elevations:
            a = np.radians(elevation)
            tilt = np.array([[1.0, 0.0, 0.0], [0.0, np.cos(a), -np.sin(a)], [0.0, np.sin(a), np.cos(a)]])
            rgb, mask = _splat(turned @ torch.as_tensor(tilt.T, dtype=torch.float32, device=device), point_colors, size)
            both = mask & t_mask
            iou = both.sum() / (mask | t_mask).sum().clamp_min(1)
            error = (rgb[both] - t_rgb[both]).abs().mean() if bool(both.any()) else torch.tensor(1.0)
            score = float(iou - error)
            if score > best:
                best, best_yaw = score, float(yaw)
    return best_yaw


def _normalization(path) -> tuple[list[float], list[float]]:
    """Média e desvio da latente, do pipeline.json baixado (só números são aceitos)."""
    args = json.loads(path.read_text(encoding="utf-8")).get("args", {})
    norm = args.get("slat_normalization", {})
    mean, std = norm.get("mean"), norm.get("std")
    ok = all(isinstance(v, list) and len(v) == 8 and all(isinstance(x, (int, float)) for x in v) for v in (mean, std))
    if not ok:
        raise EngineError("O pipeline.json do TRELLIS não é o esperado. Baixe o modelo de novo na tela Modelos.")
    return [float(x) for x in mean], [float(x) for x in std]


class TrellisBase(Engine):
    """O que o TRELLIS de imagem e o de texto têm em comum: os dois fluxos, os decodificadores e a cor.

    Os fluxos (e os modelos de condição em `staged`) esperam na memória do PC e vão à placa só na sua
    etapa, um de cada vez; os decodificadores, pequenos, ficam na placa.
    """

    models: dict | None = None
    torch_device = "cuda"
    park_device = "cpu"  # onde os modelos de `staged` esperam a sua etapa
    normalization: tuple[list[float], list[float]] | None = None
    staged: tuple[str, ...] = ("ss_flow", "slat_flow")
    structure_cfg = STRUCTURE_CFG
    latent_cfg = LATENT_CFG
    cfg_interval = CFG_INTERVAL
    nothing_found = "O modelo não encontrou o objeto. Tente outra semente."

    def _load_trellis(self, device: str, flows_root, flows: dict[str, str], progress) -> dict:
        """Lê os dois fluxos (de flows_root) e os decodificadores (do TRELLIS de imagem) só dos arquivos locais."""
        import torch

        from ..vendor.trellis.models import from_local

        if device != "gpu" or not torch.cuda.is_available():
            raise EngineError("O TRELLIS só roda numa placa de vídeo NVIDIA com CUDA.")
        self.normalization = _normalization(flows_root / "pipeline.json")
        files = {key: (flows_root / rel, FLOW_CLASSES[key]) for key, rel in flows.items()}
        files.update({key: (self.models_dir / REPO / rel, cls) for key, (rel, cls) in DECODERS.items()})
        models = {}
        for i, (key, (path, cls)) in enumerate(files.items()):
            progress(0.05 + 0.12 * i, f"Lendo os pesos do TRELLIS ({i + 1} de {len(files)})")
            try:
                models[key] = from_local(path, cls).eval()
            except ValueError as exc:
                raise EngineError(f"Um arquivo do TRELLIS não é o esperado: {exc}. "
                                  "Baixe o modelo de novo na tela Modelos.") from exc
        return models

    def _place(self, models: dict, stay_on_pc: tuple[str, ...] = ()) -> None:
        """Os de `staged` vão para a espera, os de `stay_on_pc` ficam onde estão, o resto vai para a placa."""
        for key, model in models.items():
            if key not in stay_on_pc:
                model.to(self.park_device if key in self.staged else "cuda")
        self.models = models
        self.device = "gpu"
        self.torch_device = "cuda"

    def unload(self) -> None:
        self.models = None
        try:
            import torch

            torch.cuda.empty_cache()
        except Exception:
            pass

    @contextmanager
    def _on_card(self, key: str):
        """Leva um modelo de `staged` à placa durante o bloco e o devolve à memória do PC no fim."""
        import torch

        model = self.models[key]
        model.to(self.torch_device)
        try:
            yield model
        finally:
            model.to(self.park_device)
            torch.cuda.empty_cache()

    def _shape_and_color(self, conds: list, neg, steps: int, generator, progress):
        """Estrutura → latente → malha com a cor das Gaussianas. Devolve vértices (Y para cima), faces e cores."""
        import torch

        from ..vendor.trellis.modules import sparse as sp

        device = self.torch_device
        mean, std = self.normalization or ([0.0] * 8, [1.0] * 8)

        def report(start, label):
            return lambda i: progress(start + 0.4 * (i + 1) / steps, f"Passo {i + 1} de {steps} ({label})")

        with self._on_card("ss_flow") as flow:
            reso = flow.resolution
            noise = torch.randn(1, flow.in_channels, reso, reso, reso, generator=generator).to(device)
            z = sample_flow(flow, noise, conds, neg, steps=steps, cfg_strength=self.structure_cfg,
                            cfg_interval=self.cfg_interval, rescale_t=RESCALE_T, on_step=report(0.05, "estrutura"))
        coords = torch.argwhere(self.models["ss_decoder"](z) > 0)[:, [0, 2, 3, 4]].int()
        if len(coords) == 0:
            raise EngineError(self.nothing_found)

        with self._on_card("slat_flow") as flow:
            noise = sp.SparseTensor(
                feats=torch.randn(len(coords), flow.in_channels, generator=generator).to(device), coords=coords)
            slat = sample_flow(flow, noise, conds, neg, steps=steps, cfg_strength=self.latent_cfg,
                               cfg_interval=self.cfg_interval, rescale_t=RESCALE_T, on_step=report(0.45, "detalhes"))
        slat = slat * torch.tensor(std, device=device)[None] + torch.tensor(mean, device=device)[None]

        progress(0.88, f"Montando a malha ({len(coords)} voxels)")
        mesh = self.models["slat_decoder"](slat)[0]
        if not mesh.success:
            raise EngineError("A malha saiu vazia. Tente outra semente.")
        progress(0.94, "Pintando a malha")
        vertices = mesh.vertices.float().cpu().numpy()
        colors = gaussian_colors_at(vertices, *gaussian_fields(self.models["gs_decoder"](slat)[0]))
        return vertices @ Z_UP_TO_Y_UP, mesh.faces.cpu().numpy(), colors


class TrellisEngine(TrellisBase):
    """Forma e cor a partir de uma ou várias fotos (TRELLIS-image-large)."""

    staged = ("dino", "ss_flow", "slat_flow")
    nothing_found = "O modelo não encontrou o objeto nas fotos. Tente outra foto ou outra semente."

    def load(self, device, progress) -> None:
        from transformers import Dinov2WithRegistersModel

        models = self._load_trellis(device, self.models_dir / REPO, IMAGE_FLOWS, progress)
        progress(0.7, "Lendo o DINOv2")
        models["dino"] = Dinov2WithRegistersModel.from_pretrained(
            self.models_dir / DINO, local_files_only=True).eval()
        progress(0.85, "Levando os decodificadores para a placa de vídeo")
        self._place(models)

    def _encode(self, pils: list[Image.Image]):
        """Características do DINOv2 antes da normalização final, como o x_prenorm do original."""
        import torch
        import torch.nn.functional as F

        arr = np.stack([np.asarray(p.convert("RGB"), dtype=np.float32) / 255.0 for p in pils])
        x = torch.from_numpy(arr).permute(0, 3, 1, 2)
        x = (x - torch.tensor(MEAN).view(1, 3, 1, 1)) / torch.tensor(STD).view(1, 3, 1, 1)
        with self._on_card("dino") as dino:
            features = dino(pixel_values=x.to(self.torch_device), output_hidden_states=True).hidden_states[-1]
        return F.layer_norm(features.float(), features.shape[-1:])

    def generate(self, images, params, progress) -> PolyMesh:
        import torch

        seed = seed_everything(self.param(params, "seed"))
        self.last_seed = seed
        steps = int(self.param(params, "steps"))
        views = [v for v in VIEW_ORDER if v in images] or list(images)

        progress(0.02, "Preparando as fotos")
        pils = [prepare_image(images[v]) for v in views]
        with torch.inference_mode():
            cond = self._encode(pils)
            conds = [cond[i:i + 1] for i in range(len(pils))]
            generator = torch.Generator().manual_seed(seed)
            vertices, faces, colors = self._shape_and_color(conds, torch.zeros_like(conds[0]), steps,
                                                            generator, progress)
            progress(0.97, "Virando o modelo para a foto da frente")
            yaw = facing_yaw(vertices, faces, colors, images[views[0]], device=self.torch_device)
        return PolyMesh(vertices=vertices @ rotation_y(yaw).T, faces=faces, vertex_colors=colors)
