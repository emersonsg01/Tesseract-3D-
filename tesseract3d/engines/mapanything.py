"""Adaptador do MapAnything (Meta, Apache 2.0): fotos reais do mesmo objeto, de qualquer ângulo, viram pontos 3D
e depois uma malha fechada.

O código de inferência está em tesseract3d/vendor/mapanything (com o UniCeption e o DINOv2 que ele usa,
montados com o código local, sem torch.hub). O modelo devolve, para cada foto, um ponto 3D por pixel no
referencial da câmera da primeira foto (a frente). O adaptador guarda só os pixels do objeto recortado que o
próprio modelo também marca como confiáveis, calcula a normal de cada ponto pela grade da foto (virada para a
câmera que o viu) e fecha a superfície com a reconstrução de Poisson do MeshLab. A cor de cada vértice vem do
ponto mais perto.

Diferente dos outros motores, o MapAnything não inventa o que nenhuma foto mostra: o lado que ficou sem foto
sai liso, fechado pela Poisson. Com fotos de todos os lados, a forma segue as fotos de verdade.
"""
from __future__ import annotations

import numpy as np
from PIL import Image

from ..mesh.types import PolyMesh
from .base import Engine, EngineError

REPO = "facebook/map-anything-apache"
VIEW_ORDER = ("front", "left", "back", "right")
SIZE = 518  # 37 × 14, o tamanho de entrada do DINOv2 do MapAnything
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)
TRIM_SPACING = 3.0
MAX_POINTS = 400_000  # a Poisson fica lenta acima disso; as fotos dão até 268 mil pontos cada
# câmera do OpenCV (x à direita, y para baixo, z para a cena) → programa (Y para cima, frente em +Z)
OPENCV_TO_ENGINE = np.diag([1.0, -1.0, -1.0])


def prepare_view(img: Image.Image) -> tuple[np.ndarray, np.ndarray]:
    """Foto recortada → (RGB 518×518 sobre branco, máscara do objeto). Completa até um quadrado em volta da
    foto inteira (o enquadramento das fotos de um mesmo objeto continua igual entre elas) e reduz."""
    img = img.convert("RGBA")
    if not (np.asarray(img)[:, :, 3] > 127).any():
        raise EngineError("A foto não tem um objeto recortado. Use outra foto ou ligue a remoção de fundo.")
    side = max(img.size)
    square = Image.new("RGBA", (side, side), (255, 255, 255, 0))
    square.paste(img, ((side - img.width) // 2, (side - img.height) // 2))
    arr = np.asarray(square.resize((SIZE, SIZE), Image.Resampling.LANCZOS)).astype(np.float32) / 255
    alpha = arr[:, :, 3:4]
    rgb = arr[:, :, :3] * alpha + (1 - alpha)
    return (rgb * 255).round().astype(np.uint8), alpha[:, :, 0] > 0.5


VIEW_ANGLES = {"front": 0.0, "left": 90.0, "back": 180.0, "right": 270.0}


def view_pose(view: str) -> np.ndarray:
    """Câmera (câmera → mundo, OpenCV) de cada lado, no mundo da câmera da frente: todas a 1 do centro do
    objeto, na mesma altura, olhando para ele. "left" é a frente girada 90° em torno do alto do objeto (a
    câmera fica do lado direito da foto da frente), como no resto do programa (texture/frames.py)."""
    a = np.radians(VIEW_ANGLES[view])
    rot_y = np.array([[np.cos(a), 0.0, np.sin(a)], [0.0, 1.0, 0.0], [-np.sin(a), 0.0, np.cos(a)]])
    to_center = np.array([0.0, 0.0, 1.0])
    pose = np.eye(4)
    pose[:3, :3] = OPENCV_TO_ENGINE @ rot_y @ OPENCV_TO_ENGINE
    pose[:3, 3] = OPENCV_TO_ENGINE @ (rot_y @ to_center - to_center)
    return pose


def grid_normals(pts: np.ndarray, camera_center: np.ndarray) -> np.ndarray:
    """Normal de cada ponto de uma grade (H, W, 3) pelos vizinhos, virada para a câmera. Sem vizinhança
    (borda degenerada), a normal sai NaN."""
    du = np.gradient(pts, axis=1)
    dv = np.gradient(pts, axis=0)
    n = np.cross(du, dv)
    length = np.linalg.norm(n, axis=-1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        n = n / length
    n[length[..., 0] == 0] = np.nan
    flip = np.einsum("hwc,hwc->hw", n, camera_center - pts) < 0
    n[flip] *= -1
    return n


def opencv_to_engine(points: np.ndarray) -> np.ndarray:
    """Pontos (ou normais) da câmera da frente para o referencial do programa: a direita da foto em +X, o alto
    em +Y e o lado que a câmera vê em +Z (a frente do Hunyuan)."""
    return np.asarray(points, np.float64) @ OPENCV_TO_ENGINE.T


def points_to_mesh(points: np.ndarray, normals: np.ndarray, colors: np.ndarray, depth: int = 9) -> PolyMesh:
    """Superfície fechada pelos pontos (Poisson do MeshLab); cada vértice leva a cor do ponto mais perto."""
    import pymeshlab
    from scipy.spatial import cKDTree

    ms = pymeshlab.MeshSet()
    ms.add_mesh(pymeshlab.Mesh(vertex_matrix=np.asarray(points, np.float64),
                               v_normals_matrix=np.asarray(normals, np.float64)))
    ms.generate_surface_reconstruction_screened_poisson(depth=int(depth), preclean=True)
    out = ms.current_mesh()
    vertices, faces = out.vertex_matrix(), out.face_matrix()
    if len(faces) == 0:
        raise EngineError("Os pontos não formaram uma superfície. Tente fotos com o objeto maior e mais nítido.")
    tree = cKDTree(points)
    dist, nearest = tree.query(vertices)
    # a Poisson fecha o que não foi visto com lâminas que vão até a borda da caixa: corta o que ficou longe
    # dos pontos medidos (mais que TRIM_SPACING vezes o espaço típico entre eles)
    sample = points[np.random.default_rng(0).choice(len(points), min(len(points), 20_000), replace=False)]
    spacing = float(np.median(tree.query(sample, k=2)[0][:, 1]))
    # o passo da grade da Poisson (a caixa dividida em 2^depth) também limita quão perto ela chega dos pontos
    voxel = float(np.linalg.norm(np.ptp(points, axis=0))) / 2 ** int(depth)
    near = dist <= max(TRIM_SPACING * spacing, 1.5 * voxel)
    faces = faces[near[faces].all(axis=1)]
    if len(faces) == 0:
        raise EngineError("Os pontos não formaram uma superfície. Tente fotos com o objeto maior e mais nítido.")
    used = np.unique(faces)
    remap = np.full(len(vertices), -1, np.int64)
    remap[used] = np.arange(len(used))
    vertices, faces, nearest = vertices[used], remap[faces], nearest[used]
    rgba = np.concatenate([colors[nearest], np.full((len(vertices), 1), 255, np.uint8)], axis=1)
    return PolyMesh(vertices=vertices, faces=faces, vertex_colors=rgba)


class MapAnythingEngine(Engine):
    model = None

    def load(self, device, progress):
        if device == "cpu":
            raise EngineError("O MapAnything precisa de placa de vídeo.")
        import torch

        from ..vendor.mapanything.models.mapanything.model import MapAnything

        progress(0.1, "Lendo os pesos do MapAnything")
        path = self.models_dir / REPO
        if not (path / "model.safetensors").exists():
            raise EngineError("Os arquivos do MapAnything não foram baixados. Baixe o modelo no gerenciador.")
        model = MapAnything.from_pretrained(str(path), local_files_only=True)
        self.model = model.to(torch.device("cuda")).eval()
        self.device = device
        progress(1.0, "MapAnything pronto")

    def unload(self):
        self.model = None
        try:
            import torch

            torch.cuda.empty_cache()
        except Exception:  # noqa: BLE001
            pass

    def generate(self, images, params, progress):
        import torch

        if self.model is None:
            raise EngineError("O MapAnything não foi carregado.")
        names = [v for v in VIEW_ORDER if v in images] + [v for v in images if v not in VIEW_ORDER]
        progress(0.05, "Preparando as fotos")
        prepared = [prepare_view(images[name]) for name in names]
        device = torch.device("cpu" if self.device in (None, "cpu") else "cuda")
        # com mais de uma foto, o lado de cada uma (frente, esquerda...) vai junto: sem isso o modelo confunde
        # lados parecidos de objetos lisos ou simétricos (no bule de teste, achou que a direita era a frente)
        known = len(names) > 1 and bool(self.param(params, "known_sides")) and all(n in VIEW_ANGLES for n in names)
        views = []
        for name, (rgb, _) in zip(names, prepared):
            norm = (rgb.astype(np.float32) / 255 - MEAN) / STD
            view = {"img": torch.from_numpy(norm.transpose(2, 0, 1).copy())[None].to(device),
                    "data_norm_type": ["dinov2"]}
            if known:
                view["camera_poses"] = torch.tensor(view_pose(name), dtype=torch.float32)[None].to(device)
                view["is_metric_scale"] = torch.tensor([False], device=device)
            views.append(view)

        progress(0.15, f"Calculando a posição de cada pixel ({len(views)} foto{'s' if len(views) > 1 else ''})")
        with torch.no_grad():
            preds = self.model.infer(views, memory_efficient_inference=True, use_amp=device.type == "cuda",
                                     amp_dtype="bf16", apply_mask=True, mask_edges=True)

        progress(0.6, "Juntando os pontos")
        all_pts, all_normals, all_colors = [], [], []
        for (rgb, alpha), pred in zip(prepared, preds):
            pts = pred["pts3d"][0].float().cpu().numpy().astype(np.float64)
            keep = alpha & pred["mask"][0, ..., 0].bool().cpu().numpy()
            center = pred["camera_poses"][0, :3, 3].float().cpu().numpy().astype(np.float64)
            normals = grid_normals(pts, center)
            keep &= np.isfinite(normals).all(-1) & np.isfinite(pts).all(-1)
            all_pts.append(pts[keep])
            all_normals.append(normals[keep])
            all_colors.append(rgb[keep])
        pts, normals, colors = (np.concatenate(a) for a in (all_pts, all_normals, all_colors))
        if len(pts) < 100:
            raise EngineError("O MapAnything não achou pontos do objeto nas fotos. Use fotos mais nítidas, "
                              "com o objeto grande no quadro.")
        if len(pts) > MAX_POINTS:
            pick = np.random.default_rng(0).choice(len(pts), MAX_POINTS, replace=False)
            pts, normals, colors = pts[pick], normals[pick], colors[pick]

        progress(0.75, "Fechando a superfície")
        mesh = points_to_mesh(opencv_to_engine(pts), opencv_to_engine(normals), colors,
                              depth=int(self.param(params, "detail")))
        self.last_seed = None
        progress(1.0, "Pronto")
        return mesh
