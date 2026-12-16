"""TRELLIS sem os pesos: as peças em PyTorch puro que trocam as extensões CUDA do original
(spconv, flash-attn/xformers e a grade densa do FlexiCubes) e o adaptador."""
from __future__ import annotations

import json

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from PIL import Image

from tesseract3d.engines import catalog
from tesseract3d.engines.base import EngineError
from tesseract3d.engines.trellis_text import TrellisTextEngine, text_flow_checkpoints
from tesseract3d.engines.trellis import (
    TrellisEngine,
    facing_yaw,
    gaussian_colors_at,
    gaussian_fields,
    prepare_image,
    rotation_y,
    sample_flow,
)
from tesseract3d.vendor.trellis.models.structured_latent_vae import SLatGaussianDecoder
from tesseract3d.vendor.trellis.modules import sparse as sp
from tesseract3d.vendor.trellis.modules.sparse.attention import (
    full_attn,
    sparse_scaled_dot_product_attention,
    sparse_windowed_scaled_dot_product_self_attention,
    windowed_attn,
)
from tesseract3d.vendor.trellis.representations.gaussian import Gaussian
from tesseract3d.vendor.trellis.representations.mesh.cube2mesh import MeshExtractResult, SparseFeatures2Mesh
from tesseract3d.vendor.trellis.representations.mesh.utils_cube import cube_corners


def _sparse(res=8, active=60, channels=5, batches=1, seed=0):
    """Tensor esparso aleatório; os lotes repetem posições para pegar mistura entre lotes."""
    g = torch.Generator().manual_seed(seed)
    coords, feats = [], []
    for b in range(batches):
        flat = torch.randperm(res ** 3, generator=g)[:active]
        xyz = torch.stack([flat // (res * res), (flat // res) % res, flat % res], 1)
        coords.append(torch.cat([torch.full((active, 1), b), xyz], 1).int())
        feats.append(torch.randn(active, channels, generator=g))
    return sp.SparseTensor(feats=torch.cat(feats), coords=torch.cat(coords))


@pytest.mark.parametrize("kernel", [3, 1])
def test_sparse_conv_matches_dense_conv_on_the_active_voxels(kernel):
    x = _sparse(batches=2)
    conv = sp.SparseConv3d(5, 7, kernel)
    assert conv.conv.weight.shape == (7, kernel, kernel, kernel, 5)  # o formato dos pesos do spconv
    with torch.no_grad():
        conv.conv.weight.normal_()
        conv.conv.bias.normal_()
        y = conv(x)
    assert torch.equal(y.coords, x.coords)
    c = x.coords.long()
    for b in range(2):
        rows = c[:, 0] == b
        dense = torch.zeros(1, 5, 8, 8, 8)
        dense[0, :, c[rows, 1], c[rows, 2], c[rows, 3]] = x.feats[rows].T
        ref = F.conv3d(dense, conv.conv.weight.permute(0, 4, 1, 2, 3), conv.conv.bias, padding=kernel // 2)
        expected = ref[0, :, c[rows, 1], c[rows, 2], c[rows, 3]].T
        torch.testing.assert_close(y.feats[rows], expected, rtol=1e-4, atol=1e-4)


def _reference_attention(q, k, v):
    """[n, H, C] → atenção completa entre os n elementos."""
    weights = torch.softmax(torch.einsum("nhc,mhc->hnm", q, k) / q.shape[-1] ** 0.5, dim=-1)
    return torch.einsum("hnm,mhc->nhc", weights, v)


@pytest.mark.parametrize("budget", [None, 2_000])
def test_windowed_attention_matches_attention_inside_each_window(monkeypatch, budget):
    if budget is not None:  # força vários pedaços
        monkeypatch.setattr(windowed_attn, "CHUNK_ELEMENTS", budget)
    x = _sparse(res=12, active=150, channels=1, batches=2, seed=1)
    g = torch.Generator().manual_seed(2)
    qkv = x.replace(torch.randn(len(x.feats), 3, 2, 4, generator=g))
    window, shift = 4, 2
    out = sparse_windowed_scaled_dot_product_self_attention(qkv, window, shift_window=(shift,) * 3)
    c = x.coords.long()
    cell = (c[:, 1:] + shift) // window
    key = ((c[:, 0] * 100 + cell[:, 0]) * 100 + cell[:, 1]) * 100 + cell[:, 2]
    expected = torch.empty(len(c), 2, 4)
    for k in key.unique():
        rows = (key == k).nonzero().squeeze(1)
        expected[rows] = _reference_attention(*qkv.feats[rows].unbind(1))
    torch.testing.assert_close(out.feats, expected, rtol=1e-4, atol=1e-5)


def test_full_attention_keeps_each_batch_apart():
    x = _sparse(res=6, active=20, channels=1, batches=2, seed=4)
    g = torch.Generator().manual_seed(5)
    qkv = x.replace(torch.randn(len(x.feats), 3, 2, 4, generator=g))
    context = torch.randn(2, 9, 2, 2, 4, generator=g)  # atenção cruzada com a condição da imagem
    q = x.replace(qkv.feats[:, 0])
    self_out = sparse_scaled_dot_product_attention(qkv)
    cross_out = sparse_scaled_dot_product_attention(q, context)
    for b in range(2):
        rows = x.coords[:, 0] == b
        torch.testing.assert_close(self_out.feats[rows], _reference_attention(*qkv.feats[rows].unbind(1)),
                                   rtol=1e-4, atol=1e-5)
        torch.testing.assert_close(cross_out.feats[rows],
                                   _reference_attention(qkv.feats[rows, 0], *context[b].unbind(1)),
                                   rtol=1e-4, atol=1e-5)
    assert full_attn.__name__.endswith("full_attn")


def _cube_features(res=12, seed=3):
    """Cubos numa casca em volta de uma esfera, com valores por canto parecidos com os do decodificador."""
    g = torch.Generator().manual_seed(seed)
    grid = torch.stack(torch.meshgrid(*[torch.arange(res)] * 3, indexing="ij"), -1).reshape(-1, 3)
    centers = (grid.float() + 0.5) / res - 0.5
    coords = grid[(centers.norm(dim=1) - 0.3).abs() < 1.5 / res]
    corners = (coords[:, None, :] + cube_corners[None].long()).float() / res - 0.5
    n = len(coords)
    sdf = (corners.norm(dim=-1) - 0.3) * res + 0.1 * torch.randn(n, 8, generator=g)
    deform = 0.5 * torch.randn(n, 8 * 3, generator=g)
    weights = 0.5 * torch.randn(n, 21, generator=g)
    color = torch.randn(n, 8 * 6, generator=g)
    feats = torch.cat([sdf, deform, weights, color], 1)
    coords = torch.cat([torch.zeros(n, 1, dtype=torch.long), coords], 1).int()
    return sp.SparseTensor(feats=feats, coords=coords)


def _canonical(mesh: MeshExtractResult):
    vertices = [tuple(v) for v in np.round(mesh.vertices.cpu().numpy().astype(np.float64), 4)]
    colors = {v: c for v, c in zip(vertices, mesh.vertex_attrs.cpu().numpy())}
    faces = []
    for f in mesh.faces.cpu().numpy():
        tri = [vertices[i] for i in f]
        start = tri.index(min(tri))
        faces.append(tuple(tri[start:] + tri[:start]))
    return sorted(faces), colors


def test_mesh_extraction_on_the_occupied_cubes_matches_the_dense_grid():
    feats = _cube_features()
    extractor = SparseFeatures2Mesh(res=12, use_color=True)
    sparse_mesh = extractor(feats)
    dense_mesh = extractor.dense(feats)
    assert sparse_mesh.success and len(sparse_mesh.faces) > 100
    sparse_faces, sparse_colors = _canonical(sparse_mesh)
    dense_faces, dense_colors = _canonical(dense_mesh)
    assert sparse_faces == dense_faces
    for v, color in dense_colors.items():
        np.testing.assert_allclose(sparse_colors[v], color, atol=1e-5)


class _Recorder:
    def __init__(self):
        self.conds = []

    def __call__(self, x, t, cond):
        self.conds.append(int(cond.flatten()[0]))
        return torch.zeros_like(x)


def test_flow_sampler_uses_one_photo_per_step_and_guidance_only_inside_the_interval():
    model = _Recorder()
    conds = [torch.full((1, 2, 3), float(i)) for i in range(3)]
    neg = torch.full((1, 2, 3), -1.0)
    steps_seen = []
    sample_flow(model, torch.zeros(1, 4), conds, neg, steps=5, cfg_strength=7.5, cfg_interval=(0.5, 1.0),
                rescale_t=3.0, on_step=lambda i: steps_seen.append(i))
    t = np.linspace(1, 0, 6)[:-1]
    t = 3.0 * t / (1 + 2.0 * t)  # o tempo reescalado do original
    expected = []
    for i, ti in enumerate(t):
        expected.append(i % 3)
        if 0.5 <= ti <= 1.0:
            expected.append(-1)
    assert model.conds == expected
    assert steps_seen == [0, 1, 2, 3, 4]


def test_flow_sampler_follows_the_euler_step_with_guidance():
    def model(x, t, cond):
        return x * 0 + cond.mean()  # velocidade constante: 1 com a foto, 0 sem
    x0 = torch.zeros(1, 1)
    out = sample_flow(model, x0, [torch.ones(1)], torch.zeros(1), steps=2, cfg_strength=2.0,
                      cfg_interval=(0.5, 1.0), rescale_t=1.0)
    # passo 1 (t=1→0.5, dentro do intervalo): v = (1+2)*1 - 2*0 = 3; passo 2 (t=0.5→0): v = 3 de novo
    torch.testing.assert_close(out, torch.full((1, 1), -3.0))


def _photo(size=(300, 200), box=(100, 50, 180, 150), color=(200, 40, 40)):
    img = Image.new("RGBA", size, (0, 0, 0, 0))
    img.paste(Image.new("RGBA", (box[2] - box[0], box[3] - box[1]), color + (255,)), box[:2])
    return img


def test_prepare_image_centers_the_object_with_a_margin_on_black():
    out = prepare_image(_photo())
    assert out.mode == "RGB" and out.size == (518, 518)
    arr = np.asarray(out).astype(int)
    mask = arr.sum(axis=2) > 60
    rows, cols = np.nonzero(mask.any(axis=1))[0], np.nonzero(mask.any(axis=0))[0]
    # como o original: o lado maior (100 px, medido de 99) vira int(99 * 1.2) = 118 px de quadro
    assert rows[-1] - rows[0] + 1 == pytest.approx(100 * 518 / 118, abs=3)
    assert cols[-1] - cols[0] + 1 == pytest.approx(80 * 518 / 118, abs=3)
    assert (rows[0] + rows[-1]) / 2 == pytest.approx(259, abs=4)
    assert (cols[0] + cols[-1]) / 2 == pytest.approx(259, abs=4)
    assert tuple(arr[0, 0]) == (0, 0, 0)
    assert tuple(arr[259, 259]) == pytest.approx((200, 40, 40), abs=2)


def test_gaussian_colors_follow_the_nearest_opaque_gaussian():
    centers = torch.tensor([[0.0, 0, 0], [1.0, 0, 0], [0.03, 0, 0]])
    colors = torch.tensor([[1.0, 0, 0], [0, 0, 1.0], [0, 1.0, 0]])
    scales = torch.full((3, 3), 0.1)
    rotations = torch.tensor([[1.0, 0, 0, 0]]).expand(3, 4)
    opacities = torch.tensor([1.0, 1.0, 1e-4])  # a verde, quase transparente, não pinta
    points = np.array([[0.05, 0, 0], [0.95, 0, 0], [0.5, 0, 0], [5.0, 5.0, 5.0]])
    out = gaussian_colors_at(points, centers, colors, scales, rotations, opacities, k=3)
    assert out.shape == (4, 3)
    assert out[0] == pytest.approx([1, 0, 0], abs=0.01)
    assert out[1] == pytest.approx([0, 0, 1], abs=0.01)
    assert out[2] == pytest.approx([0.5, 0, 0.5], abs=0.01)  # no meio: metade de cada
    assert out[3] == pytest.approx([0, 0, 1], abs=0.01)  # longe de todas: a mais próxima (a azul, em x = 1)


def test_gaussian_colors_never_leave_zero_to_one():
    # médias de cores 1,0 passam de 1 por arredondamento; o PolyMesh leria a malha toda como 0–255
    g = torch.Generator().manual_seed(0)
    centers = torch.rand(64, 3, generator=g)
    scales = torch.rand(64, 3, generator=g) * 0.2 + 0.05
    rotations = F.normalize(torch.randn(64, 4, generator=g), dim=-1)
    opacities = torch.rand(64, generator=g)
    points = torch.rand(5000, 3, generator=g).numpy()
    out = gaussian_colors_at(points, centers, torch.ones(64, 3), scales, rotations, opacities, k=24)
    assert out.max() <= 1.0 and out.min() >= 0.0


def test_gaussian_colors_follow_the_rotated_shape_of_each_gaussian():
    # a vermelha é comprida no seu x e está girada 30 graus em torno de z (quatérnio w, x, y, z)
    half = np.radians(15)
    point = 0.5 * np.array([np.cos(np.radians(30)), np.sin(np.radians(30)), 0.0])
    centers = torch.tensor([[0.0, 0, 0], [*point[:2], 0.1]], dtype=torch.float32)
    colors = torch.tensor([[1.0, 0, 0], [0, 0, 1.0]])
    scales = torch.tensor([[1.0, 0.05, 0.05], [0.05, 0.05, 0.05]])
    rotations = torch.tensor([[np.cos(half), 0, 0, np.sin(half)], [1.0, 0, 0, 0]], dtype=torch.float32)
    out = gaussian_colors_at(point[None], centers, colors, scales, rotations, torch.ones(2), k=2)
    assert out[0][0] > 0.8  # o ponto está no comprimento da vermelha; a azul está a 2 desvios dele


def test_gaussian_decoder_output_becomes_points_colors_and_opacity():
    n = 4
    rep = {"lr": {"_xyz": 1.0, "_features_dc": 1.0, "_opacity": 1.0, "_scaling": 1.0, "_rotation": 0.1},
           "perturb_offset": True, "voxel_size": 1.5, "num_gaussians": n, "2d_filter_kernel_size": 0.1,
           "3d_filter_kernel_size": 9e-4, "scaling_bias": 4e-3, "opacity_bias": 0.1, "scaling_activation": "softplus"}
    decoder = SLatGaussianDecoder(resolution=8, model_channels=32, latent_channels=8, num_blocks=1, num_heads=2,
                                  attn_mode="swin", window_size=4, representation_config=rep)
    bias = torch.zeros(decoder.out_channels)
    # a ordem do original: posição (n·3), cor (n·3), escala (n·3), rotação (n·4), opacidade (n)
    bias[n * 3:n * 6] = torch.tensor([1.0, -1.0, 0.0]).repeat(n)
    bias[n * 13:n * 14] = 2.0
    with torch.no_grad():
        decoder.out_layer.weight.zero_()
        decoder.out_layer.bias.copy_(bias)
    coords = torch.tensor([[0, 1, 2, 3], [0, 5, 5, 5]]).int()
    gaussian = decoder(sp.SparseTensor(feats=torch.randn(2, 8), coords=coords))[0]
    centers, colors, scales, rotations, opacities = gaussian_fields(gaussian)
    voxel = torch.tensor([[1, 2, 3], [5, 5, 5]]).float().repeat_interleave(n, 0)
    # cada Gaussiana fica a até meio voxel do centro do seu voxel, no quadro [-0,5; 0,5] da malha
    assert centers.shape == (2 * n, 3)
    assert ((centers - ((voxel + 0.5) / 8 - 0.5)).abs() <= 0.5 / 8 + 1e-6).all()
    c0 = 0.28209479177387814  # o termo de grau 0 dos harmônicos esféricos
    torch.testing.assert_close(colors, torch.tensor([0.5 + c0, 0.5 - c0, 0.5]).expand(2 * n, 3))
    torch.testing.assert_close(opacities, torch.sigmoid(torch.tensor(2.0 + np.log(0.1 / 0.9), dtype=torch.float32)).expand(2 * n))
    torch.testing.assert_close(rotations, torch.tensor([1.0, 0, 0, 0]).expand(2 * n, 4))
    # escala bruta 0: softplus(inversa(4e-3)) = 4e-3, somado ao filtro 3D de 9e-4
    torch.testing.assert_close(scales, torch.full((2 * n, 3), float(np.hypot(4e-3, 9e-4))))


def _box(extents, face_colors):
    """Caixa com vértices próprios em cada face, para cada face ter a sua cor (face_colors: "+x" → rgb)."""
    half = np.asarray(extents, dtype=float) / 2
    verts, faces, colors = [], [], []
    for axis in range(3):
        for sign in (1, -1):
            u, w = [a for a in range(3) if a != axis]
            base = len(verts)
            for du, dw in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
                p = np.zeros(3)
                p[axis], p[u], p[w] = sign, du, dw
                verts.append(p * half)
                colors.append(face_colors.get(("+" if sign > 0 else "-") + "xyz"[axis], (0.5, 0.5, 0.5)))
            faces += [[base, base + 1, base + 2], [base, base + 2, base + 3]]
    return np.array(verts), np.array(faces), np.array(colors, dtype=float)


def _flat_photo(width, height, color, size=200, opaque_background=False):
    img = Image.new("RGBA", (size, size), (255, 255, 255, 255 if opaque_background else 0))
    left, top = (size - width) // 2, (size - height) // 2
    img.paste(Image.new("RGBA", (width, height), tuple(int(c * 255) for c in color) + (255,)), (left, top))
    return img


def test_facing_yaw_turns_the_photographed_side_to_the_front():
    # cubo: a face +X vermelha, a −X azul (a de trás dela), o resto cinza; a foto mostra a vermelha
    verts, faces, colors = _box((1, 1, 1), {"+x": (1, 0, 0), "-x": (0, 0, 1)})
    yaw = facing_yaw(verts, faces, colors, _flat_photo(100, 100, (1, 0, 0)))
    assert rotation_y(yaw) @ np.array([1.0, 0, 0]) == pytest.approx([0, 0, 1], abs=0.2)


def test_facing_yaw_matches_the_silhouette_when_the_colors_are_the_same():
    # placa larga em X e fina em Z: a foto larga só bate de frente ou de costas
    verts, faces, colors = _box((3, 1, 0.2), {})
    yaw = facing_yaw(verts, faces, colors, _flat_photo(150, 50, (0.5, 0.5, 0.5)))
    assert abs((rotation_y(yaw) @ np.array([0, 0, 1.0]))[2]) > 0.9


def test_facing_yaw_keeps_the_model_when_the_photo_has_no_cutout():
    verts, faces, colors = _box((1, 1, 1), {"+x": (1, 0, 0)})
    assert facing_yaw(verts, faces, colors, _flat_photo(100, 100, (1, 0, 0), opaque_background=True)) == 0.0


def _photo_index(cond):
    """A foto i sai do falso DINO com o canal i em destaque; a condição negativa é zero."""
    return -1 if float(cond.abs().max()) == 0 else int(cond[0, 0].argmax())


class _Placed:
    """Registra onde o modelo está (o motor o leva com .to()) e quais modelos grandes estavam na placa
    a cada chamada. Nos testes a "placa" é a CPU (torch_device) e o lugar de espera é "parked"."""

    where = "parked"
    peers: dict = {}

    def to(self, device):
        self.where = device
        return self

    def _record(self):
        self.seen_on_card = getattr(self, "seen_on_card", [])
        self.seen_on_card.append(sorted(k for k in BIG_MODELS if k in self.peers and self.peers[k].where == "cpu"))


BIG_MODELS = ("dino", "ss_flow", "slat_flow")


class _FakeDino(_Placed):
    def __init__(self):
        self.batches, self.red_first = [], []

    def __call__(self, pixel_values, output_hidden_states=False):
        self._record()
        self.batches.append(tuple(pixel_values.shape))
        self.red_first = (pixel_values[:, 0, 259, 259] > pixel_values[:, 2, 259, 259]).tolist()
        n = pixel_values.shape[0]
        hidden = torch.zeros(n, 6, 4)
        for i in range(n):
            hidden[i, :, i % 4] = 1.0

        class Out:
            hidden_states = (hidden * 0, hidden)
        return Out()


class _FakeStructureFlow(_Recorder, _Placed):
    resolution, in_channels = 4, 8

    def __call__(self, x, t, cond):
        self._record()
        self.conds.append(_photo_index(cond))
        return torch.zeros_like(x)


class _FakeStructureDecoder:
    def __call__(self, z):
        occupancy = -torch.ones(1, 1, 8, 8, 8)
        occupancy[0, 0, 2:6, 2:6, 2:6] = 1
        return occupancy


class _FakeLatentFlow(_FakeStructureFlow):
    def __call__(self, x, t, cond):
        self._record()
        self.conds.append(_photo_index(cond))
        return x.replace(torch.zeros_like(x.feats))


class _FakeMeshDecoder(_Placed):
    def __init__(self):
        self.voxels = None

    def __call__(self, slat):
        self._record()
        self.voxels = len(slat.feats)
        # uma caixa alta em Z (o TRELLIS é Z para cima), vermelha
        corners = torch.tensor([[x, y, z] for x in (-0.1, 0.1) for y in (-0.2, 0.2) for z in (-0.4, 0.4)])
        faces = torch.tensor([[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1],
                              [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]])
        colors = torch.tensor([[0.0, 1.0, 0.0, 0.5, 0.5, 0.5]]).expand(8, 6)  # verde: a cor da malha não é usada
        return [MeshExtractResult(vertices=corners, faces=faces, vertex_attrs=colors, res=256)]


class _FakeGaussianDecoder:
    """Uma Gaussiana vermelha, grande e opaca no centro."""

    def __init__(self):
        self.voxels = None

    def __call__(self, slat):
        self.voxels = len(slat.feats)
        g = Gaussian(aabb=[-0.5, -0.5, -0.5, 1.0, 1.0, 1.0], scaling_bias=1.0, scaling_activation="exp")
        c0 = 0.28209479177387814
        g._xyz = torch.full((1, 3), 0.5)
        g._features_dc = torch.tensor([[[0.5 / c0, -0.5 / c0, -0.5 / c0]]])
        g._scaling = torch.zeros(1, 3)
        g._rotation = torch.zeros(1, 4)
        g._opacity = torch.full((1, 1), 10.0)
        return [g]


@pytest.fixture
def trellis(tmp_path):
    engine = TrellisEngine(catalog.get_engine_info("trellis"), tmp_path)
    engine.models = {
        "dino": _FakeDino(), "ss_flow": _FakeStructureFlow(), "ss_decoder": _FakeStructureDecoder(),
        "slat_flow": _FakeLatentFlow(), "slat_decoder": _FakeMeshDecoder(), "gs_decoder": _FakeGaussianDecoder(),
    }
    for model in engine.models.values():
        model.peers = engine.models
    engine.device, engine.torch_device, engine.park_device = "gpu", "cpu", "parked"
    return engine


def test_trellis_alternates_the_photos_and_returns_a_colored_mesh_with_y_up(trellis):
    # a foto da frente tem o contorno da caixa falsa vista de +Z (0,2 de largura por 0,8 de altura)
    images = {view: _photo(box=(100, 50, 125, 150)) for view in ("front", "left", "back", "right")}
    stages = []
    mesh = trellis.generate(images, {"steps": 3, "seed": 11}, lambda f, m: stages.append(m))
    assert trellis.models["dino"].batches == [(4, 3, 518, 518)]
    # 3 passos, todos dentro do intervalo de guia: foto do passo e depois a condição negativa
    assert trellis.models["ss_flow"].conds == [0, -1, 1, -1, 2, -1]
    assert trellis.models["slat_flow"].conds == [0, -1, 1, -1, 2, -1]
    assert trellis.models["slat_decoder"].voxels == 4 ** 3
    assert trellis.models["gs_decoder"].voxels == 4 ** 3
    assert trellis.last_seed == 11
    assert np.ptp(mesh.vertices, axis=0) == pytest.approx([0.2, 0.8, 0.4])  # Z do TRELLIS virou Y
    # a cor vem das Gaussianas (vermelha), não do decodificador de malha (verde)
    assert mesh.vertex_colors is not None and tuple(mesh.vertex_colors[0]) == (255, 0, 0, 255)
    assert "Passo 3 de 3" in " ".join(stages)


def test_trellis_takes_each_big_model_to_the_card_only_during_its_own_stage(trellis):
    # DINO e os dois fluxos (3,4 GB dos 3,8 GB) esperam na memória do PC e vão à placa um de cada vez
    trellis.generate({"front": _photo(box=(100, 50, 125, 150))}, {"steps": 2, "seed": 5}, lambda f, m: None)
    for key in BIG_MODELS:
        assert {tuple(seen) for seen in trellis.models[key].seen_on_card} == {(key,)}
        assert trellis.models[key].where == "parked"
    assert trellis.models["slat_decoder"].seen_on_card == [[]]


def test_trellis_order_of_photos_starts_at_the_front(trellis):
    images = {"back": _photo(color=(0, 0, 200)), "front": _photo(color=(200, 0, 0))}
    trellis.generate(images, {"steps": 2, "seed": 1}, lambda f, m: None)
    assert trellis.models["dino"].batches == [(2, 3, 518, 518)]
    assert trellis.models["dino"].red_first == [True, False]  # a frente (vermelha) vem primeiro
    assert trellis.models["ss_flow"].conds == [0, -1, 1, -1]


class _FakeTokenizer:
    def __init__(self):
        self.calls = []

    def __call__(self, texts, max_length, padding, truncation, return_tensors):
        self.calls.append((list(texts), max_length, padding, truncation, return_tensors))
        ids = torch.zeros(len(texts), max_length, dtype=torch.long)
        for i, text in enumerate(texts):
            ids[i, 0] = len(text) + 1  # o texto vazio também tem marca: a condição negativa não é zero
        return {"input_ids": ids}


class _FakeClip:
    def __call__(self, input_ids):
        hidden = torch.zeros(input_ids.shape[0], input_ids.shape[1], 4)
        hidden[:, :, 0] = input_ids[:, :1].float()

        class Out:
            last_hidden_state = hidden
        return Out()


def _text_mark(cond):
    return int(cond[0, 0, 0])


class _FakeTextStructureFlow(_FakeStructureFlow):
    def __call__(self, x, t, cond):
        self._record()
        self.conds.append(_text_mark(cond))
        return torch.zeros_like(x)


class _FakeTextLatentFlow(_FakeStructureFlow):
    def __call__(self, x, t, cond):
        self._record()
        self.conds.append(_text_mark(cond))
        return x.replace(torch.zeros_like(x.feats))


@pytest.fixture
def trellis_text(tmp_path):
    engine = TrellisTextEngine(catalog.get_engine_info("trellis-text-xl"), tmp_path)
    engine.models = {
        "tokenizer": _FakeTokenizer(), "clip": _FakeClip(), "ss_flow": _FakeTextStructureFlow(),
        "ss_decoder": _FakeStructureDecoder(), "slat_flow": _FakeTextLatentFlow(),
        "slat_decoder": _FakeMeshDecoder(), "gs_decoder": _FakeGaussianDecoder(),
    }
    for model in engine.models.values():
        model.peers = engine.models
    engine.device, engine.torch_device, engine.park_device = "gpu", "cpu", "parked"
    return engine


def test_trellis_text_guides_both_stages_with_the_description_against_the_empty_text(trellis_text):
    stages = []
    mesh = trellis_text.generate_from_text("a red chair", {"steps": 3, "seed": 2}, lambda f, m: stages.append(m))
    calls = trellis_text.models["tokenizer"].calls
    # o CLIP lê como no original: 77 tokens, completando e cortando; a negativa é o texto vazio
    assert sorted(text for call in calls for text in call[0]) == ["", "a red chair"]
    assert {call[1:] for call in calls} == {(77, "max_length", True, "pt")}
    # 3 passos em t = 1; 0,857 e 0,6: o primeiro fica fora do intervalo de guia do texto (0,5 a 0,95)
    assert trellis_text.models["ss_flow"].conds == [12, 12, 1, 12, 1]
    assert trellis_text.models["slat_flow"].conds == [12, 12, 1, 12, 1]
    for key in ("ss_flow", "slat_flow"):
        assert {tuple(seen) for seen in trellis_text.models[key].seen_on_card} == {(key,)}
        assert trellis_text.models[key].where == "parked"
    assert np.ptp(mesh.vertices, axis=0) == pytest.approx([0.2, 0.8, 0.4])  # Z do TRELLIS virou Y
    assert tuple(mesh.vertex_colors[0]) == (255, 0, 0, 255)  # a cor vem das Gaussianas
    assert trellis_text.last_seed == 2
    assert "Passo 3 de 3" in " ".join(stages)


def test_trellis_text_reads_its_two_flows_from_pipeline_json(tmp_path):
    data = {"args": {"models": {
        "sparse_structure_flow_model": "ckpts/ss_flow_txt_dit_XL_16l8_fp16",
        "slat_flow_model": "ckpts/slat_flow_txt_dit_XL_64l8p2_fp16",
        "slat_decoder_mesh": "JeffreyXiang/TRELLIS-image-large/ckpts/slat_dec_mesh_swin8_B_64l8m256c_fp16",
    }}}
    path = tmp_path / "pipeline.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    assert text_flow_checkpoints(path) == {"ss_flow": "ckpts/ss_flow_txt_dit_XL_16l8_fp16",
                                           "slat_flow": "ckpts/slat_flow_txt_dit_XL_64l8p2_fp16"}
    for bad in ("../../segredo", "C:/x", "ckpts/../../x", "", None):
        data["args"]["models"]["slat_flow_model"] = bad
        path.write_text(json.dumps(data), encoding="utf-8")
        with pytest.raises(EngineError):
            text_flow_checkpoints(path)
