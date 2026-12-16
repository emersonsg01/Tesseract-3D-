"""TRELLIS.2 sem os pesos: as peças em PyTorch puro que o BLIP-3D usa no lugar das extensões do original
(FlexGEMM, o-voxel e flash-attn): convolução esparsa, canal para espaço, a malha da grade dual flexível,
a cor tirada dos voxels, os fluxos com RoPE e o amostrador de Euler com guia."""
from __future__ import annotations

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from tesseract3d.vendor.trellis.modules.sparse import SparseTensor
from tesseract3d.vendor.trellis2 import decoders, flows
from tesseract3d.vendor.trellis2.mesh import flexible_dual_grid_to_mesh, sample_voxel_attrs


def _voxels(res=6, active=40, channels=5, seed=0):
    g = torch.Generator().manual_seed(seed)
    flat = torch.randperm(res ** 3, generator=g)[:active]
    xyz = torch.stack([flat // (res * res), (flat // res) % res, flat % res], 1)
    coords = torch.cat([torch.zeros(active, 1, dtype=torch.long), xyz], 1).int()
    return SparseTensor(feats=torch.randn(active, channels, generator=g), coords=coords)


def test_sparse_conv_keeps_the_weight_on_the_module_and_matches_dense_conv():
    x = _voxels()
    conv = decoders.SparseConv3d(5, 7, 3)
    # os nomes e o formato do TRELLIS.2 (FlexGEMM): weight [saída, x, y, z, entrada], direto no módulo
    assert conv.weight.shape == (7, 3, 3, 3, 5) and conv.bias.shape == (7,)
    with torch.no_grad():
        conv.weight.normal_()
        conv.bias.normal_()
        y = conv(x)
    c = x.coords.long()
    dense = torch.zeros(1, 5, 6, 6, 6)
    dense[0, :, c[:, 1], c[:, 2], c[:, 3]] = x.feats.T
    ref = F.conv3d(dense, conv.weight.detach().permute(0, 4, 1, 2, 3), conv.bias.detach(), padding=1)
    assert torch.equal(y.coords, x.coords)
    assert torch.allclose(y.feats, ref[0, :, c[:, 1], c[:, 2], c[:, 3]].T, atol=1e-4)


def test_channel_to_space_sends_each_channel_group_to_its_marked_child_in_order():
    coords = torch.tensor([[0, 1, 2, 3], [0, 4, 0, 1]], dtype=torch.int32)
    feats = torch.arange(32, dtype=torch.float32).reshape(2, 16)  # 8 grupos de 2 canais por voxel
    marked = torch.zeros(2, 8, dtype=torch.bool)
    marked[0, [0, 3, 5]] = True
    marked[1, 7] = True
    out = decoders.channel_to_space(SparseTensor(feats=feats, coords=coords), marked)
    # o filho s fica em 2·pai + (s % 2, s // 2 % 2, s // 4 % 2), na ordem dos pais e depois de s
    assert out.coords.tolist() == [[0, 2, 4, 6], [0, 3, 5, 6], [0, 3, 4, 7], [0, 9, 1, 3]]
    assert out.feats.tolist() == [[0, 1], [6, 7], [10, 11], [30, 31]]


def test_decoder_keeps_the_original_names_and_runs_the_last_layers_in_float32():
    dec = decoders.SparseUnetVaeDecoder(
        out_channels=6, model_channels=[32, 16, 8], latent_channels=4, num_blocks=[1, 1, 0],
        block_type=["SparseConvNeXtBlock3d"] * 3, up_block_type=["SparseResBlockC2S3d"] * 2,
        block_args=[{}, {}, {}], use_fp16=True)
    names = set(dec.state_dict())
    assert {"from_latent.weight", "output_layer.weight", "blocks.0.0.conv.weight", "blocks.0.0.norm.weight",
            "blocks.0.0.mlp.0.weight", "blocks.0.0.mlp.2.weight", "blocks.0.1.conv1.weight",
            "blocks.0.1.conv2.weight", "blocks.0.1.norm1.weight", "blocks.0.1.to_subdiv.weight"} <= names
    assert dec.blocks[0][0].conv.weight.dtype == torch.float16
    assert dec.blocks[0][1].to_subdiv.weight.dtype == torch.float16
    assert dec.blocks[0][0].norm.weight.dtype == torch.float32
    assert dec.from_latent.weight.dtype == torch.float32 and dec.output_layer.weight.dtype == torch.float32


def test_texture_decoder_follows_the_subdivision_of_the_shape_decoder():
    torch.manual_seed(0)
    args = dict(model_channels=[16, 8, 8], latent_channels=4, num_blocks=[1, 1, 0],
                block_type=["SparseConvNeXtBlock3d"] * 3, up_block_type=["SparseResBlockC2S3d"] * 2,
                block_args=[{}, {}, {}])
    shape = decoders.FlexiDualGridVaeDecoder(resolution=16, **args)
    tex = decoders.SparseUnetVaeDecoder(out_channels=6, pred_subdiv=False, **args)
    assert not any(k.endswith("to_subdiv.weight") for k in tex.state_dict())
    x = _voxels(res=4, active=10, channels=4)
    h, subs = shape(x, return_subs=True)
    assert [s.shape[1] for s in subs] == [8, 8]
    attrs = tex(x.replace(torch.randn(10, 4)), guide_subs=subs)
    assert torch.equal(attrs.coords, h.coords)  # os mesmos voxels nos dois, na mesma ordem
    assert h.feats.shape[1] == 7 and attrs.feats.shape[1] == 6
    assert h.feats.dtype == torch.float32


def _sphere_dual_grid(res=16, radius=5.3, hollow=0.0):
    """A grade dual de uma esfera (oca por dentro até o raio hollow): os voxels com cantos dentro e fora, o
    vértice no centro de cada um e as arestas que a superfície cruza (a de cada eixo é a do canto (+1, +1) do
    voxel nos outros dois eixos)."""
    lin = torch.arange(res + 1, dtype=torch.float32)
    corners = torch.stack(torch.meshgrid(lin, lin, lin, indexing="ij"), -1)
    distance = (corners - res / 2).norm(dim=-1)
    inside = (distance < radius) & (distance > hollow) if hollow else distance < radius
    cube = torch.stack([inside[i:i + res, j:j + res, k:k + res] for i in (0, 1) for j in (0, 1) for k in (0, 1)], -1)
    coords = torch.argwhere(cube.any(-1) & ~cube.all(-1))
    i, j, k = coords.unbind(1)
    end = inside[i + 1, j + 1, k + 1]
    flags = torch.stack([inside[i, j + 1, k + 1] != end, inside[i + 1, j, k + 1] != end,
                         inside[i + 1, j + 1, k] != end], 1)
    return coords.int(), flags


def test_dual_grid_mesh_of_a_sphere_is_closed_and_lies_on_the_sphere():
    import trimesh

    res, radius = 16, 5.3
    coords, flags = _sphere_dual_grid(res, radius)
    vertices, faces = flexible_dual_grid_to_mesh(coords, torch.full((len(coords), 3), 0.5), flags,
                                                 torch.ones(len(coords), 1), grid_size=res)
    assert len(faces) == 2 * int(flags.sum())  # cada aresta cruzada vira um quadrado
    assert trimesh.Trimesh(vertices.numpy(), faces.numpy(), process=False).is_watertight
    distance = vertices.norm(dim=1)
    assert float((distance - radius / res).abs().max()) < 0.9 / res
    # o original deixa a orientação para a limpeza: cada eixo sai com um sentido fixo
    assert not trimesh.Trimesh(vertices.numpy(), faces.numpy(), process=False).is_winding_consistent
    _, oriented = flexible_dual_grid_to_mesh(coords, torch.full((len(coords), 3), 0.5), flags,
                                             torch.ones(len(coords), 1), grid_size=res, orient=True)
    mesh = trimesh.Trimesh(vertices.numpy(), oriented.numpy(), process=False)
    assert mesh.is_winding_consistent and mesh.volume > 0
    assert sorted(map(sorted, oriented.tolist())) == sorted(map(sorted, faces.tolist()))  # os mesmos triângulos


def test_oriented_dual_grid_mesh_of_a_hollow_sphere_faces_out_outside_and_into_the_hole_inside():
    import trimesh

    res, radius, hollow = 20, 7.3, 3.6
    coords, flags = _sphere_dual_grid(res, radius, hollow)
    vertices, faces = flexible_dual_grid_to_mesh(coords, torch.full((len(coords), 3), 0.5), flags,
                                                 torch.ones(len(coords), 1), grid_size=res, orient=True)
    mesh = trimesh.Trimesh(vertices.numpy(), faces.numpy(), process=False)
    assert mesh.is_winding_consistent
    assert len(mesh.split(only_watertight=False)) == 2
    # o volume é o da casca: o de fora menos o buraco
    assert mesh.volume == pytest.approx(4 / 3 * np.pi * (radius ** 3 - hollow ** 3) / res ** 3, rel=0.15)
    centers = mesh.triangles_center
    outward = (mesh.face_normals * centers).sum(1) > 0
    inner = np.linalg.norm(centers, axis=1) < (radius + hollow) / 2 / res
    assert outward[~inner].all() and not outward[inner].any()


def test_each_quad_is_split_on_the_diagonal_with_the_larger_weight_product():
    # os quatro voxels em volta da aresta de x do primeiro, na ordem de edge_neighbor_voxel_offset
    coords = torch.tensor([[0, 0, 0], [0, 0, 1], [0, 1, 1], [0, 1, 0]], dtype=torch.int32)
    flags = torch.zeros(4, 3, dtype=torch.bool)
    flags[0, 0] = True
    dual = torch.full((4, 3), 0.5)
    vertices, faces = flexible_dual_grid_to_mesh(coords, dual, flags, torch.tensor([[2.0], [1.0], [2.0], [1.0]]),
                                                 grid_size=4)
    assert faces.tolist() == [[0, 1, 2], [0, 2, 3]]
    _, faces = flexible_dual_grid_to_mesh(coords, dual, flags, torch.tensor([[1.0], [2.0], [1.0], [2.0]]),
                                          grid_size=4)
    assert faces.tolist() == [[0, 1, 3], [3, 1, 2]]
    # vértice = (voxel + deslocamento) · tamanho do voxel + canto da caixa [-0,5, 0,5]
    assert vertices[2].tolist() == pytest.approx([-0.375, -0.125, -0.125])
    # sem um dos quatro vizinhos, não há quadrado
    _, faces = flexible_dual_grid_to_mesh(coords[:3], dual[:3], flags[:3], torch.ones(3, 1), grid_size=4)
    assert faces.shape == (0, 3)


def test_voxel_attributes_are_trilinear_between_voxel_centers_and_skip_empty_voxels():
    coords = torch.tensor([[1, 1, 1], [2, 1, 1]], dtype=torch.int32)
    attrs = torch.tensor([[0.0, 0.2, 0.4], [1.0, 0.2, 0.4]])
    # grade 4 em [-0,5, 0,5]: o centro do voxel (1, 1, 1) fica em -0,125 e o de (2, 1, 1), em 0,125
    points = torch.tensor([[-0.125, -0.125, -0.125], [0.0, -0.125, -0.125], [0.0625, -0.1, -0.15]])
    out = sample_voxel_attrs(coords, attrs, points, grid_size=4)
    assert out[:, 0].tolist() == pytest.approx([0.0, 0.5, 0.75])
    assert out[:, 1:].flatten().tolist() == pytest.approx([0.2, 0.4] * 3)  # os vizinhos vazios não puxam para zero
    far = sample_voxel_attrs(coords, attrs, torch.tensor([[0.4, 0.4, 0.4]]), grid_size=4)
    assert far.tolist() == [[0.0, 0.0, 0.0]]


def test_rope_scores_depend_only_on_the_offset_between_positions():
    torch.manual_seed(0)
    q, k = torch.randn(1, 1, 2, 16), torch.randn(1, 1, 2, 16)

    def score(p, r):
        phases = flows.rope_phases(torch.tensor([p, r]), head_dim=16)
        assert phases.shape == (2, 8)  # 3 eixos × 2 frequências e mais 2 sem giro
        return float((flows.apply_rope(q, phases[:1]) * flows.apply_rope(k, phases[1:])).sum())

    base = score([1, 2, 3], [4, 0, 7])
    assert score([6, 5, 4], [9, 3, 8]) == pytest.approx(base, rel=1e-4)
    assert score([1, 2, 3], [4, 1, 7]) != pytest.approx(base, rel=1e-4)


FLOW_ARGS = dict(in_channels=4, model_channels=48, cond_channels=16, out_channels=4, num_blocks=2, num_heads=2,
                 mlp_ratio=2.0, pe_mode="rope", share_mod=True, qk_rms_norm=True, qk_rms_norm_cross=True)


def test_flow_blocks_run_in_bfloat16_and_the_norms_in_float32():
    model = flows.SLatFlowModel(resolution=8, dtype="bfloat16", **FLOW_ARGS)
    block = model.blocks[0]
    for linear in (block.self_attn.to_qkv, block.cross_attn.to_kv, block.mlp.mlp[0]):
        assert linear.weight.dtype == torch.bfloat16
    for param in (block.norm2.weight, block.self_attn.q_rms_norm.gamma, block.modulation,
                  model.input_layer.weight, model.adaLN_modulation[1].weight):
        assert param.dtype == torch.float32


def test_sparse_flow_over_every_cell_matches_the_dense_flow():
    torch.manual_seed(0)
    dense = flows.SparseStructureFlowModel(resolution=4, **FLOW_ARGS)
    sparse = flows.SLatFlowModel(resolution=4, **FLOW_ARGS)
    with torch.no_grad():
        for p in dense.parameters():
            p.normal_(0, 0.2)
    sparse.load_state_dict({k: v for k, v in dense.state_dict().items() if k != "rope_phases"})
    x = torch.randn(1, 4, 4, 4, 4)
    t, cond = torch.tensor([500.0]), torch.randn(1, 3, 16)
    cells = torch.stack(torch.meshgrid(*[torch.arange(4)] * 3, indexing="ij"), -1).reshape(-1, 3)
    tokens = SparseTensor(feats=x.reshape(4, -1).T.contiguous(),
                          coords=torch.cat([torch.zeros(64, 1, dtype=torch.long), cells], 1).int())
    with torch.no_grad():
        out = dense(x, t, cond)
        assert torch.allclose(sparse(tokens, t, cond).feats, out.reshape(4, -1).T, atol=1e-5)
    assert float(out.abs().mean()) > 0.01


def test_flow_loads_its_weights_in_the_types_of_the_original(tmp_path):
    torch.manual_seed(0)
    model = flows.SparseStructureFlowModel(resolution=4, dtype="bfloat16", **FLOW_ARGS)
    state = {k: v.to(torch.bfloat16) if not v.is_complex() else v for k, v in model.state_dict().items()}
    del state["rope_phases"]  # os arquivos do TRELLIS.2 não trazem a tabela; o BLIP-3D traz
    loaded = flows.load_flow({"name": "SparseStructureFlowModel", "args": dict(resolution=4, dtype="bfloat16", **FLOW_ARGS)},
                             state)
    assert loaded.blocks[0].self_attn.to_qkv.weight.dtype == torch.bfloat16
    assert loaded.blocks[0].norm2.weight.dtype == torch.float32
    assert torch.equal(loaded.rope_phases, model.rope_phases)
    with pytest.raises(KeyError):
        flows.load_flow({"name": "SLatFlowModel", "args": dict(resolution=4, **FLOW_ARGS)}, {"x": torch.zeros(1)})


class _LinearVelocity:
    """v = a·x + b·(marca da condição): o resultado do passo de Euler dá para conferir à mão."""

    def __init__(self):
        self.calls = []

    def __call__(self, x, t, cond):
        self.calls.append((round(float(t[0]) / 1000, 4), float(cond)))
        return 0.5 * x + cond


def test_guided_sampler_follows_euler_and_guides_only_inside_the_interval():
    model = _LinearVelocity()
    x0 = torch.tensor([[1.0, -1.0, 3.0]])
    out = flows.sample_guided(model, x0.clone(), torch.tensor(1.0), torch.tensor(0.0), steps=2, cfg=3.0,
                              rescale=0.0, interval=(0.6, 1.0), rescale_t=1.0)
    # t = 1 (com guia) e t = 0,5 (fora do intervalo: só a condição)
    assert model.calls == [(1.0, 1.0), (1.0, 0.0), (0.5, 1.0)]
    x = x0 - 0.5 * (3.0 * (0.5 * x0 + 1.0) - 2.0 * (0.5 * x0))
    x = x - 0.5 * (0.5 * x + 1.0)
    assert torch.allclose(out, x)


def test_guided_sampler_rescale_brings_the_guided_prediction_back_to_the_spread_of_the_positive():
    model = _LinearVelocity()
    x = torch.tensor([[1.0, -1.0, 3.0, 0.5]])
    t, sigma = 1.0, 1e-5
    v_pos, v_neg = 0.5 * x + 1.0, 0.5 * x
    pred = 3.0 * v_pos - 2.0 * v_neg
    x0_pos = (1 - sigma) * x - (sigma + (1 - sigma) * t) * v_pos
    x0_cfg = (1 - sigma) * x - (sigma + (1 - sigma) * t) * pred
    x0 = 0.7 * x0_cfg * (x0_pos.std(unbiased=False) / x0_cfg.std(unbiased=False)) + 0.3 * x0_cfg
    expected = x - 1.0 * ((1 - sigma) * x - x0) / (sigma + (1 - sigma) * t)
    out = flows.sample_guided(model, x.clone(), torch.tensor(1.0), torch.tensor(0.0), steps=1, cfg=3.0,
                              rescale=0.7, interval=(0.0, 1.0), rescale_t=1.0)
    assert torch.allclose(out, expected, atol=1e-5)


def test_oriented_dual_grid_mesh_faces_out_where_a_line_lost_a_crossing():
    # a rede às vezes não marca uma aresta cruzada: a linha fica com um número ímpar de cruzamentos, e só a
    # contagem nela não diz para que lado virar o que sobrou
    res, radius = 16, 5.3
    coords, flags = _sphere_dual_grid(res, radius)
    near_pole = (coords[:, 0] < res / 2) & ((coords[:, 1:] + 1 - res / 2).abs() <= 1).all(1)
    flags[near_pole, 0] = False  # um buraco no polo -x, nas arestas do eixo x
    vertices, faces = flexible_dual_grid_to_mesh(coords, torch.full((len(coords), 3), 0.5), flags,
                                                 torch.ones(len(coords), 1), grid_size=res, orient=True)
    triangles = vertices[faces]
    normals = torch.linalg.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    assert int(near_pole.sum()) > 0
    assert ((normals * triangles.mean(1)).sum(1) > 0).all()
