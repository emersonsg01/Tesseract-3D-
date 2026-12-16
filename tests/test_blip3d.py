"""BLIP-3D (Salesforce, CC BY-NC 4.0) sem os pesos: o texto lido pelo Qwen3-VL, o conector, os nomes dos
pesos, as predefinições do texto e o motor com modelos falsos."""
from __future__ import annotations

import json
import re
import types

import numpy as np
import pytest
import torch
from PIL import Image
from safetensors.torch import save_file

from tesseract3d.engines import catalog
from tesseract3d.engines.base import EngineError
from tesseract3d.engines.blip3d import Blip3dTextEngine, latent_stats
from tesseract3d.vendor.blip3d.checkpoint import FLOW_CONFIGS, read_tower
from tesseract3d.vendor.blip3d.connector import Connector, cond_uncond
from tesseract3d.vendor.blip3d.presets import TEXT_SHAPE, TEXT_SS, TEXT_TEX, StageParams, text_preset
from tesseract3d.vendor.blip3d.prompts import encode_text, text_prompt
from tesseract3d.vendor.trellis.modules.sparse import SparseTensor
from tesseract3d.vendor.trellis2.flows import load_flow

SPECIAL = {"<|im_start|>": 1, "<|im_end|>": 2, "<|vision_start|>": 3, "<|vision_end|>": 4, "<think>": 5,
           "</think>": 6}
WORDS = {"user": 7, "assistant": 8, "\n": 9}
_TOKEN = re.compile(r"<\|[a-z_]+\|>|</?think>|\n|[^\s<]+")


def _ids(text: str) -> list[int]:
    """Um tokenizador de brinquedo: marcas especiais, papéis e quebras com número fixo; palavra, 100 + tamanho."""
    return [SPECIAL.get(tok) or WORDS.get(tok) or 100 + len(tok) for tok in _TOKEN.findall(text)]


class _FakeTokenizer:
    def convert_tokens_to_ids(self, token):
        return SPECIAL.get(token)

    def __call__(self, text, add_special_tokens=True):
        return types.SimpleNamespace(input_ids=_ids(text))


class _FakeProcessor:
    """Como o modelo de conversa do Qwen: o papel, o texto e o começo da resposta."""

    def __init__(self):
        self.tokenizer = _FakeTokenizer()
        self.chats = []

    def apply_chat_template(self, messages, tokenize, add_generation_prompt):
        self.chats.append((messages, tokenize, add_generation_prompt))
        (message,) = messages
        return f"<|im_start|>{message['role']}\n{message['content']}<|im_end|>\n<|im_start|>assistant\n"

    def __call__(self, text, return_tensors):
        assert return_tensors == "pt"
        return {"input_ids": torch.tensor([_ids(t) for t in text])}


BIG = ("qwen", "ss_flow", "shape_flow", "tex_flow")


class _Placed:
    """Registra onde o modelo está e quais modelos grandes estavam na placa a cada chamada. Nos testes a
    "placa" é a CPU (torch_device) e o lugar de espera é "parked"."""

    where = "parked"
    peers: dict = {}

    def to(self, device):
        self.where = device
        return self

    def _record(self):
        self.seen_on_card = getattr(self, "seen_on_card", [])
        self.seen_on_card.append(sorted(k for k in BIG if k in self.peers and self.peers[k].where == "cpu"))


class _FakeQwen(_Placed):
    """A saída de cada token é o próprio número do token, para ver quais chegam ao conector."""

    def __init__(self):
        self.calls = []
        outer = self

        class _Model:
            def __call__(self, input_ids, attention_mask, use_cache):
                outer._record()
                outer.calls.append((input_ids.tolist(), attention_mask.tolist(), use_cache))
                hidden = input_ids[..., None].float().expand(*input_ids.shape, 4).to(torch.bfloat16)
                return types.SimpleNamespace(last_hidden_state=hidden)

        self.model = _Model()


CHAIR_IDS = [1, 7, 9, 103, 104, 108, 101, 102, 106, 101, 103, 105, 2, 9, 1, 8, 9]
CHAIR_KEPT = [9, 103, 104, 108, 101, 102, 106, 101, 103, 105, 9, 9]


def test_text_prompt_has_the_3d_prefix_and_the_first_template():
    assert text_prompt("a red chair") == "[3D Gen] Generate a 3D asset: a red chair"


def test_encode_text_reads_the_chat_with_qwen_and_drops_the_structural_tokens():
    processor, qwen = _FakeProcessor(), _FakeQwen()
    hidden = encode_text(qwen, processor, "a red chair", "cpu")
    assert processor.chats == [([{"role": "user", "content": "[3D Gen] Generate a 3D asset: a red chair"}],
                                False, True)]
    ((ids, mask, use_cache),) = qwen.calls
    assert ids == [CHAIR_IDS] and mask == [[1] * len(CHAIR_IDS)] and use_cache is False
    # saem as marcas de conversa e os papéis ("user", "assistant"); as quebras de linha ficam
    assert hidden.dtype == torch.float16
    assert hidden[:, 0].tolist() == CHAIR_KEPT


def _small_connector(seed: int = 0) -> Connector:
    torch.manual_seed(seed)
    connector = Connector(in_dim=8, dim=16, n_blocks=2, n_heads=2, patch_lattice=2)
    with torch.no_grad():
        for p in connector.parameters():
            p.normal_(0, 0.3)
        connector.seg_code.copy_(torch.randn(2, 16))
    return connector.eval()


def test_connector_masking_a_token_is_the_same_as_removing_it():
    # o original guarda as marcas de conversa e as esconde da atenção; tirá-las antes dá a mesma conta
    connector = _small_connector()
    hidden = torch.randn(1, 6, 8)
    keep = torch.tensor([[True, False, True, True, False, True]])
    with torch.no_grad():
        masked = connector(hidden, key_mask=keep)[keep]
        removed = connector(hidden[keep][None])[0]
    assert torch.allclose(masked, removed, atol=1e-5)


def test_text_condition_adds_the_text_segment_code_and_the_negative_is_one_repeated_token():
    connector = _small_connector()
    hidden = torch.randn(5, 8).half()
    with torch.no_grad():
        cond, uncond = cond_uncond(connector, hidden)
        assert cond.shape == uncond.shape == (1, 5, 16) and cond.dtype == torch.float32
        assert torch.allclose(cond, connector(hidden.float()[None]) + connector.seg_code[1], atol=1e-6)
        # a negativa é o mesmo texto zerado: todos os tokens iguais
        assert torch.allclose(uncond, uncond[:, :1].expand_as(uncond))
        zero = connector(torch.zeros(1, 1, 8))[0, 0] + connector.seg_code[1]
        assert torch.allclose(uncond[0, 0], zero, atol=1e-6)


def test_connector_has_the_names_and_shapes_of_the_checkpoint():
    with torch.device("meta"):
        state = Connector().state_dict()
    shapes = {k: tuple(v.shape) for k, v in state.items()}
    assert shapes["in_proj.weight"] == (1024, 2048)
    assert shapes["blocks.1.qkv.weight"] == (3072, 1024)
    assert shapes["blocks.1.q_norm.weight"] == (128,)
    assert shapes["blocks.1.mlp.0.weight"] == (4096, 1024)
    assert shapes["out_norm.weight"] == (1024,)
    assert shapes["seg_code"] == (2, 1024) and shapes["patch_code"] == (1024, 1024)
    assert len(state) == 2 + 2 * 16 + 2 + 2  # in_proj, dois blocos, out_norm e os dois códigos


def test_flow_configs_give_the_shapes_in_the_checkpoints():
    shapes = {}
    for tower in ("ss", "shape", "tex"):
        with torch.device("meta"):
            from tesseract3d.vendor.trellis2.flows import FLOW_CLASSES

            config = FLOW_CONFIGS[tower]
            state = FLOW_CLASSES[config["name"]](**config["args"]).state_dict()
        shapes[tower] = {k: tuple(v.shape) for k, v in state.items()}
    # os tamanhos do cabeçalho dos arquivos do BLIP-3D
    assert shapes["ss"]["adaLN_modulation.1.weight"] == (9216, 1536)
    assert shapes["ss"]["t_embedder.mlp.0.weight"] == (1536, 256)
    assert shapes["ss"]["input_layer.weight"] == (1536, 8)
    assert shapes["ss"]["rope_phases"] == (4096, 64)
    assert shapes["ss"]["blocks.29.mlp.mlp.0.weight"] == (8192, 1536)
    assert shapes["shape"]["input_layer.weight"] == (1536, 32)
    assert shapes["tex"]["input_layer.weight"] == (1536, 64)
    assert shapes["tex"]["out_layer.weight"] == (32, 1536)
    assert len([k for k in shapes["shape"] if k.startswith("blocks.")]) == 630


def test_tower_weights_take_the_v12_names_and_skip_what_text_does_not_use(tmp_path):
    names = ["shape_slat_512.blocks.0.modulation", "shape_slat_512._orig_mod.input_layer.weight",
             "diffusion_connector.in_proj.weight", "diffusion_connector.cond_seg_embed",
             "diffusion_connector.cond_patch_pos", "dino_view_embed", "repa_projector.layers.0.weight",
             "trellis_decoders.shape_slat.blocks.0.x", "ss_flow.blocks.0.modulation"]
    state = {name: torch.zeros(2) for name in names}
    state["_road_step"] = torch.zeros(1, dtype=torch.int64)
    save_file(state, str(tmp_path / "model.safetensors"))
    flow, connector = read_tower(tmp_path / "model.safetensors", "shape")
    assert sorted(flow) == ["blocks.0.modulation", "input_layer.weight"]
    assert sorted(connector) == ["in_proj.weight", "patch_code", "seg_code"]
    save_file({"shape_slat_512.x": torch.zeros(2), "outra_coisa": torch.zeros(2)},
              str(tmp_path / "estranho.safetensors"))
    with pytest.raises(KeyError):
        read_tower(tmp_path / "estranho.safetensors", "shape")


def test_text_presets_are_the_released_ones():
    assert TEXT_SS == StageParams(24, 10.0, 0.7, (0.6, 1.0), 5.0)
    assert TEXT_SHAPE == StageParams(24, 7.5, 0.5, (0.6, 1.0), 3.0)
    assert TEXT_TEX == StageParams(24, 3.0, 0.7, (0.9, 1.0), 5.0)
    preset = text_preset(12)
    assert {stage: p.steps for stage, p in preset.items()} == {"ss": 12, "shape": 12, "tex": 12}
    assert preset["tex"].interval == (0.9, 1.0)


def test_latent_stats_read_both_normalizations_from_pipeline_json(tmp_path):
    data = {"args": {"shape_slat_normalization": {"mean": [0.5] * 32, "std": [2.0] * 32},
                     "tex_slat_normalization": {"mean": [0.25] * 32, "std": [3.0] * 32}}}
    path = tmp_path / "pipeline.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    stats = latent_stats(path)
    assert stats["shape_mean"].tolist() == [0.5] * 32 and stats["shape_std"].tolist() == [2.0] * 32
    assert stats["tex_mean"].tolist() == [0.25] * 32 and stats["tex_std"].tolist() == [3.0] * 32
    for bad in ([1.0] * 8, ["x"] * 32, None):
        data["args"]["tex_slat_normalization"]["std"] = bad
        path.write_text(json.dumps(data), encoding="utf-8")
        with pytest.raises(EngineError):
            latent_stats(path)


class _FakeConnector:
    """A condição falsa marca a torre (dezenas) e se o texto veio (1) ou foi zerado (0)."""

    def __init__(self, tower: int):
        self.tower = tower
        self.seg_code = torch.zeros(2, 4)
        self.inputs = []

    def __call__(self, hidden):
        self.inputs.append(hidden.clone())
        mark = 10 * self.tower + float(hidden.abs().sum() > 0)
        return torch.full((1, hidden.shape[1], 4), mark)


class _FakeFlow(_Placed):
    def __init__(self, in_channels: int, resolution: int | None = None):
        self.in_channels, self.resolution = in_channels, resolution
        self.calls, self.first_input, self.widths = [], None, set()

    def __call__(self, x, t, cond):
        self._record()
        self.calls.append(int(cond.flatten()[0]))
        if isinstance(x, SparseTensor):
            self.widths.add(x.feats.shape[1])
            if self.first_input is None:
                self.first_input = x.feats.clone()
            return x.replace(torch.zeros(x.feats.shape[0], 32))
        return torch.zeros_like(x)


class _FakeStructureDecoder:
    def __init__(self, empty: bool = False):
        self.empty = empty

    def __call__(self, z):
        occupancy = -torch.ones(1, 1, 8, 8, 8)
        if not self.empty:
            occupancy[0, 0, 2:6, 2:6, 2:6] = 1
        return occupancy


BOX = [[0, x, y, z] for x in (200, 300) for y in (100, 400) for z in (50, 450)]
# as faces da caixa, todas para dentro: o motor tem de pedir a malha virada para fora
BOX_FACES_INWARD = [[0, 3, 1], [0, 2, 3], [4, 7, 6], [4, 5, 7], [0, 5, 4], [0, 1, 5],
                    [2, 7, 3], [2, 6, 7], [0, 6, 2], [0, 4, 6], [1, 7, 5], [1, 3, 7]]


class _FakeShapeDecoder(_Placed):
    """Oito voxels nos cantos de uma caixa alta em Z (o TRELLIS.2 é Z para cima); a malha liga os centros."""

    def __init__(self):
        self.voxels = []

    def __call__(self, slat, return_subs=False):
        self._record()
        self.voxels.append(len(slat.feats))
        h = SparseTensor(feats=torch.zeros(8, 7), coords=torch.tensor(BOX, dtype=torch.int32))
        return (h, ["subdivisões da forma"]) if return_subs else h

    def to_mesh(self, h, resolution, orient=False):
        centers = (h.coords[:, 1:].float() + 0.5) / resolution - 0.5
        faces = torch.tensor(BOX_FACES_INWARD)
        return centers, faces[:, [0, 2, 1]] if orient else faces


class _FakeTexDecoder(_Placed):
    def __init__(self):
        self.guides = []

    def __call__(self, slat, guide_subs=None):
        self._record()
        self.guides.append(guide_subs)
        feats = torch.tensor([[1.0, -1.0, -1.0, 0.0, 0.0, 1.0]]).expand(8, 6)  # vermelho depois de ·0,5 + 0,5
        return SparseTensor(feats=feats.contiguous(), coords=torch.tensor(BOX, dtype=torch.int32))


@pytest.fixture
def blip(tmp_path):
    engine = Blip3dTextEngine(catalog.get_engine_info("blip3d-text"), tmp_path)
    engine.models = {
        "processor": _FakeProcessor(), "qwen": _FakeQwen(),
        "ss_connector": _FakeConnector(1), "shape_connector": _FakeConnector(2), "tex_connector": _FakeConnector(3),
        "ss_flow": _FakeFlow(8, resolution=4), "shape_flow": _FakeFlow(32), "tex_flow": _FakeFlow(64),
        "ss_decoder": _FakeStructureDecoder(), "shape_decoder": _FakeShapeDecoder(), "tex_decoder": _FakeTexDecoder(),
    }
    for model in engine.models.values():
        model.peers = engine.models
    engine.stats = {"shape_mean": torch.full((32,), 0.5), "shape_std": torch.full((32,), 2.0),
                    "tex_mean": torch.zeros(32), "tex_std": torch.ones(32)}
    engine.device, engine.torch_device, engine.park_device = "gpu", "cpu", "parked"
    return engine


def test_blip3d_runs_the_three_stages_with_the_text_guidance_and_returns_a_colored_mesh_with_y_up(blip):
    import trimesh

    stages = []
    mesh = blip.generate_from_text("a red chair", {"steps": 4, "seed": 3}, lambda f, m: stages.append(m))
    assert len(blip.models["qwen"].calls) == 1
    for tower in ("ss", "shape", "tex"):  # cada torre lê os mesmos tokens com o próprio conector
        cond_in, uncond_in = blip.models[f"{tower}_connector"].inputs
        assert cond_in.dtype == torch.float32 and cond_in[0, :, 0].tolist() == CHAIR_KEPT
        assert not uncond_in.any()
    # 4 passos. Estrutura (rescale_t 5): t = 1; 0,94; 0,83; 0,63, todos na guia (0,6 a 1)
    assert blip.models["ss_flow"].calls == [11, 10] * 4
    # forma (rescale_t 3): t = 1; 0,9; 0,75; 0,5: o último fica fora da guia
    assert blip.models["shape_flow"].calls == [21, 20] * 3 + [21]
    # cor (rescale_t 5, guia de 0,9 a 1): só os dois primeiros passos têm guia
    assert blip.models["tex_flow"].calls == [31, 30, 31, 30, 31, 31]
    # a cor recebe a forma junto (32 + 32 canais); cada etapa sorteia de novo com a mesma semente
    tex_in = blip.models["tex_flow"].first_input
    assert blip.models["tex_flow"].widths == {64}
    assert torch.allclose(tex_in[:, :32], tex_in[:, 32:], atol=1e-5)
    assert blip.models["shape_decoder"].voxels == [2 ** 3]
    assert blip.models["tex_decoder"].guides == [["subdivisões da forma"]]
    assert np.ptp(mesh.vertices, axis=0) == pytest.approx([100 / 512, 400 / 512, 300 / 512])  # Z virou Y
    assert tuple(mesh.vertex_colors[0]) == (255, 0, 0, 255)
    assert trimesh.Trimesh(mesh.vertices, mesh.faces, process=False).volume > 0
    assert blip.last_seed == 3
    assert "Passo 4 de 4" in " ".join(stages)


def test_blip3d_takes_each_big_model_to_the_card_only_during_its_own_stage(blip):
    blip.generate_from_text("a red chair", {"steps": 2, "seed": 1}, lambda f, m: None)
    for key in BIG:
        assert {tuple(seen) for seen in blip.models[key].seen_on_card} == {(key,)}
        assert blip.models[key].where == "parked"
    assert blip.models["shape_decoder"].seen_on_card == [[]]
    assert blip.models["tex_decoder"].seen_on_card == [[]]


def test_blip3d_reports_when_the_description_gives_no_shape(blip):
    blip.models["ss_decoder"] = _FakeStructureDecoder(empty=True)
    with pytest.raises(EngineError, match="descrição"):
        blip.generate_from_text("a red chair", {"steps": 2, "seed": 1}, lambda f, m: None)


def test_blip3d_refuses_images(blip):
    with pytest.raises(EngineError):
        blip.generate({"front": Image.new("RGB", (64, 64))}, {"steps": 2}, lambda f, m: None)


def test_flow_state_from_the_checkpoint_loads_into_the_flow(tmp_path):
    # um fluxo pequeno com os nomes do BLIP-3D, gravado em bf16 como os arquivos lançados
    args = dict(FLOW_CONFIGS["shape"]["args"], model_channels=48, cond_channels=16, num_blocks=1, num_heads=2,
                mlp_ratio=2.0)
    config = {"name": "SLatFlowModel", "args": args}
    torch.manual_seed(0)
    original = load_flow(config, {k: v for k, v in _random_state(config).items()})
    state = {f"shape_slat_512.{k}": v.to(torch.bfloat16) for k, v in original.state_dict().items()}
    state.update({"diffusion_connector.in_proj.weight": torch.zeros(1), "_road_step": torch.zeros(1)})
    save_file(state, str(tmp_path / "model.safetensors"))
    flow_state, _ = read_tower(tmp_path / "model.safetensors", "shape")
    loaded = load_flow(config, flow_state)
    assert loaded.blocks[0].norm2.weight.dtype == torch.float32
    assert torch.equal(loaded.blocks[0].self_attn.to_qkv.weight, original.blocks[0].self_attn.to_qkv.weight)


def _random_state(config):
    from tesseract3d.vendor.trellis2.flows import FLOW_CLASSES

    model = FLOW_CLASSES[config["name"]](**config["args"])
    return {k: torch.randn_like(v) if v.is_floating_point() else v for k, v in model.state_dict().items()}


def test_blip3d_text_is_offered_for_text_with_its_non_commercial_license():
    info = {e.id: e for e in catalog.list_engines()}.get("blip3d-text")
    assert info is not None, "o BLIP-3D não aparece na lista de motores"
    assert info.input_modes == ("text",) and info.outputs_color
    assert info.license_name == "CC BY-NC 4.0" and "não comerciais" in info.license_note
