"""Catálogo dos modelos: o que cada um aceita, onde roda, licença, arquivos e parâmetros.

Há três tipos (kind): motores 3D ("shape"), pintura de textura ("texture") e texto → imagem ("image").
Este módulo não importa PyTorch: a interface e a API usam só estas informações.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

GB = 1_000_000_000

DEVICE_LABELS = {"gpu": "Placa de vídeo", "hybrid": "Placa de vídeo + RAM", "cpu": "Processador"}
VIEW_LABELS = {"front": "Frente", "left": "Esquerda", "back": "Costas", "right": "Direita"}
PAINT_MODEL = "hunyuan3d-paint"         # pintura por IA da textura
DEFAULT_IMAGE_MODEL = "z-image-turbo"   # texto → imagem
KINDS = ("shape", "texture", "image")


@dataclass(frozen=True)
class ParamSpec:
    key: str
    label: str
    kind: str  # int | float | bool | choice
    default: object
    min: float | None = None
    max: float | None = None
    step: float | None = None
    choices: tuple = ()
    help: str = ""
    advanced: bool = False

    def to_dict(self) -> dict:
        data = asdict(self)
        data["choices"] = list(self.choices)
        return data


@dataclass(frozen=True)
class ModelFile:
    repo_id: str
    filename: str
    size_bytes: int


@dataclass(frozen=True)
class EngineInfo:
    id: str
    name: str
    description: str
    input_modes: tuple[str, ...]
    devices: tuple[str, ...]
    outputs_color: bool
    min_vram_gb: float
    license_name: str
    license_url: str
    adapter: str  # "módulo:Classe", importado só no worker
    downloads: tuple[ModelFile, ...] = ()
    params: tuple[ParamSpec, ...] = ()
    quality: dict = field(default_factory=dict)
    license_note: str = ""
    views: tuple[str, ...] = ("front",)
    hidden: bool = False
    kind: str = "shape"
    # motores de texto direto: dica que a tela mostra embaixo da descrição (idioma, o que escrever)
    prompt_hint: str = ""
    # referencial da malha que o motor devolve (para onde a frente aponta); ver texture/frames.py.
    # "hunyuan": frente +Z, calibrado na placa com o Hunyuan3D-2 mini, completo e multivista.
    frame: str = "hunyuan"

    def files(self) -> list[ModelFile]:
        return list(self.downloads)

    @property
    def download_size_bytes(self) -> int:
        return sum(f.size_bytes for f in self.downloads)

    def param_defaults(self) -> dict:
        return {p.key: p.default for p in self.params}

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "name": self.name,
            "description": self.description,
            "input_modes": list(self.input_modes),
            "views": list(self.views),
            "devices": list(self.devices),
            "outputs_color": self.outputs_color,
            "min_vram_gb": self.min_vram_gb,
            "license_name": self.license_name,
            "license_url": self.license_url,
            "license_note": self.license_note,
            "download_size_bytes": self.download_size_bytes,
            "params": [p.to_dict() for p in self.params],
            "quality": self.quality,
            "hidden": self.hidden,
            "kind": self.kind,
            "frame": self.frame,
            "prompt_hint": self.prompt_hint,
        }


_HIGH_RES_HELP = (
    "Resoluções maiores capturam detalhes finos. Acima de 512 a forma é extraída em blocos: "
    "leva mais tempo e a malha original fica pesada (em 2048 passa de 10 milhões de faces)."
)

_SEED = ParamSpec(
    "seed", "Semente", "int", -1, -1, 2**31 - 1, 1,
    help="Mesmo número = mesmo resultado. -1 sorteia uma nova a cada geração.",
)

def _hunyuan_params(steps: ParamSpec) -> tuple[ParamSpec, ...]:
    return (steps,) + _HUNYUAN_SHARED


_HUNYUAN_SHARED = (
    ParamSpec("octree_resolution", "Resolução da malha", "choice", 384,
              choices=(256, 320, 384, 512, 768, 1024, 1536, 2048), help=_HIGH_RES_HELP),
    ParamSpec("guidance", "Fidelidade à imagem", "float", 5.0, 1.0, 10.0, 0.5,
              help="Quanto o modelo segue a imagem de entrada.", advanced=True),
    ParamSpec("num_chunks", "Tamanho do bloco de decodificação", "int", 20000, 4000, 200000, 4000,
              help="Valores menores usam menos memória de vídeo.", advanced=True),
    _SEED,
)
_HUNYUAN_PARAMS = _hunyuan_params(ParamSpec(
    "steps", "Passos", "int", 5, 1, 50, 1,
    help="Mais passos dão mais detalhe e levam mais tempo. O modo Turbo foi feito para 5."))
_HUNYUAN_QUALITY = {
    "draft": {"steps": 5, "octree_resolution": 256},
    "standard": {"steps": 5, "octree_resolution": 384},
    "high": {"steps": 10, "octree_resolution": 512},
}
_HUNYUAN_LICENSE = dict(
    license_name="Tencent Hunyuan 3D 2.0 Community License",
    license_note=(
        "Não vale na União Europeia, no Reino Unido e na Coreia do Sul. "
        "Produtos com mais de 1 milhão de usuários por mês precisam de licença da Tencent."
    ),
)
_HUNYUAN_TURBO_VAE = (
    ModelFile("tencent/Hunyuan3D-2", "hunyuan3d-vae-v2-0-turbo/config.yaml", 336),
    ModelFile("tencent/Hunyuan3D-2", "hunyuan3d-vae-v2-0-turbo/model.fp16.safetensors", 407_410_402),
)

ENGINES: dict[str, EngineInfo] = {}


def _register(info: EngineInfo) -> None:
    ENGINES[info.id] = info


_register(EngineInfo(
    id="hunyuan3d-2mini-turbo",
    name="Hunyuan3D-2 mini Turbo",
    description="Forma detalhada a partir de uma imagem, em poucos segundos na placa de vídeo. Gera só a forma, sem cor.",
    input_modes=("single",),
    devices=("gpu", "hybrid", "cpu"),
    outputs_color=False,
    min_vram_gb=6.0,
    license_url="https://huggingface.co/tencent/Hunyuan3D-2mini/blob/main/LICENSE",
    adapter="tesseract3d.engines.hunyuan:HunyuanMiniEngine",
    downloads=(
        ModelFile("tencent/Hunyuan3D-2mini", "hunyuan3d-dit-v2-mini-turbo/config.yaml", 4_000),
        ModelFile("tencent/Hunyuan3D-2mini", "hunyuan3d-dit-v2-mini-turbo/model.fp16.safetensors", 3_823_000_000),
        ModelFile("tencent/Hunyuan3D-2mini", "hunyuan3d-vae-v2-mini-turbo/config.yaml", 2_000),
        ModelFile("tencent/Hunyuan3D-2mini", "hunyuan3d-vae-v2-mini-turbo/model.fp16.safetensors", 407_000_000),
    ),
    params=_HUNYUAN_PARAMS,
    quality=_HUNYUAN_QUALITY,
    **_HUNYUAN_LICENSE,
))

_register(EngineInfo(
    id="hunyuan3d-2mv-turbo",
    name="Hunyuan3D-2 multivista Turbo",
    description="Usa de 2 a 4 vistas (frente, esquerda, costas, direita) para uma forma mais fiel. Gera só a forma, sem cor.",
    input_modes=("multi",),
    views=("front", "left", "back", "right"),
    devices=("gpu", "hybrid"),
    outputs_color=False,
    min_vram_gb=8.0,
    license_url="https://huggingface.co/tencent/Hunyuan3D-2mv/blob/main/LICENSE",
    adapter="tesseract3d.engines.hunyuan:HunyuanMultiViewEngine",
    downloads=(
        ModelFile("tencent/Hunyuan3D-2mv", "hunyuan3d-dit-v2-mv-turbo/config.yaml", 4_000),
        ModelFile("tencent/Hunyuan3D-2mv", "hunyuan3d-dit-v2-mv-turbo/model.fp16.safetensors", 4_931_000_000),
        *_HUNYUAN_TURBO_VAE,
    ),
    params=_HUNYUAN_PARAMS,
    quality=_HUNYUAN_QUALITY,
    **_HUNYUAN_LICENSE,
))

_register(EngineInfo(
    id="hunyuan3d-2-turbo",
    name="Hunyuan3D-2 Turbo",
    description="O modelo completo do Hunyuan3D-2 no modo rápido: mais detalhe que o mini, a partir de uma imagem. Gera só a forma, sem cor.",
    input_modes=("single",),
    devices=("gpu", "hybrid"),
    outputs_color=False,
    min_vram_gb=8.0,
    license_url="https://huggingface.co/tencent/Hunyuan3D-2/blob/main/LICENSE.txt",
    adapter="tesseract3d.engines.hunyuan:HunyuanFullEngine",
    downloads=(
        ModelFile("tencent/Hunyuan3D-2", "hunyuan3d-dit-v2-0-turbo/config.yaml", 1_663),
        ModelFile("tencent/Hunyuan3D-2", "hunyuan3d-dit-v2-0-turbo/model.fp16.safetensors", 4_930_777_530),
        *_HUNYUAN_TURBO_VAE,
    ),
    params=_HUNYUAN_PARAMS,
    quality=_HUNYUAN_QUALITY,
    **_HUNYUAN_LICENSE,
))

_register(EngineInfo(
    id="hunyuan3d-21",
    name="Hunyuan3D-2.1",
    description="A versão mais nova do Hunyuan: forma mais fiel e limpa a partir de uma imagem. Mais lento que os Turbo. Gera só a forma, sem cor.",
    input_modes=("single",),
    devices=("gpu", "hybrid"),
    outputs_color=False,
    min_vram_gb=10.0,
    license_name="Tencent Hunyuan 3D 2.1 Community License",
    license_url="https://huggingface.co/tencent/Hunyuan3D-2.1/blob/main/LICENSE",
    license_note=_HUNYUAN_LICENSE["license_note"],
    adapter="tesseract3d.engines.hunyuan21:Hunyuan21Engine",
    downloads=(
        ModelFile("tencent/Hunyuan3D-2.1", "hunyuan3d-dit-v2-1/config.yaml", 2_078),
        ModelFile("tencent/Hunyuan3D-2.1", "hunyuan3d-dit-v2-1/model.fp16.ckpt", 7_366_389_768),
        # o VAE vem dentro do arquivo principal; a pasta hunyuan3d-vae-v2-1 não é necessária
    ),
    params=_hunyuan_params(ParamSpec(
        "steps", "Passos", "int", 30, 5, 100, 1,
        help="Mais passos dão mais detalhe e levam mais tempo. 30 é um bom equilíbrio.")),
    quality={
        "draft": {"steps": 20, "octree_resolution": 256},
        "standard": {"steps": 30, "octree_resolution": 384},
        "high": {"steps": 50, "octree_resolution": 512},
    },
))

_register(EngineInfo(
    id="triposg",
    name="TripoSG",
    description="Forma de alta fidelidade a partir de uma imagem, com bordas nítidas e detalhes finos. Gera só a forma, sem cor.",
    input_modes=("single",),
    devices=("gpu",),
    outputs_color=False,
    min_vram_gb=8.0,
    license_name="MIT",
    license_url="https://huggingface.co/VAST-AI/TripoSG",
    license_note=(
        "Os pesos são MIT. Parte do código vem do HunyuanDiT e do FlashVDM, da Tencent, cujas licenças "
        "não valem na União Europeia (o FlashVDM também exclui o Reino Unido e a Coreia do Sul)."
    ),
    adapter="tesseract3d.engines.triposg:TripoSGEngine",
    frame="triposg",
    downloads=(
        ModelFile("VAST-AI/TripoSG", "feature_extractor_dinov2/preprocessor_config.json", 436),
        ModelFile("VAST-AI/TripoSG", "image_encoder_dinov2/config.json", 1_104),
        ModelFile("VAST-AI/TripoSG", "image_encoder_dinov2/model.safetensors", 1_217_522_888),
        ModelFile("VAST-AI/TripoSG", "model_index.json", 525),
        ModelFile("VAST-AI/TripoSG", "scheduler/scheduler_config.json", 158),
        ModelFile("VAST-AI/TripoSG", "transformer/config.json", 191),
        ModelFile("VAST-AI/TripoSG", "transformer/diffusion_pytorch_model.safetensors", 5_758_280_104),
        ModelFile("VAST-AI/TripoSG", "vae/config.json", 335),
        ModelFile("VAST-AI/TripoSG", "vae/diffusion_pytorch_model.safetensors", 970_685_468),
    ),
    params=(
        ParamSpec("steps", "Passos", "int", 50, 8, 100, 1,
                  help="Mais passos dão mais detalhe e levam mais tempo."),
        ParamSpec("resolution", "Resolução da malha", "choice", 512,
                  choices=(256, 384, 512, 768, 1024, 1536, 2048), help=_HIGH_RES_HELP),
        ParamSpec("guidance", "Fidelidade à imagem", "float", 7.0, 1.0, 15.0, 0.5,
                  help="Quanto o modelo segue a imagem de entrada.", advanced=True),
        _SEED,
    ),
    quality={
        "draft": {"steps": 25, "resolution": 256},
        "standard": {"steps": 50, "resolution": 512},
        "high": {"steps": 50, "resolution": 768},
    },
))

_TRELLIS = "microsoft/TRELLIS-image-large"
_DINO_REG = "facebook/dinov2-with-registers-large"

_register(EngineInfo(
    id="trellis",
    name="TRELLIS",
    description="Forma e cor a partir de uma ou de várias fotos do mesmo objeto (frente, lados, costas). "
                "Com várias fotos, junta todas num modelo só.",
    input_modes=("single", "multi"),
    views=("front", "left", "back", "right"),
    devices=("gpu",),
    outputs_color=True,
    # medido na RTX 3060: o robô de teste (22 mil voxels) chegou a 4,1 GB em uso e 6,2 GB reservados
    min_vram_gb=8.0,
    license_name="MIT",
    license_url="https://huggingface.co/microsoft/TRELLIS-image-large",
    adapter="tesseract3d.engines.trellis:TrellisEngine",
    # o adaptador gira o modelo até a foto da frente bater com a vista de +Z, a frente do Hunyuan
    frame="hunyuan",
    downloads=(
        *(ModelFile(_TRELLIS, name, size) for name, size in (
            ("pipeline.json", 1_987),
            ("ckpts/ss_flow_img_dit_L_16l8_fp16.json", 385),
            ("ckpts/ss_flow_img_dit_L_16l8_fp16.safetensors", 1_130_770_840),
            ("ckpts/ss_dec_conv3d_16l8_fp16.json", 245),
            ("ckpts/ss_dec_conv3d_16l8_fp16.safetensors", 147_591_972),
            ("ckpts/slat_flow_img_dit_L_64l8p2_fp16.json", 442),
            ("ckpts/slat_flow_img_dit_L_64l8p2_fp16.safetensors", 1_203_755_136),
            ("ckpts/slat_dec_mesh_swin8_B_64l8m256c_fp16.json", 372),
            ("ckpts/slat_dec_mesh_swin8_B_64l8m256c_fp16.safetensors", 181_903_412),
            ("ckpts/slat_dec_gs_swin8_B_64l8gs32_fp16.json", 843),
            ("ckpts/slat_dec_gs_swin8_B_64l8gs32_fp16.safetensors", 171_450_952),
        )),
        ModelFile(_DINO_REG, "config.json", 1_003),
        ModelFile(_DINO_REG, "model.safetensors", 1_217_539_376),
    ),
    params=(
        ParamSpec("steps", "Passos", "int", 12, 4, 50, 1,
                  help="Mais passos dão mais detalhe e levam mais tempo."),
        _SEED,
    ),
    quality={
        "draft": {"steps": 8},
        "standard": {"steps": 12},
        "high": {"steps": 25},
    },
))

_MAPANYTHING = "facebook/map-anything-apache"

_register(EngineInfo(
    id="mapanything",
    name="MapAnything",
    description="Fotos reais do mesmo objeto, de qualquer ângulo, viram a forma medida das fotos (não inventada). "
                "O lado que nenhuma foto mostra sai liso; com fotos de todos os lados, a forma segue o objeto.",
    input_modes=("single", "multi"),
    views=("front", "left", "back", "right"),
    devices=("gpu",),
    outputs_color=True,
    # estimativa (1,2 bilhão de parâmetros em bf16 mais a inferência); medir na placa
    min_vram_gb=8.0,
    license_name="Apache 2.0",
    license_url="https://huggingface.co/facebook/map-anything-apache",
    adapter="tesseract3d.engines.mapanything:MapAnythingEngine",
    # o adaptador entrega a frente em +Z, a direita da foto em +X (a câmera da foto da frente)
    frame="hunyuan",
    downloads=(
        ModelFile(_MAPANYTHING, "config.json", 5_776),
        ModelFile(_MAPANYTHING, "model.safetensors", 4_914_062_480),
    ),
    params=(
        ParamSpec("detail", "Detalhe da superfície", "int", 9, 6, 11, 1,
                  help="Profundidade da reconstrução: mais alto segue detalhes menores e leva mais tempo."),
        ParamSpec("known_sides", "Usar o lado de cada foto", "bool", True, advanced=True,
                  help="Diz ao modelo que as fotos são frente, esquerda, costas e direita (90° entre elas). "
                       "Desligue se as fotos foram tiradas em ângulos diferentes desses."),
    ),
    quality={
        "draft": {"detail": 7},
        "standard": {"detail": 9},
        "high": {"detail": 10},
    },
))

_INSTANTMESH = "TencentARC/InstantMesh"
_ZERO123 = "sudo-ai/zero123plus-v1.2"

_register(EngineInfo(
    id="instantmesh",
    name="InstantMesh",
    description="De uma foto, desenha 6 vistas do objeto em volta dele (Zero123++) e junta as 6 numa malha "
                "com cor. Bom para objetos com detalhes dos lados.",
    input_modes=("single",),
    devices=("gpu",),
    outputs_color=True,
    # medido na RTX 3060: 5,4 GB nas vistas e 6,1 GB na malha (a consulta da forma foi fatiada)
    min_vram_gb=8.0,
    license_name="Apache 2.0 (código) e CC BY-NC 4.0 (Zero123++)",
    license_url="https://huggingface.co/TencentARC/InstantMesh",
    license_note=(
        "Os pesos do Zero123++, que desenha as vistas, só podem ser usados para fins não comerciais (a UNet do "
        "InstantMesh é derivada deles). Confira a licença antes de usar os modelos gerados num trabalho pago."
    ),
    adapter="tesseract3d.engines.instantmesh:InstantMeshEngine",
    frame="hunyuan",
    downloads=(
        ModelFile(_INSTANTMESH, "instant_mesh_large.ckpt", 1_514_818_077),
        ModelFile(_INSTANTMESH, "diffusion_pytorch_model.bin", 1_732_056_502),
        *(ModelFile(_ZERO123, name, size) for name, size in (
            ("model_index.json", 2_630),
            ("feature_extractor_clip/preprocessor_config.json", 466),
            ("feature_extractor_vae/preprocessor_config.json", 369),
            ("scheduler/scheduler_config.json", 391),
            ("text_encoder/config.json", 708),
            ("text_encoder/model.safetensors", 680_820_392),
            ("tokenizer/merges.txt", 524_619),
            ("tokenizer/special_tokens_map.json", 460),
            ("tokenizer/tokenizer_config.json", 855),
            ("tokenizer/vocab.json", 1_059_962),
            ("unet/config.json", 1_964),
            ("vae/config.json", 745),
            ("vae/diffusion_pytorch_model.safetensors", 167_335_342),
            ("vision_encoder/config.json", 672),
            ("vision_encoder/model.safetensors", 1_264_217_240),
        )),
    ),
    params=(
        ParamSpec("steps", "Passos", "int", 75, 20, 100, 1,
                  help="Passos do desenho das 6 vistas: mais passos dão vistas mais limpas e levam mais tempo."),
        _SEED,
    ),
    quality={
        "draft": {"steps": 30},
        "standard": {"steps": 50},
        "high": {"steps": 75},
    },
))

# TRELLIS de texto: só os dois fluxos mudam; os decodificadores são os do TRELLIS de imagem (o
# pipeline.json deles aponta para os mesmos arquivos) e o texto é lido pelo CLIP ViT-L/14.
_TRELLIS_TEXT_XL = "microsoft/TRELLIS-text-xlarge"
_TRELLIS_TEXT_L = "microsoft/TRELLIS-text-large"
_CLIP_L = "openai/clip-vit-large-patch14"
_TRELLIS_DECODERS = tuple(ModelFile(_TRELLIS, name, size) for name, size in (
    ("ckpts/ss_dec_conv3d_16l8_fp16.json", 245),
    ("ckpts/ss_dec_conv3d_16l8_fp16.safetensors", 147_591_972),
    ("ckpts/slat_dec_mesh_swin8_B_64l8m256c_fp16.json", 372),
    ("ckpts/slat_dec_mesh_swin8_B_64l8m256c_fp16.safetensors", 181_903_412),
    ("ckpts/slat_dec_gs_swin8_B_64l8gs32_fp16.json", 843),
    ("ckpts/slat_dec_gs_swin8_B_64l8gs32_fp16.safetensors", 171_450_952),
))
_CLIP_TEXT = tuple(ModelFile(_CLIP_L, name, size) for name, size in (
    ("config.json", 4_519),
    ("merges.txt", 524_619),
    ("model.safetensors", 1_710_540_580),
    ("special_tokens_map.json", 389),
    ("tokenizer.json", 2_224_003),
    ("tokenizer_config.json", 905),
    ("vocab.json", 961_143),
))
_TEXT_TO_3D_PARAMS = (
    ParamSpec("steps", "Passos", "int", 25, 4, 50, 1,
              help="Mais passos dão mais detalhe e levam mais tempo."),
    _SEED,
)
_TEXT_TO_3D_QUALITY = {
    "draft": {"steps": 12},
    "standard": {"steps": 25},
    "high": {"steps": 50},
}

_register(EngineInfo(
    id="trellis-text-xl",
    name="TRELLIS texto XL",
    description="Forma e cor direto de uma descrição, sem foto.",
    prompt_hint="Um objeto só, descrito em inglês: o CLIP, que lê o texto para o TRELLIS, só entende inglês.",
    input_modes=("text",),
    views=(),
    devices=("gpu",),
    outputs_color=True,
    # medido na RTX 3060: cadeira com 7,6 mil voxels, 2,9 GB em uso; os decodificadores são os do TRELLIS de
    # imagem, que chegou a 6,2 GB reservados com 22 mil voxels
    min_vram_gb=8.0,
    license_name="MIT",
    license_url="https://huggingface.co/microsoft/TRELLIS-text-xlarge",
    adapter="tesseract3d.engines.trellis_text:TrellisTextEngine",
    downloads=(
        *(ModelFile(_TRELLIS_TEXT_XL, name, size) for name, size in (
            ("pipeline.json", 2_133),
            ("ckpts/ss_flow_txt_dit_XL_16l8_fp16.json", 419),
            ("ckpts/ss_flow_txt_dit_XL_16l8_fp16.safetensors", 1_976_327_512),
            ("ckpts/slat_flow_txt_dit_XL_64l8p2_fp16.json", 441),
            ("ckpts/slat_flow_txt_dit_XL_64l8p2_fp16.safetensors", 2_151_142_688),
        )),
        *_TRELLIS_DECODERS,
        *_CLIP_TEXT,
    ),
    params=_TEXT_TO_3D_PARAMS,
    quality=_TEXT_TO_3D_QUALITY,
))

_register(EngineInfo(
    id="trellis-text-large",
    name="TRELLIS texto",
    description="Forma e cor direto de uma descrição, sem foto; menor e um pouco menos detalhado que o XL.",
    prompt_hint="Um objeto só, descrito em inglês: o CLIP, que lê o texto para o TRELLIS, só entende inglês.",
    input_modes=("text",),
    views=(),
    devices=("gpu",),
    outputs_color=True,
    # medido na RTX 3060: robô com 12,8 mil voxels, 2,6 GB em uso e 4,0 GB reservados
    min_vram_gb=8.0,
    license_name="MIT",
    license_url="https://huggingface.co/microsoft/TRELLIS-text-large",
    adapter="tesseract3d.engines.trellis_text:TrellisTextEngine",
    downloads=(
        *(ModelFile(_TRELLIS_TEXT_L, name, size) for name, size in (
            ("pipeline.json", 2_131),
            ("ckpts/ss_flow_txt_dit_L_16l8_fp16.json", 384),
            ("ckpts/ss_flow_txt_dit_L_16l8_fp16.safetensors", 1_105_604_976),
            ("ckpts/slat_flow_txt_dit_L_64l8p2_fp16.json", 441),
            ("ckpts/slat_flow_txt_dit_L_64l8p2_fp16.safetensors", 1_178_589_272),
        )),
        *_TRELLIS_DECODERS,
        *_CLIP_TEXT,
    ),
    params=_TEXT_TO_3D_PARAMS,
    quality=_TEXT_TO_3D_QUALITY,
))

# BLIP-3D (Salesforce): os três fluxos do TRELLIS.2 reaprendidos para ler a descrição pelo Qwen3-VL-2B.
# Os decodificadores de forma e de textura são os do TRELLIS.2 e o da estrutura, o do TRELLIS de imagem. Os
# arquivos de forma e de textura do BLIP-3D trazem ainda cópias dos fluxos originais do TRELLIS.2, que o
# motor não lê (cerca de 6 GB em cada um); o Hugging Face só entrega o arquivo inteiro.
_BLIP3D = "weikaih/BLIP-3D"
_TRELLIS2 = "microsoft/TRELLIS.2-4B"
_QWEN3_VL_2B = "Qwen/Qwen3-VL-2B-Instruct"

_register(EngineInfo(
    id="blip3d-text",
    name="BLIP-3D texto",
    description="Forma e cor direto de uma descrição, com o TRELLIS.2 e um leitor de texto maior que o CLIP. "
                "Mais lento que o TRELLIS texto. Só para uso não comercial.",
    prompt_hint="Um objeto só. O modelo aprendeu com descrições em inglês, que funcionam melhor.",
    input_modes=("text",),
    views=(),
    devices=("gpu",),
    outputs_color=True,
    min_vram_gb=8.0,
    license_name="CC BY-NC 4.0",
    license_url="https://huggingface.co/weikaih/BLIP-3D",
    license_note=(
        "O código e os pesos do BLIP-3D só podem ser usados para fins não comerciais. Confira a licença antes "
        "de usar os modelos gerados com ele em um trabalho pago."
    ),
    adapter="tesseract3d.engines.blip3d:Blip3dTextEngine",
    downloads=(
        *(ModelFile(_BLIP3D, name, size) for name, size in (
            ("ss_ema/model.safetensors", 2_662_140_352),
            ("shape_ema/model.safetensors", 8_759_093_278),
            ("tex_ema/model.safetensors", 8_759_190_302),
        )),
        *(ModelFile(_TRELLIS2, name, size) for name, size in (
            ("pipeline.json", 4_186),
            ("ckpts/shape_dec_next_dc_f16c32_fp16.json", 678),
            ("ckpts/shape_dec_next_dc_f16c32_fp16.safetensors", 948_490_494),
            ("ckpts/tex_dec_next_dc_f16c32_fp16.json", 705),
            ("ckpts/tex_dec_next_dc_f16c32_fp16.safetensors", 948_458_812),
        )),
        _TRELLIS_DECODERS[0],
        _TRELLIS_DECODERS[1],
        *(ModelFile(_QWEN3_VL_2B, name, size) for name, size in (
            ("chat_template.json", 5_502),
            ("config.json", 1_505),
            ("generation_config.json", 269),
            ("merges.txt", 1_671_839),
            ("model.safetensors", 4_255_140_312),
            ("preprocessor_config.json", 390),
            ("tokenizer.json", 7_032_403),
            ("tokenizer_config.json", 10_868),
            ("video_preprocessor_config.json", 385),
            ("vocab.json", 2_776_833),
        )),
    ),
    params=(
        ParamSpec("steps", "Passos", "int", 24, 4, 50, 1,
                  help="Passos de cada uma das três etapas. Mais passos dão mais detalhe e levam mais tempo."),
        _SEED,
    ),
    quality={
        "draft": {"steps": 12},
        "standard": {"steps": 24},
        "high": {"steps": 40},
    },
))

_register(EngineInfo(
    id="triposr",
    name="TripoSR",
    description="Modelo leve, com cor por vértice. Roda na placa de vídeo em segundos ou no processador em cerca de um minuto.",
    input_modes=("single",),
    devices=("gpu", "cpu"),
    outputs_color=True,
    min_vram_gb=4.0,
    license_name="MIT",
    license_url="https://huggingface.co/stabilityai/TripoSR",
    adapter="tesseract3d.engines.triposr:TripoSREngine",
    frame="triposr",  # calibrado na placa: frente −Z, direita da foto em −X
    downloads=(
        ModelFile("stabilityai/TripoSR", "config.yaml", 2_000),
        ModelFile("stabilityai/TripoSR", "model.ckpt", 1_677_000_000),
        ModelFile("facebook/dino-vitb16", "config.json", 1_000),
    ),
    params=(
        ParamSpec("mc_resolution", "Resolução da malha", "choice", 256,
                  choices=(128, 192, 256, 320, 384, 512, 768, 1024, 1536, 2048), help=_HIGH_RES_HELP),
        ParamSpec("foreground_ratio", "Ocupação do objeto", "float", 0.85, 0.5, 1.0, 0.05,
                  help="Quanto do quadro o objeto ocupa antes de gerar.", advanced=True),
        ParamSpec("threshold", "Limiar da superfície", "float", 25.0, 5.0, 50.0, 1.0,
                  help="Valores menores engordam o modelo; maiores afinam.", advanced=True),
        ParamSpec("chunk_size", "Tamanho do bloco", "int", 8192, 1024, 65536, 1024,
                  help="Valores menores usam menos memória.", advanced=True),
    ),
    quality={
        "draft": {"mc_resolution": 192},
        "standard": {"mc_resolution": 256},
        "high": {"mc_resolution": 384},
    },
))

_register(EngineInfo(
    id="debug-sphere",
    name="Teste (esfera)",
    description="Motor de teste: devolve uma esfera colorida. Não usa IA.",
    input_modes=("single", "multi"),
    views=("front", "left", "back", "right"),
    devices=("cpu",),
    outputs_color=True,
    min_vram_gb=0.0,
    license_name="—",
    license_url="",
    adapter="tesseract3d.engines.debug:DebugEngine",
    params=(
        ParamSpec("delay", "Espera (s)", "float", 0.5, 0.0, 60.0, 0.1),
        ParamSpec("subdivisions", "Subdivisões", "int", 3, 1, 5, 1),
        ParamSpec("fail", "Simular erro", "bool", False),
    ),
    hidden=True,
))

_register(EngineInfo(
    id="debug-text",
    name="Teste (texto)",
    description="Motor de teste: devolve uma esfera com a cor tirada do texto. Não usa IA.",
    input_modes=("text",),
    views=(),
    devices=("cpu",),
    outputs_color=True,
    min_vram_gb=0.0,
    license_name="—",
    license_url="",
    adapter="tesseract3d.engines.debug:DebugText",
    params=(ParamSpec("delay", "Espera (s)", "float", 0.1, 0.0, 60.0, 0.1),),
    hidden=True,
))

_PAINT = "hunyuan3d-paint-v2-0-turbo"
_DELIGHT = "hunyuan3d-delight-v2-0"

_register(EngineInfo(
    id="hunyuan3d-paint",
    kind="texture",
    name="Hunyuan3D-Paint 2.0 Turbo",
    description="Pinta a textura do modelo a partir da foto, e pode tirar a luz e a sombra da foto antes. Funciona com qualquer motor 3D.",
    input_modes=("single",),
    devices=("gpu",),
    outputs_color=True,
    min_vram_gb=6.0,
    license_url="https://huggingface.co/tencent/Hunyuan3D-2/blob/main/LICENSE.txt",
    adapter="tesseract3d.texture.paint:HunyuanPaint",
    downloads=tuple(ModelFile("tencent/Hunyuan3D-2", name, size) for name, size in (
        (f"{_DELIGHT}/feature_extractor/preprocessor_config.json", 466),
        (f"{_DELIGHT}/model_index.json", 621),
        (f"{_DELIGHT}/scheduler/scheduler_config.json", 533),
        (f"{_DELIGHT}/text_encoder/config.json", 583),
        (f"{_DELIGHT}/text_encoder/model.safetensors", 680_820_392),
        (f"{_DELIGHT}/tokenizer/merges.txt", 524_619),
        (f"{_DELIGHT}/tokenizer/special_tokens_map.json", 574),
        (f"{_DELIGHT}/tokenizer/tokenizer_config.json", 855),
        (f"{_DELIGHT}/tokenizer/vocab.json", 1_059_962),
        (f"{_DELIGHT}/unet/config.json", 1_835),
        (f"{_DELIGHT}/unet/diffusion_pytorch_model.safetensors", 3_463_772_592),
        (f"{_DELIGHT}/vae/config.json", 787),
        (f"{_DELIGHT}/vae/diffusion_pytorch_model.safetensors", 167_335_342),
        (f"{_PAINT}/feature_extractor/preprocessor_config.json", 342),
        (f"{_PAINT}/image_encoder/config.json", 672),
        (f"{_PAINT}/image_encoder/model.safetensors", 1_264_217_240),
        (f"{_PAINT}/image_encoder/preprocessor_config.json", 466),
        (f"{_PAINT}/model_index.json", 620),
        (f"{_PAINT}/scheduler/scheduler_config.json", 387),
        (f"{_PAINT}/text_encoder/config.json", 613),
        (f"{_PAINT}/text_encoder/pytorch_model.bin", 1_361_671_895),
        (f"{_PAINT}/tokenizer/merges.txt", 524_619),
        (f"{_PAINT}/tokenizer/special_tokens_map.json", 460),
        (f"{_PAINT}/tokenizer/tokenizer_config.json", 807),
        (f"{_PAINT}/tokenizer/vocab.json", 1_059_962),
        (f"{_PAINT}/unet/config.json", 911),
        # a rede de pintura em meia precisão (3,7 GB) no lugar do .bin (7,3 GB): os mesmos 1.571 tensores
        (f"{_PAINT}/unet/diffusion_pytorch_model.safetensors", 3_722_161_032),
        (f"{_PAINT}/vae/config.json", 553),
        (f"{_PAINT}/vae/diffusion_pytorch_model.bin", 334_707_217),
    )),
    **_HUNYUAN_LICENSE,
))

_Z = "Tongyi-MAI/Z-Image-Turbo"

_register(EngineInfo(
    id="z-image-turbo",
    kind="image",
    name="Z-Image Turbo",
    description="Cria a imagem do objeto a partir de um texto, para depois virar 3D.",
    input_modes=("text",),
    devices=("gpu",),
    outputs_color=True,
    min_vram_gb=8.0,
    license_name="Apache 2.0",
    license_url="https://huggingface.co/Tongyi-MAI/Z-Image-Turbo",
    adapter="tesseract3d.engines.text2image:ZImageGenerator",
    downloads=tuple(ModelFile(_Z, name, size) for name, size in (
        ("model_index.json", 467),
        ("scheduler/scheduler_config.json", 173),
        ("text_encoder/config.json", 726),
        ("text_encoder/generation_config.json", 239),
        ("text_encoder/model-00001-of-00003.safetensors", 3_957_900_840),
        ("text_encoder/model-00002-of-00003.safetensors", 3_987_450_520),
        ("text_encoder/model-00003-of-00003.safetensors", 99_630_640),
        ("text_encoder/model.safetensors.index.json", 32_819),
        ("tokenizer/merges.txt", 1_671_853),
        ("tokenizer/tokenizer.json", 11_422_654),
        ("tokenizer/tokenizer_config.json", 9_732),
        ("tokenizer/vocab.json", 2_776_833),
        ("transformer/config.json", 473),
        ("transformer/diffusion_pytorch_model-00001-of-00003.safetensors", 9_973_693_184),
        ("transformer/diffusion_pytorch_model-00002-of-00003.safetensors", 9_973_714_824),
        ("transformer/diffusion_pytorch_model-00003-of-00003.safetensors", 4_672_282_880),
        ("transformer/diffusion_pytorch_model.safetensors.index.json", 48_969),
        ("vae/config.json", 805),
        ("vae/diffusion_pytorch_model.safetensors", 167_666_902),
    )),
    params=(
        ParamSpec("steps", "Passos", "int", 9, 4, 20, 1,
                  help="O modo Turbo foi feito para 9 passos."),
        _SEED,
    ),
))

_register(EngineInfo(
    id="debug-image",
    kind="image",
    name="Teste (imagem)",
    description="Gerador de teste: desenha um círculo colorido. Não usa IA.",
    input_modes=("text",),
    devices=("cpu",),
    outputs_color=True,
    min_vram_gb=0.0,
    license_name="—",
    license_url="",
    adapter="tesseract3d.engines.debug:DebugImage",
    params=(ParamSpec("delay", "Espera (s)", "float", 0.1, 0.0, 60.0, 0.1),),
    hidden=True,
))


def list_engines(include_hidden: bool = False, kind: str = "shape") -> list[EngineInfo]:
    """Motores de um tipo (por padrão, os que geram a forma 3D)."""
    return [e for e in ENGINES.values() if e.kind == kind and (include_hidden or not e.hidden)]


def list_models(include_hidden: bool = False) -> list[EngineInfo]:
    """Todos os modelos baixáveis: motores 3D, pintura de textura e texto → imagem."""
    return [e for e in ENGINES.values() if include_hidden or not e.hidden]


def get_engine_info(engine_id: str) -> EngineInfo:
    try:
        return ENGINES[engine_id]
    except KeyError:
        raise KeyError(f"Motor desconhecido: {engine_id}") from None
