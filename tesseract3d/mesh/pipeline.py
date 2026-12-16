"""Pós-processamento: transforma a malha bruta no tipo de malha escolhido."""
from __future__ import annotations

from dataclasses import asdict, dataclass, fields
from typing import TYPE_CHECKING

from . import ops
from .types import PolyMesh

if TYPE_CHECKING:
    from ..texture.field import ColorField

MESH_TYPES = {
    "original": "Triângulos originais",
    "lowpoly": "Low poly",
    "quads": "Quads",
    "voxel": "Voxel",
    "stylized": "Low poly estilizado",
}

TEXTURES = {
    "none": "Nenhuma",
    "projection": "Projeção da foto",
    "paint": "Pintura por IA",
}
TEXTURE_SIZES = (1024, 2048, 4096)
TEXTURED_TYPES = ("original", "lowpoly", "quads")  # voxel e estilizado usam a cor por vértice da base


def _clamp(value, lo, hi):
    return max(lo, min(hi, value))


@dataclass
class PostProcess:
    mesh_type: str = "original"
    target_faces: int = 20000
    voxel_resolution: int = 40
    palette_size: int = 10
    remove_floaters: bool = True
    texture: str = "none"
    texture_size: int = 2048
    delight: bool = True

    def __post_init__(self) -> None:
        if self.mesh_type not in MESH_TYPES:
            raise ValueError(f"Tipo de malha desconhecido: {self.mesh_type}")
        if self.texture not in TEXTURES:
            raise ValueError(f"Textura desconhecida: {self.texture}. Use none, projection ou paint.")
        self.texture_size = min(TEXTURE_SIZES, key=lambda s: abs(s - int(self.texture_size)))
        self.delight = bool(self.delight)
        self.target_faces = int(_clamp(int(self.target_faces), 12, 2_000_000))
        self.voxel_resolution = int(_clamp(int(self.voxel_resolution), 4, 256))
        self.palette_size = int(_clamp(int(self.palette_size), 2, 64))
        self.remove_floaters = bool(self.remove_floaters)

    @classmethod
    def from_dict(cls, data: dict | None) -> "PostProcess":
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in (data or {}).items() if k in known})

    def to_dict(self) -> dict:
        return asdict(self)


def apply_postprocess(raw: PolyMesh, spec: PostProcess,
                      field: "ColorField | None" = None) -> tuple[PolyMesh, dict]:
    """Limpa e converte a malha. Com um campo de cor (textura pedida), a cor vem do campo."""
    base = ops.cleanup(raw) if spec.remove_floaters else raw
    textured = field is not None and spec.texture != "none"
    if textured:
        base = base.copy()
        rgba = base.vertex_colors if base.vertex_colors is not None else ops.NEUTRAL_COLOR[None].repeat(base.n_vertices, 0)
        rgba = rgba.copy()
        rgba[:, :3] = field.sample(base.vertices)
        base.vertex_colors = rgba
    if spec.mesh_type == "original":
        out = base
    elif spec.mesh_type == "lowpoly":
        out = ops.decimate(base, spec.target_faces)
    elif spec.mesh_type == "quads":
        out = ops.quad_remesh(base, spec.target_faces)
    elif spec.mesh_type == "voxel":
        out = ops.voxelize(base, spec.voxel_resolution)
    else:
        out = ops.stylize_lowpoly(base, spec.target_faces, spec.palette_size)
    if textured and spec.mesh_type in TEXTURED_TYPES:
        from ..texture.bake import apply_field

        out = apply_field(out, field, spec.texture_size, spec.mesh_type)
    info = {
        "mesh_type": spec.mesh_type,
        "label": MESH_TYPES[spec.mesh_type],
        **out.stats(),
        "texture": spec.texture if textured else "none",
    }
    return out, info
