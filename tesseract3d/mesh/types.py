"""PolyMesh: malha com triângulos e/ou quads, cores por vértice ou por face, e textura com mapa UV."""
from __future__ import annotations

import zipfile
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np


# compressão rápida: 18 milhões de faces em 6 s e 105 MB; o nível padrão (6) leva 24 s para 103 MB
NPZ_LEVEL = 1


def _as_rgba(colors: np.ndarray, count: int, what: str) -> np.ndarray:
    arr = np.asarray(colors)
    if arr.ndim != 2 or arr.shape[0] != count or arr.shape[1] not in (3, 4):
        raise ValueError(f"{what}: esperado ({count}, 3|4), recebido {arr.shape}")
    if arr.dtype.kind == "f":
        arr = np.clip(np.round(arr * 255.0 if arr.max(initial=0) <= 1.0 else arr), 0, 255)
    arr = arr.astype(np.uint8)
    if arr.shape[1] == 3:
        arr = np.concatenate([arr, np.full((count, 1), 255, np.uint8)], axis=1)
    return np.ascontiguousarray(arr)


@dataclass
class PolyMesh:
    """Malha poligonal.

    faces tem 3 colunas (só triângulos) ou 4 colunas (quads; um triângulo nesse formato
    tem -1 na quarta coluna).

    uv: (V, 2) em [0, 1], origem embaixo à esquerda (convenção do OBJ e do trimesh).
    texture: (H, W, 3) uint8, linha 0 no topo da imagem.
    """

    vertices: np.ndarray
    faces: np.ndarray
    vertex_colors: np.ndarray | None = None
    face_colors: np.ndarray | None = None
    uv: np.ndarray | None = None
    texture: np.ndarray | None = None

    def __post_init__(self) -> None:
        self.vertices = np.ascontiguousarray(self.vertices, dtype=np.float64).reshape(-1, 3)
        faces = np.asarray(self.faces, dtype=np.int64)
        if faces.ndim != 2 or faces.shape[1] not in (3, 4):
            raise ValueError("faces deve ter 3 ou 4 colunas")
        self.faces = np.ascontiguousarray(faces)
        if self.vertex_colors is not None:
            self.vertex_colors = _as_rgba(self.vertex_colors, len(self.vertices), "vertex_colors")
        if self.face_colors is not None:
            self.face_colors = _as_rgba(self.face_colors, len(self.faces), "face_colors")
        if self.uv is not None:
            uv = np.asarray(self.uv, dtype=np.float32)
            if uv.shape != (len(self.vertices), 2):
                raise ValueError(f"uv: esperado ({len(self.vertices)}, 2), recebido {uv.shape}")
            self.uv = np.ascontiguousarray(uv)
        if self.texture is not None:
            tex = np.asarray(self.texture)
            if tex.ndim != 3 or tex.shape[2] not in (3, 4):
                raise ValueError(f"texture: esperado (H, W, 3), recebido {tex.shape}")
            self.texture = np.ascontiguousarray(tex[:, :, :3].astype(np.uint8))

    # ---------- informações ----------

    @property
    def n_vertices(self) -> int:
        return int(len(self.vertices))

    @property
    def n_faces(self) -> int:
        return int(len(self.faces))

    def _is_tri(self) -> np.ndarray:
        if self.faces.shape[1] == 3:
            return np.ones(len(self.faces), dtype=bool)
        return self.faces[:, 3] < 0

    def counts(self) -> dict[str, int]:
        is_tri = self._is_tri()
        return {"triangles": int(is_tri.sum()), "quads": int((~is_tri).sum())}

    def stats(self) -> dict:
        size = (self.vertices.max(0) - self.vertices.min(0)) if self.n_vertices else np.zeros(3)
        return {
            "vertices": self.n_vertices,
            "faces": self.n_faces,
            **self.counts(),
            "size": [float(x) for x in size],
            "has_color": self.vertex_colors is not None or self.face_colors is not None or self.has_texture,
            "has_texture": self.has_texture,
            "texture_size": int(max(self.texture.shape[:2])) if self.has_texture else None,
        }

    @property
    def has_texture(self) -> bool:
        return self.uv is not None and self.texture is not None

    # ---------- conversões ----------

    def triangulate(self) -> tuple[np.ndarray, np.ndarray]:
        """Triângulos (T, 3) e, para cada um, o índice da face original."""
        index = np.arange(len(self.faces))
        if self.faces.shape[1] == 3:
            return self.faces.copy(), index
        is_tri = self._is_tri()
        tri = self.faces[is_tri][:, :3]
        quad = self.faces[~is_tri]
        tris = np.concatenate([tri, quad[:, [0, 1, 2]], quad[:, [0, 2, 3]]])
        face_index = np.concatenate([index[is_tri], index[~is_tri], index[~is_tri]])
        return tris, face_index

    def edges(self) -> np.ndarray:
        """Arestas únicas dos polígonos (sem a diagonal interna dos quads)."""
        f = self.faces
        is_tri = self._is_tri()
        t = f[is_tri][:, :3]
        parts = [t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]
        if f.shape[1] == 4:
            q = f[~is_tri]
            parts += [q[:, [0, 1]], q[:, [1, 2]], q[:, [2, 3]], q[:, [3, 0]]]
        e = np.sort(np.concatenate(parts), axis=1)
        return np.unique(e, axis=0) if len(e) else e.reshape(0, 2)

    def to_trimesh(self):
        import trimesh

        tris, face_index = self.triangulate()
        if self.has_texture:
            from PIL import Image
            from trimesh.visual import TextureVisuals
            from trimesh.visual.material import PBRMaterial

            material = PBRMaterial(baseColorTexture=Image.fromarray(self.texture), metallicFactor=0.0,
                                   roughnessFactor=0.9)
            visual = TextureVisuals(uv=self.uv, material=material)
            return trimesh.Trimesh(self.vertices, tris, visual=visual, process=False)
        if self.face_colors is not None:
            # vértices separados por face: cor chapada, sem mistura entre faces
            verts = self.vertices[tris.reshape(-1)]
            faces = np.arange(len(verts)).reshape(-1, 3)
            colors = np.repeat(self.face_colors[face_index], 3, axis=0)
            return trimesh.Trimesh(verts, faces, vertex_colors=colors, process=False)
        return trimesh.Trimesh(self.vertices, tris, vertex_colors=self.vertex_colors, process=False)

    @classmethod
    def from_trimesh(cls, mesh) -> "PolyMesh":
        colors = None
        visual = getattr(mesh, "visual", None)
        kind = getattr(visual, "kind", None)
        if kind == "vertex":
            colors = np.asarray(visual.vertex_colors)
        elif kind == "texture":
            try:
                colors = np.asarray(visual.to_color().vertex_colors)
            except Exception:
                colors = None
        if colors is not None and len(colors) != len(mesh.vertices):
            colors = None
        return cls(np.asarray(mesh.vertices), np.asarray(mesh.faces), vertex_colors=colors)

    def copy(self) -> "PolyMesh":
        return replace(
            self,
            vertices=self.vertices.copy(),
            faces=self.faces.copy(),
            vertex_colors=None if self.vertex_colors is None else self.vertex_colors.copy(),
            face_colors=None if self.face_colors is None else self.face_colors.copy(),
            uv=None if self.uv is None else self.uv.copy(),
            texture=None if self.texture is None else self.texture.copy(),
        )

    # ---------- arquivo ----------

    def save_npz(self, path: str | Path, compress: bool = True) -> None:
        """Salva em .npz. Sem compressão serve para arquivos temporários: é rápido, mas ocupa o triplo."""
        data = {"vertices": self.vertices.astype(np.float32), "faces": self.faces.astype(np.int32)}
        if self.vertex_colors is not None:
            data["vertex_colors"] = self.vertex_colors
        if self.face_colors is not None:
            data["face_colors"] = self.face_colors
        if self.uv is not None:
            data["uv"] = self.uv
        if self.texture is not None:
            data["texture"] = self.texture
        if not compress:
            np.savez(path, **data)
            return
        with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=NPZ_LEVEL) as archive:
            for name, array in data.items():
                with archive.open(name + ".npy", "w", force_zip64=True) as fh:
                    np.lib.format.write_array(fh, np.ascontiguousarray(array), allow_pickle=False)

    @classmethod
    def load_npz(cls, path: str | Path) -> "PolyMesh":
        with np.load(path) as data:
            return cls(
                data["vertices"],
                data["faces"],
                vertex_colors=data["vertex_colors"] if "vertex_colors" in data else None,
                face_colors=data["face_colors"] if "face_colors" in data else None,
                uv=data["uv"] if "uv" in data else None,
                texture=data["texture"] if "texture" in data else None,
            )
