"""Exportação: GLB, OBJ (mantém quads), STL, PLY e 3MF; arestas para o modo arame.

Com textura: o GLB leva a imagem embutida; o OBJ sai com MTL e PNG ao lado; PLY e 3MF recebem a cor
por vértice; STL é só a forma.
"""
from __future__ import annotations

import io
from pathlib import Path

import numpy as np

from .types import PolyMesh

FORMATS = {
    "glb": "GLB (jogos, web, Blender)",
    "obj": "OBJ (mantém quads)",
    "stl": "STL (impressão)",
    "3mf": "3MF (impressão)",
    "ply": "PLY (cor por vértice)",
}


def _vertex_color_version(mesh: PolyMesh) -> PolyMesh:
    """A mesma malha sem UV: a cor vem da cor por vértice ou, se faltar, da textura no UV de cada vértice."""
    colors = mesh.vertex_colors
    if colors is None and mesh.has_texture:
        h, w = mesh.texture.shape[:2]
        col = np.clip((mesh.uv[:, 0] * w).astype(np.int64), 0, w - 1)
        row = np.clip(((1.0 - mesh.uv[:, 1]) * h).astype(np.int64), 0, h - 1)
        colors = mesh.texture[row, col]
    return PolyMesh(mesh.vertices, mesh.faces, vertex_colors=colors, face_colors=mesh.face_colors)


def export_mesh(mesh: PolyMesh, path: str | Path, fmt: str) -> list[Path]:
    fmt = fmt.lower().lstrip(".")
    if fmt not in FORMATS:
        raise ValueError(f"Formato não suportado: {fmt}")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if fmt == "obj":
        return write_obj(mesh, path)
    if mesh.has_texture and fmt != "glb":
        mesh = _vertex_color_version(mesh)
    tm = mesh.to_trimesh()
    if fmt == "glb":
        data = tm.export(file_type="glb", include_normals=True)
    else:
        data = tm.export(file_type=fmt)
    path.write_bytes(data if isinstance(data, (bytes, bytearray)) else str(data).encode("utf-8"))
    return [path]


def _write_faces(out: io.StringIO, faces1: np.ndarray) -> None:
    """faces1: índices começando em 1; 0 marca a quarta posição vazia de um triângulo."""
    if len(faces1) == 0:
        return
    if faces1.shape[1] == 3:
        np.savetxt(out, faces1, fmt="f %d %d %d")
        return
    is_tri = faces1[:, 3] == 0
    if is_tri.any():
        np.savetxt(out, faces1[is_tri][:, :3], fmt="f %d %d %d")
    if (~is_tri).any():
        np.savetxt(out, faces1[~is_tri], fmt="f %d %d %d %d")


def _write_textured_obj(mesh: PolyMesh, path: Path) -> list[Path]:
    """OBJ com UV: cada vértice tem o seu vt (mesmo índice), MTL com map_Kd e a textura em PNG."""
    from PIL import Image

    mtl_path, png_path = path.with_suffix(".mtl"), path.with_suffix(".png")
    Image.fromarray(mesh.texture).save(png_path, optimize=True)
    mtl_path.write_text(
        "# Tesseract 3D Studio\nnewmtl textura\nKa 0 0 0\nKd 1 1 1\nKs 0 0 0\nillum 1\n"
        f"map_Kd {png_path.name}\n",
        encoding="utf-8",
    )
    out = io.StringIO()
    out.write(f"# Tesseract 3D Studio\nmtllib {mtl_path.name}\n")
    np.savetxt(out, mesh.vertices, fmt="v %.6f %.6f %.6f")
    np.savetxt(out, mesh.uv, fmt="vt %.6f %.6f")
    out.write("usemtl textura\n")
    faces1 = np.where(mesh.faces >= 0, mesh.faces + 1, 0)
    if faces1.shape[1] == 3:
        np.savetxt(out, np.repeat(faces1, 2, axis=1), fmt="f %d/%d %d/%d %d/%d")
    else:
        is_tri = faces1[:, 3] == 0
        if is_tri.any():
            np.savetxt(out, np.repeat(faces1[is_tri][:, :3], 2, axis=1), fmt="f %d/%d %d/%d %d/%d")
        if (~is_tri).any():
            np.savetxt(out, np.repeat(faces1[~is_tri], 2, axis=1), fmt="f %d/%d %d/%d %d/%d %d/%d")
    path.write_text(out.getvalue(), encoding="utf-8")
    return [path, mtl_path, png_path]


def write_obj(mesh: PolyMesh, path: str | Path) -> list[Path]:
    path = Path(path)
    if mesh.has_texture:
        return _write_textured_obj(mesh, path)
    written = [path]
    out = io.StringIO()
    out.write("# Tesseract 3D Studio\n")
    groups = None
    if mesh.face_colors is not None:
        palette, inverse = np.unique(mesh.face_colors, axis=0, return_inverse=True)
        inverse = np.asarray(inverse).reshape(-1)
        mtl_path = path.with_suffix(".mtl")
        lines = ["# Tesseract 3D Studio"]
        for i, c in enumerate(palette):
            r, g, b, a = (c / 255.0).tolist()
            lines += [f"newmtl cor_{i}", f"Kd {r:.4f} {g:.4f} {b:.4f}", "Ka 0 0 0", "Ks 0 0 0", f"d {a:.4f}", "illum 1", ""]
        mtl_path.write_text("\n".join(lines), encoding="utf-8")
        written.append(mtl_path)
        out.write(f"mtllib {mtl_path.name}\n")
        groups = (palette, inverse)

    if mesh.face_colors is None and mesh.vertex_colors is not None:
        data = np.hstack([mesh.vertices, mesh.vertex_colors[:, :3] / 255.0])
        np.savetxt(out, data, fmt="v %.6f %.6f %.6f %.4f %.4f %.4f")
    else:
        np.savetxt(out, mesh.vertices, fmt="v %.6f %.6f %.6f")

    faces1 = np.where(mesh.faces >= 0, mesh.faces + 1, 0)
    if groups is None:
        _write_faces(out, faces1)
    else:
        palette, inverse = groups
        for i in range(len(palette)):
            out.write(f"usemtl cor_{i}\n")
            _write_faces(out, faces1[inverse == i])
    path.write_text(out.getvalue(), encoding="utf-8")
    return written


def write_edges_bin(mesh: PolyMesh, path: str | Path, max_edges: int = 1_500_000) -> int:
    """Segmentos (float32, E x 2 x 3) para desenhar o arame no visualizador."""
    edges = mesh.edges()
    if len(edges) > max_edges:
        edges = edges[np.linspace(0, len(edges) - 1, max_edges).astype(np.int64)]
    segments = mesh.vertices[edges].astype(np.float32)
    Path(path).write_bytes(segments.tobytes())
    return int(len(edges))
