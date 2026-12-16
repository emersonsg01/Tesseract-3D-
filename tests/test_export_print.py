from __future__ import annotations

import numpy as np
import pytest
import trimesh

from tesseract3d.mesh import export, printing
from tesseract3d.mesh.pipeline import PostProcess, apply_postprocess
from tesseract3d.mesh.types import PolyMesh


# ---------- impressão ----------

def test_print_rotates_to_z_up_and_scales_to_height():
    tall = trimesh.creation.box(extents=(0.5, 2.0, 0.5))  # alto em Y (Y para cima)
    out, report = printing.prepare_for_print(PolyMesh.from_trimesh(tall), height_mm=120)
    lo, hi = out.vertices.min(0), out.vertices.max(0)
    assert hi[2] - lo[2] == pytest.approx(120.0)
    assert lo[2] == pytest.approx(0.0, abs=1e-6)
    assert report["watertight"] is True
    assert report["size_mm"][2] == pytest.approx(120.0)


def test_print_reports_volume_in_cm3():
    sphere = trimesh.creation.icosphere(subdivisions=5, radius=0.5)
    _, report = printing.prepare_for_print(PolyMesh.from_trimesh(sphere), height_mm=100)
    expected = 4 / 3 * np.pi * 50**3 / 1000  # cm³
    assert report["volume_cm3"] == pytest.approx(expected, rel=0.03)


def test_print_closes_small_hole():
    sphere = trimesh.creation.icosphere(subdivisions=3, radius=0.5)
    holed = PolyMesh(sphere.vertices, sphere.faces[1:])
    assert not holed.to_trimesh().is_watertight
    out, report = printing.prepare_for_print(holed, height_mm=50)
    assert report["watertight"] is True
    assert report["repaired"] is True


def test_print_closes_large_hole_with_voxel_remesh():
    sphere = trimesh.creation.icosphere(subdivisions=3, radius=0.5)
    top = sphere.triangles_center[:, 1] > 0.4
    holed = PolyMesh(sphere.vertices, sphere.faces[~top])
    out, report = printing.prepare_for_print(holed, height_mm=50, repair_resolution=96)
    assert report["watertight"] is True
    tm = out.to_trimesh()
    tm.merge_vertices()
    assert tm.is_watertight


# ---------- exportação ----------

@pytest.mark.parametrize("fmt", ["glb", "obj", "stl", "ply", "3mf"])
def test_export_formats_load_back(tmp_path, colored_sphere, fmt):
    path = tmp_path / f"modelo.{fmt}"
    written = export.export_mesh(colored_sphere, path, fmt)
    assert path in written and path.exists()
    loaded = trimesh.load(path, force="mesh")
    assert loaded.extents == pytest.approx(colored_sphere.to_trimesh().extents, rel=0.02)


def test_export_glb_keeps_vertex_colors(tmp_path, colored_sphere):
    path = tmp_path / "c.glb"
    export.export_mesh(colored_sphere, path, "glb")
    loaded = trimesh.load(path, force="mesh")
    assert loaded.visual.kind == "vertex"


def test_obj_keeps_quads(tmp_path, quad_and_tri):
    path = tmp_path / "q.obj"
    export.export_mesh(quad_and_tri, path, "obj")
    face_lines = [ln.split() for ln in path.read_text().splitlines() if ln.startswith("f ")]
    sizes = sorted(len(parts) - 1 for parts in face_lines)
    assert sizes == [3, 4]


def test_obj_with_face_colors_writes_materials(tmp_path, quad_and_tri):
    quad_and_tri.face_colors = np.array([[255, 0, 0, 255], [0, 0, 255, 255]], dtype=np.uint8)
    path = tmp_path / "cores.obj"
    written = export.export_mesh(quad_and_tri, path, "obj")
    mtl = tmp_path / "cores.mtl"
    assert mtl in written
    assert mtl.read_text().count("newmtl") == 2
    assert "mtllib cores.mtl" in path.read_text()


def test_unknown_format_is_rejected(tmp_path, quad_and_tri):
    with pytest.raises(ValueError):
        export.export_mesh(quad_and_tri, tmp_path / "x.abc", "abc")


def test_edges_bin_has_one_segment_per_edge(tmp_path, quad_and_tri):
    path = tmp_path / "edges.bin"
    count = export.write_edges_bin(quad_and_tri, path)
    assert count == 6
    assert path.stat().st_size == 6 * 2 * 3 * 4


# ---------- pipeline de pós-processamento ----------

@pytest.mark.parametrize(
    "mesh_type", ["original", "lowpoly", "quads", "voxel", "stylized"]
)
def test_apply_postprocess_each_mesh_type(colored_sphere, mesh_type):
    spec = PostProcess(mesh_type=mesh_type, target_faces=800, voxel_resolution=10, palette_size=5)
    out, info = apply_postprocess(colored_sphere, spec)
    assert out.n_faces > 0
    assert info["mesh_type"] == mesh_type
    assert info["faces"] == out.n_faces


def test_postprocess_rejects_unknown_type():
    with pytest.raises(ValueError):
        PostProcess(mesh_type="banana")


def test_postprocess_from_dict_ignores_unknown_keys():
    spec = PostProcess.from_dict({"mesh_type": "quads", "target_faces": 1234, "lixo": 1})
    assert spec.mesh_type == "quads" and spec.target_faces == 1234


# ---------- textura ----------

def _textured_mesh() -> PolyMesh:
    """Dois quads e um triângulo com UV e uma textura 32 x 16 (metade vermelha, metade azul)."""
    vertices = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [2, 0, 0], [2, 1, 0], [3, 0, 0]], dtype=float)
    faces = np.array([[0, 1, 2, 3], [1, 4, 5, 2], [4, 6, 5, -1]])
    uv = np.column_stack([vertices[:, 0] / 3.0, vertices[:, 1]])
    texture = np.zeros((16, 32, 3), np.uint8)
    texture[:, :16, 0] = 220
    texture[:, 16:, 2] = 220
    return PolyMesh(vertices, faces, uv=uv, texture=texture)


def test_glb_keeps_the_texture(tmp_path):
    import trimesh

    path = export.export_mesh(_textured_mesh(), tmp_path / "m.glb", "glb")[0]
    scene = trimesh.load(path)
    geom = next(iter(scene.geometry.values())) if hasattr(scene, "geometry") else scene
    assert geom.visual.kind == "texture"
    assert geom.visual.material.baseColorTexture.size == (32, 16)


def test_obj_with_texture_writes_vt_quads_mtl_and_png(tmp_path):
    import re

    from PIL import Image

    mesh = _textured_mesh()
    written = export.export_mesh(mesh, tmp_path / "modelo.obj", "obj")
    assert [p.name for p in written] == ["modelo.obj", "modelo.mtl", "modelo.png"]
    text = written[0].read_text(encoding="utf-8")
    assert "mtllib modelo.mtl" in text and "usemtl textura" in text
    assert len(re.findall(r"^vt ", text, flags=re.M)) == mesh.n_vertices
    assert re.search(r"^f (\d+)/\1 (\d+)/\2 (\d+)/\3 (\d+)/\4$", text, flags=re.M)
    assert re.search(r"^f (\d+)/\1 (\d+)/\2 (\d+)/\3$", text, flags=re.M)
    assert "map_Kd modelo.png" in written[1].read_text(encoding="utf-8")
    with Image.open(written[2]) as img:
        assert img.size == (32, 16)


def test_ply_of_textured_mesh_has_vertex_colors(tmp_path):
    import trimesh

    path = export.export_mesh(_textured_mesh(), tmp_path / "m.ply", "ply")[0]
    loaded = trimesh.load(path)
    assert loaded.visual.kind == "vertex"
    colors = np.asarray(loaded.visual.vertex_colors)
    assert colors[:, 0].max() >= 200 and colors[:, 2].max() >= 200  # as duas metades da textura
