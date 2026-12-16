from __future__ import annotations

import numpy as np
import pytest
import trimesh

from tesseract3d.mesh import ops
from tesseract3d.mesh.preview import render_preview
from tesseract3d.mesh.types import PolyMesh


# ---------- PolyMesh ----------

def test_triangulate_splits_quads_and_keeps_triangles(quad_and_tri):
    tris, face_index = quad_and_tri.triangulate()
    assert tris.shape == (3, 3)
    assert sorted(face_index.tolist()) == [0, 0, 1]
    assert [1, 4, 2] in tris.tolist()


def test_edges_follow_polygons_without_quad_diagonal(quad_and_tri):
    edges = {tuple(e) for e in quad_and_tri.edges().tolist()}
    assert edges == {(0, 1), (1, 2), (2, 3), (0, 3), (1, 4), (2, 4)}


def test_counts_triangles_and_quads(quad_and_tri):
    assert quad_and_tri.counts() == {"triangles": 1, "quads": 1}


def test_stats_reports_size(quad_and_tri):
    stats = quad_and_tri.stats()
    assert stats["vertices"] == 5
    assert stats["faces"] == 2
    assert stats["size"] == pytest.approx([2.0, 1.0, 0.0])


def test_to_trimesh_with_face_colors_gives_flat_colors(quad_and_tri):
    quad_and_tri.face_colors = np.array([[255, 0, 0, 255], [0, 255, 0, 255]], dtype=np.uint8)
    tm = quad_and_tri.to_trimesh()
    assert len(tm.faces) == 3
    colors = tm.visual.vertex_colors[tm.faces]  # (F, 3, 4)
    # cada triângulo tem as 3 cores iguais (sombreamento chapado)
    assert (colors == colors[:, :1, :]).all()
    assert {tuple(c) for c in colors[:, 0, :3].tolist()} == {(255, 0, 0), (0, 255, 0)}


def test_npz_roundtrip(tmp_path, colored_sphere):
    path = tmp_path / "m.npz"
    colored_sphere.save_npz(path)
    back = PolyMesh.load_npz(path)
    assert np.allclose(back.vertices, colored_sphere.vertices)
    assert (back.faces == colored_sphere.faces).all()
    assert (back.vertex_colors == colored_sphere.vertex_colors).all()
    assert back.face_colors is None


def test_from_trimesh_keeps_vertex_colors(colored_sphere):
    back = PolyMesh.from_trimesh(colored_sphere.to_trimesh())
    assert back.vertex_colors is not None
    assert back.n_faces == colored_sphere.n_faces


def test_rejects_faces_with_wrong_width():
    with pytest.raises(ValueError):
        PolyMesh(np.zeros((3, 3)), np.array([[0, 1, 2, 0, 1]]))


# ---------- operações ----------

def test_normalize_fits_unit_size_on_the_floor(colored_sphere):
    moved = PolyMesh(colored_sphere.vertices * 7 + [3, -2, 5], colored_sphere.faces)
    out = ops.normalize(moved)
    lo, hi = out.vertices.min(0), out.vertices.max(0)
    assert (hi - lo).max() == pytest.approx(1.0)
    assert lo[1] == pytest.approx(0.0)
    assert (lo[0] + hi[0]) / 2 == pytest.approx(0.0, abs=1e-9)
    assert (lo[2] + hi[2]) / 2 == pytest.approx(0.0, abs=1e-9)


def test_cleanup_removes_small_floaters(colored_sphere):
    big = colored_sphere.to_trimesh()
    small = trimesh.creation.icosphere(subdivisions=1, radius=0.02)
    small.apply_translation([3, 0, 0])
    small.visual.vertex_colors = [0, 255, 0, 255]
    merged = PolyMesh.from_trimesh(trimesh.util.concatenate([big, small]))
    out = ops.cleanup(merged)
    assert out.vertices[:, 0].max() < 1.0


def test_cleanup_fixes_inside_out_winding(colored_sphere):
    flipped = PolyMesh(colored_sphere.vertices, colored_sphere.faces[:, ::-1], colored_sphere.vertex_colors)
    assert flipped.to_trimesh().volume < 0
    out = ops.cleanup(flipped)
    assert out.to_trimesh().volume > 0


def test_decimate_hits_target_and_keeps_colors(colored_sphere):
    out = ops.decimate(colored_sphere, target_faces=2000)
    assert 1700 <= out.n_faces <= 2300
    assert out.vertex_colors is not None
    top = out.vertices[:, 1] > 0.2
    assert (out.vertex_colors[top, 0] > 150).all()  # parte de cima continua vermelha


def test_decimate_never_adds_faces(colored_sphere):
    out = ops.decimate(colored_sphere, target_faces=10**7)
    assert out.n_faces == colored_sphere.n_faces


def test_quad_remesh_produces_mostly_quads(colored_sphere):
    out = ops.quad_remesh(colored_sphere, target_faces=1500)
    counts = out.counts()
    total = counts["quads"] + counts["triangles"]
    assert counts["quads"] / total >= 0.8
    assert 600 <= total <= 3000
    assert out.vertex_colors is not None


def test_voxelize_box_gives_closed_quad_mesh(unit_box):
    out = ops.voxelize(unit_box, resolution=8)
    counts = out.counts()
    assert counts["triangles"] == 0
    assert counts["quads"] > 0
    tm = out.to_trimesh()
    tm.merge_vertices()
    assert tm.is_watertight
    assert tm.extents == pytest.approx([1.0, 1.0, 1.0], abs=0.26)


def test_voxelize_colors_each_face(colored_sphere):
    out = ops.voxelize(colored_sphere, resolution=12)
    assert out.face_colors is not None
    assert len(out.face_colors) == out.n_faces


def test_stylize_uses_small_palette_and_flat_faces(colored_sphere):
    out = ops.stylize_lowpoly(colored_sphere, target_faces=400, palette_size=4)
    assert out.n_faces <= 480
    assert out.face_colors is not None
    unique = np.unique(out.face_colors[:, :3], axis=0)
    assert 2 <= len(unique) <= 4
    reds = unique[:, 0] > 150
    blues = unique[:, 2] > 150
    assert reds.any() and blues.any()


def test_stylize_without_source_colors_uses_neutral_color(unit_box):
    out = ops.stylize_lowpoly(unit_box, target_faces=12, palette_size=6)
    assert len(np.unique(out.face_colors, axis=0)) == 1


def test_cleanup_of_huge_meshes_drops_floaters_and_degenerate_faces():
    big = trimesh.creation.icosphere(subdivisions=4, radius=1.0)
    small = trimesh.creation.icosphere(subdivisions=1, radius=0.01)
    small.apply_translation([3, 0, 0])
    both = trimesh.util.concatenate([big, small])
    faces = np.vstack([both.faces, [[0, 0, 1]]])  # face degenerada
    out = ops.cleanup(PolyMesh(both.vertices, faces), large_faces=10)  # força o caminho rápido
    assert out.n_faces == len(big.faces)
    assert out.n_vertices == len(big.vertices)
    tm = out.to_trimesh()
    assert tm.is_watertight and tm.volume > 0


def test_saves_are_compressed_unless_asked_not_to(colored_sphere, tmp_path):
    import zipfile

    colored_sphere.save_npz(tmp_path / "guardada.npz")
    colored_sphere.save_npz(tmp_path / "passagem.npz", compress=False)  # arquivo temporário entre processos
    kinds = {}
    for name in ("guardada.npz", "passagem.npz"):
        with zipfile.ZipFile(tmp_path / name) as archive:
            kinds[name] = {info.compress_type for info in archive.infolist()}
        back = PolyMesh.load_npz(tmp_path / name)
        assert np.array_equal(back.faces, colored_sphere.faces)
        assert np.array_equal(back.vertex_colors, colored_sphere.vertex_colors)
    assert kinds == {"guardada.npz": {zipfile.ZIP_DEFLATED}, "passagem.npz": {zipfile.ZIP_STORED}}


def test_fast_cleanup_welds_a_triangle_soup_first():
    # malha com cada triângulo solto: sem soldar, cada um vira um pedaço e a malha fica aberta
    sphere = trimesh.creation.icosphere(subdivisions=3)
    floater = trimesh.creation.icosphere(subdivisions=1, radius=0.05)
    floater.apply_translation([3, 0, 0])
    both = trimesh.util.concatenate([sphere, floater])
    soup = PolyMesh(both.vertices[both.faces].reshape(-1, 3), np.arange(3 * len(both.faces)).reshape(-1, 3))
    out = ops.cleanup(soup, large_faces=10)
    tm = trimesh.Trimesh(out.vertices, out.faces, process=False)
    assert out.n_faces == len(sphere.faces)
    assert tm.is_watertight and tm.volume > 0


# ---------- UV e textura ----------

def _textured_quad() -> PolyMesh:
    vertices = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], dtype=float)
    uv = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=np.float32)
    texture = np.zeros((8, 16, 3), dtype=np.uint8)
    texture[:4, :, 0] = 200  # metade de cima vermelha
    texture[4:, :, 2] = 200  # metade de baixo azul
    return PolyMesh(vertices, np.array([[0, 1, 2, 3]]), uv=uv, texture=texture)


def test_uv_and_texture_survive_save_load_and_copy(tmp_path):
    mesh = _textured_quad()
    for compress in (True, False):
        path = tmp_path / f"m{compress}.npz"
        mesh.save_npz(path, compress=compress)
        back = PolyMesh.load_npz(path)
        assert np.array_equal(back.uv, mesh.uv) and back.uv.dtype == np.float32
        assert np.array_equal(back.texture, mesh.texture) and back.texture.dtype == np.uint8
    copy = mesh.copy()
    copy.uv[0, 0] = 0.5
    copy.texture[0, 0, 0] = 7
    assert mesh.uv[0, 0] == 0.0 and mesh.texture[0, 0, 0] == 200
    stats = mesh.stats()
    assert stats["has_texture"] and stats["has_color"] and stats["texture_size"] == 16
    assert not PolyMesh(mesh.vertices, mesh.faces).stats()["has_texture"]


def test_textured_mesh_becomes_textured_trimesh():
    tm = _textured_quad().to_trimesh()
    assert tm.visual.kind == "texture"
    image = tm.visual.material.baseColorTexture
    assert image.size == (16, 8)
    assert np.allclose(tm.visual.uv, _textured_quad().uv)


def test_uv_must_match_vertex_count():
    mesh = _textured_quad()
    with pytest.raises(ValueError):
        PolyMesh(mesh.vertices, mesh.faces, uv=mesh.uv[:3], texture=mesh.texture)
    with pytest.raises(ValueError):
        PolyMesh(mesh.vertices, mesh.faces, uv=mesh.uv, texture=np.zeros((4, 4), np.uint8))


def _quad(size, z, color):
    v = np.array([[-size, -size, z], [size, -size, z], [size, size, z], [-size, size, z]], float)
    return v, np.full((4, 4), [*color, 255], np.uint8)


def test_preview_shows_the_nearest_surface_shaded_on_a_clear_background():
    front_v, front_c = _quad(0.3, 0.1, (220, 30, 30))  # vermelho, mais perto da câmera
    back_v, back_c = _quad(0.5, -0.1, (30, 30, 220))  # azul, maior e atrás (vem antes na lista)
    mesh = PolyMesh(np.vstack([back_v, front_v]), [[0, 1, 2, 3], [4, 5, 6, 7]],
                    vertex_colors=np.vstack([back_c, front_c]))
    img = render_preview(mesh, size=128)
    assert img.size == (128, 128) and img.mode == "RGBA"
    r, g, b, a = img.getpixel((64, 64))
    assert a == 255 and r > 100 and b < 60  # o centro mostra o quadrado da frente
    assert img.getpixel((1, 1))[3] == 0  # fundo transparente
    alpha = np.asarray(img)[:, :, 3]
    blue = (np.asarray(img)[:, :, 2] > 100) & (alpha == 255)
    assert blue.any()  # o de trás aparece em volta


def test_preview_of_a_mesh_without_colors_is_grey():
    v, _ = _quad(0.5, 0.0, (0, 0, 0))
    img = render_preview(PolyMesh(v, [[0, 1, 2, 3]]), size=64)
    r, g, b, a = img.getpixel((32, 32))
    assert a == 255 and abs(r - g) < 8 and abs(g - b) < 12 and r > 60
