"""Textura: rasterizador 2D, mapa UV, campo de cor e cozimento."""
from __future__ import annotations

import numpy as np
import pytest

from tesseract3d.mesh.types import PolyMesh


def _quad_cube(n: int = 4) -> PolyMesh:
    """Cubo de lado 1 feito de quads (n x n por lado), com os vértices das arestas compartilhados."""
    verts, faces = [], []
    g = np.linspace(-0.5, 0.5, n + 1)
    for axis in range(3):
        u, v = [a for a in range(3) if a != axis]
        for sign in (-1, 1):
            base = len(verts)
            for i in range(n + 1):
                for j in range(n + 1):
                    p = np.zeros(3)
                    p[axis], p[u], p[v] = 0.5 * sign, g[i], g[j]
                    verts.append(p)
            for i in range(n):
                for j in range(n):
                    a = base + i * (n + 1) + j
                    quad = [a, a + n + 1, a + n + 2, a + 1]
                    faces.append(quad if sign > 0 else quad[::-1])
    uniq, inverse = np.unique(np.round(np.array(verts), 9), axis=0, return_inverse=True)
    return PolyMesh(uniq, inverse.reshape(-1)[np.array(faces)])


def _area(mesh: PolyMesh) -> float:
    tris, _ = mesh.triangulate()
    t = mesh.vertices[tris]
    return float(0.5 * np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1).sum())


# ---------- rasterizador 2D ----------

def test_raster_covers_a_triangle_with_correct_barycentrics():
    from tesseract3d.texture.raster import rasterize_2d

    points = np.array([[0, 0], [8, 0], [0, 8]], dtype=float)
    face_id, bary = rasterize_2d(points, np.array([[0, 1, 2]]), 8, 8)
    assert face_id.shape == (8, 8) and bary.shape == (8, 8, 3)
    covered = face_id == 0
    # centro do pixel em (x+0,5; y+0,5): dentro quando x + y <= 7
    expected = np.add.outer(np.arange(8), np.arange(8)) <= 7
    assert covered.sum() == 36 and np.array_equal(covered, expected)
    assert np.all(face_id[~covered] == -1)
    assert np.allclose(bary[covered].sum(axis=1), 1.0)
    assert bary[1, 1, 0] == pytest.approx(1 - 1.5 / 8 - 1.5 / 8)
    assert bary[1, 1, 1] == pytest.approx(1.5 / 8)


def test_raster_lowest_face_wins_and_big_triangles_split_into_batches():
    from tesseract3d.texture.raster import rasterize_2d

    points = np.array([[0, 0], [64, 0], [0, 64], [64, 64]], dtype=float)
    faces = np.array([[3, 2, 1], [0, 1, 2], [0, 1, 3]])
    face_id, _ = rasterize_2d(points, faces, 64, 64, batch=100)
    upper_left = np.add.outer(np.arange(64), np.arange(64)) <= 62  # x + y + 1 < 64
    assert np.all(face_id[upper_left] == 1)
    assert np.all(face_id[~upper_left] == 0)


# ---------- desdobramento UV ----------

def test_unwrap_keeps_positions_and_quads():
    from tesseract3d.texture.uv import unwrap

    cube = _quad_cube(4)
    out = unwrap(cube, resolution=512, padding=2)
    assert out.uv is not None and out.uv.shape == (out.n_vertices, 2)
    assert out.uv.min() >= 0.0 and out.uv.max() <= 1.0
    originals = {tuple(p) for p in np.round(cube.vertices, 9)}
    assert all(tuple(p) in originals for p in np.round(out.vertices, 9))
    assert out.n_vertices > cube.n_vertices  # costuras duplicam vértices
    assert out.counts()["quads"] >= 0.8 * cube.n_faces
    assert _area(out) == pytest.approx(_area(cube), abs=1e-9)


def test_unwrap_carries_vertex_colors():
    from tesseract3d.texture.uv import unwrap

    cube = _quad_cube(3)
    colors = np.zeros((cube.n_vertices, 4), np.uint8)
    colors[:, 0] = (cube.vertices[:, 0] > 0) * 200
    colors[:, 3] = 255
    cube.vertex_colors = colors
    out = unwrap(cube, resolution=256, padding=2)
    assert np.array_equal(out.vertex_colors[:, 0], (out.vertices[:, 0] > 0) * 200)


def test_unwrap_handles_a_big_closed_mesh_quickly():
    """O xatlas sozinho derruba o processo numa esfera de 82 mil faces; em pedaços, funciona e é rápido."""
    import time

    import trimesh

    from tesseract3d.texture.uv import unwrap

    tm = trimesh.creation.icosphere(subdivisions=6)
    mesh = PolyMesh(tm.vertices, tm.faces)
    started = time.time()
    out = unwrap(mesh, resolution=2048, padding=4)
    assert time.time() - started < 30
    assert out.n_faces == mesh.n_faces
    assert _area(out) == pytest.approx(_area(mesh), rel=1e-6)
    assert out.uv.min() >= 0.0 and out.uv.max() <= 1.0


# ---------- campo de cor e cozimento ----------

def _plane_field() -> "object":
    """Campo sobre o plano z=0: vermelho cresce com x, verde com y, azul fixo em 90."""
    from tesseract3d.texture.field import ColorField

    g = (np.arange(300) + 0.5) / 300
    x, y = np.meshgrid(g, g)
    points = np.column_stack([x.ravel(), y.ravel(), np.zeros(x.size)]).astype(np.float32)
    colors = np.column_stack([40 + 200 * points[:, 0], 40 + 200 * points[:, 1], np.full(len(points), 90)])
    return ColorField(points, colors.astype(np.uint8))


def test_field_samples_nearest_colors(tmp_path):
    from tesseract3d.texture.field import ColorField, field_key

    field = ColorField(np.array([[0, 0, 0], [1, 0, 0]], np.float32), np.array([[255, 0, 0], [0, 0, 255]], np.uint8))
    out = field.sample(np.array([[0.01, 0, 0], [0.99, 0.01, 0]]), k=1)
    assert out.tolist() == [[255, 0, 0], [0, 0, 255]]
    mixed = field.sample(np.array([[0.5, 0, 0]]), k=2)[0]
    assert abs(int(mixed[0]) - 127) <= 1 and abs(int(mixed[2]) - 127) <= 1
    field.save(tmp_path / "f.npz")
    back = ColorField.load(tmp_path / "f.npz")
    assert len(back) == 2 and np.array_equal(back.colors, field.colors)
    assert field_key("projection", 2048, True) == "projection-2048"
    assert field_key("paint", 4096, True) == "paint-4096-delight"
    assert field_key("paint", 1024, False) == "paint-1024"


def test_bake_reproduces_a_gradient():
    from tesseract3d.texture.bake import bake_texture

    vertices = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], dtype=float)
    uv = 0.1 + 0.8 * vertices[:, :2]
    plane = PolyMesh(vertices, np.array([[0, 1, 2, 3]]), uv=uv)
    size = 128
    tex = bake_texture(plane, _plane_field(), size)
    assert tex.shape == (size, size, 3) and tex.dtype == np.uint8
    c = (np.arange(size) + 0.5) / size
    u, v = np.meshgrid(c, 1 - c)  # linha 0 da imagem = v alto
    x, y = (u - 0.1) / 0.8, (v - 0.1) / 0.8
    inside = (x >= 0.01) & (x <= 0.99) & (y >= 0.01) & (y <= 0.99)
    expected = np.stack([40 + 200 * x, 40 + 200 * y, np.full_like(x, 90)], axis=-1)
    err = np.abs(tex.astype(float) - expected)[inside].mean()
    assert err < 3
    band = (x > -0.06) & (x < 1.06) & (y > -0.06) & (y < 1.06) & ~inside  # até ~6 px fora da ilha
    assert np.all(tex[band][:, 2] > 50)


def test_huge_mesh_gets_vertex_colors_not_uv(monkeypatch, colored_sphere):
    from tesseract3d.texture import bake

    monkeypatch.setattr(bake, "UV_MAX_FACES", 100)
    out = bake.apply_field(colored_sphere, _plane_field(), 1024, "original")
    assert out.uv is None and out.texture is None
    assert out.vertex_colors is not None and len(out.vertex_colors) == colored_sphere.n_vertices


def test_lowpoly_with_field_has_uv_texture(colored_sphere):
    from tesseract3d.mesh.pipeline import PostProcess, apply_postprocess

    spec = PostProcess(mesh_type="lowpoly", target_faces=500, texture="projection", texture_size=1000)
    assert spec.texture_size == 1024
    out, info = apply_postprocess(colored_sphere, spec, field=_plane_field())
    assert out.has_texture and out.texture.shape == (1024, 1024, 3)
    assert info["texture"] == "projection" and info["texture_size"] == 1024 and info["has_texture"]
    plain, plain_info = apply_postprocess(colored_sphere, PostProcess(mesh_type="lowpoly", target_faces=500))
    assert not plain.has_texture and plain_info["texture"] == "none"
    with pytest.raises(ValueError):
        PostProcess(texture="mágica")
