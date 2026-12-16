"""Operações de malha: normalização, limpeza, low poly, quads, voxel e estilizado."""
from __future__ import annotations

import numpy as np

from .types import PolyMesh

# cor neutra (azul acinzentado) para modelos sem cor no estilo low poly
NEUTRAL_COLOR = np.array([184, 196, 210, 255], dtype=np.uint8)


def normalize(mesh: PolyMesh, size: float = 1.0) -> PolyMesh:
    """Maior dimensão = size, centralizado em X/Z e apoiado no chão (Y mínimo = 0)."""
    v = mesh.vertices
    lo, hi = v.min(0), v.max(0)
    extent = float((hi - lo).max())
    if extent <= 0:
        raise ValueError("Malha vazia ou sem volume.")
    out = (v - (lo + hi) / 2.0) * (size / extent)
    out[:, 1] -= out[:, 1].min()
    result = mesh.copy()
    result.vertices = out
    return result


LARGE_FACES = 1_000_000  # acima disso a limpeza usa o caminho vetorizado (4x mais rápido)


def _signed_volume(vertices: np.ndarray, faces: np.ndarray, chunk: int = 2_000_000) -> float:
    center = vertices.mean(axis=0)
    total = 0.0
    for s in range(0, len(faces), chunk):
        t = vertices[faces[s : s + chunk]] - center
        total += float(np.einsum("ij,ij->i", t[:, 0], np.cross(t[:, 1], t[:, 2])).sum())
    return total / 6.0


def _cleanup_large(mesh: PolyMesh, min_component_ratio: float) -> PolyMesh:
    """Limpeza vetorizada para malhas grandes: remove faces com vértice repetido e pedaços soltos
    pequenos, e deixa as normais para fora. Faces de área zero com três vértices distintos ficam:
    tirá-las abriria furos. As malhas dos motores já vêm soldadas; uma com mais vértices que faces
    tem triângulos soltos e é soldada antes."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    if len(mesh.vertices) > len(mesh.faces):
        _, first, inverse = np.unique(mesh.vertices, axis=0, return_index=True, return_inverse=True)
        mesh = PolyMesh(
            mesh.vertices[first],
            np.asarray(inverse).reshape(-1)[mesh.faces],
            vertex_colors=None if mesh.vertex_colors is None else mesh.vertex_colors[first],
            face_colors=mesh.face_colors,
        )
    v = np.asarray(mesh.vertices, dtype=np.float64)
    f = np.asarray(mesh.faces, dtype=np.int64)
    area = np.empty(len(f))
    step = 2_000_000
    for s in range(0, len(f), step):
        t = v[f[s : s + step]]
        area[s : s + step] = 0.5 * np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1)
    ok = (f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 0] != f[:, 2])
    f, area = f[ok], area[ok]
    face_colors = None if mesh.face_colors is None else mesh.face_colors[ok]
    n = len(v)
    rows = np.concatenate([f[:, 0], f[:, 1], f[:, 2]])
    cols = np.concatenate([f[:, 1], f[:, 2], f[:, 0]])
    graph = coo_matrix((np.ones(len(rows), dtype=np.int8), (rows, cols)), shape=(n, n))
    count, labels = connected_components(graph, directed=False)
    face_label = labels[f[:, 0]]
    comp_area = np.bincount(face_label, weights=area, minlength=count)
    keep = comp_area[face_label] >= comp_area.max() * min_component_ratio
    f = f[keep]
    if face_colors is not None:
        face_colors = face_colors[keep]
    used = np.zeros(n, dtype=bool)
    used[f.ravel()] = True
    index = np.nonzero(used)[0]
    remap = np.full(n, -1, dtype=np.int64)
    remap[index] = np.arange(len(index))
    f = remap[f]
    if _signed_volume(v[index], f) < 0:
        f = np.ascontiguousarray(f[:, ::-1])
    return PolyMesh(
        mesh.vertices[index],
        f,
        vertex_colors=None if mesh.vertex_colors is None else mesh.vertex_colors[index],
        face_colors=face_colors,
    )


def cleanup(mesh: PolyMesh, min_component_ratio: float = 0.005, large_faces: int = LARGE_FACES) -> PolyMesh:
    """Junta vértices, remove faces degeneradas, pedaços soltos pequenos e corrige a orientação."""
    import trimesh

    if mesh.n_faces > large_faces and mesh.faces.shape[1] == 3:
        return _cleanup_large(mesh, min_component_ratio)
    tm = mesh.to_trimesh()
    tm.merge_vertices()
    tm.update_faces(tm.nondegenerate_faces())
    tm.update_faces(tm.unique_faces())
    tm.remove_unreferenced_vertices()
    parts = tm.split(only_watertight=False)
    if len(parts) > 1:
        areas = np.array([p.area for p in parts])
        keep = [p for p, a in zip(parts, areas) if a >= areas.max() * min_component_ratio]
        tm = trimesh.util.concatenate(keep)
    trimesh.repair.fix_normals(tm, multibody=True)
    return PolyMesh.from_trimesh(tm)


def sample_colors(source: PolyMesh, points: np.ndarray, k: int = 4) -> np.ndarray | None:
    """Cor da malha de origem nos pontos dados (média ponderada dos vizinhos mais próximos)."""
    from scipy.spatial import cKDTree

    if source.vertex_colors is not None:
        ref_points, ref_colors = source.vertices, source.vertex_colors
    elif source.face_colors is not None:
        tris, face_index = source.triangulate()
        ref_points = source.vertices[tris].mean(axis=1)
        ref_colors = source.face_colors[face_index]
    else:
        return None
    k = max(1, min(k, len(ref_points)))
    dist, idx = cKDTree(ref_points).query(np.asarray(points, dtype=np.float64), k=k, workers=-1)
    if k == 1:
        dist, idx = dist[:, None], idx[:, None]
    weights = 1.0 / np.maximum(dist, 1e-9)
    weights /= weights.sum(axis=1, keepdims=True)
    colors = (ref_colors[idx].astype(np.float64) * weights[..., None]).sum(axis=1)
    return np.clip(np.round(colors), 0, 255).astype(np.uint8)


def decimate(mesh: PolyMesh, target_faces: int) -> PolyMesh:
    """Low poly: reduz para ~target_faces triângulos, mantendo as cores."""
    import fast_simplification

    tris, face_index = mesh.triangulate()
    if target_faces >= len(tris):
        return PolyMesh(
            mesh.vertices,
            tris,
            vertex_colors=mesh.vertex_colors,
            face_colors=None if mesh.face_colors is None else mesh.face_colors[face_index],
        )
    reduction = 1.0 - target_faces / len(tris)
    points, faces = fast_simplification.simplify(
        mesh.vertices.astype(np.float32), tris.astype(np.int32), target_reduction=reduction
    )
    out = PolyMesh(points, faces)
    out.vertex_colors = sample_colors(mesh, out.vertices)
    return out


def _canonical_quads(faces: np.ndarray) -> np.ndarray:
    """Converte quads com vértice repetido em triângulos (quarta coluna = -1)."""
    faces = np.asarray(faces, dtype=np.int64)
    if faces.shape[1] == 3:
        return faces
    out = faces.copy()
    for row in np.nonzero(
        (faces[:, 0] == faces[:, 1]) | (faces[:, 1] == faces[:, 2]) | (faces[:, 2] == faces[:, 3])
        | (faces[:, 3] == faces[:, 0]) | (faces[:, 0] == faces[:, 2]) | (faces[:, 1] == faces[:, 3])
    )[0]:
        uniq = list(dict.fromkeys(faces[row].tolist()))
        out[row] = (uniq + [-1, -1])[:4] if len(uniq) == 3 else [-2, -2, -2, -2]
    return out[out[:, 0] != -2]


def quad_remesh(mesh: PolyMesh, target_faces: int, smooth_iter: int = 2, crease_angle: float = 0.0) -> PolyMesh:
    """Retopologia em quads (Instant Meshes)."""
    import pynanoinstantmeshes as nim

    tris, _ = mesh.triangulate()
    # o Instant Meshes termina subdividindo cada face em ~4 quads puros
    coarse = max(int(target_faces) // 4, 8)
    verts, faces = nim.remesh(
        mesh.vertices.astype(np.float32),
        tris.astype(np.uint32),
        coarse,
        face_count=coarse,
        rosy=4,
        posy=4,
        creaseAngle=float(crease_angle),
        smooth_iter=int(smooth_iter),
        deterministic=True,
    )
    faces = _canonical_quads(np.asarray(faces))
    used = np.unique(faces[faces >= 0])
    remap = -np.ones(len(verts), dtype=np.int64)
    remap[used] = np.arange(len(used))
    faces = np.where(faces >= 0, remap[np.maximum(faces, 0)], -1)
    out = PolyMesh(np.asarray(verts)[used], faces)
    out.vertex_colors = sample_colors(mesh, out.vertices)
    return out


# cantos de cada face exposta do voxel (i, j, k), em unidades de índice, com normal para fora
_VOXEL_FACES = (
    ((0, 1), ((1, 0, 0), (1, 1, 0), (1, 1, 1), (1, 0, 1))),
    ((0, -1), ((0, 0, 0), (0, 0, 1), (0, 1, 1), (0, 1, 0))),
    ((1, 1), ((0, 1, 0), (0, 1, 1), (1, 1, 1), (1, 1, 0))),
    ((1, -1), ((0, 0, 0), (1, 0, 0), (1, 0, 1), (0, 0, 1))),
    ((2, 1), ((0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1))),
    ((2, -1), ((0, 0, 0), (0, 1, 0), (1, 1, 0), (1, 0, 0))),
)


def voxelize(mesh: PolyMesh, resolution: int = 32) -> PolyMesh:
    """Estilo blocos: só as faces externas dos voxels, em quads, com uma cor por bloco."""
    import trimesh

    tm = mesh.to_trimesh()
    pitch = float(tm.extents.max()) / max(int(resolution), 1)
    grid = tm.voxelized(pitch=pitch)
    try:
        grid = grid.fill()
    except Exception:
        pass
    occ = np.asarray(grid.matrix, dtype=bool)
    padded = np.pad(occ, 1)
    inner = (slice(1, -1),) * 3
    corners, centers = [], []
    for (axis, sign), offsets in _VOXEL_FACES:
        shift = list(inner)
        shift[axis] = slice(2, None) if sign > 0 else slice(None, -2)
        exposed = occ & ~padded[tuple(shift)]
        ijk = np.argwhere(exposed)
        if len(ijk):
            corners.append(ijk[:, None, :] + np.asarray(offsets)[None])
            centers.append(ijk)
    if not corners:
        raise ValueError("Resolução de voxel baixa demais para este modelo.")
    corners = np.concatenate(corners)  # (Q, 4, 3)
    centers = np.concatenate(centers)
    uniq, inverse = np.unique(corners.reshape(-1, 3), axis=0, return_inverse=True)
    faces = inverse.reshape(-1, 4)
    vertices = trimesh.transform_points(uniq.astype(np.float64) - 0.5, grid.transform)
    world_centers = trimesh.transform_points(centers.astype(np.float64), grid.transform)
    return PolyMesh(vertices, faces, face_colors=sample_colors(mesh, world_centers, k=3))


def _palette_quantize(colors: np.ndarray, k: int, seed: int = 0) -> np.ndarray:
    """k-means simples (k-means++) para reduzir as cores a uma paleta."""
    rgb = colors[:, :3].astype(np.float64)
    k = max(1, min(int(k), len(np.unique(np.round(rgb), axis=0))))
    rng = np.random.default_rng(seed)
    centers = [rgb[rng.integers(len(rgb))]]
    for _ in range(1, k):
        d2 = np.min(((rgb[:, None, :] - np.asarray(centers)[None]) ** 2).sum(-1), axis=1)
        if d2.sum() <= 0:
            break
        centers.append(rgb[rng.choice(len(rgb), p=d2 / d2.sum())])
    c = np.asarray(centers)
    labels = np.zeros(len(rgb), dtype=np.int64)
    for _ in range(30):
        labels = np.argmin(((rgb[:, None, :] - c[None]) ** 2).sum(-1), axis=1)
        new = np.array([rgb[labels == j].mean(0) if (labels == j).any() else c[j] for j in range(len(c))])
        if np.allclose(new, c):
            break
        c = new
    out = np.full((len(rgb), 4), 255, dtype=np.uint8)
    out[:, :3] = np.clip(np.round(c[labels]), 0, 255).astype(np.uint8)
    return out


def stylize_lowpoly(mesh: PolyMesh, target_faces: int = 800, palette_size: int = 10, seed: int = 0) -> PolyMesh:
    """Low poly estilizado: poucas faces, sombreamento chapado e paleta reduzida."""
    low = decimate(mesh, target_faces)
    tris = low.faces[:, :3]
    pts = low.vertices[tris]  # (F, 3, 3)
    bary = np.array([[1 / 3, 1 / 3, 1 / 3], [0.6, 0.2, 0.2], [0.2, 0.6, 0.2], [0.2, 0.2, 0.6]])
    samples = np.einsum("sk,fkd->fsd", bary, pts).reshape(-1, 3)
    colors = sample_colors(mesh, samples)
    if colors is None:
        face_colors = np.tile(NEUTRAL_COLOR, (len(tris), 1))
    else:
        mean = colors.reshape(len(tris), len(bary), 4).astype(np.float64).mean(axis=1)
        face_colors = _palette_quantize(mean, palette_size, seed)
    return PolyMesh(low.vertices, tris, face_colors=face_colors)
