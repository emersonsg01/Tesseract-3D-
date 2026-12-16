"""Mapa UV com o xatlas, preservando os quads onde a diagonal não virou costura."""
from __future__ import annotations

import numpy as np

from ..mesh.types import PolyMesh

# O xatlas 0.0.11 fica lento numa malha grande inteira (24 s com 80 mil faces) e chega a derrubar o
# processo (82 mil faces, violação de acesso). Separando a malha em pedaços deste tamanho, cada pedaço
# entra como uma malha própria no mesmo atlas: leva menos de um segundo e não cai.
PATCH_FACES = 4000


def _patches(mesh: PolyMesh) -> np.ndarray:
    """Agrupa as faces (quads inteiros) por posição e direção da normal; devolve o grupo de cada face."""
    n = mesh.n_faces
    k = -(-n // PATCH_FACES)
    if k <= 1:
        return np.zeros(n, dtype=np.int64)
    from scipy.cluster.vq import kmeans2

    tris, face_index = mesh.triangulate()
    t = mesh.vertices[tris]
    cross = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    normals = np.zeros((n, 3))
    np.add.at(normals, face_index, cross)
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
    centers = np.zeros((n, 3))
    np.add.at(centers, face_index, t.mean(axis=1))
    centers /= np.bincount(face_index, minlength=n)[:, None]
    lo, hi = mesh.vertices.min(0), mesh.vertices.max(0)
    centers = (centers - lo) / max(float((hi - lo).max()), 1e-12)
    features = np.hstack([centers, 0.35 * normals])
    _, labels = kmeans2(features, k, iter=10, minit="++", seed=0)
    return np.unique(labels, return_inverse=True)[1].reshape(-1)


def unwrap(mesh: PolyMesh, resolution: int = 2048, padding: int = 4) -> PolyMesh:
    """Desdobra a malha num atlas UV de `resolution` px, com `padding` px entre as ilhas.

    O xatlas trabalha em triângulos e duplica os vértices das costuras. Cada quad volta a ser
    quad quando os dois triângulos dele continuam ligados pela diagonal; senão, fica em dois
    triângulos. Cores por vértice e por face acompanham.
    """
    import xatlas

    tris, face_index = mesh.triangulate()
    group = _patches(mesh)[face_index]
    atlas = xatlas.Atlas()
    members = []
    for g in range(int(group.max()) + 1):
        sel = np.nonzero(group == g)[0]
        used, local = np.unique(tris[sel], return_inverse=True)
        atlas.add_mesh(mesh.vertices[used].astype(np.float32), local.reshape(-1, 3).astype(np.uint32))
        members.append((sel, used))
    pack = xatlas.PackOptions()
    pack.resolution = int(resolution)
    pack.padding = int(padding)
    atlas.generate(pack_options=pack)

    # junta os pedaços: vértices novos em sequência, triângulos na ordem de triangulate()
    vmaps, uv_parts = [], []
    new_tris = np.empty_like(tris)
    offset = 0
    for i, (sel, used) in enumerate(members):
        vm, ind, uv_i = atlas[i]
        ind = np.asarray(ind, dtype=np.int64)
        if len(ind) != len(sel):
            raise RuntimeError("O xatlas devolveu um número diferente de triângulos.")
        new_tris[sel] = ind + offset
        vmaps.append(used[np.asarray(vm, dtype=np.int64)])
        uv_parts.append(np.array(uv_i, dtype=np.float32))
        offset += len(vm)
    vmapping = np.concatenate(vmaps)
    uvs = np.concatenate(uv_parts)

    vertex_colors = None if mesh.vertex_colors is None else mesh.vertex_colors[vmapping]
    if mesh.faces.shape[1] == 3:
        faces, origin = new_tris, face_index
    else:
        # triangulate(): triângulos, depois as primeiras metades dos quads (0,1,2), depois as segundas (0,2,3)
        is_tri = mesh.faces[:, 3] < 0
        n_t, n_q = int(is_tri.sum()), int((~is_tri).sum())
        first = new_tris[n_t:n_t + n_q]
        second = new_tris[n_t + n_q:]
        merge = (first[:, 0] == second[:, 0]) & (first[:, 2] == second[:, 1])
        quad_origin = face_index[n_t:n_t + n_q]
        pad = lambda t: np.column_stack([t, np.full(len(t), -1, np.int64)])  # noqa: E731
        parts = [
            pad(new_tris[:n_t]),
            np.column_stack([first[merge], second[merge][:, 2]]),
            pad(first[~merge]),
            pad(second[~merge]),
        ]
        origins = [face_index[:n_t], quad_origin[merge], quad_origin[~merge], quad_origin[~merge]]
        faces = np.concatenate(parts)
        origin = np.concatenate(origins)
        order = np.argsort(origin, kind="stable")  # mantém a ordem das faces originais
        faces, origin = faces[order], origin[order]
    face_colors = None if mesh.face_colors is None else mesh.face_colors[origin]
    return PolyMesh(
        mesh.vertices[vmapping],
        faces,
        vertex_colors=vertex_colors,
        face_colors=face_colors,
        uv=np.clip(np.asarray(uvs, dtype=np.float32), 0.0, 1.0),
    )
