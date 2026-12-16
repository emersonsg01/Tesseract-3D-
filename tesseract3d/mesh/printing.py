"""Preparação para impressão 3D: Z para cima, milímetros, na mesa e malha fechada."""
from __future__ import annotations

import numpy as np

from .types import PolyMesh


def _voxel_close(tm, resolution: int):
    """Refaz a malha por voxels: o resultado é sempre fechado (watertight)."""
    import trimesh
    from scipy import ndimage
    from skimage.measure import marching_cubes

    pitch = float(tm.extents.max()) / max(int(resolution), 8)
    grid = tm.voxelized(pitch=pitch)
    dense = np.asarray(grid.matrix, dtype=bool)
    dense = np.pad(dense, 3)
    dense = ndimage.binary_closing(dense, iterations=2)
    dense = ndimage.binary_fill_holes(dense)
    volume = np.pad(dense, 1).astype(np.float32)
    verts, faces, _n, _v = marching_cubes(volume, level=0.5, gradient_direction="descent")
    verts = verts - 4.0  # desfaz os preenchimentos (3 + 1)
    out = trimesh.Trimesh(trimesh.transform_points(verts, grid.transform), faces, process=True)
    trimesh.smoothing.filter_taubin(out, iterations=8)
    return out


def prepare_for_print(
    mesh: PolyMesh,
    height_mm: float = 100.0,
    repair: bool = True,
    repair_resolution: int = 192,
) -> tuple[PolyMesh, dict]:
    import trimesh

    if height_mm <= 0:
        raise ValueError("A altura precisa ser maior que zero.")
    src = mesh.to_trimesh()
    tm = trimesh.Trimesh(src.vertices.copy(), src.faces.copy(), process=False)
    # Y para cima (glTF) → Z para cima (fatiadores)
    tm.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, [1, 0, 0]))
    tm.merge_vertices()
    tm.update_faces(tm.nondegenerate_faces())
    tm.remove_unreferenced_vertices()

    repaired = False
    if repair and not tm.is_watertight:
        repaired = True
        trimesh.repair.fill_holes(tm)
        if not tm.is_watertight:
            tm = _voxel_close(tm, repair_resolution)
    trimesh.repair.fix_normals(tm, multibody=True)

    extents = tm.extents
    if extents[2] <= 0:
        raise ValueError("O modelo não tem altura.")
    tm.apply_scale(float(height_mm) / float(extents[2]))
    b = tm.bounds
    tm.apply_translation([-(b[0, 0] + b[1, 0]) / 2, -(b[0, 1] + b[1, 1]) / 2, -b[0, 2]])

    watertight = bool(tm.is_watertight)
    report = {
        "watertight": watertight,
        "repaired": repaired,
        "volume_cm3": float(abs(tm.volume)) / 1000.0 if watertight else None,
        "size_mm": [float(x) for x in tm.extents],
        "faces": int(len(tm.faces)),
    }
    return PolyMesh.from_trimesh(tm), report
