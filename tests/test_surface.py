"""Extração da superfície em blocos, testada com campos exatos (sem IA)."""
import numpy as np
import pytest
import torch
import trimesh

from tesseract3d.engines.surface import extract_surface, levels_for


def sphere(radius=0.5):
    return lambda p: radius - p.norm(dim=1)


def torus(big=0.5, small=0.15):
    def field(p):
        ring = torch.sqrt(p[:, 0] ** 2 + p[:, 2] ** 2) - big
        return small - torch.sqrt(ring**2 + p[:, 1] ** 2)

    return field


def plate(center_y, half_thickness, half_size=0.6):
    """Placa fina (caixa) com distância com sinal: positiva dentro."""

    def field(p):
        d = torch.stack(
            [p[:, 0].abs() - half_size, (p[:, 1] - center_y).abs() - half_thickness, p[:, 2].abs() - half_size],
            dim=1,
        )
        outside = d.clamp(min=0).norm(dim=1)
        inside = d.max(dim=1).values.clamp(max=0)
        return -(outside + inside)

    return field


class Counter:
    def __init__(self, field):
        self.field = field
        self.points = 0

    def __call__(self, p):
        self.points += len(p)
        return self.field(p)


def test_levels_halve_down_to_a_small_base():
    assert levels_for(2048) == [64, 128, 256, 512, 1024, 2048]
    assert levels_for(1536) == [48, 96, 192, 384, 768, 1536]
    assert levels_for(768) == [48, 96, 192, 384, 768]
    assert levels_for(64) == [64]


def test_sphere_in_many_tiles_is_closed_accurate_and_faces_out():
    verts, faces = extract_surface(sphere(), 128, bounds=1.0, dense_limit=32, tile=16)
    mesh = trimesh.Trimesh(verts, faces, process=False)
    assert mesh.is_watertight
    expected = 4 / 3 * np.pi * 0.5**3
    assert mesh.volume > 0  # normais para fora
    assert abs(mesh.volume - expected) / expected < 0.01
    assert np.abs(np.linalg.norm(verts, axis=1) - 0.5).max() < 2.0 / 128


def test_tiles_give_the_same_faces_as_one_dense_marching_cubes():
    from skimage.measure import marching_cubes

    n = 64
    verts, faces = extract_surface(torus(), n, bounds=1.0, dense_limit=16, tile=16)
    idx = torch.stack(torch.meshgrid(*(torch.arange(n + 1),) * 3, indexing="ij"), -1).reshape(-1, 3)
    dense = torus()(idx.float() * (2.0 / n) - 1.0).reshape((n + 1,) * 3).numpy()
    _, ref_faces, _, _ = marching_cubes(dense, 0.0)
    assert len(faces) == len(ref_faces)
    mesh = trimesh.Trimesh(verts, faces, process=False)
    assert mesh.is_watertight
    assert mesh.euler_number == 0  # um toro tem um furo


def test_only_the_region_near_the_surface_is_sampled():
    field = Counter(sphere())
    extract_surface(field, 128, bounds=1.0, dense_limit=32, tile=16)
    assert field.points < 0.3 * 129**3


def test_dense_only_when_the_resolution_fits_in_memory():
    verts, faces = extract_surface(sphere(), 32, bounds=1.0, dense_limit=64, tile=16)
    assert trimesh.Trimesh(verts, faces, process=False).is_watertight


def test_band_keeps_parts_thinner_than_the_coarse_grid():
    # a placa fica entre duas amostras da grade grossa (64 células: passo 1/32)
    thin = plate(center_y=1 / 64, half_thickness=0.012)
    verts, faces = extract_surface(thin, 256, bounds=1.0, band=0.05, dense_limit=64, tile=64)
    mesh = trimesh.Trimesh(verts, faces, process=False)
    assert mesh.is_watertight
    assert mesh.volume == pytest.approx(1.2 * 0.024 * 1.2, rel=0.05)
    with pytest.raises(ValueError):
        extract_surface(thin, 256, bounds=1.0, band=None, dense_limit=64, tile=64)


def test_empty_field_raises():
    with pytest.raises(ValueError):
        extract_surface(lambda p: -torch.ones(len(p)), 64, bounds=1.0)


def test_samples_exactly_on_the_surface_keep_the_mesh_closed():
    # octaedro |x|+|y|+|z| = 0,5 com passo 1/32: muitas amostras valem exatamente zero, várias
    # sobre as divisas entre blocos, e cada uma tem até três vizinhos do lado de dentro
    octahedron = lambda p: 0.5 - p.abs().sum(dim=1)  # noqa: E731
    verts, faces = extract_surface(octahedron, 64, bounds=1.0, dense_limit=64, tile=16)
    assert not ((faces[:, 0] == faces[:, 1]) | (faces[:, 1] == faces[:, 2]) | (faces[:, 0] == faces[:, 2])).any()
    assert trimesh.Trimesh(verts, faces, process=False).is_watertight
