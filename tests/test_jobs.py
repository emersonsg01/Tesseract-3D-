"""Fila de trabalhos com o worker de verdade (processo separado) e o motor de teste."""
from __future__ import annotations

import json
import time

import pytest
from PIL import Image

from tesseract3d.engines.debug import prompt_color
from tesseract3d.events import EventBus
from tesseract3d.jobs import JobManager, JobSpec
from tesseract3d.mesh.types import PolyMesh
from tesseract3d.paths import AppPaths


@pytest.fixture
def manager(tmp_path):
    mgr = JobManager(AppPaths(tmp_path / "data"), EventBus())
    yield mgr
    mgr.shutdown()


def _spec(assets_dir, **kw):
    base = dict(
        engine="debug-sphere",
        images={"front": str(assets_dir / "chair.png")},
        params={"delay": 0.05},
        remove_bg=False,
        postprocess={"mesh_type": "lowpoly", "target_faces": 300},
        name="cadeira",
    )
    base.update(kw)
    return JobSpec(**base)


def test_job_runs_to_done_with_variant_files(manager, assets_dir):
    job = manager.submit(_spec(assets_dir))
    job = manager.wait(job.id, timeout=120)
    assert job.status == "done", job.error
    assert job.device_used == "cpu"
    variant = job.variants[0]
    assert variant["stats"]["faces"] <= 360
    for key in ("preview", "edges", "mesh"):
        assert manager.variant_file(job.id, variant["id"], key).exists()
    assert manager.raw_mesh_path(job.id).exists()
    assert job.thumbnail and (manager.paths.jobs_dir / job.id / job.thumbnail).exists()


def test_events_report_progress(manager, assets_dir):
    seen = []
    manager.events.subscribe_callback(lambda ev: seen.append(ev))
    job = manager.wait(manager.submit(_spec(assets_dir)).id, timeout=120)
    statuses = [ev["job"]["status"] for ev in seen if ev.get("type") == "job" and ev["job"]["id"] == job.id]
    assert "running" in statuses and statuses[-1] == "done"


def test_engine_error_marks_job_as_error(manager, assets_dir):
    job = manager.wait(manager.submit(_spec(assets_dir, params={"fail": True})).id, timeout=120)
    assert job.status == "error"
    assert "teste" in job.error.lower()
    # o worker continua vivo para o próximo trabalho
    ok = manager.wait(manager.submit(_spec(assets_dir)).id, timeout=120)
    assert ok.status == "done"


def test_cancel_running_job(manager, assets_dir):
    job = manager.submit(_spec(assets_dir, params={"delay": 30}))
    deadline = time.time() + 60
    while manager.get(job.id).status != "running" and time.time() < deadline:
        time.sleep(0.05)
    manager.cancel(job.id)
    assert manager.wait(job.id, timeout=30).status == "cancelled"
    nxt = manager.wait(manager.submit(_spec(assets_dir)).id, timeout=120)
    assert nxt.status == "done"


def test_add_variant_and_export(manager, assets_dir, tmp_path):
    job = manager.wait(manager.submit(_spec(assets_dir)).id, timeout=120)
    variant = manager.add_variant(job.id, {"mesh_type": "voxel", "voxel_resolution": 10})
    assert variant["postprocess"]["mesh_type"] == "voxel"
    assert len(manager.get(job.id).variants) == 2
    out = manager.export(job.id, variant["id"], "stl", tmp_path / "saida" / "cubo.stl", print_height_mm=80)
    assert out[0].exists()
    report = manager.print_check(job.id, variant["id"], height_mm=80)
    assert report["size_mm"][2] == pytest.approx(80, abs=0.5)


def test_batch_auto_export(manager, assets_dir, tmp_path):
    out_dir = tmp_path / "lote"
    jobs = [
        manager.submit(_spec(assets_dir, name=n, export={"formats": ["glb", "stl"], "dir": str(out_dir)}, batch_id="b1"))
        for n in ("a", "b")
    ]
    for j in jobs:
        assert manager.wait(j.id, timeout=120).status == "done"
    assert sorted(p.name for p in out_dir.iterdir()) == ["a.glb", "a.stl", "b.glb", "b.stl"]


def test_history_survives_restart_and_interrupted_jobs(tmp_path, assets_dir):
    paths = AppPaths(tmp_path / "data")
    first = JobManager(paths, EventBus())
    done = first.wait(first.submit(_spec(assets_dir)).id, timeout=120)
    first.shutdown()
    # simula um trabalho que estava rodando quando o programa fechou
    ghost = paths.jobs_dir / "fantasma"
    ghost.mkdir(parents=True)
    data = json.loads((paths.jobs_dir / done.id / "job.json").read_text(encoding="utf-8"))
    data.update(id="fantasma", status="running", variants=[])
    (ghost / "job.json").write_text(json.dumps(data), encoding="utf-8")

    second = JobManager(paths, EventBus())
    try:
        assert second.get(done.id).status == "done"
        assert second.get("fantasma").status == "interrupted"
        assert [j.id for j in second.list()][0] in {done.id, "fantasma"}
    finally:
        second.shutdown()


def test_delete_job_removes_folder(manager, assets_dir):
    job = manager.wait(manager.submit(_spec(assets_dir)).id, timeout=120)
    manager.delete(job.id)
    assert not (manager.paths.jobs_dir / job.id).exists()
    with pytest.raises(KeyError):
        manager.get(job.id)


def test_huge_variant_gets_a_lighter_preview(manager, assets_dir, monkeypatch):
    import trimesh

    import tesseract3d.jobs as jobs_module

    monkeypatch.setattr(jobs_module, "PREVIEW_MAX_FACES", 200)
    job = manager.wait(manager.submit(_spec(assets_dir, postprocess={"mesh_type": "original"})).id, timeout=120)
    assert job.status == "done", job.error
    variant = job.variants[0]
    stats = variant["stats"]
    assert stats["faces"] > 200
    assert 0 < stats["preview_faces"] <= 240
    preview = trimesh.load(manager.variant_file(job.id, variant["id"], "preview"), force="mesh")
    assert len(preview.faces) == stats["preview_faces"]


def test_texture_field_is_cached_per_setting(manager, assets_dir):
    calls = []
    original = manager.worker.run_command

    def counting(cmd, payload, on_progress):
        calls.append(cmd)
        return original(cmd, payload, on_progress)

    manager.worker.run_command = counting
    textured = {"mesh_type": "lowpoly", "target_faces": 300, "texture": "projection", "texture_size": 1024}
    job = manager.wait(manager.submit(_spec(assets_dir, postprocess=textured)).id, timeout=120)
    assert job.status == "done", job.error
    first = job.variants[0]
    assert first["stats"]["texture"] == "projection" and first["stats"]["has_texture"]
    tex_dir = manager.job_dir(job.id) / "texture"
    assert [p.name for p in tex_dir.iterdir()] == ["projection-1024.npz"]
    assert calls.count("texture") == 1
    before = manager.variant_file(job.id, first["id"], "mesh").read_bytes()

    manager.add_variant(job.id, dict(textured, mesh_type="quads"))
    assert calls.count("texture") == 1  # mesma configuração: usa o campo salvo
    other = manager.add_variant(job.id, dict(textured, texture_size=2048))
    assert calls.count("texture") == 2
    assert other["stats"]["texture_size"] == 2048
    assert sorted(p.name for p in tex_dir.iterdir()) == ["projection-1024.npz", "projection-2048.npz"]
    assert manager.variant_file(job.id, first["id"], "mesh").read_bytes() == before


def test_prompt_job_generates_the_image_first(manager):
    spec = JobSpec(engine="debug-sphere", images={}, prompt="  um vaso azul  ", image_model="debug-image",
                   params={"delay": 0.05, "seed": 11}, remove_bg=False,
                   postprocess={"mesh_type": "lowpoly", "target_faces": 300})
    job = manager.wait(manager.submit(spec).id, timeout=120)
    assert job.status == "done", job.error
    assert job.name == "um vaso azul"
    assert (manager.job_dir(job.id) / "inputs" / "front.png").exists()
    assert set(job.spec.images) == {"front"} and job.image_seed == 11
    assert job.thumbnail == "inputs/front.png"


def test_text_engine_job_takes_the_description_straight_to_the_engine(manager):
    spec = JobSpec(engine="debug-text", images={}, prompt="  a blue vase  ", params={"delay": 0.05, "seed": 4},
                   remove_bg=False, postprocess={"mesh_type": "lowpoly", "target_faces": 300})
    job = manager.wait(manager.submit(spec).id, timeout=120)
    assert job.status == "done", job.error
    assert job.name == "a blue vase" and job.seed == 4
    # sem a etapa da imagem: o texto foi direto para o motor, que pintou a esfera com a cor do texto
    assert job.spec.images == {} and job.image_seed is None
    assert not (manager.job_dir(job.id) / "texto.png").exists()
    raw = PolyMesh.load_npz(manager.raw_mesh_path(job.id))
    assert tuple(int(c) for c in raw.vertex_colors[0, :3]) == prompt_color("a blue vase")
    # sem foto, a miniatura é uma vista do próprio modelo
    assert job.thumbnail == "preview.png"
    with Image.open(manager.job_dir(job.id) / "preview.png") as img:
        assert img.size == (256, 256) and img.getpixel((128, 128))[3] == 255 and img.getpixel((2, 2))[3] == 0


def test_text_engine_refuses_images(manager, assets_dir):
    with pytest.raises(ValueError, match="descrição"):
        manager.submit(_spec(assets_dir, engine="debug-text", prompt="a blue vase"))
