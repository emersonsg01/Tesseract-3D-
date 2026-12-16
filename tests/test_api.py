from __future__ import annotations

import io
import time

import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from tesseract3d.api import create_app
from tesseract3d.paths import AppPaths


@pytest.fixture
def client(tmp_path):
    app = create_app(AppPaths(tmp_path / "data"), include_hidden_engines=True)
    with TestClient(app) as c:
        yield c


def _upload(client, path):
    with open(path, "rb") as fh:
        r = client.post("/api/uploads", files={"file": (path.name, fh, "image/png")})
    assert r.status_code == 200, r.text
    return r.json()


def _wait_done(client, job_id, timeout=120):
    deadline = time.time() + timeout
    while time.time() < deadline:
        job = client.get(f"/api/jobs/{job_id}").json()
        if job["status"] in ("done", "error", "cancelled"):
            return job
        time.sleep(0.1)
    raise AssertionError("trabalho não terminou")


def test_system_info(client):
    data = client.get("/api/system").json()
    assert data["app"]["name"] == "Tesseract 3D Studio"
    assert data["ram_gb"] > 0 and data["cpu_threads"] > 0
    assert "gpus" in data


def test_engines_and_presets(client):
    engines = client.get("/api/engines").json()
    ids = {e["id"] for e in engines}
    assert {"triposr", "debug-sphere"} <= ids
    debug = next(e for e in engines if e["id"] == "debug-sphere")
    assert debug["status"]["installed"] is True
    presets = client.get("/api/presets").json()
    assert presets[0]["id"] == "ultra"
    settings = client.get("/api/presets/game_mobile/settings", params={"engine": "triposr"}).json()
    assert settings["postprocess"]["mesh_type"] == "lowpoly"


def test_upload_rejects_non_image(client):
    r = client.post("/api/uploads", files={"file": ("x.txt", b"oi", "text/plain")})
    assert r.status_code == 400


def test_full_generation_flow(client, assets_dir):
    up = _upload(client, assets_dir / "chair.png")
    assert client.get(up["url"]).status_code == 200
    r = client.post("/api/jobs", json={
        "engine": "debug-sphere",
        "images": {"front": up["id"]},
        "params": {"delay": 0.05},
        "remove_bg": False,
        "postprocess": {"mesh_type": "quads", "target_faces": 400},
    })
    assert r.status_code == 200, r.text
    job = _wait_done(client, r.json()["id"])
    assert job["status"] == "done", job.get("error")
    variant = job["variants"][0]
    assert client.get(variant["files"]["preview"]).status_code == 200
    assert client.get(variant["files"]["edges"]).status_code == 200

    exp = client.get(f"/api/jobs/{job['id']}/variants/{variant['id']}/export", params={"format": "obj"})
    assert exp.status_code == 200
    assert b"\nf " in exp.content

    stl = client.get(
        f"/api/jobs/{job['id']}/variants/{variant['id']}/export",
        params={"format": "stl", "print": 1, "height_mm": 60},
    )
    assert stl.status_code == 200 and len(stl.content) > 1000

    check = client.get(f"/api/jobs/{job['id']}/variants/{variant['id']}/print-check", params={"height_mm": 60}).json()
    assert check["size_mm"][2] == pytest.approx(60, abs=0.5)

    new = client.post(f"/api/jobs/{job['id']}/variants", json={"mesh_type": "stylized", "target_faces": 200, "palette_size": 4})
    assert new.status_code == 200, new.text
    assert len(client.get(f"/api/jobs/{job['id']}").json()["variants"]) == 2

    listed = client.get("/api/jobs").json()
    assert listed[0]["id"] == job["id"]
    assert client.delete(f"/api/jobs/{job['id']}").status_code == 200
    assert client.get(f"/api/jobs/{job['id']}").status_code == 404


def test_job_with_unknown_upload_is_rejected(client):
    r = client.post("/api/jobs", json={"engine": "debug-sphere", "images": {"front": "nao-existe"}})
    assert r.status_code == 400


def test_job_with_engine_not_installed_is_rejected(client, assets_dir):
    up = _upload(client, assets_dir / "chair.png")
    r = client.post("/api/jobs", json={"engine": "triposr", "images": {"front": up["id"]}})
    assert r.status_code == 400
    assert "baixe" in r.json()["detail"].lower()


def test_multi_view_requires_multi_engine(client, assets_dir):
    up = _upload(client, assets_dir / "chair.png")
    r = client.post("/api/jobs", json={"engine": "triposr", "images": {"front": up["id"], "back": up["id"]}})
    assert r.status_code == 400


def test_sheet_split_endpoint(client, tmp_path):
    img = Image.new("RGB", (600, 200), "white")
    d = ImageDraw.Draw(img)
    for i in range(3):
        d.rectangle([i * 200 + 50, 40, i * 200 + 150, 160], fill="red")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    r = client.post("/api/uploads", files={"file": ("folha.png", buf.getvalue(), "image/png")})
    up = r.json()
    views = client.post("/api/sheets/split", json={"upload_id": up["id"], "mode": "auto"}).json()
    assert [v["label"] for v in views] == ["front", "left", "back"]
    assert client.get(views[0]["url"]).status_code == 200


def test_batch_scan_and_create(client, assets_dir, tmp_path):
    files = [
        ("files", ("chair.png", (assets_dir / "chair.png").read_bytes(), "image/png")),
        ("files", ("robot.png", (assets_dir / "robot.png").read_bytes(), "image/png")),
    ]
    scan = client.post("/api/batches/scan", files=files, data={"pdf_mode": "pages", "gif_mode": "frames"})
    assert scan.status_code == 200, scan.text
    items = scan.json()["items"]
    assert [i["name"] for i in items] == ["chair", "robot"]

    out_dir = tmp_path / "saida"
    r = client.post("/api/batches", json={
        "items": items,
        "engine": "debug-sphere",
        "params": {"delay": 0.05},
        "remove_bg": False,
        "postprocess": {"mesh_type": "lowpoly", "target_faces": 200},
        "export": {"formats": ["glb"], "dir": str(out_dir)},
    })
    assert r.status_code == 200, r.text
    batch = r.json()
    assert len(batch["job_ids"]) == 2
    for jid in batch["job_ids"]:
        assert _wait_done(client, jid)["status"] == "done"
    assert sorted(p.name for p in out_dir.iterdir()) == ["chair.glb", "robot.glb"]


def test_batch_without_folder_saves_in_its_own_subfolder(client, assets_dir):
    files = [("files", ("chair.png", (assets_dir / "chair.png").read_bytes(), "image/png"))]
    scan = client.post("/api/batches/scan", files=files).json()
    r = client.post("/api/batches", json={
        "items": scan["items"],
        "batch_id": scan["batch_id"],
        "engine": "debug-sphere",
        "params": {"delay": 0.01},
        "remove_bg": False,
        "export": {"formats": None, "dir": None, "print_height_mm": None},
    })
    assert r.status_code == 200, r.text
    batch = r.json()
    assert batch["export_dir"].replace("\\", "/").endswith(f"exportados/{scan['batch_id']}")
    job = _wait_done(client, batch["job_ids"][0])
    assert job["status"] == "done"
    assert [p.replace("\\", "/").rsplit("/", 2)[-2:] for p in job["exports"]] == [[scan["batch_id"], "chair.glb"]]


def test_missing_paint_or_text_model_is_refused_up_front(client, assets_dir):
    up = _upload(client, assets_dir / "chair.png")
    r = client.post("/api/jobs", json={"engine": "debug-sphere", "images": {}, "prompt": "um vaso azul"})
    assert r.status_code == 400 and "Z-Image Turbo" in r.json()["detail"]
    r = client.post("/api/images/generate", json={"prompt": "um vaso azul"})
    assert r.status_code == 400 and "Z-Image Turbo" in r.json()["detail"]
    paint = {"mesh_type": "lowpoly", "target_faces": 300, "texture": "paint"}
    r = client.post("/api/jobs", json={"engine": "debug-sphere", "images": {"front": up["id"]}, "remove_bg": False,
                                       "params": {"delay": 0.05}, "postprocess": paint})
    assert r.status_code == 400 and "Hunyuan3D-Paint" in r.json()["detail"]

    r = client.post("/api/jobs", json={"engine": "debug-sphere", "images": {"front": up["id"]}, "remove_bg": False,
                                       "params": {"delay": 0.05}, "postprocess": {"mesh_type": "lowpoly"}})
    job = _wait_done(client, r.json()["id"])
    r = client.post(f"/api/jobs/{job['id']}/variants", json=paint)
    assert r.status_code == 400 and "Hunyuan3D-Paint" in r.json()["detail"]


def test_image_endpoint_returns_an_upload(client):
    r = client.post("/api/images/generate", json={"prompt": "oi", "model": "debug-image"})
    assert r.status_code == 400 and "3" in r.json()["detail"]
    r = client.post("/api/images/generate", json={"prompt": "um vaso azul", "seed": 7, "model": "debug-image"})
    assert r.status_code == 200, r.text
    data = r.json()
    assert data["seed"] == 7 and data["upload_id"] and data["path"]
    assert client.get(data["url"]).status_code == 200
    r = client.post("/api/jobs", json={"engine": "debug-sphere", "images": {"front": data["upload_id"]},
                                       "remove_bg": False, "params": {"delay": 0.05}})
    assert r.status_code == 200, r.text
    assert _wait_done(client, r.json()["id"])["status"] == "done"


def test_batch_accepts_descriptions(client, tmp_path):
    out = tmp_path / "lote-textos"
    r = client.post("/api/batches", json={
        "items": [{"prompt": "um vaso azul"}, {"prompt": "uma cadeira de madeira", "name": "cadeira"}],
        "engine": "debug-sphere", "image_model": "debug-image", "params": {"delay": 0.05}, "remove_bg": False,
        "postprocess": {"mesh_type": "lowpoly", "target_faces": 300}, "export": {"formats": ["glb"], "dir": str(out)},
    })
    assert r.status_code == 200, r.text
    jobs = [_wait_done(client, job_id) for job_id in r.json()["job_ids"]]
    assert [j["status"] for j in jobs] == ["done", "done"], [j.get("error") for j in jobs]
    assert [j["spec"]["prompt"] for j in jobs] == ["um vaso azul", "uma cadeira de madeira"]
    assert sorted(p.name for p in out.iterdir()) == ["cadeira.glb", "um vaso azul.glb"]
    r = client.post("/api/batches", json={"items": [{"prompt": "um vaso azul"}], "engine": "debug-sphere"})
    assert r.status_code == 400 and "Z-Image Turbo" in r.json()["detail"]


def test_text_engine_needs_no_image_model(client, assets_dir):
    # o Z-Image não está instalado nos testes: um motor de texto não depende dele
    body = {"engine": "debug-text", "images": {}, "prompt": "a blue vase", "remove_bg": False,
            "params": {"delay": 0.05}, "postprocess": {"mesh_type": "lowpoly", "target_faces": 300}}
    r = client.post("/api/jobs", json=body)
    assert r.status_code == 200, r.text
    job = _wait_done(client, r.json()["id"])
    assert job["status"] == "done", job.get("error")
    assert job["spec"]["image_model"] is None
    assert client.get(job["thumbnail_url"]).status_code == 200
    up = _upload(client, assets_dir / "chair.png")
    r = client.post("/api/jobs", json={**body, "images": {"front": up["id"]}, "prompt": None})
    assert r.status_code == 400 and "descrição" in r.json()["detail"]
    r = client.post("/api/batches", json={"items": [{"prompt": "a blue vase"}], "engine": "debug-text",
                                          "params": {"delay": 0.05}, "remove_bg": False,
                                          "postprocess": {"mesh_type": "lowpoly", "target_faces": 300}})
    assert r.status_code == 200, r.text
    assert _wait_done(client, r.json()["job_ids"][0])["status"] == "done"


def test_text_engine_has_no_photo_to_project_or_paint(client):
    plain = {"mesh_type": "lowpoly", "target_faces": 300}
    body = {"engine": "debug-text", "images": {}, "prompt": "a blue vase", "remove_bg": False,
            "params": {"delay": 0.05}, "postprocess": {**plain, "texture": "projection"}}
    r = client.post("/api/jobs", json=body)
    assert r.status_code == 400 and "foto" in r.json()["detail"]
    r = client.post("/api/jobs", json={**body, "postprocess": plain})
    job = _wait_done(client, r.json()["id"])
    r = client.post(f"/api/jobs/{job['id']}/variants", json={**plain, "texture": "projection"})
    assert r.status_code == 400 and "foto" in r.json()["detail"]


def test_batch_scan_reads_description_lists(client, assets_dir, tmp_path):
    lista = tmp_path / "objetos.txt"
    lista.write_text("a blue vase\na wooden chair\n", encoding="utf-8")
    scan = client.post("/api/batches/scan-paths", json={"paths": [str(lista), str(assets_dir / "chair.png")]})
    assert scan.status_code == 200, scan.text
    items = {i["name"]: i for i in scan.json()["items"]}
    assert items["a blue vase"]["prompt"] == "a blue vase" and items["a blue vase"]["thumb_url"] is None
    assert items["chair"]["thumb_url"]
