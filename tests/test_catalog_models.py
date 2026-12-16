from __future__ import annotations

import pytest

from tesseract3d import models, presets
from tesseract3d.engines import catalog


def test_catalog_lists_real_engines_and_hides_debug():
    ids = [e.id for e in catalog.list_engines()]
    assert {"hunyuan3d-2mini-turbo", "hunyuan3d-2mv-turbo", "triposr"} <= set(ids)
    assert "debug-sphere" not in ids
    assert "debug-sphere" in [e.id for e in catalog.list_engines(include_hidden=True)]


def test_engine_info_is_complete():
    for info in catalog.list_engines():
        assert info.name and info.description and info.license_name
        # imagens (uma ou várias) ou só texto: um motor de texto direto não recebe imagens
        assert set(info.input_modes) <= {"single", "multi"} or info.input_modes == ("text",)
        assert set(info.devices) <= {"gpu", "hybrid", "cpu"}
        assert info.downloads, info.id
        assert info.download_size_bytes > 100_000_000
        keys = [p.key for p in info.params]
        assert len(keys) == len(set(keys))
        for level in ("draft", "standard", "high"):
            assert set(info.quality.get(level, {})) <= set(keys)


def test_engine_to_dict_is_json_friendly():
    import json

    data = catalog.get_engine_info("triposr").to_dict()
    json.dumps(data)
    assert data["id"] == "triposr"
    assert data["params"][0]["key"]


def test_unknown_engine_raises():
    with pytest.raises(KeyError):
        catalog.get_engine_info("nao-existe")


def test_status_not_installed_in_empty_folder(tmp_path):
    info = catalog.get_engine_info("triposr")
    st = models.engine_status(info, tmp_path)
    assert st["installed"] is False
    assert st["missing"]


def test_status_installed_when_files_exist_and_remove_deletes(tmp_path):
    info = catalog.get_engine_info("triposr")
    for f in info.files():
        path = tmp_path / f.repo_id / f.filename
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"x")
    assert models.engine_status(info, tmp_path)["installed"] is True
    models.remove_engine_files(info, tmp_path)
    assert models.engine_status(info, tmp_path)["installed"] is False


def test_debug_engine_needs_no_download(tmp_path):
    info = catalog.get_engine_info("debug-sphere")
    assert models.engine_status(info, tmp_path)["installed"] is True


# ---------- predefinições ----------

def test_presets_cover_the_range():
    ids = [p["id"] for p in presets.list_presets()]
    assert ids == ["ultra", "game_realistic", "game_mobile", "lowpoly_stylized", "voxel"]


def test_build_settings_combines_preset_and_engine_quality():
    s = presets.build_settings("ultra", "triposr")
    assert s["postprocess"]["mesh_type"] == "original"
    assert s["params"]["mc_resolution"] >= 320
    mobile = presets.build_settings("game_mobile", "hunyuan3d-2mini-turbo")
    assert mobile["postprocess"] == {"mesh_type": "lowpoly", "target_faces": 4000}
    assert "octree_resolution" in mobile["params"]


def test_build_settings_fills_every_engine_param_with_defaults():
    info = catalog.get_engine_info("hunyuan3d-2mv-turbo")
    s = presets.build_settings("voxel", info.id)
    assert set(s["params"]) == {p.key for p in info.params}


# ---------- tipos de modelo (forma, textura, texto → imagem) ----------

def test_kinds_split_shape_engines_from_other_models():
    shape_ids = {e.id for e in catalog.list_engines()}
    assert {"triposg", "hunyuan3d-21", "hunyuan3d-2-turbo"} <= shape_ids
    assert "hunyuan3d-paint" not in shape_ids
    assert "z-image-turbo" not in shape_ids
    all_ids = {e.id for e in catalog.list_models()}
    assert {"triposg", "hunyuan3d-21", "hunyuan3d-2-turbo", "hunyuan3d-paint", "z-image-turbo"} <= all_ids
    assert "debug-image" not in all_ids
    assert catalog.get_engine_info("hunyuan3d-paint").kind == "texture"
    assert catalog.get_engine_info("z-image-turbo").kind == "image"
    assert catalog.get_engine_info("triposg").kind == "shape"
    assert catalog.get_engine_info("debug-image").kind == "image"
    for info in catalog.list_models():
        data = info.to_dict()
        assert data["kind"] == info.kind and data["frame"] == info.frame
        assert info.license_name and info.download_size_bytes > 100_000_000


def test_removing_a_model_keeps_files_another_installed_model_uses(tmp_path):
    from tesseract3d.paths import AppPaths
    from tesseract3d.studio import Studio

    paths = AppPaths(tmp_path / "data")
    for engine_id in ("hunyuan3d-2mv-turbo", "hunyuan3d-2-turbo"):
        for f in catalog.get_engine_info(engine_id).files():
            path = paths.models_dir / f.repo_id / f.filename
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"x")
    studio = Studio(paths)
    try:
        studio.remove_engine("hunyuan3d-2-turbo")
    finally:
        studio.shutdown()
    repo = paths.models_dir / "tencent" / "Hunyuan3D-2"
    assert (repo / "hunyuan3d-vae-v2-0-turbo" / "model.fp16.safetensors").exists()
    assert not (repo / "hunyuan3d-dit-v2-0-turbo" / "model.fp16.safetensors").exists()
    assert models.engine_status(catalog.get_engine_info("hunyuan3d-2mv-turbo"), paths.models_dir)["installed"]


def test_texture_and_image_models_are_refused_as_shape_engines(tmp_path):
    from tesseract3d.paths import AppPaths
    from tesseract3d.studio import Studio, StudioError

    studio = Studio(AppPaths(tmp_path / "data"))
    try:
        for model_id in ("hunyuan3d-paint", "z-image-turbo"):
            with pytest.raises(StudioError, match="não gera a forma"):
                studio.validate_engine(model_id, {"front": "x.png"})
    finally:
        studio.shutdown()


@pytest.mark.parametrize("engine_id", ["hunyuan3d-2mini-turbo", "hunyuan3d-2mv-turbo", "hunyuan3d-2-turbo"])
def test_hunyuan_adapters_load_from_the_downloaded_folder(engine_id):
    import importlib

    info = catalog.get_engine_info(engine_id)
    module_name, class_name = info.adapter.split(":")
    cls = getattr(importlib.import_module(module_name), class_name)
    assert any(f.repo_id == cls.REPO and f.filename.startswith(cls.SUBFOLDER + "/") for f in info.files())
