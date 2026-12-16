from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw

from tesseract3d import images
from tesseract3d.batch import scan_inputs


def _sheet(n_views: int, size=(900, 300)) -> Image.Image:
    """Folha branca com n blocos coloridos lado a lado (como uma folha de vistas)."""
    img = Image.new("RGB", size, "white")
    draw = ImageDraw.Draw(img)
    w = size[0] // n_views
    colors = ["red", "green", "blue", "orange", "purple"]
    for i in range(n_views):
        x0 = i * w + w // 5
        draw.ellipse([x0, 60, x0 + w * 3 // 5, 240], fill=colors[i % len(colors)])
    return img


def _save(img: Image.Image, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path)
    return path


# ---------- imagens ----------

def test_load_image_returns_rgba(assets_dir):
    img = images.load_image(assets_dir / "chair.png")
    assert img.mode == "RGBA"


def test_has_alpha_detects_transparency():
    solid = Image.new("RGBA", (10, 10), (255, 0, 0, 255))
    cut = solid.copy()
    cut.putpixel((0, 0), (0, 0, 0, 0))
    assert not images.has_alpha(solid)
    assert images.has_alpha(cut)


def test_split_sheet_auto_finds_views_left_to_right():
    views = images.split_sheet(_sheet(3))
    assert len(views) == 3
    xs = [v.box[0] for v in views]
    assert xs == sorted(xs)
    assert [v.label for v in views] == ["front", "left", "back"]
    # o recorte do primeiro é vermelho
    arr = np.asarray(views[0].image.convert("RGB"))
    center = arr[arr.shape[0] // 2, arr.shape[1] // 2]
    assert center[0] > 200 and center[1] < 80


def test_split_sheet_ignores_tiny_marks():
    img = _sheet(2)
    ImageDraw.Draw(img).rectangle([5, 5, 9, 9], fill="black")  # sujeira pequena
    assert len(images.split_sheet(img)) == 2


def test_split_sheet_grid_mode_cuts_equal_columns():
    views = images.split_sheet(_sheet(4, size=(800, 200)), mode="grid", columns=4)
    assert len(views) == 4
    assert all(v.image.size[0] == 200 for v in views)


def test_default_view_labels():
    assert images.default_view_labels(1) == ["front"]
    assert images.default_view_labels(2) == ["front", "back"]
    assert images.default_view_labels(4) == ["front", "left", "back", "right"]
    assert images.default_view_labels(6)[4:] == ["ignore", "ignore"]


def test_pdf_pages_become_images(tmp_path):
    pages = [_sheet(1), _sheet(2)]
    pdf = tmp_path / "projeto.pdf"
    pages[0].save(pdf, save_all=True, append_images=pages[1:])
    out = images.pdf_to_images(pdf, dpi=72)
    assert len(out) == 2
    assert all(isinstance(p, Image.Image) for p in out)


def test_gif_frames_and_turntable(tmp_path):
    frames = [Image.new("RGB", (32, 32), (i * 30, 0, 0)) for i in range(8)]
    gif = tmp_path / "giro.gif"
    frames[0].save(gif, save_all=True, append_images=frames[1:], duration=100, loop=0)
    out = images.gif_frames(gif)
    assert len(out) == 8
    views = images.pick_turntable_views(out)
    assert list(views) == ["front", "left", "back", "right"]
    # frente = quadro 0, costas = quadro do meio
    assert views["front"].convert("RGB").getpixel((0, 0))[0] == 0
    assert views["back"].convert("RGB").getpixel((0, 0))[0] == 120


# ---------- lote ----------

def test_scan_single_images(tmp_path, assets_dir):
    items, skipped = scan_inputs([assets_dir / "chair.png", assets_dir / "robot.png"], tmp_path / "work")
    assert [i.name for i in items] == ["chair", "robot"]
    assert all(i.mode == "single" for i in items)
    assert skipped == []


def test_scan_folder_with_named_views_groups_into_one_model(tmp_path):
    folder = tmp_path / "entrada" / "robo"
    for view in ["frente", "costas", "esquerda"]:
        _save(Image.new("RGB", (20, 20), "red"), folder / f"{view}.png")
    _save(Image.new("RGB", (20, 20), "blue"), tmp_path / "entrada" / "cadeira.jpg")
    items, _ = scan_inputs([tmp_path / "entrada"], tmp_path / "work")
    by_name = {i.name: i for i in items}
    assert by_name["robo"].mode == "multi"
    assert set(by_name["robo"].views) == {"front", "back", "left"}
    assert by_name["cadeira"].mode == "single"


def test_scan_groups_files_by_view_suffix(tmp_path):
    for view in ["front", "back"]:
        _save(Image.new("RGB", (20, 20), "red"), tmp_path / "in" / f"carro_{view}.png")
    items, _ = scan_inputs([tmp_path / "in"], tmp_path / "work")
    assert len(items) == 1
    assert items[0].name == "carro" and items[0].mode == "multi"


def test_scan_pdf_pages_and_sheets(tmp_path):
    pdf = tmp_path / "proj.pdf"
    _sheet(3).save(pdf, save_all=True, append_images=[_sheet(2)])
    pages, _ = scan_inputs([pdf], tmp_path / "w1", pdf_mode="pages")
    assert [i.mode for i in pages] == ["single", "single"]
    assert all(Path(p).exists() for i in pages for p in i.views.values())
    sheets, _ = scan_inputs([pdf], tmp_path / "w2", pdf_mode="sheet")
    assert [len(i.views) for i in sheets] == [3, 2]
    assert all(i.mode == "multi" for i in sheets)


def test_scan_gif_frames_or_turntable(tmp_path):
    frames = [Image.new("RGB", (16, 16), (i * 20, 0, 0)) for i in range(6)]
    gif = tmp_path / "anim.gif"
    frames[0].save(gif, save_all=True, append_images=frames[1:], duration=80, loop=0)
    each, _ = scan_inputs([gif], tmp_path / "w1", gif_mode="frames")
    assert len(each) == 6
    turn, _ = scan_inputs([gif], tmp_path / "w2", gif_mode="turntable")
    assert len(turn) == 1 and turn[0].mode == "multi" and len(turn[0].views) == 4


def test_scan_skips_unsupported_files(tmp_path):
    doc = tmp_path / "leia.docx"
    doc.write_text("oi")
    items, skipped = scan_inputs([doc], tmp_path / "work")
    assert items == [] and skipped == [str(doc)]


def test_scan_text_file_gives_one_model_per_description(tmp_path):
    txt = tmp_path / "objetos.txt"
    txt.write_text("a red chair\n\n  a blue teapot  \n# comentário\nab\na red chair\n", encoding="utf-8")
    items, skipped = scan_inputs([txt], tmp_path / "work")
    assert skipped == []
    assert [(i.mode, i.prompt, i.views) for i in items] == [("text", "a red chair", {}),
                                                          ("text", "a blue teapot", {})]
    assert [i.name for i in items] == ["a red chair", "a blue teapot"]
    assert all(i.source == str(txt) for i in items)


def test_scan_folder_mixes_images_and_descriptions(tmp_path, assets_dir):
    folder = tmp_path / "lote"
    folder.mkdir()
    (folder / "chair.png").write_bytes((assets_dir / "chair.png").read_bytes())
    (folder / "lista.txt").write_text("chair\n", encoding="utf-8")
    items, _ = scan_inputs([folder], tmp_path / "work")
    assert sorted((i.mode, i.name) for i in items) == [("single", "chair"), ("text", "chair-2")]


def test_scan_images_as_sheets(tmp_path):
    sheet = _save(_sheet(3), tmp_path / "folha.png")
    items, _ = scan_inputs([sheet], tmp_path / "work", images_as_sheets=True)
    assert len(items) == 1 and items[0].mode == "multi" and len(items[0].views) == 3
