"""Imagens de entrada: carregar, remover fundo, recortar folhas de vistas, PDF e GIF."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps, ImageSequence

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}
VIEWS = ("front", "left", "back", "right")


def load_image(path: str | Path) -> Image.Image:
    with Image.open(path) as img:
        img = ImageOps.exif_transpose(img)
        return img.convert("RGBA")


def has_alpha(img: Image.Image) -> bool:
    if img.mode not in ("RGBA", "LA", "PA") and not (img.mode == "P" and "transparency" in img.info):
        return False
    alpha = np.asarray(img.convert("RGBA"))[..., 3]
    return bool((alpha < 250).any())


_REMBG_SESSIONS: dict = {}


def remove_background(img: Image.Image, model: str = "isnet-general-use") -> Image.Image:
    from rembg import new_session, remove

    session = _REMBG_SESSIONS.get(model)
    if session is None:
        session = _REMBG_SESSIONS[model] = new_session(model)
    return remove(img.convert("RGB"), session=session).convert("RGBA")


def ensure_cutout(img: Image.Image, remove_bg: bool = True) -> Image.Image:
    """Mantém a transparência que já existe; senão remove o fundo (se pedido)."""
    if has_alpha(img) or not remove_bg:
        return img.convert("RGBA")
    return remove_background(img)


def crop_to_content(img: Image.Image, ratio: float = 0.85, size: int | None = None) -> Image.Image:
    """Recorta o objeto, deixa quadrado e com margem: o objeto ocupa `ratio` do quadro."""
    arr = np.asarray(img.convert("RGBA"))
    ys, xs = np.nonzero(arr[..., 3] > 10)
    if len(xs) == 0:
        return img.convert("RGBA")
    fg = arr[ys.min(): ys.max() + 1, xs.min(): xs.max() + 1]
    side = max(fg.shape[:2])
    full = int(round(side / max(min(ratio, 1.0), 0.1)))
    canvas = np.zeros((full, full, 4), dtype=np.uint8)
    y0, x0 = (full - fg.shape[0]) // 2, (full - fg.shape[1]) // 2
    canvas[y0: y0 + fg.shape[0], x0: x0 + fg.shape[1]] = fg
    out = Image.fromarray(canvas, "RGBA")
    return out.resize((size, size), Image.LANCZOS) if size else out


def foreground_mask(img: Image.Image, tolerance: int = 40) -> np.ndarray:
    """Máscara do que não é fundo: usa a transparência ou a cor da borda da imagem."""
    arr = np.asarray(img.convert("RGBA"))
    if has_alpha(img):
        return arr[..., 3] > 10
    rgb = arr[..., :3].astype(np.int16)
    border = np.concatenate([rgb[0], rgb[-1], rgb[:, 0], rgb[:, -1]])
    background = np.median(border, axis=0)
    return np.abs(rgb - background).max(axis=-1) > tolerance


@dataclass
class SheetView:
    box: tuple[int, int, int, int]
    image: Image.Image
    label: str


def default_view_labels(n: int) -> list[str]:
    base = {1: ["front"], 2: ["front", "back"], 3: ["front", "left", "back"]}.get(n, list(VIEWS))
    base = base[:n]
    return base + ["ignore"] * (n - len(base))


def _sort_reading_order(boxes: list[tuple[int, int, int, int]]) -> list[tuple[int, int, int, int]]:
    rows: list[list[tuple[int, int, int, int]]] = []
    for box in sorted(boxes, key=lambda b: (b[1] + b[3]) / 2):
        center = (box[1] + box[3]) / 2
        if rows and center <= max(b[3] for b in rows[-1]):
            rows[-1].append(box)
        else:
            rows.append([box])
    return [b for row in rows for b in sorted(row, key=lambda b: b[0])]


def split_sheet(
    img: Image.Image,
    mode: str = "auto",
    columns: int | None = None,
    rows: int = 1,
    min_area_ratio: float = 0.02,
    padding: int = 8,
) -> list[SheetView]:
    """Separa uma folha de referência nas vistas que ela contém."""
    img = img.convert("RGBA")
    width, height = img.size
    if mode == "grid":
        cols, rws = max(1, int(columns or 1)), max(1, int(rows or 1))
        boxes = [
            (c * width // cols, r * height // rws, (c + 1) * width // cols, (r + 1) * height // rws)
            for r in range(rws)
            for c in range(cols)
        ]
    else:
        from scipy import ndimage

        mask = foreground_mask(img)
        grow = max(2, int(0.01 * max(width, height)))
        merged = ndimage.binary_dilation(ndimage.binary_closing(mask, iterations=2), iterations=grow)
        labels, count = ndimage.label(merged)
        if count == 0:
            return []
        areas = ndimage.sum(mask, labels, index=range(1, count + 1))
        boxes = []
        for i, sl in enumerate(ndimage.find_objects(labels)):
            if sl is None or areas[i] < areas.max() * min_area_ratio:
                continue
            ys, xs = np.nonzero((labels[sl] == i + 1) & mask[sl])
            if len(xs) == 0:
                continue
            x0, y0 = sl[1].start + xs.min(), sl[0].start + ys.min()
            x1, y1 = sl[1].start + xs.max() + 1, sl[0].start + ys.max() + 1
            boxes.append((max(0, x0 - padding), max(0, y0 - padding), min(width, x1 + padding), min(height, y1 + padding)))
        boxes = _sort_reading_order(boxes)
    labels_out = default_view_labels(len(boxes))
    return [SheetView(tuple(int(v) for v in box), img.crop(box), label) for box, label in zip(boxes, labels_out)]


def pdf_to_images(path: str | Path, dpi: int = 150) -> list[Image.Image]:
    import pypdfium2 as pdfium

    pdf = pdfium.PdfDocument(str(path))
    try:
        pages = []
        for i in range(len(pdf)):
            bitmap = pdf[i].render(scale=dpi / 72.0)
            pages.append(bitmap.to_pil().convert("RGB"))
        return pages
    finally:
        pdf.close()


def gif_frames(path: str | Path) -> list[Image.Image]:
    with Image.open(path) as img:
        return [frame.convert("RGBA").copy() for frame in ImageSequence.Iterator(img)]


def pick_turntable_views(frames: list[Image.Image], reverse: bool = False) -> dict[str, Image.Image]:
    """Num GIF girando 360°, pega frente, 90°, costas e 270°."""
    n = len(frames)
    if n < 4:
        raise ValueError("O GIF precisa de pelo menos 4 quadros para virar vistas.")
    side_a, side_b = frames[n // 4], frames[(3 * n) // 4]
    if reverse:
        side_a, side_b = side_b, side_a
    return {"front": frames[0], "left": side_a, "back": frames[n // 2], "right": side_b}
