"""Lote: transforma arquivos e pastas (imagens, PDF, GIF e listas de descrições .txt) em itens de geração."""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from pathlib import Path

from . import images

VIEW_ALIASES = {
    "front": {"front", "frente", "frontal"},
    "back": {"back", "costas", "tras", "traseira", "traseiro", "atras"},
    "left": {"left", "esquerda", "esquerdo", "esq"},
    "right": {"right", "direita", "direito", "dir"},
}
_ALIAS_TO_VIEW = {alias: view for view, aliases in VIEW_ALIASES.items() for alias in aliases}


@dataclass
class BatchItem:
    name: str
    mode: str  # single | multi | text
    views: dict[str, str] = field(default_factory=dict)
    source: str = ""
    prompt: str | None = None

    def to_dict(self) -> dict:
        return asdict(self)


def view_of(stem: str) -> tuple[str, str] | None:
    """'carro_frente' → ('carro', 'front'); 'costas' → ('', 'back')."""
    tokens = [t for t in re.split(r"[_\-\s.]+", stem) if t]
    if not tokens:
        return None
    view = _ALIAS_TO_VIEW.get(tokens[-1].lower())
    if view is None:
        return None
    base = stem[: stem.lower().rfind(tokens[-1].lower())].rstrip("_- .")
    return base, view


PROMPT_MIN, PROMPT_MAX = 3, 1000


def read_prompts(path: Path) -> list[str]:
    """Uma descrição por linha; ignora linhas vazias, curtas, repetidas e as que começam com #."""
    prompts: list[str] = []
    for line in path.read_text(encoding="utf-8-sig", errors="replace").splitlines():
        text = line.strip()[:PROMPT_MAX]
        if len(text) >= PROMPT_MIN and not text.startswith("#") and text not in prompts:
            prompts.append(text)
    return prompts


def _safe(name: str) -> str:
    return re.sub(r"[^\w\-. ]+", "_", name).strip() or "item"


def _save(img, path: Path) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path)
    return str(path)


def _expand_sheet(img, name: str, work: Path, source: str) -> BatchItem | None:
    views = [v for v in images.split_sheet(img) if v.label != "ignore"]
    if not views:
        return None
    files = {v.label: _save(v.image, work / f"{v.label}.png") for v in views}
    mode = "multi" if len(files) > 1 else "single"
    return BatchItem(name, mode, files, source)


def scan_inputs(
    paths: list[str | Path],
    work_dir: str | Path,
    pdf_mode: str = "pages",
    gif_mode: str = "frames",
    images_as_sheets: bool = False,
    group_views: bool = True,
    reverse_turntable: bool = False,
) -> tuple[list[BatchItem], list[str]]:
    """Retorna (itens, arquivos ignorados)."""
    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    items: list[BatchItem] = []
    skipped: list[str] = []
    used_names: set[str] = set()

    def unique(name: str) -> str:
        base, n = _safe(name), 2
        candidate = base
        while candidate.lower() in used_names:
            candidate, n = f"{base}-{n}", n + 1
        used_names.add(candidate.lower())
        return candidate

    def handle_file(path: Path, display: str | None = None) -> None:
        ext = path.suffix.lower()
        stem = display or path.stem
        if ext == ".pdf":
            pages = images.pdf_to_images(path)
            for i, page in enumerate(pages, start=1):
                name = unique(f"{stem} p{i}" if len(pages) > 1 else stem)
                target = work_dir / name
                if pdf_mode == "sheet":
                    item = _expand_sheet(page, name, target, str(path))
                    if item:
                        items.append(item)
                else:
                    items.append(BatchItem(name, "single", {"front": _save(page, target / "front.png")}, str(path)))
        elif ext == ".gif":
            frames = images.gif_frames(path)
            if gif_mode == "turntable" and len(frames) >= 4:
                name = unique(stem)
                views = images.pick_turntable_views(frames, reverse=reverse_turntable)
                files = {v: _save(img, work_dir / name / f"{v}.png") for v, img in views.items()}
                items.append(BatchItem(name, "multi", files, str(path)))
            else:
                for i, frame in enumerate(frames, start=1):
                    name = unique(f"{stem} q{i:02d}" if len(frames) > 1 else stem)
                    items.append(BatchItem(name, "single", {"front": _save(frame, work_dir / name / "front.png")}, str(path)))
        elif ext == ".txt":
            for prompt in read_prompts(path):
                items.append(BatchItem(unique(prompt[:60]), "text", {}, str(path), prompt))
        elif ext in images.IMAGE_EXTS:
            if images_as_sheets:
                name = unique(stem)
                item = _expand_sheet(images.load_image(path), name, work_dir / name, str(path))
                if item:
                    items.append(item)
            else:
                items.append(BatchItem(unique(stem), "single", {"front": str(path)}, str(path)))
        else:
            skipped.append(str(path))

    def handle_group(files: list[Path], folder: Path) -> None:
        """Arquivos de uma mesma pasta: junta os que têm nome de vista num modelo multivista."""
        groups: dict[str, dict[str, Path]] = {}
        rest: list[Path] = []
        for f in files:
            parsed = view_of(f.stem) if group_views and f.suffix.lower() in images.IMAGE_EXTS else None
            if parsed:
                base, view = parsed
                groups.setdefault(base or folder.name, {})[view] = f
            else:
                rest.append(f)
        for base, views in groups.items():
            if len(views) >= 2:
                items.append(BatchItem(unique(base), "multi", {v: str(p) for v, p in views.items()}, str(folder)))
            else:
                (view, p), = views.items()
                handle_file(p, display=base if base != folder.name else p.stem)
        for f in rest:
            handle_file(f)

    loose: list[Path] = []
    for raw in paths:
        p = Path(raw)
        if p.is_dir():
            folders: dict[Path, list[Path]] = {}
            for f in sorted(p.rglob("*")):
                if f.is_file():
                    folders.setdefault(f.parent, []).append(f)
            for folder, files in folders.items():
                handle_group(files, folder)
        elif p.is_file():
            loose.append(p)
        else:
            skipped.append(str(p))
    if loose:
        by_folder: dict[Path, list[Path]] = {}
        for f in loose:
            by_folder.setdefault(f.parent, []).append(f)
        for folder, files in by_folder.items():
            handle_group(files, folder)
    return items, skipped
