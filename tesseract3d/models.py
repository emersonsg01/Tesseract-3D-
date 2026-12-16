"""Arquivos dos modelos: situação, download (com progresso) e remoção."""
from __future__ import annotations

import shutil
import threading
from pathlib import Path
from typing import Callable

from .engines.catalog import EngineInfo, ModelFile, list_models


def file_path(models_dir: Path, f: ModelFile) -> Path:
    return Path(models_dir) / f.repo_id / f.filename


def engine_status(info: EngineInfo, models_dir: Path) -> dict:
    missing = [f"{f.repo_id}/{f.filename}" for f in info.files() if not file_path(models_dir, f).exists()]
    present = sum(
        file_path(models_dir, f).stat().st_size for f in info.files() if file_path(models_dir, f).exists()
    )
    return {
        "installed": not missing,
        "missing": missing,
        "size_bytes": info.download_size_bytes,
        "present_bytes": present,
    }


def files_in_use_by_others(info: EngineInfo, models_dir: Path) -> frozenset[tuple[str, str]]:
    """Arquivos deste modelo que outro modelo instalado também usa (por exemplo, o VAE turbo do Hunyuan)."""
    mine = {(f.repo_id, f.filename) for f in info.files()}
    shared: set[tuple[str, str]] = set()
    for other in list_models(include_hidden=True):
        if other.id == info.id or not other.downloads:
            continue
        theirs = {(f.repo_id, f.filename) for f in other.files()}
        if mine & theirs and engine_status(other, models_dir)["installed"]:
            shared |= mine & theirs
    return frozenset(shared)


def remove_engine_files(info: EngineInfo, models_dir: Path, keep: frozenset[tuple[str, str]] = frozenset()) -> None:
    """Apaga os arquivos do modelo, menos os de `keep` (pares repositório/arquivo)."""
    models_dir = Path(models_dir)
    for f in info.files():
        if (f.repo_id, f.filename) in keep:
            continue
        target = file_path(models_dir, f)
        if target.exists():
            target.unlink()
        meta = models_dir / f.repo_id / ".cache" / "huggingface" / "download" / f.filename
        for extra in meta.parent.glob(meta.name + ".*") if meta.parent.exists() else []:
            extra.unlink(missing_ok=True)
        # remove pastas que ficaram vazias, até a raiz dos modelos
        parent = target.parent
        while parent != models_dir and parent.exists() and not any(parent.iterdir()):
            parent.rmdir()
            parent = parent.parent
    for repo in {f.repo_id for f in info.files()}:
        repo_dir = models_dir / repo
        cache = repo_dir / ".cache"
        if repo_dir.exists() and all(p == cache for p in repo_dir.iterdir()):
            shutil.rmtree(repo_dir, ignore_errors=True)
            org = repo_dir.parent
            if org != models_dir and org.exists() and not any(org.iterdir()):
                org.rmdir()


def _downloaded_bytes(info: EngineInfo, models_dir: Path) -> int:
    total = 0
    for f in info.files():
        target = file_path(models_dir, f)
        if target.exists():
            total += target.stat().st_size
            continue
        cache = Path(models_dir) / f.repo_id / ".cache" / "huggingface" / "download"
        if cache.exists():
            for part in cache.rglob("*.incomplete"):
                try:
                    total += part.stat().st_size
                except OSError:
                    pass
    return total


def download_engine(
    info: EngineInfo,
    models_dir: Path,
    on_progress: Callable[[int, int, str], None] | None = None,
) -> None:
    """Baixa os arquivos que faltam. on_progress(bytes_baixados, total, arquivo_atual)."""
    from huggingface_hub import hf_hub_download

    models_dir = Path(models_dir)
    total = info.download_size_bytes
    current = {"name": ""}
    stop = threading.Event()

    def monitor() -> None:
        while not stop.wait(0.5):
            if on_progress:
                on_progress(min(_downloaded_bytes(info, models_dir), total), total, current["name"])

    thread = threading.Thread(target=monitor, daemon=True)
    thread.start()
    try:
        for f in info.files():
            if file_path(models_dir, f).exists():
                continue
            current["name"] = f.filename
            hf_hub_download(repo_id=f.repo_id, filename=f.filename, local_dir=models_dir / f.repo_id)
    finally:
        stop.set()
        thread.join(timeout=2)
    if on_progress:
        on_progress(total, total, "")
