"""Pastas de dados do programa (modelos, envios, trabalhos, lotes, registros)."""
from __future__ import annotations

import os
from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = PACKAGE_DIR.parent


def default_data_dir() -> Path:
    env = os.environ.get("TESSERACT3D_HOME")
    return Path(env) if env else PROJECT_ROOT / "data"


class AppPaths:
    def __init__(self, root: str | Path | None = None) -> None:
        self.root = Path(root) if root else default_data_dir()
        self.models_dir = self.root / "models"
        self.jobs_dir = self.root / "jobs"
        self.uploads_dir = self.root / "uploads"
        self.batches_dir = self.root / "batches"
        self.logs_dir = self.root / "logs"
        for d in (self.models_dir, self.jobs_dir, self.uploads_dir, self.batches_dir, self.logs_dir):
            d.mkdir(parents=True, exist_ok=True)

    def runtime_env(self) -> dict[str, str]:
        """Variáveis de ambiente para que tudo (modelos, caches) fique na pasta do programa."""
        return {
            "TESSERACT3D_HOME": str(self.root),
            "HF_HOME": str(self.models_dir / ".hf"),
            "HY3DGEN_MODELS": str(self.models_dir),
            "U2NET_HOME": str(self.models_dir / "rembg"),
            "TORCH_HOME": str(self.models_dir / "torch"),
            "HF_HUB_DISABLE_TELEMETRY": "1",
            "HF_HUB_DISABLE_SYMLINKS_WARNING": "1",
            "PYTHONIOENCODING": "utf-8",
        }

    def apply_env(self) -> None:
        for key, value in self.runtime_env().items():
            os.environ.setdefault(key, value)
