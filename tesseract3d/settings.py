"""Configurações salvas em data/settings.json."""
from __future__ import annotations

import copy
import json
import threading
from pathlib import Path

DEFAULTS: dict = {
    "assistant": {
        "provider": "anthropic",  # anthropic | openai (qualquer API compatível: Ollama, LM Studio...)
        "base_url": "",
        "model": "claude-opus-5-5",
        "api_key": "",
        "effort": "medium",
    },
}


class Settings:
    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self._lock = threading.Lock()
        self._data = copy.deepcopy(DEFAULTS)
        if self.path.exists():
            try:
                saved = json.loads(self.path.read_text(encoding="utf-8"))
                for section, values in saved.items():
                    if isinstance(values, dict):
                        self._data.setdefault(section, {}).update(values)
            except (OSError, json.JSONDecodeError):
                pass

    def get(self, section: str) -> dict:
        with self._lock:
            return copy.deepcopy(self._data.get(section, {}))

    def update(self, section: str, values: dict) -> dict:
        with self._lock:
            current = self._data.setdefault(section, {})
            current.update(values)
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(json.dumps(self._data, ensure_ascii=False, indent=1), encoding="utf-8")
            tmp.replace(self.path)
            return copy.deepcopy(current)
