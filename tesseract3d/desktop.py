"""Janela do programa (pywebview / WebView2) com a interface servida pela API local."""
from __future__ import annotations

import os
import subprocess
import webbrowser
from pathlib import Path

from . import APP_NAME
from .backend import LocalServer, running_backend
from .paths import AppPaths

MODEL_FILTERS = {
    "glb": "Modelo GLB (*.glb)",
    "obj": "Modelo OBJ (*.obj)",
    "stl": "Modelo STL (*.stl)",
    "3mf": "Modelo 3MF (*.3mf)",
    "ply": "Modelo PLY (*.ply)",
}


def _first(result):
    if isinstance(result, (list, tuple)):
        return result[0] if result else None
    return result


class DesktopBridge:
    """Funções do Windows que a interface chama por window.pywebview.api."""

    def _window(self):
        import webview

        return webview.windows[0]

    def save_file(self, suggested_name: str, fmt: str):
        import webview

        result = self._window().create_file_dialog(
            webview.FileDialog.SAVE, save_filename=suggested_name,
            file_types=(MODEL_FILTERS.get(fmt, "Todos os arquivos (*.*)"),),
        )
        return _first(result)

    def pick_folder(self):
        import webview

        return _first(self._window().create_file_dialog(webview.FileDialog.FOLDER))

    def pick_files(self):
        import webview

        result = self._window().create_file_dialog(
            webview.FileDialog.OPEN, allow_multiple=True,
            file_types=("Imagens, PDF, GIF e listas de descrições (*.png;*.jpg;*.jpeg;*.webp;*.bmp;*.pdf;*.gif;*.txt)", "Todos os arquivos (*.*)"),
        )
        return list(result or [])

    def show_in_folder(self, path: str):
        target = Path(path)
        if target.is_file():
            subprocess.Popen(["explorer", "/select,", str(target)])
        elif target.exists():
            os.startfile(str(target))  # noqa: S606 - abre a pasta no Explorador
        return True

    def open_url(self, url: str):
        if url.startswith(("http://", "https://")):
            webbrowser.open(url)
        return True


def run_desktop(paths: AppPaths, url: str | None = None) -> None:
    import webview

    server = None
    if url is None:
        url = running_backend(paths)
    if url is None:
        server = LocalServer(paths)
        url = server.start()
    webview.create_window(APP_NAME, url, js_api=DesktopBridge(), width=1480, height=920, min_size=(1100, 700),
                          background_color="#EEF2F6", text_select=True)
    try:
        webview.start(storage_path=str(paths.root / "janela"), private_mode=False)
    finally:
        if server:
            server.stop()
