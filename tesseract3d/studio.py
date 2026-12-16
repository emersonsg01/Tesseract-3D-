"""Serviço central do programa: junta fila, modelos, envios, lotes e configurações.

A API (e, por ela, o MCP e o assistente) usa só esta classe.
"""
from __future__ import annotations

import io
import json
import os
import platform
import secrets
import shutil
import subprocess
import threading
import time
from pathlib import Path

import psutil
from PIL import Image

from . import APP_NAME, __version__, batch, images, models, presets
from .engines.catalog import DEFAULT_IMAGE_MODEL, PAINT_MODEL, get_engine_info, list_models
from .events import EventBus
from .jobs import JobManager, JobSpec, safe_name
from .mesh.pipeline import PostProcess
from .worker_client import WorkerCancelled, WorkerError
from .paths import AppPaths
from .settings import Settings

SIGNATURE = "Tesseract Studio / Emerson de Souza Gonçalves"
SIGNATURE_URL = "https://portifolio-henna-omega.vercel.app/"

PDF_MODES = {"pages", "sheet"}
GIF_MODES = {"frames", "turntable"}


class StudioError(ValueError):
    """Pedido inválido, com mensagem pronta para o usuário (vira HTTP 400)."""


class NotFound(KeyError):
    pass


def _cpu_name() -> str:
    if os.name == "nt":
        try:
            import winreg

            key = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
            return str(winreg.QueryValueEx(key, "ProcessorNameString")[0]).strip()
        except OSError:
            pass
    return platform.processor() or platform.machine()


PROMPT_MIN, PROMPT_MAX = 3, 1000  # caracteres do texto que vira imagem


class Studio:
    def __init__(self, paths: AppPaths, include_hidden_engines: bool = False, worker=None) -> None:
        self.paths = paths
        self.include_hidden = include_hidden_engines
        self.events = EventBus()
        self.jobs = JobManager(paths, self.events, worker)
        self.settings = Settings(paths.root / "settings.json")
        self.downloads: dict[str, dict] = {}
        self._gpu_cache: tuple[float, list] = (0.0, [])
        self._cpu_name = _cpu_name()
        self.last_activity = time.time()
        self.sse_clients = 0
        self.images_running = 0  # imagens sendo criadas a partir de texto

    def touch(self) -> None:
        self.last_activity = time.time()

    def busy(self) -> bool:
        return self.sse_clients > 0 or self.images_running > 0 \
            or any(j.status in ("queued", "running", "processing") for j in self.jobs.list()) \
            or any(d["status"] == "running" for d in self.downloads.values())

    def shutdown(self) -> None:
        self.jobs.shutdown()

    # ---------- sistema ----------

    def gpus(self) -> list[dict]:
        stamp, cached = self._gpu_cache
        if time.time() - stamp < 3:
            return cached
        result: list[dict] = []
        exe = shutil.which("nvidia-smi")
        if exe:
            try:
                out = subprocess.run(
                    [exe, "--query-gpu=name,memory.total,memory.free,driver_version", "--format=csv,noheader,nounits"],
                    capture_output=True, text=True, timeout=5,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                ).stdout
                for line in out.strip().splitlines():
                    name, total, free, driver = [p.strip() for p in line.split(",")]
                    result.append({"name": name, "vram_total_gb": round(float(total) / 1024, 1),
                                   "vram_free_gb": round(float(free) / 1024, 1), "driver": driver})
            except (OSError, ValueError, subprocess.SubprocessError):
                pass
        self._gpu_cache = (time.time(), result)
        return result

    def system_info(self) -> dict:
        mem = psutil.virtual_memory()
        return {
            "app": {"name": APP_NAME, "version": __version__, "author": SIGNATURE, "author_url": SIGNATURE_URL},
            "cpu_name": self._cpu_name,
            "cpu_threads": os.cpu_count() or 1,
            "ram_gb": round(mem.total / 1e9, 1),
            "ram_free_gb": round(mem.available / 1e9, 1),
            "gpus": self.gpus(),
            "worker": self.jobs.worker.loaded,
            "data_dir": str(self.paths.root),
        }

    # ---------- motores e modelos ----------

    def engine_list(self) -> list[dict]:
        out = []
        for info in list_models(self.include_hidden):
            data = info.to_dict()
            data["status"] = models.engine_status(info, self.paths.models_dir)
            data["download"] = self.downloads.get(info.id)
            out.append(data)
        return out

    def engine_installed(self, engine_id: str) -> bool:
        return models.engine_status(get_engine_info(engine_id), self.paths.models_dir)["installed"]

    def start_download(self, engine_id: str) -> dict:
        info = get_engine_info(engine_id)
        current = self.downloads.get(engine_id)
        if current and current["status"] == "running":
            return current
        state = {"engine": engine_id, "status": "running", "done": 0, "total": info.download_size_bytes,
                 "file": "", "error": None}
        self.downloads[engine_id] = state

        def publish() -> None:
            self.events.publish({"type": "download", "download": dict(state)})

        def progress(done: int, total: int, name: str) -> None:
            state.update(done=done, total=total, file=name)
            publish()

        def run() -> None:
            try:
                models.download_engine(info, self.paths.models_dir, progress)
                state.update(status="done", done=state["total"])
            except Exception as exc:  # noqa: BLE001 - qualquer falha vira mensagem
                state.update(status="error", error=f"Falha no download: {exc}")
            publish()

        threading.Thread(target=run, daemon=True, name=f"download-{engine_id}").start()
        publish()
        return state

    def remove_engine(self, engine_id: str) -> None:
        info = get_engine_info(engine_id)
        loaded = self.jobs.worker.loaded
        if loaded and loaded.get("engine") == engine_id:
            self.jobs.unload_worker()
        keep = models.files_in_use_by_others(info, self.paths.models_dir)
        models.remove_engine_files(info, self.paths.models_dir, keep)
        self.downloads.pop(engine_id, None)

    # ---------- envios ----------

    def generate_image(self, prompt: str, seed: int = -1, model: str | None = None) -> dict:
        """Imagem criada a partir do texto, guardada como uma imagem enviada (para revisar antes do 3D)."""
        prompt = (prompt or "").strip()
        model = self.validate_prompt(prompt, model)
        upload_id = secrets.token_hex(8)
        path = self.paths.uploads_dir / f"{upload_id}.png"
        self.paths.uploads_dir.mkdir(parents=True, exist_ok=True)
        self.touch()
        self.images_running += 1
        try:
            result = self.jobs.generate_image(prompt, path, seed=int(seed), model=model)
        except WorkerCancelled:
            raise StudioError("A criação da imagem foi cancelada.") from None
        except WorkerError as exc:
            raise StudioError(str(exc)) from None
        finally:
            self.images_running -= 1
            self.touch()
        meta = {"id": upload_id, "name": safe_name(prompt[:40]), "file": path.name, "prompt": prompt,
                "seed": result["seed"], "model": model}
        (self.paths.uploads_dir / f"{upload_id}.json").write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
        return dict(self.upload_view(upload_id), upload_id=upload_id, seed=result["seed"], prompt=prompt)

    def save_upload(self, filename: str, data: bytes) -> dict:
        try:
            with Image.open(io.BytesIO(data)) as probe:
                probe.verify()
            with Image.open(io.BytesIO(data)) as img:
                fmt = (img.format or "PNG").lower()
        except Exception:  # noqa: BLE001
            raise StudioError("O arquivo não é uma imagem que o programa consiga ler (use PNG, JPG ou WEBP).") from None
        ext = {"jpeg": ".jpg", "png": ".png", "webp": ".webp", "bmp": ".bmp", "gif": ".gif", "tiff": ".tif"}.get(fmt, ".png")
        upload_id = secrets.token_hex(8)
        path = self.paths.uploads_dir / f"{upload_id}{ext}"
        path.write_bytes(data)
        meta = {"id": upload_id, "name": Path(filename or "imagem").stem, "file": path.name}
        (self.paths.uploads_dir / f"{upload_id}.json").write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
        return self.upload_view(upload_id)

    def save_image_upload(self, img: Image.Image, name: str) -> dict:
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        return self.save_upload(f"{name}.png", buf.getvalue())

    def upload_path(self, upload_id: str) -> Path:
        meta = self.paths.uploads_dir / f"{upload_id}.json"
        if not upload_id.isalnum() or not meta.exists():
            raise StudioError(f"Imagem enviada não encontrada: {upload_id}")
        return self.paths.uploads_dir / json.loads(meta.read_text(encoding="utf-8"))["file"]

    def upload_view(self, upload_id: str) -> dict:
        path = self.upload_path(upload_id)
        meta = json.loads((self.paths.uploads_dir / f"{upload_id}.json").read_text(encoding="utf-8"))
        img = images.load_image(path)
        return {"id": upload_id, "name": meta["name"], "url": f"/files/uploads/{path.name}", "path": str(path),
                "width": img.width, "height": img.height, "has_alpha": images.has_alpha(img)}

    def resolve_image(self, ref: str) -> Path:
        """Aceita o id de uma imagem enviada ou um caminho de arquivo no computador."""
        if ref and ref.isalnum() and (self.paths.uploads_dir / f"{ref}.json").exists():
            return self.upload_path(ref)
        path = Path(ref).expanduser()
        if not path.is_file():
            raise StudioError(f"Imagem não encontrada: {ref}")
        if path.suffix.lower() not in images.IMAGE_EXTS and path.suffix.lower() != ".gif":
            raise StudioError(f"Formato de imagem não suportado: {path.name}")
        return path.resolve()

    def split_sheet(self, path: Path, mode: str = "auto", columns: int | None = None, rows: int = 1) -> list[dict]:
        if mode not in ("auto", "grid"):
            raise StudioError("Modo de separação inválido: use auto ou grid.")
        views = images.split_sheet(images.load_image(path), mode=mode, columns=columns, rows=rows)
        if not views:
            raise StudioError("Não encontrei vistas separadas nesta imagem. Tente o modo grade.")
        out = []
        for v in views:
            up = self.save_image_upload(v.image, f"{path.stem}-{v.label}")
            out.append({"label": v.label, "box": list(v.box), "upload_id": up["id"], "url": up["url"], "path": up["path"]})
        return out

    # ---------- trabalhos ----------

    def default_engine(self, n_views: int) -> str:
        order = ["hunyuan3d-2mv-turbo"] if n_views > 1 else ["hunyuan3d-2mini-turbo", "triposr"]
        for engine_id in order:
            if self.engine_installed(engine_id):
                return engine_id
        if n_views > 1:
            raise StudioError("Para várias vistas, baixe o Hunyuan3D-2 multivista na tela Modelos.")
        raise StudioError("Nenhum motor instalado. Abra o Tesseract 3D Studio e baixe um na tela Modelos.")

    def validate_engine(self, engine_id: str, views: dict) -> None:
        try:
            info = get_engine_info(engine_id)
        except KeyError:
            raise StudioError(f"Motor desconhecido: {engine_id}") from None
        if info.hidden and not self.include_hidden:
            raise StudioError(f"Motor desconhecido: {engine_id}")
        if info.kind != "shape":
            raise StudioError(f"O {info.name} não gera a forma 3D. Escolha um motor 3D, como o Hunyuan3D-2 ou o TripoSR.")
        if not self.engine_installed(engine_id):
            raise StudioError(f"O motor {info.name} não está instalado. Baixe-o na tela Modelos do programa.")
        unknown = set(views) - set(images.VIEWS)
        if unknown:
            raise StudioError(f"Vista desconhecida: {', '.join(sorted(unknown))}. Use front, left, back ou right.")
        if len(views) > 1 and "multi" not in info.input_modes:
            raise StudioError(f"O {info.name} usa uma imagem só. Para várias vistas, use o Hunyuan3D-2 multivista.")
        if "multi" in info.input_modes and "single" not in info.input_modes and "front" not in views:
            raise StudioError("O modo multivista precisa da vista de frente.")

    @staticmethod
    def validate_prompt_length(prompt: str) -> None:
        if not PROMPT_MIN <= len(prompt) <= PROMPT_MAX:
            raise StudioError(f"O texto precisa ter de {PROMPT_MIN} a {PROMPT_MAX} caracteres.")

    def validate_prompt(self, prompt: str, model: str | None = None) -> str:
        """Confere o texto e o modelo de texto → imagem; devolve o id do modelo."""
        self.validate_prompt_length(prompt)
        model = model or DEFAULT_IMAGE_MODEL
        try:
            info = get_engine_info(model)
        except KeyError:
            raise StudioError(f"Modelo de imagem desconhecido: {model}") from None
        if info.kind != "image" or (info.hidden and not self.include_hidden):
            raise StudioError(f"Modelo de imagem desconhecido: {model}")
        if not self.engine_installed(model):
            raise StudioError(f"Para criar a imagem a partir do texto, baixe o {info.name} na tela Modelos.")
        return model

    def validate_postprocess(self, postprocess: dict | None, engine: str | None = None) -> PostProcess:
        """Confere os ajustes; a pintura por IA precisa do modelo de pintura instalado e as duas texturas
        precisam de uma foto (os motores de texto direto não têm)."""
        try:
            spec = PostProcess.from_dict(postprocess)
        except (TypeError, ValueError) as exc:
            raise StudioError(str(exc)) from None
        if spec.texture != "none" and engine and "text" in get_engine_info(engine).input_modes:
            raise StudioError(f"O {get_engine_info(engine).name} já cria o modelo com cor, sem foto: a projeção e a "
                              "pintura por IA precisam de uma foto. Escolha a textura Nenhuma.")
        if spec.texture == "paint" and not self.engine_installed(PAINT_MODEL):
            name = get_engine_info(PAINT_MODEL).name
            raise StudioError(f"A pintura por IA precisa do {name}. Baixe-o na tela Modelos ou use a projeção da foto.")
        return spec

    def build_spec(self, *, images_ref: dict, engine: str | None = None, preset: str | None = None,
                   device: str = "auto", params: dict | None = None, remove_bg: bool = True,
                   postprocess: dict | None = None, name: str | None = None, export: dict | None = None,
                   batch_id: str | None = None, prompt: str | None = None,
                   image_model: str | None = None) -> JobSpec:
        prompt = (prompt or "").strip() or None
        if images_ref and prompt:
            raise StudioError("Envie imagens ou um texto, não os dois.")
        if not images_ref and not prompt:
            raise StudioError("Envie pelo menos uma imagem ou escreva um texto.")
        views = {view: str(self.resolve_image(ref)) for view, ref in (images_ref or {}).items()}
        engine = engine or self.default_engine(len(views) or 1)
        self.validate_engine(engine, views or {"front": None})
        if "text" in get_engine_info(engine).input_modes:  # o texto vai direto para o motor, sem imagem
            if not prompt:
                raise StudioError(f"O {get_engine_info(engine).name} cria o modelo só a partir de uma descrição: "
                                  "escreva um texto ou escolha um motor de imagens.")
            self.validate_prompt_length(prompt)
            image_model = None
        elif prompt:
            image_model = self.validate_prompt(prompt, image_model)
        if device not in ("auto", "gpu", "hybrid", "cpu"):
            raise StudioError("Dispositivo inválido: use auto, gpu, hybrid ou cpu.")
        merged_params: dict = {}
        merged_post: dict = {}
        if preset:
            try:
                settings = presets.build_settings(preset, engine)
            except KeyError:
                raise StudioError(f"Predefinição desconhecida: {preset}") from None
            merged_params.update(settings["params"])
            merged_post.update(settings["postprocess"])
        merged_params.update(params or {})
        merged_post.update(postprocess or {})
        self.validate_postprocess(merged_post, engine)
        if export:
            formats = [f.lower().lstrip(".") for f in export.get("formats") or ["glb"]]
            bad = [f for f in formats if f not in ("glb", "obj", "stl", "3mf", "ply")]
            if bad:
                raise StudioError(f"Formato desconhecido: {', '.join(bad)}. Use glb, obj, stl, 3mf ou ply.")
            export = {"formats": formats, "dir": str(Path(export.get("dir") or self.paths.root / "exportados")),
                      "print_height_mm": export.get("print_height_mm")}
        return JobSpec(engine=engine, images=views, device=device, params=merged_params, remove_bg=remove_bg,
                       postprocess=merged_post, preset=preset, name=name, batch_id=batch_id, export=export,
                       prompt=prompt, image_model=image_model if prompt else None)

    def submit(self, spec: JobSpec) -> dict:
        try:
            return self.job_view(self.jobs.submit(spec).to_dict())
        except ValueError as exc:
            raise StudioError(str(exc)) from None

    def get_job(self, job_id: str):
        try:
            return self.jobs.get(job_id)
        except KeyError:
            raise NotFound(f"Trabalho não encontrado: {job_id}") from None

    def job_view(self, data: dict) -> dict:
        data = json.loads(json.dumps(data))
        base = f"/files/jobs/{data['id']}"
        data["thumbnail_url"] = f"{base}/{data['thumbnail']}" if data.get("thumbnail") else None
        inputs = self.paths.jobs_dir / data["id"] / "inputs"
        data["input_urls"] = {p.stem: f"{base}/inputs/{p.name}" for p in sorted(inputs.glob("*.png"))} if inputs.exists() else {}
        for v in data.get("variants", []):
            v["paths"] = dict(v["files"])
            v["files"] = {k: f"{base}/{rel}" for k, rel in v["files"].items()}
        return data

    # ---------- lotes ----------

    def scan_batch(self, paths: list[Path], pdf_mode: str = "pages", gif_mode: str = "frames",
                   images_as_sheets: bool = False, batch_id: str | None = None) -> dict:
        if pdf_mode not in PDF_MODES or gif_mode not in GIF_MODES:
            raise StudioError("Modo inválido: PDF usa pages ou sheet; GIF usa frames ou turntable.")
        batch_id = batch_id or time.strftime("%Y%m%d-%H%M%S") + "-" + secrets.token_hex(2)
        root = self.paths.batches_dir / batch_id
        items, skipped = batch.scan_inputs(paths, root / "itens", pdf_mode=pdf_mode, gif_mode=gif_mode,
                                           images_as_sheets=images_as_sheets)
        thumbs = root / "miniaturas"
        thumbs.mkdir(parents=True, exist_ok=True)
        out = []
        for i, item in enumerate(items):
            data = item.to_dict()
            if not item.views:  # descrição: não há imagem para mostrar
                data["thumb_url"] = None
                out.append(data)
                continue
            first = item.views.get("front") or next(iter(item.views.values()))
            try:
                img = images.load_image(first)
                img.thumbnail((256, 256))
                name = f"{i:04d}.png"
                img.save(thumbs / name)
                data["thumb_url"] = f"/files/batches/{batch_id}/miniaturas/{name}"
            except Exception:  # noqa: BLE001 - sem miniatura não impede o lote
                data["thumb_url"] = None
            out.append(data)
        return {"batch_id": batch_id, "items": out, "skipped": skipped}

    def submit_batch(self, items: list[dict], *, engine: str | None, preset: str | None, device: str,
                     params: dict | None, remove_bg: bool, postprocess: dict | None, export: dict | None,
                     batch_id: str | None = None, image_model: str | None = None) -> dict:
        if not items:
            raise StudioError("O lote está vazio.")
        batch_id = batch_id or time.strftime("%Y%m%d-%H%M%S") + "-" + secrets.token_hex(2)
        export = dict(export or {})
        # campo vazio ou nulo vale o padrão: GLB numa pasta só deste lote
        if not export.get("formats"):
            export["formats"] = ["glb"]
        if not export.get("dir"):
            export["dir"] = str(self.paths.root / "exportados" / batch_id)
        specs = []
        for item in items:
            prompt = (item.get("prompt") or "").strip()
            views = {} if prompt else dict(item.get("views") or {})
            chosen = engine or self.default_engine(len(views) or 1)
            if len(views) > 1 and "multi" not in get_engine_info(chosen).input_modes:
                views = {"front": views.get("front") or next(iter(views.values()))}
            specs.append(self.build_spec(images_ref=views, engine=chosen, preset=preset, device=device,
                                         params=params, remove_bg=remove_bg, postprocess=postprocess,
                                         name=safe_name(item.get("name") or prompt[:60] or "item"), export=export,
                                         batch_id=batch_id, prompt=prompt or None,
                                         image_model=item.get("image_model") or image_model))
        job_ids = [self.jobs.submit(spec).id for spec in specs]
        return {"batch_id": batch_id, "job_ids": job_ids, "export_dir": export["dir"]}
