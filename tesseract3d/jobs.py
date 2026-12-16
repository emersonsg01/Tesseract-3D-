"""Fila de trabalhos: gera no worker, pós-processa, guarda o histórico e exporta."""
from __future__ import annotations

import json
import logging
import queue
import re
import secrets
import shutil
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field, fields, replace
from pathlib import Path

from .engines.catalog import DEFAULT_IMAGE_MODEL, get_engine_info
from .events import EventBus
from .mesh import ops
from .mesh.export import export_mesh, write_edges_bin
from .mesh.pipeline import PostProcess, apply_postprocess
from .mesh.preview import render_preview
from .mesh.printing import prepare_for_print
from .mesh.types import PolyMesh
from .paths import AppPaths
from .worker_client import WorkerCancelled, WorkerClient, WorkerError

log = logging.getLogger(__name__)

TERMINAL = {"done", "error", "cancelled", "interrupted"}
PREVIEW_MAX_FACES = 1_500_000  # acima disso o visualizador recebe uma prévia simplificada
PRINT_FORMATS = {"stl", "3mf"}
PROMPT_IMAGE_SIZE = 1024  # lado da imagem criada a partir do texto


def safe_name(name: str) -> str:
    return re.sub(r'[<>:"/\\|?*\x00-\x1f]+', "_", name).strip(" .") or "modelo"


@dataclass
class JobSpec:
    engine: str
    images: dict[str, str]
    device: str = "auto"
    params: dict = field(default_factory=dict)
    remove_bg: bool = True
    postprocess: dict = field(default_factory=dict)
    preset: str | None = None
    name: str | None = None
    batch_id: str | None = None
    export: dict | None = None  # {"formats": [...], "dir": str, "print_height_mm": float | None}
    prompt: str | None = None  # sem imagens, o texto vira a imagem da frente antes da forma
    image_model: str | None = None  # modelo de texto → imagem (padrão: z-image-turbo)

    @classmethod
    def from_dict(cls, data: dict) -> "JobSpec":
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in data.items() if k in known})


@dataclass
class Job:
    id: str
    spec: JobSpec
    name: str
    status: str = "queued"
    progress: float = 0.0
    stage: str = "queued"
    message: str = "Na fila"
    error: str | None = None
    created_at: float = field(default_factory=time.time)
    started_at: float | None = None
    finished_at: float | None = None
    device_used: str | None = None
    seed: int | None = None
    vram_peak_gb: float | None = None
    timings: dict = field(default_factory=dict)
    thumbnail: str | None = None
    variants: list = field(default_factory=list)
    exports: list = field(default_factory=list)
    image_seed: int | None = None  # semente da imagem criada a partir do texto
    warning: str | None = None  # algo pedido que não deu certo, sem impedir o resultado

    def to_dict(self) -> dict:
        data = asdict(self)
        data["spec"] = asdict(self.spec)
        return data

    @classmethod
    def from_dict(cls, data: dict) -> "Job":
        known = {f.name for f in fields(cls)}
        values = {k: v for k, v in data.items() if k in known}
        values["spec"] = JobSpec.from_dict(values["spec"])
        return cls(**values)


class JobManager:
    def __init__(self, paths: AppPaths, events: EventBus, worker: WorkerClient | None = None) -> None:
        self.paths = paths
        self.events = events
        self.worker = worker or WorkerClient(paths)
        self._lock = threading.RLock()
        self._jobs: dict[str, Job] = {}
        self._finished: dict[str, threading.Event] = {}
        self._cancel_requested: set[str] = set()
        self._last_publish: dict[str, float] = {}
        self._queue: "queue.Queue[str | None]" = queue.Queue()
        self._post = ThreadPoolExecutor(max_workers=2, thread_name_prefix="pos-processo")
        self._texture_lock = threading.Lock()  # dois pedidos iguais calculam o campo uma vez só
        self._load_history()
        self._runner = threading.Thread(target=self._run_loop, daemon=True, name="fila")
        self._runner.start()

    # ---------- histórico ----------

    def job_dir(self, job_id: str) -> Path:
        return self.paths.jobs_dir / job_id

    def _load_history(self) -> None:
        for d in sorted(self.paths.jobs_dir.iterdir()) if self.paths.jobs_dir.exists() else []:
            meta = d / "job.json"
            if not meta.exists():
                continue
            try:
                job = Job.from_dict(json.loads(meta.read_text(encoding="utf-8")))
            except Exception:  # noqa: BLE001 - um arquivo estragado não impede o resto
                log.exception("histórico ilegível: %s", meta)
                continue
            if job.status not in TERMINAL:
                job.status = "interrupted"
                job.error = "O programa foi fechado antes de este trabalho terminar."
                job.message = "Interrompido"
                self._write(job)
            self._jobs[job.id] = job
            done = threading.Event()
            done.set()
            self._finished[job.id] = done

    def _write(self, job: Job) -> None:
        path = self.job_dir(job.id) / "job.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        with self._lock:
            tmp.write_text(json.dumps(job.to_dict(), ensure_ascii=False, indent=1), encoding="utf-8")
        tmp.replace(path)

    def _publish(self, job: Job, force: bool = True) -> None:
        now = time.time()
        if not force and now - self._last_publish.get(job.id, 0) < 0.15:
            return
        self._last_publish[job.id] = now
        with self._lock:
            data = job.to_dict()
        self.events.publish({"type": "job", "job": data})

    def _update(self, job: Job, **changes) -> None:
        with self._lock:
            for key, value in changes.items():
                setattr(job, key, value)
        self._write(job)
        self._publish(job)
        if job.status in TERMINAL:
            self._finished[job.id].set()

    # ---------- consulta ----------

    def list(self) -> list[Job]:
        with self._lock:
            return sorted(self._jobs.values(), key=lambda j: j.created_at, reverse=True)

    def get(self, job_id: str) -> Job:
        with self._lock:
            try:
                return self._jobs[job_id]
            except KeyError:
                raise KeyError(f"Trabalho não encontrado: {job_id}") from None

    def wait(self, job_id: str, timeout: float | None = None) -> Job:
        self._finished[job_id].wait(timeout)
        return self.get(job_id)

    def raw_mesh_path(self, job_id: str) -> Path:
        return self.job_dir(job_id) / "raw.npz"

    def variant(self, job_id: str, variant_id: str) -> dict:
        for v in self.get(job_id).variants:
            if v["id"] == variant_id:
                return v
        raise KeyError(f"Variante não encontrada: {variant_id}")

    def variant_file(self, job_id: str, variant_id: str, key: str) -> Path:
        return self.job_dir(job_id) / self.variant(job_id, variant_id)["files"][key]

    # ---------- ações ----------

    def submit(self, spec: JobSpec) -> Job:
        info = get_engine_info(spec.engine)  # valida o motor
        spec.prompt = (spec.prompt or "").strip() or None
        if not spec.images and not spec.prompt:
            raise ValueError("Envie pelo menos uma imagem ou um texto.")
        if "text" in info.input_modes and spec.images:
            raise ValueError(f"O {info.name} cria o modelo só a partir de uma descrição: "
                             "escreva um texto ou escolha um motor de imagens.")
        for path in spec.images.values():
            if not Path(path).exists():
                raise ValueError(f"Imagem não encontrada: {path}")
        job_id = time.strftime("%Y%m%d-%H%M%S") + "-" + secrets.token_hex(3)
        name = spec.name or (Path(next(iter(spec.images.values()))).stem if spec.images else spec.prompt[:60])
        job = Job(id=job_id, spec=spec, name=name)
        with self._lock:
            self._jobs[job_id] = job
            self._finished[job_id] = threading.Event()
        self._write(job)
        self._publish(job)
        self._queue.put(job_id)
        return job

    def cancel(self, job_id: str) -> Job:
        job = self.get(job_id)
        if job.status == "queued":
            self._update(job, status="cancelled", message="Cancelado", finished_at=time.time())
        elif job.status == "running":
            self._cancel_requested.add(job_id)
            self.worker.cancel_job(job_id)
        return job

    def delete(self, job_id: str) -> None:
        job = self.get(job_id)
        if job.status in ("queued", "running"):
            self.cancel(job_id)
            self.wait(job_id, timeout=30)
        with self._lock:
            self._jobs.pop(job_id, None)
        shutil.rmtree(self.job_dir(job_id), ignore_errors=True)
        self.events.publish({"type": "job_deleted", "id": job_id})

    def unload_worker(self) -> None:
        self.worker.unload()

    def shutdown(self) -> None:
        self._queue.put(None)
        self.worker.shutdown()
        self._post.shutdown(wait=True, cancel_futures=True)

    # ---------- execução ----------

    def _run_loop(self) -> None:
        while True:
            job_id = self._queue.get()
            if job_id is None:
                return
            job = self._jobs.get(job_id)
            if job is None or job.status != "queued":
                continue
            try:
                self._execute(job)
            except Exception as exc:  # noqa: BLE001 - a fila nunca para por causa de um trabalho
                log.exception("falha inesperada no trabalho %s", job_id)
                self._update(job, status="error", error=str(exc), message="Erro", finished_at=time.time())

    def _run_worker(self, job: Job, cmd: str, payload: dict, on_progress) -> dict | None:
        """Roda um comando do trabalho no worker; None quando o trabalho terminou ali (cancelado ou erro)."""
        try:
            return self.worker.run_command(cmd, payload, on_progress)
        except WorkerCancelled:
            self._cancel_requested.discard(job.id)
            self._update(job, status="cancelled", message="Cancelado", finished_at=time.time())
        except WorkerError as exc:
            if job.id in self._cancel_requested:
                self._cancel_requested.discard(job.id)
                self._update(job, status="cancelled", message="Cancelado", finished_at=time.time())
                return None
            if exc.details:
                (self.job_dir(job.id) / "erro.txt").write_text(exc.details, encoding="utf-8")
            self._update(job, status="error", error=str(exc), message="Erro", finished_at=time.time())
        return None

    def _execute(self, job: Job) -> None:
        spec = job.spec
        self._update(job, status="running", started_at=time.time(), stage="starting", message="Iniciando", progress=0.01)
        text_engine = "text" in get_engine_info(spec.engine).input_modes  # o texto vai direto para o motor
        from_text = bool(spec.prompt and not spec.images) and not text_engine

        def progress_in(low: float, high: float):
            def on_progress(msg: dict) -> None:
                with self._lock:
                    job.progress = low + (high - low) * msg.get("progress", 0.0)
                    job.stage = msg.get("stage", job.stage)
                    job.message = msg.get("message", job.message)
                self._publish(job, force=False)
            return on_progress

        if from_text:
            out = self.job_dir(job.id) / "texto.png"
            out.parent.mkdir(parents=True, exist_ok=True)
            payload = {"job_id": job.id, "model": spec.image_model or DEFAULT_IMAGE_MODEL, "prompt": spec.prompt,
                       "seed": spec.params.get("seed", -1), "width": PROMPT_IMAGE_SIZE, "height": PROMPT_IMAGE_SIZE,
                       "device": "auto", "out_path": str(out)}
            result = self._run_worker(job, "image", payload, progress_in(0.0, 0.3))
            if result is None:
                return
            with self._lock:
                spec.images = {"front": result["image_path"]}
                job.image_seed = result.get("seed")
            self._write(job)

        payload = {
            "job_id": job.id,
            "engine": spec.engine,
            "device": spec.device,
            "images": spec.images,
            "prompt": spec.prompt if text_engine else None,
            "params": spec.params,
            "remove_bg": spec.remove_bg,
            "out_dir": str(self.job_dir(job.id)),
        }
        result = self._run_worker(job, "generate", payload, progress_in(0.3, 1.0) if from_text else progress_in(0.0, 1.0))
        if result is None:
            return

        if job.id in self._cancel_requested:  # terminou antes de o cancelamento chegar
            self._cancel_requested.discard(job.id)
            self._update(job, status="cancelled", message="Cancelado", finished_at=time.time())
            return
        inputs = self.job_dir(job.id) / "inputs"
        thumb = next((f"inputs/{v}.png" for v in ("front", *spec.images) if (inputs / f"{v}.png").exists()), None)
        self._update(
            job,
            status="processing",
            stage="processing",
            message="Preparando a malha",
            progress=0.96,
            device_used=result.get("device_used"),
            seed=result.get("seed"),
            vram_peak_gb=result.get("vram_peak_gb"),
            timings=result.get("timings", {}),
            thumbnail=thumb,
        )
        self._post.submit(self._finish, job, Path(result["mesh_path"]))

    def _finish(self, job: Job, engine_mesh: Path) -> None:
        try:
            started = time.time()
            raw = ops.normalize(PolyMesh.load_npz(engine_mesh))
            raw.save_npz(self.raw_mesh_path(job.id))
            engine_mesh.unlink(missing_ok=True)
            if job.thumbnail is None:  # sem foto (motor de texto): a miniatura é uma vista do modelo
                render_preview(raw).save(self.job_dir(job.id) / "preview.png")
                self._update(job, thumbnail="preview.png")
            variant = self._make_variant(job, job.spec.postprocess, first=True)
            if job.spec.export:
                self._update(job, message="Exportando")
                self._auto_export(job, variant)
            timings = dict(job.timings, pos=round(time.time() - started, 2))
            self._update(job, status="done", progress=1.0, stage="done", message="Pronto",
                         finished_at=time.time(), timings=timings)
        except Exception as exc:  # noqa: BLE001
            log.exception("pós-processamento falhou")
            self._update(job, status="error", error=f"Falha ao preparar a malha: {exc}", message="Erro",
                         finished_at=time.time())

    def _texture_field(self, job: Job, spec: PostProcess):
        """Campo de cor do trabalho para esta configuração de textura; calcula no worker só na primeira vez."""
        if spec.texture == "none":
            return None
        from .texture.field import ColorField, field_key

        path = self.job_dir(job.id) / "texture" / f"{field_key(spec.texture, spec.texture_size, spec.delight)}.npz"
        with self._texture_lock:
            if not path.exists():
                inputs = self.job_dir(job.id) / "inputs"
                views = {view: str(inputs / f"{view}.png") for view in job.spec.images
                         if (inputs / f"{view}.png").exists()}
                if not views:
                    raise RuntimeError("As fotos de entrada deste trabalho não estão mais na pasta dele.")

                def on_progress(msg: dict) -> None:
                    self.events.publish({"type": "texture", "job_id": job.id, "progress": msg.get("progress", 0.0),
                                         "message": msg.get("message", "")})
                    if job.status == "processing":
                        with self._lock:
                            job.message = msg.get("message", job.message)
                        self._publish(job, force=False)

                payload = {"job_id": job.id, "mesh_path": str(self.raw_mesh_path(job.id)), "images": views,
                           "method": spec.texture, "size": spec.texture_size, "delight": spec.delight,
                           "frame": get_engine_info(job.spec.engine).frame, "seed": job.seed,
                           "device": job.spec.device, "out_path": str(path)}
                self.worker.run_command("texture", payload, on_progress)
            return ColorField.load(path)

    def _make_variant(self, job: Job, postprocess: dict | None, first: bool = False) -> dict:
        spec = PostProcess.from_dict(postprocess)
        raw = PolyMesh.load_npz(self.raw_mesh_path(job.id))
        try:
            field_ = self._texture_field(job, spec)
        except (WorkerError, WorkerCancelled, RuntimeError, ValueError, OSError) as exc:
            reason = str(exc) or "o processo de geração foi interrompido"
            if not first:
                raise RuntimeError(f"Não consegui criar a textura: {reason}") from exc
            # a forma já está pronta: entrega sem textura e avisa, em vez de perder o trabalho
            log.warning("textura falhou no trabalho %s: %s", job.id, reason)
            spec, field_ = replace(spec, texture="none"), None
            with self._lock:
                job.warning = f"O modelo ficou sem textura: {reason}"
        mesh, info = apply_postprocess(raw, spec, field_)
        with self._lock:
            numbers = [int(v["id"][1:]) for v in job.variants if v["id"][1:].isdigit()]
            vid = f"v{max(numbers, default=0) + 1}"
            vdir = self.job_dir(job.id) / "variants" / vid
            vdir.mkdir(parents=True, exist_ok=True)
        mesh.save_npz(vdir / "mesh.npz")
        preview = mesh
        counts = mesh.counts()
        if counts["triangles"] + 2 * counts["quads"] > PREVIEW_MAX_FACES:
            preview = ops.decimate(mesh, PREVIEW_MAX_FACES)  # só para ver; exportar usa a malha inteira
            info["preview_faces"] = preview.n_faces
        export_mesh(preview, vdir / "preview.glb", "glb")
        info["edges"] = write_edges_bin(preview, vdir / "edges.bin")
        variant = {
            "id": vid,
            "postprocess": spec.to_dict(),
            "stats": info,
            "created_at": time.time(),
            "files": {
                "mesh": f"variants/{vid}/mesh.npz",
                "preview": f"variants/{vid}/preview.glb",
                "edges": f"variants/{vid}/edges.bin",
            },
        }
        with self._lock:
            job.variants.append(variant)
        self._write(job)
        self._publish(job)
        return variant

    def generate_image(self, prompt: str, out_path: Path, seed: int = -1, model: str = DEFAULT_IMAGE_MODEL) -> dict:
        """Cria uma imagem a partir do texto, fora de um trabalho (na mesma fila do worker)."""
        image_id = "imagem-" + secrets.token_hex(4)

        def on_progress(msg: dict) -> None:
            self.events.publish({"type": "image", "id": image_id, "progress": msg.get("progress", 0.0),
                                 "message": msg.get("message", "")})

        payload = {"job_id": image_id, "model": model, "prompt": prompt, "seed": seed, "width": PROMPT_IMAGE_SIZE,
                   "height": PROMPT_IMAGE_SIZE, "device": "auto", "out_path": str(out_path)}
        result = self.worker.run_command("image", payload, on_progress)
        return {"path": result["image_path"], "seed": result.get("seed")}

    def add_variant(self, job_id: str, postprocess: dict) -> dict:
        job = self.get(job_id)
        if not self.raw_mesh_path(job_id).exists():
            raise RuntimeError("Este trabalho ainda não tem uma malha pronta.")
        return self._make_variant(job, postprocess)

    def delete_variant(self, job_id: str, variant_id: str) -> None:
        job = self.get(job_id)
        if len(job.variants) <= 1:
            raise RuntimeError("O trabalho precisa de pelo menos uma variante.")
        self.variant(job_id, variant_id)
        with self._lock:
            job.variants = [v for v in job.variants if v["id"] != variant_id]
        shutil.rmtree(self.job_dir(job_id) / "variants" / variant_id, ignore_errors=True)
        self._write(job)
        self._publish(job)

    # ---------- exportação ----------

    def export(self, job_id: str, variant_id: str, fmt: str, dest: str | Path,
               print_height_mm: float | None = None) -> list[Path]:
        mesh = PolyMesh.load_npz(self.variant_file(job_id, variant_id, "mesh"))
        if print_height_mm:
            mesh, _report = prepare_for_print(mesh, float(print_height_mm))
        return export_mesh(mesh, dest, fmt)

    def print_check(self, job_id: str, variant_id: str, height_mm: float = 100.0) -> dict:
        mesh = PolyMesh.load_npz(self.variant_file(job_id, variant_id, "mesh"))
        return prepare_for_print(mesh, float(height_mm))[1]

    def _auto_export(self, job: Job, variant: dict) -> None:
        exp = job.spec.export or {}
        out_dir = Path(exp.get("dir") or (self.paths.root / "exports"))
        for fmt in exp.get("formats") or ["glb"]:
            # STL e 3MF são para impressão: saem fechados, com Z para cima e na altura pedida (padrão 100 mm)
            height = (exp.get("print_height_mm") or 100.0) if fmt in PRINT_FORMATS else None
            written = self.export(job.id, variant["id"], fmt, out_dir / f"{safe_name(job.name)}.{fmt}", height)
            with self._lock:
                job.exports.extend(str(p) for p in written)
