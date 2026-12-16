"""Processo de geração (worker). Conversa com o programa por linhas JSON em stdin/stdout.

Comandos recebidos: generate, texture, image, unload, ping, exit.
Mensagens enviadas: ready, progress, result, error, unloaded, pong.
Um modelo fica carregado por vez (motor 3D, pintura ou texto → imagem), com a chave (id, aparelho).
"""
from __future__ import annotations

import gc
import importlib
import json
import os
import sys
import time
import traceback
from pathlib import Path


def _open_protocol():
    """Separa o canal de mensagens do stdout comum: prints de bibliotecas vão para o stderr."""
    proto = os.fdopen(os.dup(1), "w", encoding="utf-8", buffering=1)
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    return proto


def resolve_device(requested: str, info) -> str:
    supported = set(info.devices)
    if supported == {"cpu"}:
        return "cpu"
    if requested == "cpu":
        from .engines.base import EngineError

        if "cpu" not in supported:
            raise EngineError(f"O {info.name} não roda no processador. Escolha a placa de vídeo.")
        return "cpu"
    import torch

    if not torch.cuda.is_available():
        if "cpu" in supported:
            return "cpu"
        from .engines.base import EngineError

        raise EngineError(f"Nenhuma placa de vídeo NVIDIA disponível, e o {info.name} não roda no processador.")
    if requested == "gpu":
        return "gpu" if "gpu" in supported else ("hybrid" if "hybrid" in supported else "cpu")
    if requested == "hybrid":
        return "hybrid" if "hybrid" in supported else "gpu"
    free, _total = torch.cuda.mem_get_info()
    if "gpu" in supported and free / 1e9 >= info.min_vram_gb:
        return "gpu"
    if "hybrid" in supported:
        return "hybrid"
    return "gpu" if "gpu" in supported else "cpu"


def _make_engine(info, models_dir: Path):
    module_name, class_name = info.adapter.split(":")
    cls = getattr(importlib.import_module(module_name), class_name)
    return cls(info, models_dir)


def _torch_device(requested: str | None) -> str:
    """Aparelho do PyTorch para as contas da projeção: a placa quando existe, a não ser que peçam o processador."""
    if requested == "cpu":
        return "cpu"
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


class Worker:
    def __init__(self, send) -> None:
        self.send = send
        self.engine = None
        self.key: tuple[str, str] | None = None
        self.models_dir = Path(os.environ.get("TESSERACT3D_HOME", "data")) / "models"

    def unload(self) -> None:
        if self.engine is not None:
            try:
                self.engine.unload()
            finally:
                self.engine = None
                self.key = None
                gc.collect()
                if "torch" in sys.modules:
                    import torch

                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()

    # ---------- partes comuns ----------

    def _progress(self, job_id: str):
        def progress(value: float, stage: str, message: str) -> None:
            self.send({"type": "progress", "job_id": job_id, "progress": round(float(value), 4),
                       "stage": stage, "message": message})
        return progress

    def _ensure(self, info, device: str, progress, start: float, span: float):
        """Deixa carregado o modelo pedido; troca o anterior se for outro."""
        from .engines.catalog import DEVICE_LABELS

        key = (info.id, device)
        if self.key != key:
            self.unload()
            progress(start, "loading", f"Carregando o {info.name} ({DEVICE_LABELS[device].lower()})")
            engine = _make_engine(info, self.models_dir)
            engine.load(device, lambda f, m: progress(start + span * f, "loading", m))
            self.engine, self.key = engine, key
        return self.engine

    def _result(self, job_id: str, **fields) -> None:
        self.send({"type": "result", "job_id": job_id, "loaded": list(self.key) if self.key else None, **fields})

    def _fail(self, job_id: str, exc: BaseException) -> None:
        from .engines.base import friendly_error

        if isinstance(exc, KeyboardInterrupt):
            raise exc
        message = friendly_error(exc)
        traceback.print_exc()  # o erro completo fica em data/logs/worker.log
        if "memória de vídeo" in message:
            self.unload()
        self.send({"type": "error", "job_id": job_id, "message": message, "traceback": traceback.format_exc(),
                   "loaded": list(self.key) if self.key else None})

    # ---------- comandos ----------

    def generate(self, msg: dict) -> None:
        from .engines.catalog import get_engine_info
        from .images import ensure_cutout, load_image

        job_id = msg["job_id"]
        progress = self._progress(job_id)
        started = time.time()
        timings: dict[str, float] = {}
        try:
            info = get_engine_info(msg["engine"])
            out_dir = Path(msg["out_dir"])
            inputs_dir = out_dir / "inputs"
            inputs_dir.mkdir(parents=True, exist_ok=True)

            prompt = msg.get("prompt")  # só nos motores que criam direto do texto (sem imagens)
            progress(0.02, "preparing", "Lendo a descrição" if prompt else "Preparando as imagens")
            images = {}
            views = list(msg["images"].items())
            for i, (view, path) in enumerate(views):
                if msg.get("remove_bg", True):
                    progress(0.03 + 0.07 * i / len(views), "preparing", "Removendo o fundo")
                img = ensure_cutout(load_image(path), msg.get("remove_bg", True))
                img.save(inputs_dir / f"{view}.png")
                images[view] = img
            timings["preparar"] = time.time() - started

            device = resolve_device(msg.get("device", "auto"), info)
            if self.key != (info.id, device):
                t = time.time()
                self._ensure(info, device, progress, 0.12, 0.08)
                timings["carregar"] = time.time() - t

            if "torch" in sys.modules:
                import torch

                if torch.cuda.is_available():
                    torch.cuda.reset_peak_memory_stats()

            t = time.time()
            on_step = lambda f, m: progress(0.2 + 0.75 * f, "generating", m)  # noqa: E731
            if prompt and not images:
                mesh = self.engine.generate_from_text(prompt, msg.get("params") or {}, on_step)
            else:
                mesh = self.engine.generate(images, msg.get("params") or {}, on_step)
            timings["gerar"] = time.time() - t
            if mesh.n_faces == 0:
                raise RuntimeError("O modelo devolveu uma malha vazia.")
            mesh_path = out_dir / "engine_mesh.npz"
            mesh.save_npz(mesh_path, compress=False)  # o programa lê e apaga logo em seguida

            vram_peak = None
            if "torch" in sys.modules:
                import torch

                if torch.cuda.is_available() and device != "cpu":
                    vram_peak = round(torch.cuda.max_memory_allocated() / 1e9, 2)
            timings["total"] = time.time() - started
            self._result(job_id, mesh_path=str(mesh_path), device_used=device, seed=self.engine.last_seed,
                         vram_peak_gb=vram_peak, timings={k: round(v, 2) for k, v in timings.items()})
        except BaseException as exc:  # noqa: BLE001 - tudo vira mensagem de erro para o programa
            self._fail(job_id, exc)

    def texture(self, msg: dict) -> None:
        """Campo de cor da malha: projeção das fotos (sem modelo) ou pintura por IA."""
        from .engines.base import EngineError
        from .engines.catalog import PAINT_MODEL, get_engine_info
        from .images import load_image
        from .mesh.types import PolyMesh

        job_id = msg["job_id"]
        progress = self._progress(job_id)
        try:
            mesh = PolyMesh.load_npz(msg["mesh_path"])
            images = {view: load_image(path) for view, path in msg["images"].items()}
            size = int(msg.get("size", 2048))
            method = msg.get("method")
            if method == "projection":
                from .texture.projection import project_views

                progress(0.1, "texture", "Projetando a foto no modelo")
                field = project_views(mesh, images, msg["frame"], n_points=size * 1000,
                                      device=_torch_device(msg.get("device")))
            elif method == "paint":
                info = get_engine_info(PAINT_MODEL)
                painter = self._ensure(info, resolve_device("gpu", info), progress, 0.02, 0.18)
                field = painter.paint(mesh, images, frame=msg["frame"], size=size,
                                      delight=bool(msg.get("delight", True)), seed=msg.get("seed"),
                                      progress=lambda f, m: progress(0.2 + 0.78 * f, "texture", m))
            else:
                raise EngineError(f"Tipo de textura desconhecido: {method}")
            out = Path(msg["out_path"])
            out.parent.mkdir(parents=True, exist_ok=True)
            partial = out.with_name(out.stem + ".parcial.npz")
            field.save(partial)
            partial.replace(out)
            self._result(job_id, field_path=str(out))
        except BaseException as exc:  # noqa: BLE001
            self._fail(job_id, exc)

    def image(self, msg: dict) -> None:
        """Imagem a partir de um texto, salva em out_path."""
        from .engines.catalog import get_engine_info

        job_id = msg["job_id"]
        progress = self._progress(job_id)
        try:
            info = get_engine_info(msg["model"])
            generator = self._ensure(info, resolve_device(msg.get("device", "auto"), info), progress, 0.02, 0.3)
            params = dict(msg.get("params") or {}, seed=msg.get("seed", -1),
                          width=int(msg.get("width", 1024)), height=int(msg.get("height", 1024)))
            img = generator.generate_image(msg["prompt"], params,
                                           lambda f, m: progress(0.35 + 0.63 * f, "image", m))
            out = Path(msg["out_path"])
            out.parent.mkdir(parents=True, exist_ok=True)
            img.save(out)
            self._result(job_id, image_path=str(out), seed=generator.last_seed)
        except BaseException as exc:  # noqa: BLE001
            self._fail(job_id, exc)


def main() -> None:
    proto = _open_protocol()

    def send(msg: dict) -> None:
        proto.write(json.dumps(msg, ensure_ascii=False) + "\n")
        proto.flush()

    worker = Worker(send)
    send({"type": "ready", "pid": os.getpid()})
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except json.JSONDecodeError:
            continue
        cmd = msg.get("cmd")
        if cmd == "generate":
            worker.generate(msg)
        elif cmd == "texture":
            worker.texture(msg)
        elif cmd == "image":
            worker.image(msg)
        elif cmd == "unload":
            worker.unload()
            send({"type": "unloaded"})
        elif cmd == "ping":
            send({"type": "pong", "engine": worker.key[0] if worker.key else None,
                  "device": worker.key[1] if worker.key else None})
        elif cmd == "exit":
            break
    worker.unload()


if __name__ == "__main__":
    main()
