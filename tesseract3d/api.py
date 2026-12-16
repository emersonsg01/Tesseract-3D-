"""API local (FastAPI): usada pela interface, por scripts e por agentes de IA.

Só aceita conexões deste computador. A documentação interativa fica em /docs e o MCP por HTTP em /mcp/.
"""
from __future__ import annotations

import asyncio
import inspect
import json
import os
import secrets
import shutil
import sys
import zipfile
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import httpx
from fastapi import Body, FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.background import BackgroundTask

from . import APP_NAME, __version__, presets
from .agent_tools import StudioApi, build_mcp_server
from .assistant import AssistantConfig, Conversation, ConversationStore, list_models, run_turn
from .jobs import safe_name
from .paths import PROJECT_ROOT, AppPaths
from .studio import SIGNATURE, SIGNATURE_URL, NotFound, Studio, StudioError

UI_DIST = PROJECT_ROOT / "ui" / "dist"
LOCAL_HOSTS = {"127.0.0.1", "localhost", "::1", "[::1]", "testserver"}


# ---------- modelos dos pedidos ----------

class JobCreate(BaseModel):
    images: dict[str, str] = Field(default_factory=dict,
                                   description="Vista → id de imagem enviada ou caminho no computador.")
    prompt: str | None = Field(None, description="Sem imagens: texto que vira a imagem da frente antes do 3D. Nos "
                                                 "motores de texto (input_modes [\"text\"]), vai direto para o motor.")
    image_model: str | None = Field(None, description="Modelo de texto → imagem (padrão: z-image-turbo).")
    engine: str | None = None
    preset: str | None = None
    device: str = "auto"
    params: dict[str, Any] = Field(default_factory=dict)
    remove_bg: bool = True
    postprocess: dict[str, Any] = Field(default_factory=dict)
    name: str | None = None
    export: dict[str, Any] | None = None


class GenerateRequest(JobCreate):
    wait: float = Field(0, ge=0, le=900, description="Segundos para esperar o resultado (0 = não espera).")


class ImageGenerate(BaseModel):
    prompt: str = Field(description="Descrição do objeto (de 3 a 1000 caracteres).")
    seed: int = Field(-1, description="Semente; -1 sorteia uma.")
    model: str | None = Field(None, description="Modelo de texto → imagem (padrão: z-image-turbo).")


class SaveRequest(BaseModel):
    path: str
    format: str | None = None
    print_height_mm: float | None = Field(None, gt=0, le=2000)


class SplitRequest(BaseModel):
    upload_id: str | None = None
    path: str | None = None
    mode: str = "auto"
    columns: int | None = Field(None, ge=1, le=8)
    rows: int = Field(1, ge=1, le=8)


class ScanPathsRequest(BaseModel):
    paths: list[str]
    pdf_mode: str = "pages"
    gif_mode: str = "frames"
    images_as_sheets: bool = False


class BatchCreate(BaseModel):
    items: list[dict[str, Any]] = Field(description="Cada item: {name, views} com imagens ou {name, prompt} com um texto.")
    image_model: str | None = Field(None, description="Modelo de texto → imagem dos itens com texto (padrão: z-image-turbo).")
    batch_id: str | None = None
    engine: str | None = None
    preset: str | None = None
    device: str = "auto"
    params: dict[str, Any] = Field(default_factory=dict)
    remove_bg: bool = True
    postprocess: dict[str, Any] = Field(default_factory=dict)
    export: dict[str, Any] | None = None


class DownloadRequest(BaseModel):
    accept_license: bool = False


class AssistantSettingsIn(BaseModel):
    provider: str = "anthropic"
    model: str = "claude-opus-5-5"
    base_url: str = ""
    api_key: str | None = None  # None mantém a chave salva
    effort: str = "medium"


class ChatRequest(BaseModel):
    text: str
    conversation_id: str | None = None
    attachments: list[str] = Field(default_factory=list)


# ---------- segurança: só este computador ----------

class LocalOnlyMiddleware:
    """Recusa pedidos vindos de outros sites (Origin) ou de nomes de host estranhos (DNS rebinding)."""

    def __init__(self, app, studio: Studio) -> None:
        self.app = app
        self.studio = studio

    async def __call__(self, scope, receive, send):
        if scope["type"] in ("http", "websocket"):
            headers = {k.decode("latin-1").lower(): v.decode("latin-1") for k, v in scope.get("headers", [])}
            if not _is_local(headers.get("host", "")) or ("origin" in headers and not _is_local_origin(headers["origin"])):
                response = JSONResponse({"detail": "Acesso permitido só a partir deste computador."}, status_code=403)
                await response(scope, receive, send)
                return
            self.studio.touch()
        await self.app(scope, receive, send)


def _hostname(host: str) -> str:
    host = host.strip().lower()
    if host.startswith("["):
        return host.split("]")[0] + "]"
    return host.rsplit(":", 1)[0] if host.count(":") == 1 else host


def _is_local(host: str) -> bool:
    return _hostname(host) in LOCAL_HOSTS


def _is_local_origin(origin: str) -> bool:
    if "://" not in origin:
        return False
    scheme, rest = origin.split("://", 1)
    return scheme in ("http", "https") and _is_local(rest.split("/")[0])


# ---------- aplicativo ----------

def create_app(paths: AppPaths | None = None, include_hidden_engines: bool = False, studio: Studio | None = None) -> FastAPI:
    paths = paths or AppPaths()
    studio = studio or Studio(paths, include_hidden_engines=include_hidden_engines)
    conversations = ConversationStore(paths.root / "assistente")
    mcp_http = build_mcp_server(lambda: StudioApi(app.state.self_client))
    mcp_asgi = mcp_http.streamable_http_app(streamable_http_path="/", stateless_http=True, json_response=True)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.self_client = _self_client(app)
        async with mcp_http.session_manager.run():
            try:
                yield
            finally:
                await app.state.self_client.aclose()
                await asyncio.to_thread(studio.shutdown)

    app = FastAPI(
        title=f"{APP_NAME} API",
        version=__version__,
        description="API local do Tesseract 3D Studio: gerar modelos 3D a partir de imagens, em lote, "
                    "exportar e preparar para impressão. Agentes de IA podem usar o servidor MCP em /mcp/.",
        contact={"name": SIGNATURE, "url": SIGNATURE_URL},
        lifespan=lifespan,
    )
    app.state.studio = studio
    app.add_middleware(LocalOnlyMiddleware, studio=studio)

    @app.exception_handler(StudioError)
    async def _bad_request(_request, exc: StudioError):
        return JSONResponse({"detail": str(exc)}, status_code=400)

    @app.exception_handler(NotFound)
    async def _not_found(_request, exc: NotFound):
        return JSONResponse({"detail": exc.args[0] if exc.args else "Não encontrado."}, status_code=404)

    def job_or_404(job_id: str):
        return studio.get_job(job_id)

    # ----- sistema -----

    @app.get("/api/health")
    def health():
        return {"ok": True, "app": APP_NAME, "version": __version__, "pid": os.getpid()}

    @app.get("/api/system")
    def system():
        return studio.system_info()

    @app.get("/api/integrations")
    async def integrations(request: Request):
        base = str(request.base_url).rstrip("/")
        exe = Path(sys.executable).with_name("tesseract3d.exe")
        command = [str(exe), "mcp"] if exe.exists() else [sys.executable, "-m", "tesseract3d", "mcp"]
        listed = mcp_http.list_tools()
        if inspect.isawaitable(listed):
            listed = await listed
        tools = [{"name": t.name, "description": (t.description or "").strip().split("\n")[0]} for t in listed]
        return {
            "tools": tools,
            "api_url": f"{base}/api",
            "docs_url": f"{base}/docs",
            "mcp_http_url": f"{base}/mcp/",
            "mcp_stdio": {"command": command[0], "args": command[1:]},
            "claude_code": "claude mcp add tesseract3d -- " + " ".join(f'"{c}"' if " " in c else c for c in command),
            "claude_desktop": {"mcpServers": {"tesseract3d": {"command": command[0], "args": command[1:]}}},
        }

    @app.post("/api/worker/unload")
    def unload_worker():
        studio.jobs.unload_worker()
        return {"ok": True}

    @app.get("/api/events")
    async def events():
        queue, close = studio.events.open_queue()
        studio.sse_clients += 1

        async def stream():
            try:
                yield "retry: 2000\n\n"
                while True:
                    try:
                        event = await asyncio.wait_for(queue.get(), timeout=15)
                    except asyncio.TimeoutError:
                        yield ": ping\n\n"
                        continue
                    if event.get("type") == "job":
                        event = {"type": "job", "job": studio.job_view(event["job"])}
                    yield f"data: {json.dumps(event, ensure_ascii=False)}\n\n"
            finally:
                close()
                studio.sse_clients -= 1

        return StreamingResponse(stream(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    # ----- motores e predefinições -----

    @app.get("/api/engines")
    def engines():
        return studio.engine_list()

    @app.post("/api/engines/{engine_id}/download")
    def download_engine(engine_id: str, body: DownloadRequest = Body(default_factory=DownloadRequest)):
        if not body.accept_license:
            raise StudioError("Aceite a licença do modelo para baixar.")
        try:
            return studio.start_download(engine_id)
        except KeyError:
            raise NotFound(f"Motor desconhecido: {engine_id}") from None

    @app.delete("/api/engines/{engine_id}/files")
    def remove_engine(engine_id: str):
        try:
            studio.remove_engine(engine_id)
        except KeyError:
            raise NotFound(f"Motor desconhecido: {engine_id}") from None
        return {"ok": True}

    @app.get("/api/presets")
    def list_presets():
        return presets.list_presets()

    @app.get("/api/presets/{preset_id}/settings")
    def preset_settings(preset_id: str, engine: str):
        try:
            return presets.build_settings(preset_id, engine)
        except KeyError as exc:
            raise NotFound(str(exc.args[0] if exc.args else exc)) from None

    # ----- imagens -----

    @app.post("/api/uploads")
    async def upload(file: UploadFile = File(...)):
        data = await file.read()
        return await asyncio.to_thread(studio.save_upload, file.filename or "imagem", data)

    @app.post("/api/images/generate")
    def generate_image(body: ImageGenerate):
        """Cria a imagem a partir do texto; ela volta como uma imagem enviada, pronta para virar 3D."""
        return studio.generate_image(body.prompt, body.seed, body.model)

    @app.post("/api/sheets/split")
    def split_sheet(body: SplitRequest):
        ref = body.upload_id or body.path
        if not ref:
            raise StudioError("Informe upload_id ou path.")
        return studio.split_sheet(studio.resolve_image(ref), body.mode, body.columns, body.rows)

    # ----- trabalhos -----

    def _spec(body: JobCreate):
        return studio.build_spec(images_ref=body.images, engine=body.engine, preset=body.preset, device=body.device,
                                 params=body.params, remove_bg=body.remove_bg, postprocess=body.postprocess,
                                 name=body.name, export=body.export, prompt=body.prompt,
                                 image_model=body.image_model)

    @app.post("/api/jobs")
    def create_job(body: JobCreate):
        return studio.submit(_spec(body))

    @app.post("/api/generate")
    def generate(body: GenerateRequest):
        """Cria um trabalho e (opcionalmente) espera terminar. Aceita caminhos de arquivo."""
        job = studio.submit(_spec(body))
        if body.wait:
            return studio.job_view(studio.jobs.wait(job["id"], body.wait).to_dict())
        return job

    @app.get("/api/jobs")
    def list_jobs(limit: int = Query(200, ge=1, le=1000)):
        return [studio.job_view(j.to_dict()) for j in studio.jobs.list()[:limit]]

    @app.get("/api/jobs/{job_id}")
    def get_job(job_id: str):
        return studio.job_view(job_or_404(job_id).to_dict())

    @app.get("/api/jobs/{job_id}/wait")
    def wait_job(job_id: str, timeout: float = Query(60, gt=0, le=900)):
        job_or_404(job_id)
        return studio.job_view(studio.jobs.wait(job_id, timeout).to_dict())

    @app.post("/api/jobs/{job_id}/cancel")
    def cancel_job(job_id: str):
        job_or_404(job_id)
        return studio.job_view(studio.jobs.cancel(job_id).to_dict())

    @app.delete("/api/jobs/{job_id}")
    def delete_job(job_id: str):
        job_or_404(job_id)
        studio.jobs.delete(job_id)
        return {"ok": True}

    @app.post("/api/jobs/{job_id}/variants")
    def add_variant(job_id: str, postprocess: dict[str, Any] = Body(...)):
        job = job_or_404(job_id)
        studio.validate_postprocess(postprocess, job.spec.engine)
        try:
            return studio.jobs.add_variant(job_id, postprocess)
        except (RuntimeError, ValueError) as exc:
            raise StudioError(str(exc)) from None

    @app.delete("/api/jobs/{job_id}/variants/{variant_id}")
    def delete_variant(job_id: str, variant_id: str):
        job_or_404(job_id)
        try:
            studio.jobs.delete_variant(job_id, variant_id)
        except KeyError:
            raise NotFound(f"Variante não encontrada: {variant_id}") from None
        except RuntimeError as exc:
            raise StudioError(str(exc)) from None
        return {"ok": True}

    def _check_variant(job_id: str, variant_id: str):
        job = job_or_404(job_id)
        try:
            studio.jobs.variant(job_id, variant_id)
        except KeyError:
            raise NotFound(f"Variante não encontrada: {variant_id}") from None
        return job

    def _check_format(fmt: str) -> str:
        fmt = (fmt or "glb").lower().lstrip(".")
        if fmt not in ("glb", "obj", "stl", "3mf", "ply"):
            raise StudioError(f"Formato desconhecido: {fmt}. Use glb, obj, stl, 3mf ou ply.")
        return fmt

    @app.get("/api/jobs/{job_id}/variants/{variant_id}/export")
    def export_variant(job_id: str, variant_id: str, format: str = "glb",
                       print_: bool = Query(False, alias="print"), height_mm: float = Query(100, gt=0, le=2000)):
        job = _check_variant(job_id, variant_id)
        fmt = _check_format(format)
        tmp = paths.root / "tmp" / secrets.token_hex(6)
        name = safe_name(job.name)
        files = studio.jobs.export(job_id, variant_id, fmt, tmp / f"{name}.{fmt}", height_mm if print_ else None)
        cleanup = BackgroundTask(shutil.rmtree, tmp, True)
        if len(files) == 1:
            return FileResponse(files[0], filename=files[0].name, background=cleanup)
        archive = tmp / f"{name}-{fmt}.zip"
        with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as zf:
            for f in files:
                zf.write(f, f.name)
        return FileResponse(archive, filename=archive.name, background=cleanup)

    @app.post("/api/jobs/{job_id}/variants/{variant_id}/save")
    def save_variant(job_id: str, variant_id: str, body: SaveRequest):
        _check_variant(job_id, variant_id)
        target = Path(body.path).expanduser()
        fmt = _check_format(body.format or target.suffix)
        if target.suffix.lower() != f".{fmt}":
            target = target.with_suffix(f".{fmt}")
        files = studio.jobs.export(job_id, variant_id, fmt, target, body.print_height_mm)
        return {"files": [str(f) for f in files]}

    @app.get("/api/jobs/{job_id}/variants/{variant_id}/print-check")
    def print_check(job_id: str, variant_id: str, height_mm: float = Query(100, gt=0, le=2000)):
        _check_variant(job_id, variant_id)
        return studio.jobs.print_check(job_id, variant_id, height_mm)

    # ----- lotes -----

    @app.post("/api/batches/scan")
    async def scan_batch(files: list[UploadFile] = File(...), pdf_mode: str = Form("pages"),
                         gif_mode: str = Form("frames"), images_as_sheets: bool = Form(False)):
        batch_id = secrets.token_hex(4)
        src = paths.batches_dir / batch_id / "origem"
        src.mkdir(parents=True, exist_ok=True)
        saved = []
        for f in files:
            target = src / safe_name(Path(f.filename or "arquivo").name)
            target.write_bytes(await f.read())
            saved.append(target)
        return await asyncio.to_thread(studio.scan_batch, saved, pdf_mode, gif_mode, images_as_sheets, batch_id)

    @app.post("/api/batches/scan-paths")
    def scan_paths(body: ScanPathsRequest):
        missing = [p for p in body.paths if not Path(p).expanduser().exists()]
        if missing:
            raise StudioError(f"Caminho não encontrado: {missing[0]}")
        return studio.scan_batch([Path(p).expanduser() for p in body.paths], body.pdf_mode, body.gif_mode,
                                 body.images_as_sheets)

    @app.post("/api/batches")
    def create_batch(body: BatchCreate):
        return studio.submit_batch(body.items, engine=body.engine, preset=body.preset, device=body.device,
                                   params=body.params, remove_bg=body.remove_bg, postprocess=body.postprocess,
                                   export=body.export, batch_id=body.batch_id, image_model=body.image_model)

    # ----- assistente -----

    @app.get("/api/assistant/settings")
    def assistant_settings():
        return AssistantConfig.from_dict(studio.settings.get("assistant")).public_dict()

    @app.put("/api/assistant/settings")
    def save_assistant_settings(body: AssistantSettingsIn):
        if body.provider not in ("anthropic", "openai"):
            raise StudioError("Provedor inválido: use anthropic ou openai.")
        values = body.model_dump()
        if values["api_key"] is None:
            values.pop("api_key")
        studio.settings.update("assistant", values)
        return assistant_settings()

    @app.get("/api/assistant/models")
    async def assistant_models():
        cfg = AssistantConfig.from_dict(studio.settings.get("assistant"))
        try:
            return {"models": await list_models(cfg)}
        except Exception as exc:  # noqa: BLE001
            raise StudioError(f"Não consegui listar os modelos: {exc}") from None

    @app.get("/api/assistant/conversations")
    def conversation_list():
        return conversations.list()

    @app.get("/api/assistant/conversations/{conv_id}")
    def conversation_get(conv_id: str):
        try:
            conv = conversations.load(conv_id)
        except KeyError:
            raise NotFound("Conversa não encontrada.") from None
        return {"id": conv.id, "title": conv.title, "provider": conv.provider, "model": conv.model,
                "display": conv.display}

    @app.delete("/api/assistant/conversations/{conv_id}")
    def conversation_delete(conv_id: str):
        try:
            conversations.delete(conv_id)
        except KeyError:
            raise NotFound("Conversa não encontrada.") from None
        return {"ok": True}

    @app.post("/api/assistant/chat")
    async def chat(body: ChatRequest):
        cfg = AssistantConfig.from_dict(studio.settings.get("assistant"))
        conv = None
        if body.conversation_id:
            try:
                conv = conversations.load(body.conversation_id)
            except KeyError:
                conv = None
        if conv is None or conv.provider != cfg.provider or conv.model != cfg.model:
            conv = Conversation.new(cfg)
        attached = [str(studio.resolve_image(a)) for a in body.attachments]
        text = body.text.strip()
        if attached:
            text += "\n\nImagens anexadas (use estes caminhos nas ferramentas):\n" + "\n".join(attached)

        async def stream():
            yield json.dumps({"type": "conversation", "id": conv.id}) + "\n"
            conv.display.append({"type": "user", "text": body.text.strip(), "attachments": attached})
            async with _self_client(app) as http:
                server = build_mcp_server(lambda: StudioApi(http))
                from mcp.client.client import Client

                async with Client(server) as mcp_client:
                    listed = await mcp_client.list_tools()
                    tools = [{"name": t.name, "description": t.description or "", "input_schema": t.input_schema}
                             for t in listed.tools]

                    async def call_tool(name: str, args: dict) -> tuple[bool, str]:
                        result = await mcp_client.call_tool(name, args)
                        texts = [c.text for c in result.content if getattr(c, "type", "") == "text"]
                        return (not result.is_error, "\n".join(texts))

                    image_paths = attached if cfg.provider == "anthropic" else []
                    async for event in run_turn(conv, text, cfg, tools, call_tool, image_paths=image_paths):
                        if event["type"] != "done":
                            conv.display.append(event)
                        conversations.save(conv)
                        yield json.dumps(event, ensure_ascii=False) + "\n"

        return StreamingResponse(stream(), media_type="application/x-ndjson")

    # ----- arquivos e interface -----

    app.mount("/mcp", mcp_asgi)
    app.mount("/files/uploads", StaticFiles(directory=paths.uploads_dir), name="uploads")
    app.mount("/files/jobs", StaticFiles(directory=paths.jobs_dir), name="jobs")
    app.mount("/files/batches", StaticFiles(directory=paths.batches_dir), name="batches")
    if (UI_DIST / "index.html").exists():
        app.mount("/", StaticFiles(directory=UI_DIST, html=True), name="ui")
    else:
        @app.get("/", response_class=HTMLResponse)
        def no_ui():
            return (f"<h1>{APP_NAME}</h1><p>A interface ainda não foi compilada. Rode <code>npm run build</code> "
                    "na pasta <code>ui</code>. A API está em <a href='/docs'>/docs</a>.</p>")

    return app


def _self_client(app: FastAPI) -> httpx.AsyncClient:
    """Cliente HTTP que fala com esta mesma API sem passar pela rede."""
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1",
                             timeout=httpx.Timeout(None))
