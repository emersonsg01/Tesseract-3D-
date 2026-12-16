"""Ferramentas para agentes de IA, publicadas como servidor MCP.

As mesmas ferramentas servem ao MCP por stdio (Claude Code, Claude Desktop...), ao MCP por HTTP
(em /mcp/ enquanto o programa está aberto) e ao assistente interno. Todas chamam a API local.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated, Any, Callable, Literal

import httpx
from mcp import types
from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from pydantic import Field

from . import APP_NAME, __version__

MeshType = Literal["original", "lowpoly", "quads", "voxel", "stylized"]
Device = Literal["auto", "gpu", "hybrid", "cpu"]
Format = Literal["glb", "obj", "stl", "3mf", "ply"]
Texture = Literal["none", "projection", "paint"]

INSTRUCTIONS = """\
Tesseract 3D Studio gera modelos 3D no computador do usuário a partir de imagens: uma imagem, \
várias vistas (frente, esquerda, costas, direita), folhas de referência, PDFs e GIFs.
Fluxo comum: listar_motores (veja o que está instalado), gerar_modelo (gera e espera), \
criar_variante (outro tipo de malha sem gerar de novo) e exportar_modelo.
Tipos de malha: original (triângulos densos), lowpoly, quads (bom para jogos e animação), \
voxel (cubos) e stylized (low poly facetado com cores chapadas).
Os caminhos são do computador do usuário. Motores que faltam são baixados pelo usuário na tela \
Modelos do programa, onde ele aceita a licença; não há ferramenta de download."""

_READ = types.ToolAnnotations(read_only_hint=True)
_WRITE = types.ToolAnnotations(read_only_hint=False, destructive_hint=False)


class StudioApi:
    """Cliente da API local do programa."""

    def __init__(self, http: httpx.AsyncClient) -> None:
        self.http = http

    async def request(self, method: str, path: str, **kwargs) -> Any:
        try:
            response = await self.http.request(method, path, **kwargs)
        except httpx.TimeoutException:
            raise ToolError("O Tesseract 3D Studio demorou demais para responder.") from None
        except httpx.HTTPError as exc:
            raise ToolError(f"Não consegui falar com o Tesseract 3D Studio: {exc}") from None
        if response.status_code >= 400:
            try:
                detail = response.json().get("detail")
            except ValueError:
                detail = response.text
            if not isinstance(detail, str):
                detail = json.dumps(detail, ensure_ascii=False)
            raise ToolError(detail or f"Erro {response.status_code}")
        return response.json()

    async def get(self, path: str, **params) -> Any:
        return await self.request("GET", path, params={k: v for k, v in params.items() if v is not None})

    async def post(self, path: str, body: dict | None = None) -> Any:
        return await self.request("POST", path, json=body or {})


def _dump(data: Any) -> str:
    return json.dumps(data, ensure_ascii=False, indent=1)


def job_summary(job: dict) -> dict:
    return {
        "id": job["id"],
        "nome": job["name"],
        "status": job["status"],
        "mensagem": job["message"],
        "progresso": round(float(job.get("progress") or 0), 3),
        "erro": job.get("error"),
        "motor": job["spec"]["engine"],
        "descricao": job["spec"].get("prompt"),
        "dispositivo": job.get("device_used"),
        "semente": job.get("seed"),
        "tempos_s": job.get("timings") or {},
        "variantes": [variant_summary(v) for v in job.get("variants", [])],
        "arquivos_exportados": job.get("exports", []),
    }


def variant_summary(v: dict) -> dict:
    stats = v.get("stats", {})
    return {
        "id": v["id"],
        "tipo": v["postprocess"]["mesh_type"],
        "faces": stats.get("faces"),
        "textura": stats.get("texture"),
        "vertices": stats.get("vertices"),
        "quads": stats.get("quads"),
        "triangulos": stats.get("triangles"),
        "tem_cor": stats.get("has_color"),
    }


def _postprocess(tipo_malha, faces_alvo, resolucao_voxel, cores_paleta, textura=None, tamanho_textura=None,
                 remover_luz=None) -> dict:
    post: dict = {}
    if textura:
        post["texture"] = textura
    if tamanho_textura:
        post["texture_size"] = tamanho_textura
    if remover_luz is not None:
        post["delight"] = remover_luz
    if tipo_malha:
        post["mesh_type"] = tipo_malha
    if faces_alvo:
        post["target_faces"] = faces_alvo
    if resolucao_voxel:
        post["voxel_resolution"] = resolucao_voxel
    if cores_paleta:
        post["palette_size"] = cores_paleta
    return post


def _export(formatos, pasta_saida, altura) -> dict | None:
    if not formatos and not pasta_saida:
        return None
    return {"formats": list(formatos or ["glb"]), "dir": pasta_saida, "print_height_mm": altura}


def build_mcp_server(get_api: Callable[[], StudioApi]) -> MCPServer:
    mcp = MCPServer(name=APP_NAME, version=__version__, instructions=INSTRUCTIONS,
                    website_url="https://portifolio-henna-omega.vercel.app/")

    @mcp.tool(name="status_do_estudio", annotations=_READ,
              description="Mostra a máquina (placa de vídeo, memória), os motores instalados e a fila de trabalhos.")
    async def status_do_estudio() -> str:
        api = get_api()
        system = await api.get("/api/system")
        engines = await api.get("/api/engines")
        jobs = await api.get("/api/jobs", limit=5)
        return _dump({
            "programa": system["app"],
            "processador": system["cpu_name"],
            "ram_gb": system["ram_gb"],
            "placas_de_video": system["gpus"],
            "motor_carregado": system["worker"],
            "motores_instalados": [e["id"] for e in engines if e["status"]["installed"]],
            "trabalhos_recentes": [{"id": j["id"], "nome": j["name"], "status": j["status"]} for j in jobs],
        })

    @mcp.tool(name="listar_motores", annotations=_READ,
              description="Lista os modelos: tipo shape (gera o 3D), texture (pinta a textura) ou image (texto → "
                          "imagem); se estão instalados, que entradas aceitam (single = uma imagem, multi = várias "
                          "vistas, text = descrição), onde rodam, licença e parâmetros.")
    async def listar_motores() -> str:
        engines = await get_api().get("/api/engines")
        return _dump([{
            "id": e["id"], "tipo": e["kind"], "nome": e["name"], "descricao": e["description"],
            "instalado": e["status"]["installed"], "entradas": e["input_modes"], "vistas": e["views"],
            "dispositivos": e["devices"], "gera_cor": e["outputs_color"], "licenca": e["license_name"],
            "parametros": {p["key"]: {"rotulo": p["label"], "padrao": p["default"], "min": p["min"], "max": p["max"],
                                      "opcoes": p["choices"] or None} for p in e["params"]},
        } for e in engines])

    @mcp.tool(name="listar_predefinicoes", annotations=_READ,
              description="Lista as predefinições, do ultra realista ao voxel, com o pós-processamento de cada uma.")
    async def listar_predefinicoes() -> str:
        items = await get_api().get("/api/presets")
        return _dump([{"id": p["id"], "nome": p["label"], "descricao": p["description"],
                       "malha": p["postprocess"]} for p in items])

    @mcp.tool(name="gerar_modelo", annotations=_WRITE,
              description="Gera um modelo 3D a partir de uma imagem (imagem), de várias vistas (imagens) ou de "
                          "uma descrição em inglês (descricao). Com textura, pinta o modelo pela foto. "
                          "Por padrão espera terminar e devolve o resultado; com formatos ou pasta_saida "
                          "também salva os arquivos (STL e 3MF saem prontos para impressão, com Z para cima).")
    async def gerar_modelo(
        imagem: Annotated[str | None, Field(description="Caminho de uma imagem (PNG, JPG, WEBP).")] = None,
        imagens: Annotated[dict[str, str] | None, Field(
            description="Várias vistas: chaves front, left, back, right; valores são caminhos.")] = None,
        motor: Annotated[str | None, Field(description="Id do motor. Vazio escolhe o melhor instalado.")] = None,
        predefinicao: Annotated[str | None, Field(
            description="ultra, game_realistic, game_mobile, lowpoly_stylized ou voxel.")] = None,
        tipo_malha: Annotated[MeshType | None, Field(description="Tipo da malha final.")] = None,
        faces_alvo: Annotated[int | None, Field(ge=50, le=500000, description="Número de faces desejado.")] = None,
        resolucao_voxel: Annotated[int | None, Field(ge=8, le=160, description="Cubos no lado maior (voxel).")] = None,
        cores_paleta: Annotated[int | None, Field(ge=2, le=32, description="Cores do low poly estilizado.")] = None,
        dispositivo: Annotated[Device, Field(
            description="gpu, hybrid (placa de vídeo + RAM), cpu ou auto.")] = "auto",
        remover_fundo: Annotated[bool, Field(description="Remove o fundo da imagem antes de gerar.")] = True,
        parametros: Annotated[dict[str, Any] | None, Field(
            description="Parâmetros do motor (veja listar_motores), como steps ou seed.")] = None,
        nome: Annotated[str | None, Field(description="Nome do modelo e dos arquivos.")] = None,
        formatos: Annotated[list[Format] | None, Field(description="Formatos para salvar.")] = None,
        pasta_saida: Annotated[str | None, Field(description="Pasta onde salvar os arquivos.")] = None,
        altura_impressao_mm: Annotated[float | None, Field(
            gt=0, le=2000, description="Altura para impressão (STL e 3MF). Padrão 100 mm.")] = None,
        aguardar: Annotated[bool, Field(description="Espera terminar (até cerca de 10 minutos).")] = True,
        descricao: Annotated[str | None, Field(
            min_length=3, max_length=1000, description="Sem imagens: descrição do objeto, em inglês. Motores de "
            "texto (entradas [\"text\"]) criam direto; os outros recebem antes uma imagem gerada.")] = None,
        modelo_imagem: Annotated[str | None, Field(
            description="Modelo de texto → imagem para a descrição (padrão z-image-turbo).")] = None,
        textura: Annotated[Texture | None, Field(
            description="none, projection (a foto projetada) ou paint (pintura por IA). Precisa de foto.")] = None,
        tamanho_textura: Annotated[Literal[1024, 2048, 4096] | None, Field(
            description="Lado da textura em pixels. Padrão 2048.")] = None,
        remover_luz: Annotated[bool | None, Field(
            description="Na pintura por IA, tira luz e sombra da foto antes. Padrão sim.")] = None,
    ) -> str:
        views = dict(imagens or {})
        if imagem:
            views.setdefault("front", imagem)
        if not views and not descricao:
            raise ToolError("Informe imagem, imagens ou descricao.")
        job = await get_api().post("/api/generate", {
            "images": views, "engine": motor, "preset": predefinicao, "device": dispositivo,
            "remove_bg": remover_fundo, "params": parametros or {}, "name": nome,
            "prompt": None if views else descricao, "image_model": modelo_imagem,
            "postprocess": _postprocess(tipo_malha, faces_alvo, resolucao_voxel, cores_paleta, textura,
                                        tamanho_textura, remover_luz),
            "export": _export(formatos, pasta_saida, altura_impressao_mm),
            "wait": 600 if aguardar else 0,
        })
        return _dump(job_summary(job))

    @mcp.tool(name="gerar_lote", annotations=_WRITE,
              description="Gera vários modelos de uma vez a partir de arquivos e pastas (imagens, PDFs, GIFs e listas .txt "
                          "com uma descrição por linha) "
                          "e de descrições em inglês (descricoes, um modelo por texto). "
                          "Numa pasta, imagens com nome de vista (carro_frente, carro_costas...) viram um "
                          "modelo multivista. Salva tudo em pasta_saida.")
    async def gerar_lote(
        pasta_saida: Annotated[str, Field(description="Pasta onde salvar os modelos.")],
        caminhos: Annotated[list[str] | None, Field(description="Arquivos e pastas.")] = None,
        descricoes: Annotated[list[str] | None, Field(
            description="Descrições de objetos, em inglês; cada uma vira um modelo.")] = None,
        modelo_imagem: Annotated[str | None, Field(
            description="Modelo de texto → imagem das descrições (padrão z-image-turbo).")] = None,
        formatos: Annotated[list[Format] | None, Field(description="Formatos para salvar. Padrão glb.")] = None,
        motor: Annotated[str | None, Field(description="Id do motor. Vazio escolhe o melhor instalado.")] = None,
        predefinicao: Annotated[str | None, Field(description="Id da predefinição.")] = None,
        tipo_malha: Annotated[MeshType | None, Field(description="Tipo da malha final.")] = None,
        faces_alvo: Annotated[int | None, Field(ge=50, le=500000)] = None,
        dispositivo: Device = "auto",
        remover_fundo: bool = True,
        parametros: dict[str, Any] | None = None,
        modo_pdf: Annotated[Literal["pages", "sheet"], Field(
            description="pages: cada página é um modelo; sheet: cada página é uma folha de vistas.")] = "pages",
        modo_gif: Annotated[Literal["frames", "turntable"], Field(
            description="frames: cada quadro é um modelo; turntable: o GIF gira 360° e vira um modelo multivista.")] = "frames",
        imagens_sao_folhas: Annotated[bool, Field(
            description="Trata cada imagem como folha de referência com várias vistas.")] = False,
        altura_impressao_mm: Annotated[float | None, Field(gt=0, le=2000)] = None,
        aguardar: Annotated[bool, Field(description="Espera todos terminarem antes de responder.")] = False,
    ) -> str:
        api = get_api()
        texts = [d.strip()[:1000] for d in descricoes or [] if len(d.strip()) >= 3]
        if not caminhos and not texts:
            raise ToolError("Informe caminhos ou descricoes.")
        scan = {"items": [], "batch_id": None, "skipped": []}
        if caminhos:
            scan = await api.post("/api/batches/scan-paths", {
                "paths": caminhos, "pdf_mode": modo_pdf, "gif_mode": modo_gif,
                "images_as_sheets": imagens_sao_folhas,
            })
            if not scan["items"] and not texts:
                raise ToolError("Nenhuma imagem, PDF ou GIF encontrado nesses caminhos.")
        items = scan["items"] + [{"name": text[:60], "prompt": text} for text in texts]
        batch = await api.post("/api/batches", {
            "items": items, "batch_id": scan["batch_id"], "image_model": modelo_imagem,
            "engine": motor, "preset": predefinicao,
            "device": dispositivo, "remove_bg": remover_fundo, "params": parametros or {},
            "postprocess": _postprocess(tipo_malha, faces_alvo, None, None),
            "export": _export(formatos or ["glb"], pasta_saida, altura_impressao_mm),
        })
        jobs = []
        for job_id in batch["job_ids"]:
            if aguardar:
                job = await api.get(f"/api/jobs/{job_id}/wait", timeout=900)
            else:
                job = await api.get(f"/api/jobs/{job_id}")
            jobs.append(job_summary(job))
        return _dump({"lote": batch["batch_id"], "pasta_saida": batch["export_dir"],
                      "ignorados": scan["skipped"], "trabalhos": jobs})

    @mcp.tool(name="ver_trabalho", annotations=_READ,
              description="Mostra a situação de um trabalho: status (queued, running, processing, done, error, "
                          "cancelled), progresso, variantes e arquivos exportados.")
    async def ver_trabalho(id_trabalho: str) -> str:
        return _dump(job_summary(await get_api().get(f"/api/jobs/{id_trabalho}")))

    @mcp.tool(name="aguardar_trabalho", annotations=_READ,
              description="Espera um trabalho terminar (ou o tempo acabar) e devolve a situação.")
    async def aguardar_trabalho(
        id_trabalho: str,
        segundos: Annotated[float, Field(gt=0, le=900, description="Tempo máximo de espera.")] = 300,
    ) -> str:
        return _dump(job_summary(await get_api().get(f"/api/jobs/{id_trabalho}/wait", timeout=segundos)))

    @mcp.tool(name="listar_trabalhos", annotations=_READ, description="Lista os trabalhos mais recentes.")
    async def listar_trabalhos(limite: Annotated[int, Field(ge=1, le=100)] = 10) -> str:
        jobs = await get_api().get("/api/jobs", limit=limite)
        return _dump([{"id": j["id"], "nome": j["name"], "status": j["status"], "motor": j["spec"]["engine"],
                       "variantes": len(j["variants"])} for j in jobs])

    @mcp.tool(name="cancelar_trabalho", annotations=_WRITE, description="Cancela um trabalho na fila ou rodando.")
    async def cancelar_trabalho(id_trabalho: str) -> str:
        return _dump(job_summary(await get_api().post(f"/api/jobs/{id_trabalho}/cancel")))

    @mcp.tool(name="criar_variante", annotations=_WRITE,
              description="Cria outra versão da malha de um trabalho pronto (low poly, quads, voxel, estilizado "
                          "ou original), sem gerar de novo.")
    async def criar_variante(
        id_trabalho: str,
        tipo_malha: MeshType,
        faces_alvo: Annotated[int | None, Field(ge=50, le=500000)] = None,
        resolucao_voxel: Annotated[int | None, Field(ge=8, le=160)] = None,
        cores_paleta: Annotated[int | None, Field(ge=2, le=32)] = None,
    ) -> str:
        variant = await get_api().post(f"/api/jobs/{id_trabalho}/variants",
                                       _postprocess(tipo_malha, faces_alvo, resolucao_voxel, cores_paleta))
        return _dump(variant_summary(variant))

    @mcp.tool(name="exportar_modelo", annotations=_WRITE,
              description="Salva um modelo em arquivo (glb, obj, stl, 3mf ou ply). Com altura_impressao_mm, "
                          "prepara para impressão: fecha furos, põe Z para cima e ajusta a altura.")
    async def exportar_modelo(
        id_trabalho: str,
        caminho: Annotated[str, Field(description="Arquivo de destino, por exemplo C:/modelos/carro.glb.")],
        formato: Format | None = None,
        id_variante: Annotated[str | None, Field(description="Vazio usa a variante mais recente.")] = None,
        altura_impressao_mm: Annotated[float | None, Field(gt=0, le=2000)] = None,
    ) -> str:
        api = get_api()
        job = await api.get(f"/api/jobs/{id_trabalho}")
        if not job["variants"]:
            raise ToolError("Este trabalho ainda não tem malha pronta.")
        vid = id_variante or job["variants"][-1]["id"]
        fmt = formato or Path(caminho).suffix.lstrip(".").lower() or "glb"
        saved = await api.post(f"/api/jobs/{id_trabalho}/variants/{vid}/save",
                               {"format": fmt, "path": caminho, "print_height_mm": altura_impressao_mm})
        return _dump({"arquivos": saved["files"]})

    @mcp.tool(name="verificar_impressao", annotations=_READ,
              description="Confere se o modelo está pronto para imprimir: fechado (watertight), volume e "
                          "tamanho em milímetros na altura pedida.")
    async def verificar_impressao(
        id_trabalho: str,
        id_variante: str | None = None,
        altura_mm: Annotated[float, Field(gt=0, le=2000)] = 100,
    ) -> str:
        api = get_api()
        job = await api.get(f"/api/jobs/{id_trabalho}")
        if not job["variants"]:
            raise ToolError("Este trabalho ainda não tem malha pronta.")
        vid = id_variante or job["variants"][-1]["id"]
        return _dump(await api.get(f"/api/jobs/{id_trabalho}/variants/{vid}/print-check", height_mm=altura_mm))

    @mcp.tool(name="separar_folha", annotations=_WRITE,
              description="Separa uma folha de referência (várias vistas numa imagem) em imagens por vista: "
                          "da esquerda para a direita viram front, left, back e right.")
    async def separar_folha(
        imagem: Annotated[str, Field(description="Caminho da folha.")],
        modo: Annotated[Literal["auto", "grid"], Field(description="auto acha as vistas; grid divide igual.")] = "auto",
        colunas: Annotated[int | None, Field(ge=1, le=8)] = None,
        linhas: Annotated[int, Field(ge=1, le=8)] = 1,
    ) -> str:
        views = await get_api().post("/api/sheets/split",
                                     {"path": imagem, "mode": modo, "columns": colunas, "rows": linhas})
        return _dump([{"vista": v["label"], "caminho": v["path"]} for v in views])

    return mcp
