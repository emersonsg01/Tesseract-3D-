"""Linha de comando do Tesseract 3D Studio."""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from . import APP_NAME, __version__

SIGNATURE = "Tesseract Studio / Emerson de Souza Gonçalves"
SIGNATURE_URL = "https://portifolio-henna-omega.vercel.app/"


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="tesseract3d",
        description=f"{APP_NAME}: gera modelos 3D a partir de imagens, no seu computador.",
        epilog=f"{SIGNATURE} — {SIGNATURE_URL}",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--version", action="version",
                        version=f"{APP_NAME} {__version__}\n{SIGNATURE}\n{SIGNATURE_URL}")
    parser.add_argument("--data", help="Pasta de dados (padrão: data/ do programa ou TESSERACT3D_HOME).")
    sub = parser.add_subparsers(dest="cmd", metavar="comando")

    desk = sub.add_parser("desktop", help="Abre o programa (é o padrão).")
    desk.add_argument("--url", help="Abre a janela num servidor já em execução.")

    serve = sub.add_parser("serve", help="Roda só a API local, sem janela.")
    serve.add_argument("--port", type=int, default=8765)
    serve.add_argument("--idle-exit", type=int, default=0, help="Encerra após N segundos sem uso.")

    sub.add_parser("mcp", help="Servidor MCP por stdio, para agentes de IA.")

    batch = sub.add_parser("batch", help="Gera modelos em lote a partir de imagens, pastas, PDFs, GIFs e listas .txt (uma descrição por linha).")
    batch.add_argument("inputs", nargs="+", help="Arquivos e pastas. Um .txt vira um modelo por linha.")
    batch.add_argument("--out", required=True, help="Pasta de saída.")
    batch.add_argument("--formats", default="glb", help="Formatos separados por vírgula: glb,obj,stl,3mf,ply.")
    batch.add_argument("--engine", help="Id do motor (veja: tesseract3d models list).")
    batch.add_argument("--preset", help="ultra, game_realistic, game_mobile, lowpoly_stylized ou voxel.")
    batch.add_argument("--device", default="auto", choices=["auto", "gpu", "hybrid", "cpu"])
    batch.add_argument("--mesh-type", choices=["original", "lowpoly", "quads", "voxel", "stylized"])
    batch.add_argument("--faces", type=int, help="Número de faces desejado.")
    batch.add_argument("--pdf-mode", default="pages", choices=["pages", "sheet"])
    batch.add_argument("--gif-mode", default="frames", choices=["frames", "turntable"])
    batch.add_argument("--sheets", action="store_true", help="Cada imagem é uma folha com várias vistas.")
    batch.add_argument("--print-height", type=float, help="Altura em mm para STL e 3MF.")
    batch.add_argument("--no-remove-bg", action="store_true", help="Não remove o fundo das imagens.")

    models = sub.add_parser("models", help="Lista, baixa ou remove os modelos de IA.")
    msub = models.add_subparsers(dest="models_cmd", metavar="ação", required=True)
    msub.add_parser("list", help="Lista os motores e se estão instalados.")
    dl = msub.add_parser("download", help="Baixa os arquivos de um motor.")
    dl.add_argument("engine")
    dl.add_argument("--accept-license", action="store_true", help="Confirma que você aceita a licença do modelo.")
    rm = msub.add_parser("remove", help="Apaga os arquivos de um motor.")
    rm.add_argument("engine")
    return parser


def _gb(n: int) -> str:
    return f"{n / 1e9:.1f} GB".replace(".", ",")


def cmd_models(args, paths) -> int:
    from . import models
    from .engines.catalog import get_engine_info, list_models

    if args.models_cmd == "list":
        for info in list_models():
            status = models.engine_status(info, paths.models_dir)
            mark = "instalado" if status["installed"] else "não instalado"
            print(f"{info.id:24} {info.name:32} {_gb(info.download_size_bytes):>8}  {mark:14} {info.license_name}")
        return 0
    try:
        info = get_engine_info(args.engine)
    except KeyError as exc:
        print(exc.args[0], file=sys.stderr)
        return 2
    if args.models_cmd == "remove":
        models.remove_engine_files(info, paths.models_dir, models.files_in_use_by_others(info, paths.models_dir))
        print(f"Arquivos do {info.name} apagados.")
        return 0
    if not args.accept_license:
        print(f"Licença: {info.license_name} — {info.license_url}", file=sys.stderr)
        if info.license_note:
            print(info.license_note, file=sys.stderr)
        print("Rode de novo com --accept-license para confirmar que aceita a licença.", file=sys.stderr)
        return 2

    def progress(done: int, total: int, name: str) -> None:
        pct = 100 * done / total if total else 100
        print(f"\r{info.name}: {pct:5.1f}% ({_gb(done)} de {_gb(total)}) {Path(name).name:40}", end="", flush=True)

    models.download_engine(info, paths.models_dir, progress)
    print(f"\n{info.name} instalado.")
    return 0


def cmd_batch(args, paths) -> int:
    import httpx

    from .backend import running_backend, start_headless

    url = running_backend(paths) or start_headless(paths)
    http = httpx.Client(base_url=url, timeout=httpx.Timeout(None, connect=10))

    def call(method: str, path: str, **kw):
        response = http.request(method, path, **kw)
        if response.status_code >= 400:
            raise SystemExit(f"Erro: {response.json().get('detail', response.text)}")
        return response.json()

    scan = call("POST", "/api/batches/scan-paths", json={
        "paths": [str(Path(p).resolve()) for p in args.inputs], "pdf_mode": args.pdf_mode,
        "gif_mode": args.gif_mode, "images_as_sheets": args.sheets,
    })
    for skipped in scan["skipped"]:
        print(f"Ignorado (formato não suportado): {skipped}")
    if not scan["items"]:
        print("Nada para gerar.")
        return 1
    post = {}
    if args.mesh_type:
        post["mesh_type"] = args.mesh_type
    if args.faces:
        post["target_faces"] = args.faces
    batch = call("POST", "/api/batches", json={
        "items": scan["items"], "batch_id": scan["batch_id"], "engine": args.engine, "preset": args.preset,
        "device": args.device, "remove_bg": not args.no_remove_bg, "postprocess": post,
        "export": {"formats": [f.strip() for f in args.formats.split(",") if f.strip()],
                   "dir": str(Path(args.out).resolve()), "print_height_mm": args.print_height},
    })
    total = len(batch["job_ids"])
    print(f"{total} modelo(s) na fila. Saída: {batch['export_dir']}")
    failures = 0
    for i, job_id in enumerate(batch["job_ids"], start=1):
        started = time.time()
        while True:
            job = call("GET", f"/api/jobs/{job_id}/wait", params={"timeout": 2})
            if job["status"] in ("done", "error", "cancelled", "interrupted"):
                break
            print(f"\r[{i}/{total}] {job['name']}: {job['message'][:50]:50} {100 * job['progress']:5.1f}%", end="", flush=True)
        took = time.time() - started
        if job["status"] == "done":
            print(f"\r[{i}/{total}] {job['name']}: pronto em {took:.0f} s".ljust(90))
        else:
            failures += 1
            print(f"\r[{i}/{total}] {job['name']}: {job['status']} — {job.get('error') or ''}".ljust(90))
    print(f"Concluído: {total - failures} de {total}.")
    return 0 if failures == 0 else 1


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8")
        except (AttributeError, ValueError):
            pass
    args = _parser().parse_args(argv)
    from .paths import AppPaths

    paths = AppPaths(args.data) if args.data else AppPaths()
    paths.apply_env()
    cmd = args.cmd or "desktop"
    if cmd == "desktop":
        from .desktop import run_desktop

        run_desktop(paths, getattr(args, "url", None))
        return 0
    if cmd == "serve":
        import logging

        from .backend import LocalServer

        logging.basicConfig(filename=paths.logs_dir / "server.log", level=logging.INFO,
                            format="%(asctime)s %(levelname)s %(name)s: %(message)s")
        server = LocalServer(paths, port=args.port, headless=True)
        print(f"{APP_NAME} rodando em {server.url} (documentação em {server.url}/docs, MCP em {server.url}/mcp/)")
        server.run_forever(idle_exit=args.idle_exit)
        return 0
    if cmd == "mcp":
        from .mcp_server import run_stdio

        run_stdio(paths)
        return 0
    if cmd == "batch":
        return cmd_batch(args, paths)
    if cmd == "models":
        return cmd_models(args, paths)
    return 2


if __name__ == "__main__":
    sys.exit(main())
