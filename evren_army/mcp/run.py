"""Entry point.

stdio (one squad):    python -m evren_army.mcp.run beyin
stdio (whole army):   python -m evren_army.mcp.run ordu
HTTP (all squads):    python -m evren_army.mcp.run --http   ->  /<squad>/mcp and /ordu/mcp
"""
from __future__ import annotations

import argparse
import contextlib
import anyio
import os

from mcp.server.fastmcp import FastMCP

from .. import config
from .common import CALLER_COMMAND
from .komuta_squad import DESC as KOMUTA_DESC, register_komuta
from .squads import SQUADS

ARMY_INSTRUCTIONS = (
    "EVREN MCP ordusu: yurt içi EVREN LLM filosuna (glm-5.3, deepseek-v4.1-flash, qwen3.8-flash-next, "
    "gemma-4-31b, qwen3-vl-30b, OCR, ASR, TTS, gömme, rerank, laya/clef karar, guard) erişim. "
    "Dosya girdileri sunucudaki /data altında (ör. inbox/x.pdf), http(s) URL veya data: URI olabilir."
)


class ArmyMCP(FastMCP):
    """/ordu: komuta (yönetim) araçları yalnız yetkili kişinin araç listesinde görünür.
    Çağrı yetkisi ayrıca her araçta (_guard) denetlenir."""

    komuta_tools: set[str] = set()

    async def list_tools(self):
        tools = await super().list_tools()
        if CALLER_COMMAND.get():
            return tools
        return [t for t in tools if t.name not in self.komuta_tools]


def build(name: str, http: bool = False) -> FastMCP:
    kw = {}
    if http:
        kw = dict(stateless_http=True, streamable_http_path="/mcp")
        try:
            from mcp.server.transport_security import TransportSecuritySettings
            # Auth is enforced by our bearer middleware; host header varies behind tunnels.
            kw["transport_security"] = TransportSecuritySettings(enable_dns_rebinding_protection=False)
        except ImportError:
            pass
    if name == "ordu":
        m = ArmyMCP("evren-ordu", instructions=ARMY_INSTRUCTIONS, **kw)
        for _, (_, reg) in SQUADS.items():
            reg(m)
        before = {t.name for t in m._tool_manager.list_tools()}
        register_komuta(m)
        m.komuta_tools = {t.name for t in m._tool_manager.list_tools()} - before
        return m
    if name == "komuta":  # yalnız yönetim araçları (aynıları /ordu'da yetkiliye görünür)
        m = FastMCP("evren-komuta", instructions=f"{KOMUTA_DESC}. Geri alınamaz işlemler onay ister.", **kw)
        register_komuta(m)
        return m
    desc, reg = SQUADS[name]
    m = FastMCP(f"evren-{name}", instructions=f"{desc}. {ARMY_INSTRUCTIONS}", **kw)
    reg(m)
    return m


def http_app():
    from starlette.applications import Starlette
    from starlette.responses import FileResponse, JSONResponse, PlainTextResponse
    from starlette.routing import Mount, Route

    from .. import auth as army_auth
    from .common import CALLER_COMMAND, CALLER_NAME, CALLER_SPACE, CALLER_TOKEN, resolve_download

    servers = {n: build(n, http=True) for n in [*SQUADS, "ordu", "komuta"]}

    class PersonAuth:
        """Pure ASGI middleware: per-person token + squad permission, caller token in a contextvar."""
        def __init__(self, app):
            self.app = app

        async def __call__(self, scope, receive, send):
            # /dl/: imzalı, süreli indirme linki; yetki imzanın kendisi (token istemez)
            if scope["type"] != "http" or scope["path"] == "/health" or scope["path"].startswith("/dl/"):
                return await self.app(scope, receive, send)
            headers = {k.decode().lower(): v.decode() for k, v in scope["headers"]}
            tok = army_auth.token_from_headers(headers)
            who = await anyio.to_thread.run_sync(army_auth.authenticate, tok)
            if who is None:
                return await JSONResponse({"error": "unauthorized"}, 401)(scope, receive, send)
            squad = scope["path"].strip("/").split("/")[0]
            if squad == "komuta" and not who.can_command:
                return await JSONResponse({"error": "komuta yalnız yöneticiye ve komuta yetkili kişilere açık"}, 403)(scope, receive, send)
            if squad in servers and squad != "komuta" and not who.squad_ok(squad):
                return await JSONResponse({"error": f"'{squad}' birliğine yetkin yok"}, 403)(scope, receive, send)
            ctx = CALLER_TOKEN.set(tok)
            ctx2 = CALLER_SPACE.set("" if who.admin else f"u{who.id}")
            ctx3 = CALLER_COMMAND.set(who.can_command)
            ctx4 = CALLER_NAME.set(who.name)
            try:
                await self.app(scope, receive, send)
            finally:
                CALLER_NAME.reset(ctx4)
                CALLER_COMMAND.reset(ctx3)
                CALLER_SPACE.reset(ctx2)
                CALLER_TOKEN.reset(ctx)

    @contextlib.asynccontextmanager
    async def lifespan(app):
        async with contextlib.AsyncExitStack() as stack:
            for s in servers.values():
                await stack.enter_async_context(s.session_manager.run())
            yield

    async def download(request):
        p = resolve_download(request.path_params["exp"], request.path_params["sig"], request.path_params["rel"])
        if p is None:
            return PlainTextResponse("link geçersiz ya da süresi dolmuş", 404)
        return FileResponse(p, filename=p.name, headers={"Cache-Control": "private, no-store",
                                                          "X-Content-Type-Options": "nosniff"},
                            content_disposition_type="attachment")

    routes = [Route("/health", lambda r: PlainTextResponse("ok")),
              Route("/dl/{exp}/{sig}/{rel:path}", download, methods=["GET", "HEAD"])]
    routes += [Mount(f"/{n}", app=s.streamable_http_app()) for n, s in servers.items()]
    return PersonAuth(Starlette(routes=routes, lifespan=lifespan))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("squad", nargs="?", default="ordu", choices=[*SQUADS, "ordu", "komuta"])
    ap.add_argument("--http", action="store_true")
    ap.add_argument("--port", type=int, default=int(os.environ.get("MCP_PORT", 8791)))
    a = ap.parse_args()
    if a.http:
        import uvicorn
        uvicorn.run(http_app(), host="0.0.0.0", port=a.port, log_level="info")
    else:
        build(a.squad).run("stdio")


if __name__ == "__main__":
    main()
