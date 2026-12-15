"""Steer server: REST + WebSockets, and the built dashboard on the same origin (so the session cookie covers both)."""
from contextlib import asynccontextmanager
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

from fastapi import FastAPI, Request  # noqa: E402  (env must be loaded before db/auth read it)
from fastapi.exceptions import RequestValidationError  # noqa: E402
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse  # noqa: E402
from fastapi.staticfiles import StaticFiles  # noqa: E402

from . import api, demo, llm_keys, memory, notify, share, ws  # noqa: E402
from .db import create_all  # noqa: E402

WEB_DIST = Path(__file__).resolve().parents[2] / "web" / "dist"
DOCS_SITE = Path(__file__).resolve().parents[2] / "site"  # `mkdocs build` output, served at /docs/


@asynccontextmanager
async def lifespan(_: FastAPI):
    create_all()
    yield


app = FastAPI(title="Steer", lifespan=lifespan, docs_url="/api/docs", redoc_url=None)  # /docs is the user docs
app.include_router(api.router)
app.include_router(ws.router)
app.include_router(memory.router)
app.include_router(notify.router)
app.include_router(share.router)
app.include_router(llm_keys.router)
app.include_router(demo.router)


@app.exception_handler(RequestValidationError)
async def validation_error(_: Request, exc: RequestValidationError):
    # Only where and why: the echoed input can hold NaN (unserializable, so a 422 became a 500) or a password.
    return JSONResponse(status_code=422, content={"detail": [{"loc": e["loc"], "msg": e["msg"], "type": e["type"]}
                                                             for e in exc.errors()]})


@app.get("/api/health")
def health():
    return {"ok": True}


if DOCS_SITE.is_dir():  # before the dashboard's catch-all route
    @app.get("/docs", include_in_schema=False)
    def docs_slash():  # the site's links are relative, so they only resolve under /docs/
        return RedirectResponse("/docs/")

    app.mount("/docs", StaticFiles(directory=DOCS_SITE, html=True), name="docs")

if WEB_DIST.is_dir():
    app.mount("/assets", StaticFiles(directory=WEB_DIST / "assets"), name="assets")

    @app.get("/{path:path}", include_in_schema=False)
    def spa(path: str):
        file = (WEB_DIST / path).resolve()
        if path and file.is_file() and file.is_relative_to(WEB_DIST):
            return FileResponse(file)
        return FileResponse(WEB_DIST / "index.html")
