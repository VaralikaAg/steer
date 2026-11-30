"""Steer server: REST + WebSockets, and the built dashboard on the same origin (so the session cookie covers both)."""
from contextlib import asynccontextmanager
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

from fastapi import FastAPI  # noqa: E402  (env must be loaded before db/auth read it)
from fastapi.responses import FileResponse  # noqa: E402
from fastapi.staticfiles import StaticFiles  # noqa: E402

from . import api, memory, notify, ws  # noqa: E402
from .db import create_all  # noqa: E402

WEB_DIST = Path(__file__).resolve().parents[2] / "web" / "dist"


@asynccontextmanager
async def lifespan(_: FastAPI):
    create_all()
    yield


app = FastAPI(title="Steer", lifespan=lifespan)
app.include_router(api.router)
app.include_router(ws.router)
app.include_router(memory.router)
app.include_router(notify.router)


@app.get("/api/health")
def health():
    return {"ok": True}


if WEB_DIST.is_dir():
    app.mount("/assets", StaticFiles(directory=WEB_DIST / "assets"), name="assets")

    @app.get("/{path:path}", include_in_schema=False)
    def spa(path: str):
        file = (WEB_DIST / path).resolve()
        if path and file.is_file() and file.is_relative_to(WEB_DIST):
            return FileResponse(file)
        return FileResponse(WEB_DIST / "index.html")
