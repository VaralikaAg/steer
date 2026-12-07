"""Phone alerts through ntfy with Approve/Veto buttons.

The buttons POST straight to /api/suggestions/{id}/{decision}/phone with no cookie: an HMAC of
(suggestion id, decision, expiry) keyed by SECRET_KEY is the auth. Links are single-use because a
suggestion can only be resolved while it is pending.
"""
import asyncio
import hashlib
import hmac
import logging
import os
import time
from typing import Literal

import httpx
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from .db import Run, SessionLocal, Suggestion, get_db

log = logging.getLogger("steer.notify")
router = APIRouter(prefix="/api")

LINK_TTL = 2 * 3600  # seconds a phone button stays valid


def sign(suggestion_id: int, decision: str, exp: int) -> str:
    return hmac.new(os.environ["SECRET_KEY"].encode(), f"{suggestion_id}:{decision}:{exp}".encode(),
                    hashlib.sha256).hexdigest()


def _run_name(run_id: int) -> str:
    with SessionLocal() as db:
        run = db.get(Run, run_id)
        return run.name if run else f"run {run_id}"


async def suggestion_created(run_id: int, suggestion: dict) -> None:
    """Called after an agent parks a suggestion for a person. Must never raise."""
    topic = os.getenv("NTFY_TOPIC", "").strip()
    if not topic:
        return
    try:
        from .agents.base import describe  # agents.base imports this module
        base = os.getenv("STEER_PUBLIC_URL", "").strip().rstrip("/")
        name = await asyncio.to_thread(_run_name, run_id)
        # The topic is readable, and its signed buttons usable, by anyone who guesses its name: it must be a long
        # random secret. Only the run name and the agent's proposal go out.
        body = {"topic": topic, "title": f"Steer: {name} needs you", "priority": 4, "tags": ["robot"],
                "message": f"{describe(suggestion['action'], suggestion['args'], False)}. "
                           f"{suggestion['reason'][:300]}"}
        if base:
            body["click"] = f"{base}/#/runs/{run_id}"
            if os.getenv("SECRET_KEY"):
                exp, sid = int(time.time()) + LINK_TTL, suggestion["id"]
                body["actions"] = [
                    {"action": "http", "label": label, "method": "POST", "clear": True,
                     "url": f"{base}/api/suggestions/{sid}/{d}/phone?exp={exp}&sig={sign(sid, d, exp)}"}
                    for label, d in (("Approve", "apply"), ("Veto", "dismiss"))]
        async with httpx.AsyncClient(timeout=5) as client:
            (await client.post(os.getenv("NTFY_SERVER") or "https://ntfy.sh", json=body)).raise_for_status()
    except Exception:  # a failed alert must never break the agent that raised it
        log.exception("ntfy notification for run %s failed", run_id)


@router.post("/suggestions/{suggestion_id}/{decision}/phone")
async def resolve_from_phone(suggestion_id: int, decision: Literal["apply", "dismiss"], exp: int, sig: str,
                             db: Session = Depends(get_db)):
    from .api import resolve  # api imports agents, which import this module
    if not os.getenv("SECRET_KEY") or exp < time.time() or \
            not hmac.compare_digest(sig.encode(), sign(suggestion_id, decision, exp).encode()):
        raise HTTPException(403, "Invalid or expired link")
    def load() -> tuple[Run, Suggestion]:
        s = db.get(Suggestion, suggestion_id)
        if not s:
            raise HTTPException(404, "Suggestion not found")
        return db.get(Run, s.run_id), s
    run, s = await asyncio.to_thread(load)
    return await resolve(db, run, s, decision, None, author_agent=f"{s.agent} via phone"[:64])
