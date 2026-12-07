"""A project's own AI provider keys (owner only): listed without the key, tested before saving, encrypted at rest."""
import asyncio
import ipaddress
import os
import socket
from collections import deque
from typing import Literal
from urllib.parse import urlsplit

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.orm import Session

from . import auth, llm
from .db import LlmKey, User, get_db

router = APIRouter(prefix="/api")

# shortcut: in-memory per-process limiter (like logins); move to the DB/Redis if the server ever runs >1 instance.
_tests: dict[int, deque] = {}
TEST_LIMIT, TEST_WINDOW = 5, 60.0


class LlmKeyIn(BaseModel):
    provider: Literal[tuple(llm.PRESETS)]  # type: ignore[valid-type]
    base_url: str = Field("", max_length=500)  # only read for "custom"
    model: str = Field(min_length=1, max_length=200)
    api_key: str = Field("", max_length=1000)


def _out(k: LlmKey) -> dict:
    return {"id": k.id, "provider": k.provider, "base_url": k.base_url, "model": k.model, "last4": k.last4,
            "created_at": k.created_at, "last_used_at": k.last_used_at, "last_error": k.last_error}


def _rate_limit(user_id: int) -> None:
    auth.rate_limit(_tests, user_id, TEST_LIMIT, TEST_WINDOW, "Too many key tests, try again in a minute")


async def _check_url(url: str) -> None:
    """Hosted servers set STEER_BLOCK_PRIVATE_LLM_URLS=1 so a key's URL can't reach the server's own network (SSRF).
    shortcut: checked at save time only, so a host that later re-resolves to a private IP (DNS rebinding) gets
    through; pin the checked IP in a custom httpx transport if hosted use grows beyond trusted owners."""
    parts = urlsplit(url)
    if parts.scheme not in ("http", "https") or not parts.hostname:
        raise HTTPException(422, "The base URL must start with http:// or https://")
    if os.getenv("STEER_BLOCK_PRIVATE_LLM_URLS") != "1":
        return  # self-host: local models such as Ollama are fine
    try:
        infos = await asyncio.get_running_loop().getaddrinfo(parts.hostname, parts.port or 443,
                                                             type=socket.SOCK_STREAM)
    except (socket.gaierror, ValueError):
        raise HTTPException(422, f"Can't resolve {parts.hostname}") from None
    for info in infos:
        ip = ipaddress.ip_address(info[4][0].split("%")[0])
        ip = getattr(ip, "ipv4_mapped", None) or ip
        if not ip.is_global or ip.is_multicast:  # also shared (100.64/10) space, e.g. Alibaba's metadata service
            raise HTTPException(422, "This server doesn't allow AI provider URLs on private or internal networks")


@router.get("/projects/{project_id}/llm-keys")
def list_llm_keys(project_id: int, user: User = Depends(auth.current_user), db: Session = Depends(get_db)):
    auth.require_role(db, user, project_id, "owner")
    keys = db.scalars(select(LlmKey).where(LlmKey.project_id == project_id).order_by(LlmKey.id))
    return {"providers": llm.PRESETS, "keys": [_out(k) for k in keys]}


@router.post("/projects/{project_id}/llm-keys", status_code=201)
async def add_llm_key(project_id: int, body: LlmKeyIn, user: User = Depends(auth.current_user),
                      db: Session = Depends(get_db)):
    await asyncio.to_thread(auth.require_role, db, user, project_id, "owner")
    f = llm.fernet()
    if f is None:
        raise HTTPException(503, "This server can't store AI keys yet: its admin needs to set STEER_SECRET_KEY")
    base_url = (body.base_url.strip() if body.provider == "custom" else llm.PRESETS[body.provider]).rstrip("/")
    key = body.api_key.strip()
    if not key and body.provider != "ollama":
        raise HTTPException(422, "Paste the provider's API key")
    await _check_url(base_url)
    _rate_limit(user.id)
    try:  # one tiny real call through the same path the agents use, so a saved key is one they can use
        await llm.OpenAICompatibleProvider(base_url, key, body.model.strip()).chat(
            [{"role": "user", "content": "Reply with the word OK."}])
    except Exception as e:  # already scrubbed of the key by the provider
        raise HTTPException(400, f"The provider refused this key: {e}") from None
    k = LlmKey(project_id=project_id, provider=body.provider, base_url=base_url, model=body.model.strip(),
               key_encrypted=f.encrypt(key.encode()).decode(), last4=key[-4:] if len(key) >= 12 else "",
               added_by=user.id)
    db.add(k)
    await asyncio.to_thread(db.commit)
    return _out(k)


@router.delete("/projects/{project_id}/llm-keys/{key_id}", status_code=204)
def delete_llm_key(project_id: int, key_id: int, user: User = Depends(auth.current_user),
                   db: Session = Depends(get_db)):
    auth.require_role(db, user, project_id, "owner")
    k = db.get(LlmKey, key_id)
    if not k or k.project_id != project_id:
        raise HTTPException(404, "Key not found")
    db.delete(k)
    db.commit()
