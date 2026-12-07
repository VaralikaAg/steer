"""Model-agnostic chat with tool calls. Agents only see `chat()`; which model answers is configuration.

A project's own keys (the `llm_keys` table, added on the project page) are tried first, in the order they were added.
Then the server's: STEER_LLM="groq:openai/gpt-oss-120b,anthropic:claude-sonnet-5-5" is a fallback chain (tried in
order on errors or rate limits). Unset, it uses whichever provider key exists. Every provider here speaks the OpenAI
chat API (Anthropic through its OpenAI-compatible endpoint), so one client covers them all.
"""
import asyncio
import base64
import hashlib
import json
import logging
import os
from contextvars import ContextVar
from dataclasses import dataclass, field

from cryptography.fernet import Fernet, InvalidToken
from openai import AsyncOpenAI, DefaultAsyncHttpxClient
from sqlalchemy import exists, select

from .db import LlmKey, SessionLocal, now

log = logging.getLogger("steer.llm")

# provider -> (base_url, key env var, default model), for the server's own keys
PROVIDERS = {
    "groq": ("https://api.groq.com/openai/v1", "GROQ_API_KEY", "openai/gpt-oss-120b"),
    "anthropic": ("https://api.anthropic.com/v1/", "ANTHROPIC_API_KEY", "claude-sonnet-5-5"),
    "openai": (None, "OPENAI_API_KEY", None),
    "openrouter": ("https://openrouter.ai/api/v1", "OPENROUTER_API_KEY", None),
    "ollama": ("http://localhost:11434/v1", None, None),
}

# provider -> OpenAI-compatible base URL, for a project's own keys; "custom" takes the URL the owner types
PRESETS = {
    "openai": "https://api.openai.com/v1",
    "anthropic": "https://api.anthropic.com/v1/",
    "grok": "https://api.x.ai/v1",
    "gemini": "https://generativelanguage.googleapis.com/v1beta/openai/",  # checked against Google's docs, Dec 2026
    "groq": "https://api.groq.com/openai/v1",
    "openrouter": "https://openrouter.ai/api/v1",
    "mistral": "https://api.mistral.ai/v1",
    "deepseek": "https://api.deepseek.com/v1",
    "together": "https://api.together.xyz/v1",
    "ollama": "http://localhost:11434/v1",
    "custom": "",
}

# The project whose keys chat() tries; agents set it per handler (each handler runs in its own task).
PROJECT: ContextVar[int | None] = ContextVar("steer_llm_project", default=None)


@dataclass
class Reply:
    text: str
    calls: list[tuple[str, dict]] = field(default_factory=list)  # (tool name, parsed arguments)


class Provider:
    """Agents only ever call chat(). A native SDK adapter can be added later behind this without touching them."""

    async def chat(self, messages: list[dict], tools: list[dict] | None = None,
                   tool_choice: str | None = None) -> Reply:
        raise NotImplementedError


class OpenAICompatibleProvider(Provider):
    def __init__(self, base_url: str | None, api_key: str, model: str):
        self.base_url, self.api_key, self.model = base_url, api_key, model

    async def chat(self, messages, tools=None, tool_choice=None) -> Reply:
        kwargs: dict = {"model": self.model, "messages": messages, "temperature": 0.2}
        if tools:
            kwargs["tools"] = tools
            if tool_choice:
                kwargs["tool_choice"] = {"type": "function", "function": {"name": tool_choice}}
        try:  # a client per call, closed after it: providers are built per chat() and would leak connections
            # no redirects: a public URL must not bounce the request (and the key) to an internal one (SSRF)
            async with AsyncOpenAI(base_url=self.base_url, api_key=self.api_key or "none", timeout=60, max_retries=1,
                                   http_client=DefaultAsyncHttpxClient(follow_redirects=False)) as client:
                msg = (await client.chat.completions.create(**kwargs)).choices[0].message
        except Exception as e:  # a provider's error may echo the key back; it must never reach logs or the browser
            text = str(e).replace(self.api_key, "***") if self.api_key else str(e)
            raise RuntimeError(text[:500]) from None
        calls = []
        for c in msg.tool_calls or []:
            try:
                calls.append((c.function.name, json.loads(c.function.arguments or "{}")))
            except json.JSONDecodeError:
                calls.append((c.function.name, {"_invalid_json": c.function.arguments}))
        return Reply(msg.content or "", calls)


def fernet() -> Fernet | None:
    """Encrypts stored keys. Any STEER_SECRET_KEY string works: it is hashed into a Fernet key."""
    secret = os.getenv("STEER_SECRET_KEY")
    return Fernet(base64.urlsafe_b64encode(hashlib.sha256(secret.encode()).digest())) if secret else None


def chain() -> list[tuple[str, str]]:
    """The server's [(provider, model)] that can actually be called, in fallback order."""
    spec = os.getenv("STEER_LLM", "").strip()
    pairs = [tuple(s.strip().split(":", 1)) for s in spec.split(",") if ":" in s] if spec else \
        [(p, d[2]) for p, d in PROVIDERS.items() if d[1] and d[2]]
    return [(p, m) for p, m in pairs if p in PROVIDERS and (PROVIDERS[p][1] is None or os.getenv(PROVIDERS[p][1]))]


def configured(project_id: int | None = None) -> bool:
    """Blocking when the project has to be looked up; agents call it through asyncio.to_thread."""
    pid = project_id if project_id is not None else PROJECT.get()
    if chain():
        return True
    if pid is None:
        return False
    with SessionLocal() as db:
        return bool(db.scalar(select(exists().where(LlmKey.project_id == pid))))


def _mark(key_id: int, error: str | None) -> None:
    with SessionLocal() as db:
        if k := db.get(LlmKey, key_id):
            k.last_error = error
            if error is None:
                k.last_used_at = now()
            db.commit()


def _providers(project_id: int | None) -> list[tuple[int | None, str, Provider]]:
    """(llm_keys id or None for the server's, label, provider) in the order chat() tries them."""
    out: list[tuple[int | None, str, Provider]] = []
    if project_id is not None:
        with SessionLocal() as db:
            rows = db.scalars(select(LlmKey).where(LlmKey.project_id == project_id).order_by(LlmKey.id)).all()
        f = fernet()
        if rows and f is None:
            log.warning("project %s has LLM keys but STEER_SECRET_KEY is not set; skipping them", project_id)
            rows = []
        for k in rows:
            try:
                key = f.decrypt(k.key_encrypted.encode()).decode()
            except InvalidToken:
                _mark(k.id, "Can't decrypt this key: STEER_SECRET_KEY changed. Remove it and add it again.")
                continue
            out.append((k.id, f"{k.provider}:{k.model}", OpenAICompatibleProvider(k.base_url, key, k.model)))
    for p, m in chain():
        base_url, key_env, _ = PROVIDERS[p]
        out.append((None, f"{p}:{m}", OpenAICompatibleProvider(base_url, os.getenv(key_env) if key_env else "", m)))
    return out


async def chat(messages: list[dict], tools: list[dict] | None = None, tool_choice: str | None = None,
               project_id: int | None = None) -> Reply:
    """Ask the first provider that answers: the project's keys, then the server's. `tool_choice` forces that tool."""
    pid = project_id if project_id is not None else PROJECT.get()
    errors = []
    for key_id, label, provider in await asyncio.to_thread(_providers, pid):
        try:
            reply = await provider.chat(messages, tools, tool_choice)
        except Exception as e:  # try the next provider in the chain
            log.warning("llm %s failed: %s", label, e)
            errors.append(f"{label}: {e}")
            if key_id is not None:
                await asyncio.to_thread(_mark, key_id, str(e))
            continue
        if key_id is not None:
            await asyncio.to_thread(_mark, key_id, None)
        return reply
    raise RuntimeError("No LLM answered: " + ("; ".join(errors) or "no provider configured"))
