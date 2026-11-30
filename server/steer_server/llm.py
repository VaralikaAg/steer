"""Model-agnostic chat with tool calls. Agents only see `chat()`; which model answers is configuration.

STEER_LLM="groq:openai/gpt-oss-120b,anthropic:claude-sonnet-5-5" is a fallback chain (tried in order on
errors or rate limits). Unset, it uses whichever provider key exists. Every provider here speaks the OpenAI
chat API (Anthropic through its OpenAI-compatible endpoint), so one client covers them all.
"""
import json
import logging
import os
from dataclasses import dataclass, field

from openai import AsyncOpenAI

log = logging.getLogger("steer.llm")

# provider -> (base_url, key env var, default model)
PROVIDERS = {
    "groq": ("https://api.groq.com/openai/v1", "GROQ_API_KEY", "openai/gpt-oss-120b"),
    "anthropic": ("https://api.anthropic.com/v1/", "ANTHROPIC_API_KEY", "claude-sonnet-5-5"),
    "openai": (None, "OPENAI_API_KEY", None),
    "openrouter": ("https://openrouter.ai/api/v1", "OPENROUTER_API_KEY", None),
    "ollama": ("http://localhost:11434/v1", None, None),
}


@dataclass
class Reply:
    text: str
    calls: list[tuple[str, dict]] = field(default_factory=list)  # (tool name, parsed arguments)


def chain() -> list[tuple[str, str]]:
    """[(provider, model)] that can actually be called, in fallback order."""
    spec = os.getenv("STEER_LLM", "").strip()
    pairs = [tuple(s.strip().split(":", 1)) for s in spec.split(",") if ":" in s] if spec else \
        [(p, d[2]) for p, d in PROVIDERS.items() if d[1] and d[2]]
    return [(p, m) for p, m in pairs if p in PROVIDERS and (PROVIDERS[p][1] is None or os.getenv(PROVIDERS[p][1]))]


def configured() -> bool:
    return bool(chain())


async def chat(messages: list[dict], tools: list[dict] | None = None, tool_choice: str | None = None) -> Reply:
    """Ask the first provider that answers. `tool_choice` forces that tool to be called."""
    errors = []
    for provider, model in chain():
        base_url, key_env, _ = PROVIDERS[provider]
        client = AsyncOpenAI(base_url=base_url, api_key=os.getenv(key_env) if key_env else "none",
                             timeout=60, max_retries=1)
        kwargs: dict = {"model": model, "messages": messages, "temperature": 0.2}
        if tools:
            kwargs["tools"] = tools
            if tool_choice:
                kwargs["tool_choice"] = {"type": "function", "function": {"name": tool_choice}}
        try:
            msg = (await client.chat.completions.create(**kwargs)).choices[0].message
        except Exception as e:  # try the next provider in the chain
            log.warning("llm %s:%s failed: %s", provider, model, e)
            errors.append(f"{provider}: {e}")
            continue
        calls = []
        for c in msg.tool_calls or []:
            try:
                calls.append((c.function.name, json.loads(c.function.arguments or "{}")))
            except json.JSONDecodeError:
                calls.append((c.function.name, {"_invalid_json": c.function.arguments}))
        return Reply(msg.content or "", calls)
    raise RuntimeError("No LLM answered: " + ("; ".join(errors) or "no provider configured"))
