import importlib
import importlib.util
import inspect
import os
from pathlib import Path

from .base import Agent, RunContext, Runtime, on, suggestion_out
from .doctor import Doctor
from .experimenter import Experimenter
from .scribe import Scribe
from .watchdog import Watchdog

BUILT_IN: list[type[Agent]] = [Watchdog, Doctor, Experimenter, Scribe]


def load_plugins(spec: str) -> list[type[Agent]]:
    """Agent subclasses from STEER_AGENTS: comma-separated .py paths or module names, e.g.
    STEER_AGENTS=examples/agents/grad_clip.py. A plugin that fails to load stops the server rather than
    silently running without it."""
    found: list[type[Agent]] = []
    for item in filter(None, (s.strip() for s in spec.split(","))):
        if item.endswith(".py"):
            path = Path(item).resolve()
            mod_spec = importlib.util.spec_from_file_location(f"steer_plugin_{path.stem}", path)
            if mod_spec is None or not path.is_file():
                raise ImportError(f"STEER_AGENTS: no such file {item}")
            module = importlib.util.module_from_spec(mod_spec)
            mod_spec.loader.exec_module(module)
        else:
            module = importlib.import_module(item)
        agents = [c for _, c in inspect.getmembers(module, inspect.isclass)
                  if issubclass(c, Agent) and c is not Agent and c.__module__ == module.__name__]
        if not agents:
            raise ImportError(f"STEER_AGENTS: {item} defines no Agent subclass")
        found += agents
    return found


runtime = Runtime(BUILT_IN + load_plugins(os.getenv("STEER_AGENTS", "")))

__all__ = ["Agent", "RunContext", "Runtime", "on", "runtime", "suggestion_out", "load_plugins", "Doctor",
           "Experimenter", "Scribe", "Watchdog"]
