"""`steer mcp`: Steer's runs as MCP tools, so Claude Code / Claude Desktop (or any MCP client) can babysit training.

    pip install "steer-ml[mcp]"
    claude mcp add steer -e STEER_SERVER=https://your-steer -e STEER_EMAIL=you@x.com -e STEER_PASSWORD=... -- steer mcp

It logs in as you and calls the same REST API as the dashboard, so your project role and every run's agent
policy apply unchanged.
"""
from __future__ import annotations

import json
import os
import shlex
from typing import Any

import httpx
from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

TREND_POINTS = 200  # points per metric that run_status summarises


def login(server: str, email: str, password: str) -> httpx.Client:
    http = httpx.Client(base_url=server.rstrip("/"), timeout=30)
    http.post("/api/auth/login", json={"email": email, "password": password}).raise_for_status()
    return http


def build(http: httpx.Client) -> MCPServer:
    def call(method: str, path: str, body: Any = None) -> Any:
        r = http.request(method, path, json=body)
        if r.is_error:  # the API's own message ("Run is not connected", "Requires controller role") is the useful part
            raise ToolError(f"{r.status_code}: {r.json().get('detail', r.text) if r.content else r.reason_phrase}")
        return r.json() if r.content else None

    mcp = MCPServer("steer", instructions=(
        "Steer controls live ML training runs. Start with list_runs, then run_status. Changes are applied at the "
        "run's next safe point; the run's agents (Watchdog, Doctor, Experimenter, Scribe) keep working alongside you."))

    @mcp.tool()
    def list_runs() -> list[dict]:
        """Every run in your projects: id, name, status, step, whether it's connected, and fixes agents made."""
        out = []
        for p in call("GET", "/api/projects"):
            for r in call("GET", f"/api/projects/{p['id']}/runs"):
                out.append({"project": p["name"], **{k: r[k] for k in (
                    "id", "name", "status", "live", "current_step", "model_family", "optimizer", "agent_fixes")}})
        return out

    @mcp.tool()
    def run_status(run_id: int) -> dict:
        """One run: status, live params with their bounds, agent policy, pending suggestions, and a summary of
        each metric over its last 200 points (first, min, last)."""
        run = call("GET", f"/api/runs/{run_id}")
        start = max(-1, run["current_step"] - TREND_POINTS)
        trends = {name: {"first": pts[0][1], "min": min(v for _, v in pts), "last": pts[-1][1],
                         "last_step": pts[-1][0]} for name, pts in call("GET", f"/api/runs/{run_id}/metrics?after_step={start}").items() if pts}
        pending = [s for s in call("GET", f"/api/runs/{run_id}/suggestions") if s["status"] == "pending"]
        return {**{k: run[k] for k in ("id", "name", "status", "live", "current_step", "model_family", "optimizer",
                                        "policy", "params", "agent_fixes")},
                "metrics": trends, "pending_suggestions": pending}

    @mcp.tool()
    def get_metrics(run_id: int, name: str = "loss", last: int = 500) -> list[list[float]]:
        """[[step, value], ...] for one metric, at most 100 points evenly spread over the last `last` steps."""
        run = call("GET", f"/api/runs/{run_id}")
        pts = call("GET", f"/api/runs/{run_id}/metrics?after_step={run['current_step'] - last}").get(name, [])
        return pts[::len(pts) // 100 + 1]

    @mcp.tool()
    def read_journal(run_id: int, last: int = 30) -> list[dict]:
        """The run's journal: what the agents saw, thought and did, and events from the training process."""
        return [{k: j[k] for k in ("step", "agent", "kind", "message")}
                for j in call("GET", f"/api/runs/{run_id}/journal")[-last:]]

    @mcp.tool()
    def set_param(run_id: int, name: str, value: float | int | bool | str) -> str:
        """Change a live parameter (e.g. lr, dropout). The training process validates it against its bounds."""
        call("POST", f"/api/runs/{run_id}/commands", {"type": "set_param", "name": name, "value": value})
        return f"Queued {name} = {value}; it applies at the next training step."

    @mcp.tool()
    def pause(run_id: int) -> str:
        """Pause training at the next step."""
        call("POST", f"/api/runs/{run_id}/commands", {"type": "pause"})
        return "Pause queued."

    @mcp.tool()
    def resume(run_id: int) -> str:
        """Resume a paused run."""
        call("POST", f"/api/runs/{run_id}/commands", {"type": "resume"})
        return "Resume queued."

    @mcp.tool()
    def probe(run_id: int, param: str, values: list[float]) -> str:
        """Race up to 4 values of one param against the current setting for a few steps each from the same
        checkpoint, then rewind; the winner is applied if the run's policy allows. See read_journal for the result."""
        call("POST", f"/api/runs/{run_id}/probe", {"fixes": [{"param": param, "value": v} for v in values]})
        return "The Experimenter will start the probe at the next step."

    @mcp.tool()
    def ask_doctor(run_id: int) -> str:
        """Ask the Doctor agent to diagnose the run now; its diagnosis and fixes appear in read_journal."""
        call("POST", f"/api/runs/{run_id}/ask")
        return "The Doctor is looking at the run."

    @mcp.tool()
    def rerun_command(run_id: int, changes: dict[str, float | int | bool | str] | None = None) -> dict:
        """Steer can't restart a training process itself. This returns the STEER_OVERRIDES value and the commands
        that start the script again with the run's last param values plus `changes`; give them to the user to run
        where they train. The SDK checks each value against its param's bounds at startup."""
        params = {p["name"]: p["value"] for p in call("GET", f"/api/runs/{run_id}")["params"]}
        if unknown := sorted(set(changes or {}) - set(params)):
            raise ToolError(f"This run has no params named {', '.join(unknown)}; it has {', '.join(params) or 'none'}")
        value = json.dumps(params | (changes or {}))
        sh = shlex.quote(value)
        return {"STEER_OVERRIDES": value, "terminal": f"STEER_OVERRIDES={sh} python train.py",
                "slurm": f"STEER_OVERRIDES={sh} sbatch train.sh",
                "notebook": f"import os\nos.environ['STEER_OVERRIDES'] = {value!r}  # before steer.init",
                "note": "Replace train.py / train.sh with the user's script."}

    @mcp.tool()
    def decide_suggestion(run_id: int, suggestion_id: int, apply: bool) -> dict:
        """Apply (apply=true) or dismiss a pending agent suggestion."""
        return call("POST", f"/api/runs/{run_id}/suggestions/{suggestion_id}/{'apply' if apply else 'dismiss'}")

    return mcp


def main() -> None:
    missing = [v for v in ("STEER_EMAIL", "STEER_PASSWORD") if not os.getenv(v)]
    if missing:
        raise SystemExit(f"steer mcp: set {' and '.join(missing)} (and STEER_SERVER)")
    http = login(os.getenv("STEER_SERVER", "http://localhost:8000"), os.environ["STEER_EMAIL"],
                 os.environ["STEER_PASSWORD"])
    build(http).run()  # stdio
