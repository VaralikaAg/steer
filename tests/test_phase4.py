"""Phase 4: plugin agents, OOM rescue, the impact counter, the manual probe endpoint and `steer mcp`."""
import asyncio
import json
from pathlib import Path

import pytest
import torch
from test_agents import _connect, wait_for
from test_sdk import make_run

import steer
from steer import Param
from steer_server.agents import Watchdog, load_plugins, runtime

ROOT = Path(__file__).resolve().parents[1]


def test_load_plugins():
    [agent] = load_plugins(f" {ROOT}/examples/agents/grad_clip.py ,")
    assert agent.__name__ == "GradClipAgent" and agent().handlers["metrics"]
    assert load_plugins("") == []
    with pytest.raises(ImportError):
        load_plugins("nope/missing.py")
    with pytest.raises(ImportError):
        load_plugins("json")  # a module without any Agent


def test_grad_clip_plugin_acts_once_through_the_policy(client, owner, monkeypatch):
    [GradClip] = load_plugins(f"{ROOT}/examples/agents/grad_clip.py")
    monkeypatch.setattr(runtime, "agent_types", [GradClip])
    cm, run_ws, run_id = _connect(client, owner[2])
    try:
        run_ws.send_json({"type": "hello", "name": "r", "params": {"grad_clip": {"value": 0.0, "schema": {}}}})
        client.put(f"/api/runs/{run_id}/policy", json={"autonomy": "auto"})
        wait_for(lambda: len(client.get(f"/api/runs/{run_id}").json()["params"]) == 2)
        for step in (1, 2):  # the second spike must not fire again
            run_ws.send_json({"type": "metrics", "step": step, "points": [{"step": step, "name": "grad_norm",
                                                                           "value": 80.0}]})
        assert run_ws.receive_json() == {"type": "set_param", "name": "grad_clip", "value": 1.0,
                                         "author_agent": "grad_clip"}
        # The SDK confirms; the fix counts towards the run's impact.
        run_ws.send_json({"type": "change_applied", "step": 2, "name": "grad_clip", "old": 0.0, "new": 1.0,
                          "author_agent": "grad_clip"})
        wait_for(lambda: client.get(f"/api/runs/{run_id}").json()["agent_fixes"] == 1)
        actions = [j for j in client.get(f"/api/runs/{run_id}/journal").json() if j["agent"] == "grad_clip"]
        assert len(actions) == 1 and "80" in actions[0]["message"]
    finally:
        cm.__exit__(None, None, None)


def test_impact_counts_agent_fixes_not_manual_ones(client, owner):
    _, pid, key = owner
    cm, run_ws, run_id = _connect(client, key)
    try:
        for author in ({"author_agent": "doctor"}, {"author_user_id": 1}, {"author_user_id": 1, "suggestion_id": 7}):
            run_ws.send_json({"type": "change_applied", "step": 5, "name": "lr", "old": 0.1, "new": 0.01, **author})
        wait_for(lambda: len(client.get(f"/api/runs/{run_id}/changes").json()) == 3)
    finally:
        cm.__exit__(None, None, None)
    assert client.get(f"/api/projects/{pid}/runs").json()[0]["agent_fixes"] == 2  # the plain manual change isn't
    imp = client.get(f"/api/projects/{pid}").json()["impact"]
    assert imp["restarts_avoided"] == 2 and imp["runs_rescued"] == 1 and imp["gpu_minutes_saved"] >= 0
    [p] = [p for p in client.get("/api/projects").json() if p["id"] == pid]
    assert p["impact"] == imp


def test_probe_endpoint_wakes_experimenter(client, owner, monkeypatch):
    from steer_server.agents import Experimenter

    monkeypatch.setattr(runtime, "agent_types", [Watchdog, Experimenter])
    cm, run_ws, run_id = _connect(client, owner[2])
    try:
        assert client.post(f"/api/runs/{run_id}/probe", json={"fixes": [{"param": "dropout", "value": 0.1}]}) \
            .status_code == 422
        assert client.post(f"/api/runs/{run_id}/probe", json={"fixes": []}).status_code == 422
        r = client.post(f"/api/runs/{run_id}/probe", json={"fixes": [{"param": "lr", "value": 0.01}]})
        assert r.status_code == 202
        cmd = run_ws.receive_json()  # approve mode: a probe within budget runs on its own
        assert cmd["type"] == "probe" and cmd["variants"] == [{"lr": 0.1}, {"lr": 0.01}]
    finally:
        cm.__exit__(None, None, None)
    assert client.post(f"/api/runs/{run_id}/probe", json={"fixes": [{"param": "lr", "value": 0.01}]}) \
        .status_code == 409


def _oom(run, monkeypatch, bs_min=1):
    monkeypatch.setattr(steer, "_run", run)
    run.params["batch_size"] = Param("batch_size", 4, min=bs_min)
    sent = []
    monkeypatch.setattr(run.conn, "send", sent.append)
    return sent


def test_oom_guard_halves_batch_size_until_it_cannot(monkeypatch):
    run, _ = make_run()
    sent = _oom(run, monkeypatch, bs_min=2)
    with steer.oom_guard():
        raise torch.cuda.OutOfMemoryError("CUDA out of memory")
    assert run.params["batch_size"].value == 2
    change = next(m for m in sent if m["type"] == "change_applied")
    assert change == {"type": "change_applied", "step": 0, "name": "batch_size", "old": 4, "new": 2,
                      "author_agent": "oom_rescue"}
    assert any(m.get("kind") == "oom" for m in sent)
    with pytest.raises(torch.cuda.OutOfMemoryError):  # 1 is below the param's min
        with steer.oom_guard():
            raise torch.cuda.OutOfMemoryError("CUDA out of memory")
    with pytest.raises(ValueError):  # other errors pass through untouched
        with steer.oom_guard():
            raise ValueError("bug")
    run.conn.stopping.set()


def test_mcp_tools_drive_a_run(client, owner):
    from mcp import Client

    from steer.mcp_server import build

    cm, run_ws, run_id = _connect(client, owner[2])

    async def session():
        async with Client(build(client)) as c:
            names = {t.name for t in (await c.list_tools()).tools}
            assert {"list_runs", "run_status", "set_param", "pause", "probe", "read_journal"} <= names
            runs = (await c.call_tool("list_runs", {})).structured_content["result"]
            assert any(r["id"] == run_id and r["live"] for r in runs)
            status = json.loads((await c.call_tool("run_status", {"run_id": run_id})).content[0].text)
            assert status["metrics"]["loss"]["last"] == 2.0 and status["params"][0]["name"] == "lr"
            await c.call_tool("set_param", {"run_id": run_id, "name": "lr", "value": 0.02})
            bad = await c.call_tool("set_param", {"run_id": run_id, "name": "nope", "value": 1})
            assert bad.is_error and "Unknown parameter" in bad.content[0].text
            rerun = json.loads((await c.call_tool("rerun_command", {"run_id": run_id, "changes": {"lr": 0.001}})).content[0].text)
            assert json.loads(rerun["STEER_OVERRIDES"])["lr"] == 0.001 and "sbatch train.sh" in rerun["slurm"]
            typo = await c.call_tool("rerun_command", {"run_id": run_id, "changes": {"nope": 1}})
            assert typo.is_error and "no params named nope" in typo.content[0].text

    try:
        run_ws.send_json({"type": "metrics", "step": 2, "points": [{"step": 1, "name": "loss", "value": 3.0},
                                                                   {"step": 2, "name": "loss", "value": 2.0}]})
        wait_for(lambda: client.get(f"/api/runs/{run_id}/metrics").json())
        asyncio.run(session())
        cmd = run_ws.receive_json()
        assert (cmd["type"], cmd["name"], cmd["value"]) == ("set_param", "lr", 0.02) and cmd["author_user_id"]
    finally:
        cm.__exit__(None, None, None)
