"""F6 restart, server side: the restartable flag, POST /restart, policy, the Doctor's restart card, resolve() and
per-attempt agent resets. The SDK is played by a raw socket that speaks its protocol."""
import asyncio
import json

import pytest
import websockets
from conftest import signup
from test_agents import LR, _journal, _propose, wait_for
from test_notify import _phone_path, posts  # noqa: F401  (posts is a fixture)
from test_sdk import live_server  # noqa: F401  (a fixture)

from steer_server import llm
from steer_server.agents import Doctor, Scribe, Watchdog, runtime
from steer_server.agents.doctor import MIN_STEPS_BETWEEN
from steer_server.bus import restartable
from steer_server.db import Probe, SessionLocal
from steer_server.policy import Policy, check

RESTART_WHY = "a restart can't be undone, so a person must approve it"


def _connect(client, key, **hello):
    cm = client.websocket_connect("/ws/run", headers={"Authorization": f"Bearer {key}"})
    ws = cm.__enter__()
    ws.send_json({"type": "hello", "name": "r", "optimizer": "SGD", "params": {"lr": {"value": 0.1, "schema": LR}},
                  **hello})
    return cm, ws, ws.receive_json()["run_id"]


def _detail(client, run_id):
    return client.get(f"/api/runs/{run_id}").json()


def _pts(start, stop, value):
    return [{"step": s, "name": "loss", "value": value} for s in range(start, stop)]


def test_restartable_follows_hello_and_the_socket(client, owner):
    _, _, key = owner
    cm, ws, run_id = _connect(client, key)  # an old SDK never says it can restart
    try:
        assert _detail(client, run_id)["restartable"] is False
        with client.websocket_connect(f"/ws/dash/{run_id}") as dash:
            ws.send_json({"type": "hello", "restartable": True, "attempt": 2})
            assert dash.receive_json() == {"type": "status", "status": "running", "live": True, "restartable": True}
        assert restartable[run_id] == 2 and _detail(client, run_id)["restartable"] is True
        for bad in ({"restartable": False, "attempt": 2}, {"restartable": True, "attempt": 0},
                    {"restartable": True, "attempt": "2"}, {"restartable": True, "attempt": True},
                    {"restartable": "yes"}):
            ws.send_json({"type": "hello", **bad})
            wait_for(lambda: run_id not in restartable)
            ws.send_json({"type": "hello", "restartable": True})  # attempt defaults to 1
            wait_for(lambda: restartable.get(run_id) == 1)
    finally:
        cm.__exit__(None, None, None)
    wait_for(lambda: run_id not in restartable)
    assert _detail(client, run_id)["restartable"] is False


def test_restartable_is_dropped_with_a_real_socket(live_server):  # noqa: F811
    import httpx
    web = httpx.Client(base_url=live_server)
    web.post("/api/auth/signup", json={"email": "f6raw@example.com", "password": "password123"})
    pid = web.post("/api/projects", json={"name": "raw"}).json()["id"]
    key = web.post(f"/api/projects/{pid}/keys").json()["key"]

    async def connect():
        url = live_server.replace("http", "ws") + "/ws/run"
        async with websockets.connect(url, additional_headers={"Authorization": f"Bearer {key}"}) as ws:
            await ws.send(json.dumps({"type": "hello", "name": "raw", "restartable": True, "attempt": 3}))
            run_id = json.loads(await ws.recv())["run_id"]
            await asyncio.to_thread(wait_for, lambda: web.get(f"/api/runs/{run_id}").json()["restartable"])
        return run_id  # dropped without a bye

    run_id = asyncio.run(connect())
    wait_for(lambda: web.get(f"/api/runs/{run_id}").json()["restartable"] is False)


def test_restart_route(client, owner):
    email, pid, key = owner
    cm, ws, run_id = _connect(client, key, restartable=True, attempt=1)
    url = f"/api/runs/{run_id}/restart"
    try:
        ws.send_json({"type": "event", "step": 5, "kind": "checkpoint", "message": "Saved",
                      "data": {"path": "/ckpt/r-step5.pt"}})
        wait_for(lambda: [j for j in client.get(f"/api/runs/{run_id}/journal").json() if j["kind"] == "checkpoint"])

        assert client.post(url, json={"params": {"nope": 1}}).status_code == 422
        assert client.post(url, json={"source": "/etc/passwd"}).status_code == 422
        assert client.post(url, json={"source": "/ckpt/r-step5.pt.bak"}).status_code == 422
        r = client.post(url, content='{"params": {"lr": NaN}}', headers={"content-type": "application/json"})
        assert r.status_code == 422
        # out of the param's own bounds, or the wrong type: refused here, so the audit never claims a restart
        for bad in (5.0, 0.0, "fast", True):
            r = client.post(url, json={"params": {"lr": bad}})
            assert r.status_code == 422 and "lr" in r.json()["detail"], (bad, r.text)
        assert not _journal(client, run_id, "steer")

        r = client.post(url, json={"source": "fresh", "params": {"lr": 0.01}})
        assert r.status_code == 202, r.text
        uid = client.get("/api/auth/me").json()["id"]
        assert ws.receive_json() == {"type": "restart", "attempt": 1, "source": "fresh", "params": {"lr": 0.01},
                                     "reset_optimizer": True, "author_user_id": uid}
        (audit,) = _journal(client, run_id, "steer")
        assert audit["kind"] == "restart"
        assert audit["message"] == f"{email} restarted the run: attempt 2 from fresh weights, lr → 0.01"

        # A second click before the SDK answers: refused here, so the audit doesn't log a restart that won't happen.
        r = client.post(url, json={"source": "fresh"})
        assert r.status_code == 409 and "already on its way" in r.json()["detail"]
        assert len(_journal(client, run_id, "steer")) == 1
        ws.send_json({"type": "hello", "restartable": True, "attempt": 1})  # e.g. the SDK refused it: offered again
        wait_for(lambda: restartable.get(run_id) == 1)

        assert client.post(url, json={"source": "/ckpt/r-step5.pt", "reset_optimizer": False}).status_code == 202
        assert ws.receive_json()["source"] == "/ckpt/r-step5.pt"
        ws.send_json({"type": "hello", "restartable": True, "attempt": 1})
        wait_for(lambda: restartable.get(run_id) == 1)
        # The guardrail's own checkpoint (data.checkpoint) is a valid place to restart from too.
        ws.send_json({"type": "event", "step": 6, "kind": "guardrail", "message": "Loss spiked",
                      "data": {"loss": 9.0, "checkpoint": "/ckpt/r-step6.pt"}})
        wait_for(lambda: [j for j in client.get(f"/api/runs/{run_id}/journal").json() if j["kind"] == "guardrail"])
        assert client.post(url, json={"source": "/ckpt/r-step6.pt"}).status_code == 202
        assert ws.receive_json()["source"] == "/ckpt/r-step6.pt"
        assert _journal(client, run_id, "steer")[1]["message"] == \
            f"{email} restarted the run: attempt 2 from checkpoint r-step5.pt, keeping the optimizer state"

        # The SDK reports the restart: attempt event ends a pause, the edits are normal changes.
        ws.send_json({"type": "event", "step": 6, "kind": "paused", "message": "Paused"})
        wait_for(lambda: _detail(client, run_id)["status"] == "paused")
        data = {"number": 2, "start_step": 7, "source": "fresh", "param_changes": {"lr": [0.1, 0.01]},
                "reset_optimizer": True, "author_user_id": uid}
        ws.send_json({"type": "event", "step": 7, "kind": "attempt", "message": "Attempt 2 started", "data": data})
        wait_for(lambda: _detail(client, run_id)["status"] == "running")  # before the hello, which also sets it
        ws.send_json({"type": "change_applied", "step": 7, "name": "lr", "old": 0.1, "new": 0.01, "restart": True,
                      "author_user_id": uid})
        ws.send_json({"type": "hello", "restartable": True, "attempt": 2})
        wait_for(lambda: restartable.get(run_id) == 2)
        (entry,) = [j for j in client.get(f"/api/runs/{run_id}/journal").json() if j["kind"] == "attempt"]
        assert entry["data"] == data and entry["step"] == 7
        (change,) = client.get(f"/api/runs/{run_id}/changes").json()
        assert (change["param"], change["new_value"], change["step"]) == ("lr", 0.01, 7)

        # A share link never offers a restart, and hides the person.
        token = client.post(f"/api/runs/{run_id}/share", json={}).json()["token"]
        assert client.get(f"/api/share/{token}").json()["restartable"] is False
        assert email not in client.get(f"/api/share/{token}/journal").text

        # A probe in flight blocks it.
        with SessionLocal() as db:
            p = Probe(run_id=run_id, step=7, agent="experimenter", steps=20, variants=[{"lr": 0.1}])
            db.add(p)
            db.commit()
            r = client.post(url, json={})
            assert r.status_code == 409 and "probe" in r.json()["detail"]
            p.status = "running"
            db.commit()
            assert client.post(url, json={}).status_code == 409
            p.status = "done"
            db.commit()

        # Viewers can't.
        viewer = signup(client, "viewer")
        client.post("/api/auth/login", json={"email": email, "password": "password123"})
        client.post(f"/api/projects/{pid}/members", json={"email": viewer, "role": "viewer"})
        client.post("/api/auth/login", json={"email": viewer, "password": "password123"})
        assert client.post(url, json={}).status_code == 403
        client.post("/api/auth/login", json={"email": email, "password": "password123"})

        ws.send_json({"type": "hello", "restartable": False, "attempt": 2})  # left its `with attempt:` block
        wait_for(lambda: run_id not in restartable)
        r = client.post(url, json={})
        assert r.status_code == 409 and "can't restart" in r.json()["detail"]
    finally:
        cm.__exit__(None, None, None)
    wait_for(lambda: not _detail(client, run_id)["live"])
    r = client.post(url, json={})
    assert r.status_code == 409 and r.json()["detail"] == "Run is not connected"


@pytest.mark.parametrize("autonomy", ["suggest", "approve", "auto"])
def test_policy_never_lets_a_restart_run_on_its_own(autonomy):
    args = {"attempt": 1, "source": "fresh", "params": {}, "reset_optimizer": True}
    assert check(Policy(autonomy=autonomy, max_actions_per_hour=100), "restart", args, {}, 0) == RESTART_WHY


def _doctor(monkeypatch, restart=True):
    async def fake_chat(messages, tools=None, tool_choice=None):
        reply = _propose(0.01, diagnosis="The network is dead: accuracy hasn't moved.")
        reply.calls[0][1]["restart"] = restart
        return reply

    monkeypatch.setattr(llm, "chat", fake_chat)
    monkeypatch.setattr(llm, "configured", lambda: True)
    monkeypatch.setattr(runtime, "agent_types", [Watchdog, Doctor])


def test_doctor_restart_is_a_card_even_in_auto_and_resolve_checks_the_attempt(client, owner, monkeypatch):
    _doctor(monkeypatch)
    cm, ws, run_id = _connect(client, owner[2], restartable=True, attempt=1)
    try:
        client.put(f"/api/runs/{run_id}/policy", json={"autonomy": "auto"})
        ws.send_json({"type": "event", "step": 10, "kind": "guardrail", "message": "Loss is nan"})
        (s,) = wait_for(lambda: client.get(f"/api/runs/{run_id}/suggestions").json())
        assert s["action"] == "restart" and s["status"] == "pending"
        assert s["args"] == {"attempt": 1, "source": "fresh", "params": {"lr": 0.01}, "reset_optimizer": True}
        msg = wait_for(lambda: [j for j in _journal(client, run_id, "doctor") if j["kind"] == "suggestion"])[0]
        assert msg["message"].startswith("Suggested: Restart the run from fresh weights with lr 0.01.")
        assert RESTART_WHY in msg["message"]
        assert not [j for j in _journal(client, run_id, "doctor") if j["kind"] == "action"]

        # Made for attempt 1, but the run moved on: refused, and the card stays.
        ws.send_json({"type": "hello", "restartable": True, "attempt": 2})
        wait_for(lambda: restartable.get(run_id) == 2)
        r = client.post(f"/api/runs/{run_id}/suggestions/{s['id']}/apply")
        assert r.status_code == 409
        assert r.json()["detail"] == "This restart was suggested for attempt 1; the run is on attempt 2"
        assert client.get(f"/api/runs/{run_id}/suggestions").json()[0]["status"] == "pending"

        ws.send_json({"type": "hello", "restartable": True, "attempt": 1})
        ws.send_json({"type": "event", "step": 11, "kind": "paused", "message": "Paused"})
        wait_for(lambda: _detail(client, run_id)["status"] == "paused")  # a set_param would also resume
        r = client.post(f"/api/runs/{run_id}/suggestions/{s['id']}/apply")
        assert r.status_code == 200 and r.json()["status"] == "applied"
        uid = client.get("/api/auth/me").json()["id"]
        assert ws.receive_json() == {"type": "restart", "attempt": 1, "source": "fresh", "params": {"lr": 0.01},
                                     "reset_optimizer": True, "author_user_id": uid, "suggestion_id": s["id"]}
        client.post(f"/api/runs/{run_id}/commands", json={"type": "checkpoint"})
        assert ws.receive_json()["type"] == "checkpoint"  # no resume came in between
    finally:
        cm.__exit__(None, None, None)


def test_doctor_without_restartable_run_applies_the_fix_instead(client, owner, monkeypatch):
    _doctor(monkeypatch)
    cm, ws, run_id = _connect(client, owner[2])
    try:
        client.put(f"/api/runs/{run_id}/policy", json={"autonomy": "auto"})
        ws.send_json({"type": "event", "step": 10, "kind": "guardrail", "message": "Loss is nan"})
        assert ws.receive_json() == {"type": "set_param", "name": "lr", "value": 0.01, "author_agent": "doctor"}
        assert client.get(f"/api/runs/{run_id}/suggestions").json() == []
    finally:
        cm.__exit__(None, None, None)


def test_restart_approved_from_the_phone(client, owner, monkeypatch, posts):  # noqa: F811
    _doctor(monkeypatch)
    cm, ws, run_id = _connect(client, owner[2], restartable=True, attempt=1)
    try:
        ws.send_json({"type": "event", "step": 10, "kind": "guardrail", "message": "Loss is nan"})
        (_, body), = wait_for(lambda: posts)
        assert body["message"].startswith("Restart the run from fresh weights with lr 0.01. ")
        client.cookies.clear()
        r = client.post(_phone_path(body["actions"][0]["url"]))
        assert r.status_code == 200 and r.json()["status"] == "applied"
        cmd = ws.receive_json()
        assert cmd["type"] == "restart" and cmd["author_agent"] == "doctor via phone" and cmd["attempt"] == 1
    finally:
        cm.__exit__(None, None, None)


def test_agents_start_over_with_each_attempt(client, owner, monkeypatch):
    monkeypatch.setattr(runtime, "agent_types", [Watchdog])
    cm, ws, run_id = _connect(client, owner[2], restartable=True, attempt=1)
    pauses = lambda: [j for j in _journal(client, run_id, "watchdog") if j["kind"] == "action"]  # noqa: E731
    try:
        ws.send_json({"type": "metrics", "step": 200, "points": _pts(1, 101, 1.0) + _pts(101, 201, 2.0)})
        assert ws.receive_json() == {"type": "pause", "author_agent": "watchdog"}
        ws.send_json({"type": "event", "step": 201, "kind": "attempt", "message": "Attempt 2 started",
                      "data": {"number": 2, "start_step": 201}})
        # Fresh weights start with a high loss: not a rise against the old attempt's curve.
        ws.send_json({"type": "metrics", "step": 300, "points": _pts(201, 301, 5.0)})
        client.post(f"/api/runs/{run_id}/commands", json={"type": "checkpoint"})
        assert ws.receive_json()["type"] == "checkpoint"
        # A real rise in attempt 2 is caught at once: the old attempt's cooldown is gone.
        ws.send_json({"type": "metrics", "step": 400, "points": _pts(301, 401, 10.0)})
        second = wait_for(lambda: len(pauses()) == 2 and pauses()[1])
        assert "average 10, up from 5" in second["message"]  # not 5 vs the old attempt's 2
        assert ws.receive_json()["type"] == "pause"
    finally:
        cm.__exit__(None, None, None)


def test_doctor_cooldown_resets():
    d = Doctor()
    d.last_step = 1000
    d.reset()
    assert d.last_step == -MIN_STEPS_BETWEEN


def test_scribe_makes_no_lesson_from_a_restarts_edits(client, owner, monkeypatch):
    monkeypatch.setattr(runtime, "agent_types", [Scribe])
    cm, ws, run_id = _connect(client, owner[2], restartable=True, attempt=1)
    scribe = lambda kind: [j for j in _journal(client, run_id, "scribe") if j["kind"] == kind]  # noqa: E731
    try:
        ws.send_json({"type": "metrics", "step": 100, "points": _pts(1, 101, 2.0)})
        ws.send_json({"type": "change_applied", "step": 100, "name": "lr", "old": 0.1, "new": 0.01, "restart": True,
                      "author_agent": "doctor"})
        ws.send_json({"type": "metrics", "step": 200, "points": _pts(101, 201, 0.5)})
        # A later change ends any measurement still open, so a lesson would be written before its journal line.
        ws.send_json({"type": "change_applied", "step": 200, "name": "lr", "old": 0.01, "new": 0.02,
                      "author_agent": "doctor"})
        wait_for(lambda: scribe("journal"))
        # The restart's edit gets no Scribe line (the SDK's attempt entry already says it, with the right step and
        # no made-up cause), and no lesson.
        assert [j["message"].split(":")[0] for j in scribe("journal")] == ["step 200"]
        assert scribe("lesson") == []
    finally:
        cm.__exit__(None, None, None)


def test_restart_describe_without_params():
    from steer_server.agents.base import describe
    args = {"attempt": 1, "source": r"C:\ckpt\r-step5.pt", "params": {}, "reset_optimizer": True}
    assert describe("restart", args, False) == "Restart the run from checkpoint r-step5.pt"
    assert describe("restart", {**args, "source": "fresh"}, True) == "Restarted the run from fresh weights"


def test_new_attempt_dismisses_the_old_attempts_pending_suggestions(client, owner, monkeypatch):
    from steer_server.db import Suggestion
    monkeypatch.setattr(runtime, "agent_types", [])
    cm, ws, run_id = _connect(client, owner[2], restartable=True, attempt=1)
    try:
        with SessionLocal() as db:
            db.add(Suggestion(run_id=run_id, step=3, agent="doctor", action="set_param",
                              args={"name": "lr", "value": 0.02}, reason="lower lr"))
            db.commit()
        ws.send_json({"type": "event", "step": 7, "kind": "attempt", "message": "Attempt 2 started",
                      "data": {"number": 2, "start_step": 7}})
        wait_for(lambda: client.get(f"/api/runs/{run_id}/suggestions").json()[0]["status"] == "dismissed")
    finally:
        cm.__exit__(None, None, None)


def test_agents_reload_only_the_current_attempts_history(client, owner):
    """After a server restart the agents reload history from the DB: attempt 1's tail must not look like a rise."""
    from steer_server.agents.base import RunContext
    from steer_server.db import Journal, Metric
    cm, ws, run_id = _connect(client, owner[2], restartable=True, attempt=2)
    cm.__exit__(None, None, None)
    with SessionLocal() as db:
        db.add_all([Metric(run_id=run_id, step=s, name="loss", value=0.1) for s in range(1, 301)] +
                   [Metric(run_id=run_id, step=s, name="loss", value=2.0) for s in range(301, 331)] +
                   [Journal(run_id=run_id, step=301, agent="sdk", kind="attempt", message="Attempt 2 started",
                            data={"number": 2, "start_step": 301})])
        db.get(__import__("steer_server.db", fromlist=["Run"]).Run, run_id).current_step = 330
        db.commit()
    ctx = RunContext(run_id, [])
    ctx._load_history()
    assert [s for s, _ in ctx.history["loss"]] == list(range(301, 331))
