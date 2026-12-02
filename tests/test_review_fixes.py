"""Regressions for bugs found in review: stuck pauses, status after reconnect, stale agent steps."""
from steer_server import llm
from steer_server.agents import Doctor, Watchdog, runtime

from test_agents import LR, _connect, _journal, _propose, wait_for


def _loss(steps, value):
    return [{"step": s, "name": "loss", "value": value(s)} for s in steps]


def test_reconnect_while_paused_keeps_paused_status(client, owner):
    _, _, key = owner
    cm, run_ws, run_id = _connect(client, key)
    run_ws.send_json({"type": "event", "step": 5, "kind": "paused", "message": "Paused from dashboard"})
    wait_for(lambda: client.get(f"/api/runs/{run_id}").json()["status"] == "paused")
    cm.__exit__(None, None, None)
    # The SDK is still blocked in its pause loop when its socket comes back.
    with client.websocket_connect("/ws/run", headers={"Authorization": f"Bearer {key}"}) as ws:
        ws.send_json({"type": "hello", "run_id": run_id, "name": "r", "paused": True,
                      "params": {"lr": {"value": 0.1, "schema": LR}}})
        assert ws.receive_json()["run_id"] == run_id
        assert client.get(f"/api/runs/{run_id}").json()["status"] == "paused"


def test_pause_soon_after_another_wake_still_gets_a_diagnosis(client, owner, monkeypatch):
    """Plateau wakes the Doctor, then <200 steps later the Watchdog pauses: the pause must not be ignored."""
    _, _, key = owner
    calls = []

    async def fake_chat(messages, tools=None, tool_choice=None):
        calls.append(messages)
        return _propose(0.05)

    monkeypatch.setattr(llm, "chat", fake_chat)
    monkeypatch.setattr(llm, "configured", lambda: True)
    monkeypatch.setattr(runtime, "agent_types", [Watchdog, Doctor])
    cm, run_ws, run_id = _connect(client, key)
    try:
        run_ws.send_json({"type": "metrics", "step": 400, "points": _loss(range(1, 401), lambda s: 1.0)})
        wait_for(lambda: len(calls) == 1)  # plateau; in approve mode its fix is only a card, nothing is sent
        run_ws.send_json({"type": "metrics", "step": 500, "points": _loss(range(401, 501), lambda s: 3.0)})
        assert run_ws.receive_json() == {"type": "pause", "author_agent": "watchdog"}
        wait_for(lambda: len(calls) == 2)
    finally:
        cm.__exit__(None, None, None)


def test_healthy_diagnosis_on_a_paused_run_suggests_resuming(client, owner, monkeypatch):
    _, _, key = owner

    async def fake_chat(messages, tools=None, tool_choice=None):
        return _propose(diagnosis="That spike was one bad batch; the run is fine.")

    monkeypatch.setattr(llm, "chat", fake_chat)
    monkeypatch.setattr(llm, "configured", lambda: True)
    monkeypatch.setattr(runtime, "agent_types", [Watchdog, Doctor])
    cm, run_ws, run_id = _connect(client, key)
    try:
        run_ws.send_json({"type": "event", "step": 10, "kind": "guardrail", "message": "Loss spiked"})
        s = wait_for(lambda: client.get(f"/api/runs/{run_id}/suggestions").json())
        assert s[0]["action"] == "resume"
    finally:
        cm.__exit__(None, None, None)


def test_agent_entries_use_the_latest_step_not_the_last_metrics_batch(client, owner):
    _, _, key = owner
    cm, run_ws, run_id = _connect(client, key)
    try:
        run_ws.send_json({"type": "metrics", "step": 245, "points": _loss(range(240, 246), lambda s: 1.0)})
        run_ws.send_json({"type": "event", "step": 300, "kind": "guardrail", "message": "Loss spiked"})
        entry = wait_for(lambda: _journal(client, run_id, "doctor"))[0]
        assert entry["step"] == 300
    finally:
        cm.__exit__(None, None, None)


def test_sdk_reinit_closes_the_open_run_instead_of_raising(monkeypatch):
    import sys
    import steer
    sent = []
    monkeypatch.setattr(steer._Connection, "start", lambda self: None)  # no network
    monkeypatch.setattr(steer._Connection, "join", lambda self, timeout=None: None)
    monkeypatch.setattr(steer._Connection, "send", lambda self, msg: sent.append(msg))
    try:
        steer.init(api_key="sk_x", server="http://localhost:1")
        hook = sys.excepthook
        steer.init(api_key="sk_x", server="http://localhost:1")  # a notebook re-running its init cell
        assert sent[-1] == {"type": "bye", "step": 0, "status": "crashed"}
        assert sys.excepthook is hook  # hooks aren't stacked
    finally:
        steer.finish()


def test_dead_network_pause_soon_after_another_wake_still_gets_a_diagnosis(client, owner, monkeypatch):
    """Like the rising-loss case: the dead-network rule pauses, so its wake must be urgent or the run stays paused."""
    _, _, key = owner
    calls = []

    async def fake_chat(messages, tools=None, tool_choice=None):
        calls.append(messages)
        return _propose(0.05)

    monkeypatch.setattr(llm, "chat", fake_chat)
    monkeypatch.setattr(llm, "configured", lambda: True)
    monkeypatch.setattr(runtime, "agent_types", [Watchdog, Doctor])
    cm, run_ws, run_id = _connect(client, key)
    try:
        learning = [{"step": s, "name": "acc", "value": 0.1 + s * 1e-3} for s in range(1, 401)]
        run_ws.send_json({"type": "metrics", "step": 400, "points": _loss(range(1, 401), lambda s: 1.0) + learning})
        wait_for(lambda: len(calls) == 1)  # flat loss: plateau wakes the Doctor
        collapsed = [{"step": s, "name": "acc", "value": 0.1} for s in range(401, 501)]
        run_ws.send_json({"type": "metrics", "step": 500, "points": _loss(range(401, 501), lambda s: 1.0) + collapsed})
        assert run_ws.receive_json() == {"type": "pause", "author_agent": "watchdog"}
        assert "acc hasn't improved" in _journal(client, run_id, "watchdog")[-1]["message"]
        wait_for(lambda: len(calls) == 2, timeout=5)
    finally:
        cm.__exit__(None, None, None)
