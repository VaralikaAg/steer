from test_agents import _connect, _journal, _propose, wait_for

from steer_server import llm

VARIANTS = [{"lr": 0.1}, {"lr": 0.05}, {"lr": 0.01}]  # control first, then the Doctor's fixes


def _start(client, owner, monkeypatch, **policy):
    """A connected run whose Doctor always proposes lr 0.05 and 0.01; returns (cm, run_ws, run_id)."""
    async def fake_chat(messages, tools=None, tool_choice=None):
        return _propose(0.05, 0.01)

    monkeypatch.setattr(llm, "chat", fake_chat)
    monkeypatch.setattr(llm, "configured", lambda: True)
    cm, run_ws, run_id = _connect(client, owner[2])
    assert client.put(f"/api/runs/{run_id}/policy", json=policy).status_code == 200
    return cm, run_ws, run_id


def _result(run_ws, probe, winner):
    run_ws.send_json({"type": "probe_started", "probe_id": probe["probe_id"], "step": 10, "steps": probe["steps"],
                      "variants": probe["variants"]})
    branches = [{"params": v, "score": -loss, "final_loss": loss, "diverged": False, "curve": [[1, 2.0], [100, loss]]}
                for v, loss in zip(probe["variants"], (1.37, 0.8, 0.41))]
    run_ws.send_json({"type": "probe_result", "probe_id": probe["probe_id"], "step": 10, "branches": branches,
                      "winner": winner})


def test_auto_probe_applies_winner_and_resumes(client, owner, monkeypatch):
    cm, run_ws, run_id = _start(client, owner, monkeypatch, autonomy="auto")
    try:
        run_ws.send_json({"type": "event", "step": 10, "kind": "guardrail", "message": "Loss is nan"})  # pauses
        probe = run_ws.receive_json()
        assert probe == {"type": "probe", "probe_id": probe["probe_id"], "steps": 100, "variants": VARIANTS,
                         "author_agent": "experimenter"}
        _result(run_ws, probe, winner=2)
        assert run_ws.receive_json() == {"type": "set_param", "name": "lr", "value": 0.01,
                                         "author_agent": "experimenter"}
        assert run_ws.receive_json() == {"type": "resume", "author_agent": "experimenter"}
        [p] = client.get(f"/api/runs/{run_id}/probes").json()
        assert p["status"] == "done" and p["winner"] == 2 and p["variants"] == VARIANTS and p["finished_at"]
        assert len(p["results"]["branches"]) == 3
        feed = [j["message"] for j in _journal(client, run_id, "experimenter")]
        assert feed[0].startswith("Started testing 3 variants for 100 steps each")
        assert "loss 0.41 vs 1.37 for the current settings (70% lower)" in feed[-1]
    finally:
        cm.__exit__(None, None, None)


def test_approve_probe_runs_but_winner_waits_for_a_person(client, owner, monkeypatch):
    cm, run_ws, run_id = _start(client, owner, monkeypatch, autonomy="approve")
    try:
        assert client.post(f"/api/runs/{run_id}/ask").status_code == 202
        probe = run_ws.receive_json()
        assert probe["type"] == "probe"
        _result(run_ws, probe, winner=1)
        [s] = wait_for(lambda: client.get(f"/api/runs/{run_id}/suggestions").json())
        assert s["agent"] == "experimenter" and s["status"] == "pending" and s["args"] == {"name": "lr", "value": 0.05}
    finally:
        cm.__exit__(None, None, None)


def test_small_budget_falls_back_to_the_doctors_choice(client, owner, monkeypatch):
    cm, run_ws, run_id = _start(client, owner, monkeypatch, autonomy="auto", probe_budget_steps=30)
    try:
        assert client.post(f"/api/runs/{run_id}/ask").status_code == 202
        assert run_ws.receive_json() == {"type": "set_param", "name": "lr", "value": 0.05,
                                         "author_agent": "experimenter"}
        [s] = wait_for(lambda: client.get(f"/api/runs/{run_id}/suggestions").json())
        assert s["args"] == {"name": "lr", "value": 0.01}
        assert "budget" in _journal(client, run_id, "experimenter")[0]["message"]
        assert client.get(f"/api/runs/{run_id}/probes").json() == []
    finally:
        cm.__exit__(None, None, None)


def test_failed_probe_falls_back(client, owner, monkeypatch):
    cm, run_ws, run_id = _start(client, owner, monkeypatch, autonomy="auto")
    try:
        assert client.post(f"/api/runs/{run_id}/ask").status_code == 202
        probe = run_ws.receive_json()
        run_ws.send_json({"type": "probe_result", "probe_id": probe["probe_id"], "step": 10, "error": "out of memory"})
        assert run_ws.receive_json()["value"] == 0.05
        [p] = client.get(f"/api/runs/{run_id}/probes").json()
        assert p["status"] == "failed" and p["results"] == {"error": "out of memory"} and p["winner"] is None
    finally:
        cm.__exit__(None, None, None)


def test_suggest_mode_probe_card_dismissed_marks_probe_failed(client, owner, monkeypatch):
    cm, run_ws, run_id = _start(client, owner, monkeypatch, autonomy="suggest")
    try:
        assert client.post(f"/api/runs/{run_id}/ask").status_code == 202
        [s] = wait_for(lambda: client.get(f"/api/runs/{run_id}/suggestions").json())
        assert s["action"] == "probe" and s["args"]["variants"] == VARIANTS
        assert client.post(f"/api/runs/{run_id}/suggestions/{s['id']}/dismiss").status_code == 200
        [p] = client.get(f"/api/runs/{run_id}/probes").json()
        assert p["status"] == "failed" and p["results"] == {"error": "Dismissed"}
        assert client.post(f"/api/runs/{run_id}/suggestions/{s['id']}/apply").status_code == 409  # already resolved
    finally:
        cm.__exit__(None, None, None)


def test_control_winning_on_a_paused_run_resumes_it(client, owner, monkeypatch):
    """Found on a real CIFAR run: the current settings won, and the paused run then waited forever."""
    cm, run_ws, run_id = _start(client, owner, monkeypatch, autonomy="auto")
    try:
        run_ws.send_json({"type": "event", "step": 10, "kind": "guardrail", "message": "Loss spiked"})  # pauses
        _result(run_ws, run_ws.receive_json(), winner=0)
        assert run_ws.receive_json() == {"type": "resume", "author_agent": "experimenter"}
    finally:
        cm.__exit__(None, None, None)


def test_all_diverged_on_a_paused_run_leaves_resume_to_a_person(client, owner, monkeypatch):
    cm, run_ws, run_id = _start(client, owner, monkeypatch, autonomy="auto")
    try:
        run_ws.send_json({"type": "event", "step": 10, "kind": "guardrail", "message": "Loss spiked"})
        _result(run_ws, run_ws.receive_json(), winner=None)
        s = wait_for(lambda: [x for x in client.get(f"/api/runs/{run_id}/suggestions").json() if x["action"] == "resume"])
        assert s[0]["agent"] == "experimenter" and s[0]["status"] == "pending"
    finally:
        cm.__exit__(None, None, None)
