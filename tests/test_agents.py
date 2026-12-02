import time

import pytest

from steer_server import llm
from steer_server.agents import Doctor, Watchdog, runtime
from steer_server.agents.doctor import validate
from steer_server.llm import Reply
from steer_server.policy import Policy, check

LR = {"type": "number", "minimum": 1e-6, "maximum": 1.0}


def test_policy_levels_bounds_and_limits():
    cur = {"lr": 0.1}
    lower = {"name": "lr", "value": 0.01}
    assert check(Policy(autonomy="suggest"), "pause", {}, cur, 0) is not None
    assert check(Policy(autonomy="approve"), "pause", {}, cur, 0) is None
    assert check(Policy(autonomy="approve"), "set_param", lower, cur, 0) is not None
    assert check(Policy(autonomy="auto"), "set_param", lower, cur, 0) is None
    assert "bounds" in check(Policy(autonomy="auto", bounds={"lr": (0.05, None)}), "set_param", lower, cur, 0)
    assert "raising" in check(Policy(autonomy="auto"), "set_param", {"name": "lr", "value": 0.2}, cur, 0)
    assert check(Policy(autonomy="auto", lr_may_increase=True), "set_param", {"name": "lr", "value": 0.2}, cur, 0) is None
    assert "limit" in check(Policy(autonomy="auto"), "set_param", lower, cur, 4)


def test_doctor_validates_fixes_against_param_schemas():
    params = {"lr": {"value": 0.1, "schema": LR}, "aug": {"value": True, "schema": {"type": "boolean"}}}
    diagnosis, fixes = validate({"diagnosis": " Too hot. ", "fixes": [
        {"param": "lr", "value": 0.01, "rationale": "cool it"}, {"param": "aug", "value": True}]}, params)
    assert diagnosis == "Too hot." and fixes == [{"param": "lr", "value": 0.01, "rationale": "cool it"}]  # no-op dropped
    for bad in ({"param": "lr", "value": 5.0}, {"param": "momentum", "value": 0.9}, {"param": "aug", "value": "yes"}):
        with pytest.raises(ValueError):
            validate({"diagnosis": "x", "fixes": [bad]}, params)



def test_doctor_rejects_nan_for_an_unbounded_float():
    params = {"wd": {"value": 0.1, "schema": {"type": "number"}}}  # no min/max: bounds can't catch NaN
    for bad in (float("nan"), float("inf")):
        with pytest.raises(ValueError):
            validate({"diagnosis": "x", "fixes": [{"param": "wd", "value": bad}]}, params)


def wait_for(fn, timeout=5.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if result := fn():
            return result
        time.sleep(0.02)
    raise AssertionError("timed out")


def _connect(client, key):
    ws = client.websocket_connect("/ws/run", headers={"Authorization": f"Bearer {key}"})
    run_ws = ws.__enter__()
    run_ws.send_json({"type": "hello", "name": "r", "optimizer": "SGD", "params": {"lr": {"value": 0.1, "schema": LR}}})
    return ws, run_ws, run_ws.receive_json()["run_id"]


def _journal(client, run_id, agent):
    return [j for j in client.get(f"/api/runs/{run_id}/journal").json() if j["agent"] == agent]


def _propose(*values, diagnosis="The learning rate is too high for this run."):
    fixes = [{"param": "lr", "value": v, "rationale": "lower lr"} for v in values]
    return Reply("", [("propose_fixes", {"diagnosis": diagnosis, "fixes": fixes})])


def test_guardrail_wakes_doctor_policy_blocks_then_applies(client, owner, monkeypatch):
    _, _, key = owner
    replies = [_propose(0.08, 0.06)]
    calls = []

    async def fake_chat(messages, tools=None, tool_choice=None):
        calls.append(messages)
        return replies.pop(0)

    monkeypatch.setattr(llm, "chat", fake_chat)
    monkeypatch.setattr(llm, "configured", lambda: True)
    # Without an Experimenter the Doctor acts on its best fix and parks the alternatives.
    monkeypatch.setattr(runtime, "agent_types", [Watchdog, Doctor])
    cm, run_ws, run_id = _connect(client, key)
    try:
        r = client.put(f"/api/runs/{run_id}/policy", json={"autonomy": "auto", "bounds": {"lr": [1e-5, 0.05]}})
        assert r.status_code == 200
        assert client.get(f"/api/runs/{run_id}").json()["policy"]["autonomy"] == "auto"

        # Spike in the training process -> Watchdog wakes the Doctor -> 0.08 is outside the policy bounds;
        # the alternative (0.06) is always left to a person.
        run_ws.send_json({"type": "event", "step": 10, "kind": "guardrail", "message": "Loss is nan"})
        alt, s = wait_for(lambda: len(r := client.get(f"/api/runs/{run_id}/suggestions").json()) == 2 and r)
        assert s["status"] == "pending" and s["args"] == {"name": "lr", "value": 0.08}
        assert alt["args"]["value"] == 0.06
        wait_for(lambda: any(j["kind"] == "suggestion" for j in _journal(client, run_id, "doctor")))
        assert "SGD" in calls[0][1]["content"] and "Loss is nan" in calls[0][1]["content"]

        # Asking: an invalid answer (above the schema max) is retried, never applied; the valid one is.
        replies += [_propose(5.0), _propose(0.01)]
        assert client.post(f"/api/runs/{run_id}/ask").status_code == 202
        assert run_ws.receive_json() == {"type": "set_param", "name": "lr", "value": 0.01, "author_agent": "doctor"}
        assert run_ws.receive_json() == {"type": "resume", "author_agent": "doctor"}
        assert "invalid" in calls[2][-1]["content"]

        # A person applies the parked suggestion (the run is still paused, so it also resumes);
        # its alternative is retired.
        r = client.post(f"/api/runs/{run_id}/suggestions/{s['id']}/apply")
        assert r.status_code == 200 and r.json()["status"] == "applied"
        cmd = run_ws.receive_json()
        assert cmd["type"] == "set_param" and cmd["value"] == 0.08 and cmd["suggestion_id"] == s["id"]
        assert run_ws.receive_json()["type"] == "resume"
        assert {x["id"]: x["status"] for x in client.get(f"/api/runs/{run_id}/suggestions").json()} == \
            {s["id"]: "applied", alt["id"]: "dismissed"}
        assert client.post(f"/api/runs/{run_id}/suggestions/{s['id']}/dismiss").status_code == 409
        kinds = {j["kind"] for j in _journal(client, run_id, "doctor")}
        assert {"thought", "diagnosis", "suggestion", "action"} <= kinds
    finally:
        cm.__exit__(None, None, None)


def test_watchdog_pauses_rising_loss_and_doctor_reports_off(client, owner):
    _, _, key = owner
    cm, run_ws, run_id = _connect(client, key)
    try:
        points = [{"step": s, "name": "loss", "value": 1.0 if s <= 100 else 2.0} for s in range(1, 201)]
        run_ws.send_json({"type": "metrics", "step": 200, "points": points})
        assert run_ws.receive_json() == {"type": "pause", "author_agent": "watchdog"}  # approve mode: safety acts
        wait_for(lambda: _journal(client, run_id, "doctor"))
        assert "off" in _journal(client, run_id, "doctor")[0]["message"]
        assert _journal(client, run_id, "watchdog")[0]["kind"] == "action"
    finally:
        cm.__exit__(None, None, None)


def test_diagnosis_survives_a_disconnect_mid_call(client, owner, monkeypatch):
    """The SDK drops while the Doctor waits on the LLM: the diagnosis still lands, and its fix becomes a card."""
    import asyncio

    from steer_server.agents import base

    monkeypatch.setattr(base, "RECONNECT_GRACE", 5.0)
    monkeypatch.setattr(runtime, "agent_types", [Watchdog, Doctor])
    release = asyncio.Event()

    async def slow_chat(messages, tools=None, tool_choice=None):
        await asyncio.wait_for(release.wait(), 5)
        return _propose(0.01)

    monkeypatch.setattr(llm, "chat", slow_chat)
    monkeypatch.setattr(llm, "configured", lambda: True)
    cm, run_ws, run_id = _connect(client, owner[2])
    client.put(f"/api/runs/{run_id}/policy", json={"autonomy": "auto"})  # it would act, but can't reach the run
    assert client.post(f"/api/runs/{run_id}/ask").status_code == 202
    wait_for(lambda: any(j["kind"] == "thought" for j in _journal(client, run_id, "doctor")))
    cm.__exit__(None, None, None)  # training process goes away mid-diagnosis
    wait_for(lambda: client.get(f"/api/runs/{run_id}").json()["live"] is False)
    client.portal.call(release.set)
    wait_for(lambda: any(j["kind"] == "diagnosis" for j in _journal(client, run_id, "doctor")))
    [s] = wait_for(lambda: client.get(f"/api/runs/{run_id}/suggestions").json())
    assert s["args"] == {"name": "lr", "value": 0.01} and s["status"] == "pending"
    assert "isn't connected" in _journal(client, run_id, "doctor")[-1]["message"]


@pytest.mark.parametrize("chance", [0.1, 10.0])  # fraction and percent scale
def test_watchdog_pauses_a_dead_network(client, owner, chance):
    cm, run_ws, run_id = _connect(client, owner[2])
    try:
        points = [p for s in range(1, 401) for p in ({"step": s, "name": "loss", "value": 2.3 - s * 1e-4},
                                                       {"step": s, "name": "val_acc", "value": chance})]
        run_ws.send_json({"type": "metrics", "step": 400, "points": points})
        assert run_ws.receive_json() == {"type": "pause", "author_agent": "watchdog"}
        assert "val_acc hasn't improved" in _journal(client, run_id, "watchdog")[0]["message"]
        wait_for(lambda: _journal(client, run_id, "doctor"))
    finally:
        cm.__exit__(None, None, None)


def test_watchdog_leaves_a_learning_network_running(client, owner):
    cm, run_ws, run_id = _connect(client, owner[2])
    try:
        points = [p for s in range(1, 401) for p in ({"step": s, "name": "loss", "value": 2.3 - s * 1e-3},
                                                       {"step": s, "name": "acc", "value": 0.1 + s * 1e-3})]
        run_ws.send_json({"type": "metrics", "step": 400, "points": points})
        # a later rising loss pauses the run, so the first pause proves the healthy batch didn't
        rising = [{"step": s, "name": "loss", "value": 10.0} for s in range(401, 501)]
        run_ws.send_json({"type": "metrics", "step": 500, "points": rising})
        assert run_ws.receive_json() == {"type": "pause", "author_agent": "watchdog"}
        [only] = _journal(client, run_id, "watchdog")
        assert "loss curve is rising" in only["message"]
    finally:
        cm.__exit__(None, None, None)
