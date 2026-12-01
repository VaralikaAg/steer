"""Regression tests for edge cases that used to crash the server, corrupt data or kill a run's connection."""
import pytest
from starlette.websockets import WebSocketDisconnect

from steer_server.agents import runtime
from steer_server.db import Change, Journal, Param, Run, SessionLocal

JSON = {"Content-Type": "application/json"}


@pytest.fixture
def run(client, owner, monkeypatch):
    """A connected run: yields (run_ws, run_id, project_id)."""
    monkeypatch.setattr(runtime, "agent_types", [])
    _, pid, key = owner
    with client.websocket_connect("/ws/run", headers={"Authorization": f"Bearer {key}"}) as ws:
        ws.send_json({"type": "hello", "name": "r", "params": {
            "lr": {"value": 0.1, "schema": {"type": "number"}}}})
        yield ws, ws.receive_json()["run_id"], pid


def _sdk(client, owner):
    return client.websocket_connect("/ws/run", headers={"Authorization": f"Bearer {owner[2]}"})


# ---------- NaN / Infinity in REST bodies (Python's JSON parser accepts them) ----------

@pytest.mark.parametrize("bounds", ["[NaN, 1]", "[0, Infinity]", "[-Infinity, 1]"])
def test_policy_rejects_non_finite_bounds_and_run_page_still_loads(client, run, bounds):
    _, run_id, _ = run
    r = client.put(f"/api/runs/{run_id}/policy", content=f'{{"bounds": {{"lr": {bounds}}}}}', headers=JSON)
    assert r.status_code == 422  # was 500, after saving the NaN
    assert client.get(f"/api/runs/{run_id}").status_code == 200  # was 500 for everyone, for good


def test_policy_rejects_min_above_max(client, run):
    _, run_id, _ = run
    r = client.put(f"/api/runs/{run_id}/policy", json={"bounds": {"lr": [1, 0.1]}})
    assert r.status_code == 422 and "above the maximum" in r.json()["detail"]
    assert client.put(f"/api/runs/{run_id}/policy", json={"bounds": {"lr": [0.1, 0.1]}}).status_code == 200
    assert client.put(f"/api/runs/{run_id}/policy", json={"bounds": {"lr": [None, 1]}}).status_code == 200


@pytest.mark.parametrize("value", ["NaN", "Infinity", "-Infinity"])
def test_set_param_and_probe_reject_non_finite_values(client, run, value):
    ws, run_id, _ = run
    r = client.post(f"/api/runs/{run_id}/commands", content=f'{{"type":"set_param","name":"lr","value":{value}}}',
                    headers=JSON)
    assert r.status_code == 422  # was 202: forwarded to the training script
    r = client.post(f"/api/runs/{run_id}/probe", content=f'{{"fixes":[{{"param":"lr","value":{value}}}]}}',
                    headers=JSON)
    assert r.status_code == 422
    # the SDK got nothing: the next thing it sees is this pause
    assert client.post(f"/api/runs/{run_id}/commands", json={"type": "pause"}).status_code == 202
    assert ws.receive_json()["type"] == "pause"


def test_validation_errors_do_not_echo_the_input(client):
    r = client.post("/api/auth/signup", json={"email": "x@example.com", "password": "secret1"})
    assert r.status_code == 422 and "secret1" not in r.text
    assert r.json()["detail"][0]["loc"] == ["body", "password"]  # the dashboard still gets where and why


def test_metrics_after_step_out_of_range(client, run):
    _, run_id, _ = run
    assert client.get(f"/api/runs/{run_id}/metrics?after_step={10**20}").status_code == 422  # was 500
    assert client.get(f"/api/runs/{run_id}/metrics?after_step=-2").status_code == 422


# ---------- malformed messages from the training script ----------

MALFORMED = {
    "not JSON": "not json",
    "a JSON list": "[1, 2]",
    "metric value is a string": '{"type":"metrics","step":1,"points":[{"step":1,"name":"l","value":"abc"}]}',
    "metric value missing": '{"type":"metrics","step":1,"points":[{"step":1,"name":"l"}]}',
    "points not a list": '{"type":"metrics","step":1,"points":5}',
    "step not a number": '{"type":"metrics","step":"abc","points":[]}',
    "step too big": '{"type":"metrics","step":1180591620717411303424,"points":[]}',
    "change without a name": '{"type":"change_applied","step":1}',
    "hello with params as a list": '{"type":"hello","params":[1]}',
}


@pytest.mark.parametrize("raw", MALFORMED.values(), ids=MALFORMED.keys())
def test_malformed_sdk_message_is_skipped_not_fatal(client, run, raw):
    ws, run_id, _ = run
    ws.send_text(raw)  # used to raise inside the socket handler and drop the run's connection
    ws.send_json({"type": "metrics", "step": 5, "points": [{"step": 5, "name": "loss", "value": 0.5}]})
    ws.send_json({"type": "bye", "step": 5, "status": "finished"})
    assert ws.receive()["type"] == "websocket.close"
    assert client.get(f"/api/runs/{run_id}/metrics").json()["loss"] == [[5, 0.5]]
    assert client.get(f"/api/runs/{run_id}").json()["status"] == "finished"


@pytest.mark.parametrize("first", ["junk", "[1]", '{"type":"metrics"}'])
def test_bad_first_message_is_refused_cleanly(client, owner, first):
    with pytest.raises(WebSocketDisconnect) as e:
        with _sdk(client, owner) as ws:
            ws.send_text(first)
            ws.receive_json()
    assert e.value.code == 4400


def test_nan_from_the_sdk_is_stored_as_null_and_pages_still_load(client, owner, monkeypatch):
    monkeypatch.setattr(runtime, "agent_types", [])
    _, pid, _ = owner
    with _sdk(client, owner) as ws:
        ws.send_text('{"type":"hello","name":"n","gpu_info":{"mem":NaN},'
                     '"params":{"wd":{"value":Infinity,"schema":{"type":"number"}}}}')
        run_id = ws.receive_json()["run_id"]
        ws.send_text('{"type":"event","step":1,"kind":"info","message":"m","data":{"x":NaN}}')
        ws.send_text('{"type":"change_applied","step":1,"name":"wd","old":1,"new":-Infinity}')
        ws.send_json({"type": "bye", "step": 1, "status": "finished"})
        ws.receive()
    for path in (f"/api/runs/{run_id}", f"/api/projects/{pid}/runs", f"/api/runs/{run_id}/journal",
                 f"/api/runs/{run_id}/changes"):
        assert client.get(path).status_code == 200, path  # each was a 500 once a NaN was stored
    assert client.get(f"/api/runs/{run_id}").json()["params"][0]["value"] is None


def test_long_strings_fit_their_columns(client, owner, monkeypatch):
    """SQLite ignores String(n); Postgres (Supabase) rejects the row, which used to fail the run's hello."""
    monkeypatch.setattr(runtime, "agent_types", [])
    with _sdk(client, owner) as ws:
        ws.send_json({"type": "hello", "name": "n" * 300, "model_family": "m" * 300, "optimizer": "o" * 300,
                      "params": {"p" * 300: {"value": 1}, "ok": {"value": 1}}})
        run_id = ws.receive_json()["run_id"]
        ws.send_json({"type": "event", "step": 1, "kind": "k" * 200, "message": "x"})
        ws.send_json({"type": "change_applied", "step": 1, "name": "c" * 300, "old": 1, "new": 2})
        ws.send_json({"type": "bye", "step": 1, "status": "finished"})
        ws.receive()
    with SessionLocal() as db:
        run = db.get(Run, run_id)
        assert len(run.name) == len(run.model_family) == len(run.optimizer) == 120
        assert [p.name for p in db.query(Param).filter(Param.run_id == run_id)] == ["ok"]  # too long to control
        assert len(db.query(Journal).filter(Journal.run_id == run_id).one().kind) == 32
        assert len(db.query(Change).filter(Change.run_id == run_id).one().param) == 120


def test_hello_with_a_non_integer_run_id_starts_a_new_run(client, owner, monkeypatch):
    monkeypatch.setattr(runtime, "agent_types", [])
    with _sdk(client, owner) as ws:
        ws.send_json({"type": "hello", "name": "r"})
        first = ws.receive_json()["run_id"]
    for bad in ("abc", str(first)):  # on Postgres, a string id used to fail the lookup itself
        with _sdk(client, owner) as ws:
            ws.send_json({"type": "hello", "name": "r", "run_id": bad})
            assert ws.receive_json()["run_id"] != first
