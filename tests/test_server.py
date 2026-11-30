import pytest
from starlette.websockets import WebSocketDisconnect

from conftest import signup
from steer_server.agents import runtime


def test_signup_login_logout(client):
    email = signup(client)
    assert client.get("/api/auth/me").json()["email"] == email
    assert client.post("/api/auth/logout").status_code == 204
    assert client.get("/api/auth/me").status_code == 401
    assert client.post("/api/auth/login", json={"email": email, "password": "wrongpass1"}).status_code == 401
    r = client.post("/api/auth/login", json={"email": email.upper(), "password": "password123"})
    assert r.status_code == 200
    assert client.get("/api/auth/me").status_code == 200


def test_signup_rules(client):
    assert client.post("/api/auth/signup", json={"email": "a@example.com", "password": "short"}).status_code == 422
    email = signup(client)
    assert client.post("/api/auth/signup", json={"email": email, "password": "password123"}).status_code == 409


def test_unknown_user_and_wrong_password_look_the_same(client):
    email = signup(client)
    a = client.post("/api/auth/login", json={"email": "nobody@example.com", "password": "password123"})
    b = client.post("/api/auth/login", json={"email": email, "password": "nope-nope"})
    assert a.status_code == b.status_code == 401 and a.json() == b.json()


def test_login_rate_limit(client):
    email = signup(client)
    codes = [client.post("/api/auth/login", json={"email": email, "password": "badbadbad"}).status_code
             for _ in range(6)]
    assert codes[:5] == [401] * 5 and codes[5] == 429


def test_projects_are_private_and_roles_enforced(client, owner):
    owner_email, pid, _ = owner
    viewer = signup(client, "viewer")  # now logged in as viewer
    assert client.get(f"/api/projects/{pid}").status_code == 404
    client.post("/api/auth/login", json={"email": owner_email, "password": "password123"})
    assert client.post(f"/api/projects/{pid}/members", json={"email": viewer, "role": "viewer"}).status_code == 201
    client.post("/api/auth/login", json={"email": viewer, "password": "password123"})
    assert client.get(f"/api/projects/{pid}").json()["role"] == "viewer"
    assert {m["role"] for m in client.get(f"/api/projects/{pid}/members").json()} == {"owner", "viewer"}
    assert client.post(f"/api/projects/{pid}/keys").status_code == 403


def _hello(ws, **extra):
    ws.send_json({"type": "hello", "name": "r1", "params": {"lr": {"value": 0.1, "schema": {"type": "number"}}},
                  **extra})
    return ws.receive_json()["run_id"]


def test_run_socket_rejects_bad_and_revoked_keys(client, owner):
    _, pid, key = owner
    with pytest.raises(WebSocketDisconnect):
        with client.websocket_connect("/ws/run", headers={"Authorization": "Bearer sk_nope"}) as ws:
            ws.receive_json()
    key_id = client.get(f"/api/projects/{pid}/keys").json()[0]["id"]
    client.delete(f"/api/projects/{pid}/keys/{key_id}")
    with pytest.raises(WebSocketDisconnect):
        with client.websocket_connect("/ws/run", headers={"Authorization": f"Bearer {key}"}) as ws:
            ws.receive_json()


def test_run_flow_relays_and_persists(client, owner, monkeypatch):
    monkeypatch.setattr(runtime, "agent_types", [])  # relay and persistence only; agents add their own messages
    _, pid, key = owner
    with client.websocket_connect("/ws/run", headers={"Authorization": f"Bearer {key}"}) as run_ws:
        run_id = _hello(run_ws)
        assert client.get(f"/api/runs/{run_id}").json()["live"] is True
        with client.websocket_connect(f"/ws/dash/{run_id}") as dash:
            run_ws.send_json({"type": "metrics", "step": 2, "points": [
                {"step": 1, "name": "loss", "value": 2.0}, {"step": 2, "name": "loss", "value": float("nan")}]})
            assert dash.receive_json()["points"] == [{"step": 1, "name": "loss", "value": 2.0}]  # NaN dropped

            assert client.post(f"/api/runs/{run_id}/commands",
                               json={"type": "set_param", "name": "nope", "value": 1}).status_code == 422
            assert client.post(f"/api/runs/{run_id}/commands",
                               json={"type": "set_param", "name": "lr", "value": 0.01}).status_code == 202
            cmd = run_ws.receive_json()
            assert cmd["type"] == "set_param" and cmd["value"] == 0.01 and cmd["author_user_id"]
            run_ws.send_json({"type": "change_applied", "step": 2, "name": "lr", "old": 0.1, "new": 0.01,
                              "author_user_id": cmd["author_user_id"]})
            assert dash.receive_json()["type"] == "change_applied"

            run_ws.send_json({"type": "event", "step": 2, "kind": "guardrail", "message": "Loss is nan"})
            assert dash.receive_json()["type"] == "event"
            assert dash.receive_json() == {"type": "status", "status": "paused", "live": True}

    run = client.get(f"/api/runs/{run_id}").json()
    assert run["status"] == "disconnected" and run["live"] is False
    assert run["params"][0]["value"] == 0.01
    assert client.get(f"/api/runs/{run_id}/metrics").json() == {"loss": [[1, 2.0]]}  # NaN not stored
    change = client.get(f"/api/runs/{run_id}/changes").json()[0]
    assert change["param"] == "lr" and change["author"].startswith("owner")
    assert client.get(f"/api/runs/{run_id}/journal").json()[0]["kind"] == "guardrail"
    assert client.post(f"/api/runs/{run_id}/commands", json={"type": "pause"}).status_code == 409


def test_reconnect_reattaches_same_run_and_bye_finishes(client, owner):
    _, pid, key = owner
    hdr = {"Authorization": f"Bearer {key}"}
    with client.websocket_connect("/ws/run", headers=hdr) as ws:
        run_id = _hello(ws)
    with client.websocket_connect("/ws/run", headers=hdr) as ws:
        assert _hello(ws, run_id=run_id) == run_id
        ws.send_json({"type": "bye", "step": 5, "status": "finished"})
        assert ws.receive()["type"] == "websocket.close"  # server closes after persisting bye
    runs = client.get(f"/api/projects/{pid}/runs").json()
    assert len(runs) == 1 and runs[0]["status"] == "finished"


def test_viewer_cannot_command_or_others_watch(client, owner):
    owner_email, pid, key = owner
    with client.websocket_connect("/ws/run", headers={"Authorization": f"Bearer {key}"}) as run_ws:
        run_id = _hello(run_ws)
        viewer = signup(client, "viewer")
        with pytest.raises(WebSocketDisconnect):  # not a member yet
            with client.websocket_connect(f"/ws/dash/{run_id}") as dash:
                dash.receive_json()
        client.post("/api/auth/login", json={"email": owner_email, "password": "password123"})
        client.post(f"/api/projects/{pid}/members", json={"email": viewer, "role": "viewer"})
        client.post("/api/auth/login", json={"email": viewer, "password": "password123"})
        assert client.get(f"/api/runs/{run_id}").status_code == 200
        assert client.post(f"/api/runs/{run_id}/commands", json={"type": "pause"}).status_code == 403
