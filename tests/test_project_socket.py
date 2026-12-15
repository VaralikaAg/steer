"""/ws/project/{id}: a project page hears about its runs starting and changing status, members only."""
import pytest
from starlette.websockets import WebSocketDisconnect

from conftest import signup
from steer_server.agents import runtime


@pytest.fixture(autouse=True)
def no_agents(monkeypatch):
    monkeypatch.setattr(runtime, "agent_types", [])


def _run_msgs(page, until):
    """Read `run` messages from the project socket until one matches `until`."""
    while not until(m := page.receive_json()):
        assert m["type"] == "run"
    return m


def test_member_hears_a_new_run_its_status_changes_and_its_end(client, owner):
    _, pid, key = owner
    with client.websocket_connect(f"/ws/project/{pid}") as page:
        with client.websocket_connect("/ws/run", headers={"Authorization": f"Bearer {key}"}) as run_ws:
            run_ws.send_json({"type": "hello", "name": "first", "params": {}})
            run_id = run_ws.receive_json()["run_id"]
            assert page.receive_json() == {"type": "run", "run": {"id": run_id, "status": "running", "live": True}}
            run_ws.send_json({"type": "event", "step": 5, "kind": "guardrail", "message": "Loss is nan"})
            assert page.receive_json() == {"type": "run", "run": {"id": run_id, "status": "paused", "live": True}}
            run_ws.send_json({"type": "bye", "step": 6, "status": "finished"})
            _run_msgs(page, lambda m: m["run"] == {"id": run_id, "status": "finished", "live": False})


# The disconnect publish is checked against a real server (TestClient cancels the handler on close).


def test_other_projects_runs_are_not_sent(client, owner):
    _, pid, key = owner
    other = client.post("/api/projects", json={"name": "other"}).json()["id"]
    other_key = client.post(f"/api/projects/{other}/keys").json()["key"]
    with client.websocket_connect(f"/ws/project/{pid}") as page:
        with client.websocket_connect("/ws/run", headers={"Authorization": f"Bearer {other_key}"}) as run_ws:
            run_ws.send_json({"type": "hello", "name": "elsewhere", "params": {}})
            run_ws.receive_json()
        with client.websocket_connect("/ws/run", headers={"Authorization": f"Bearer {key}"}) as run_ws:
            run_ws.send_json({"type": "hello", "name": "mine", "params": {}})
            mine = run_ws.receive_json()["run_id"]
            assert page.receive_json()["run"]["id"] == mine  # the other project's run never arrived first


@pytest.mark.parametrize("who", ["stranger", "logged out"])
def test_non_members_are_closed_4403(client, owner, who):
    _, pid, _ = owner
    if who == "stranger":
        signup(client, "stranger")
    else:
        client.cookies.clear()
    with client.websocket_connect(f"/ws/project/{pid}") as page:
        with pytest.raises(WebSocketDisconnect) as e:
            page.receive_json()
    assert e.value.code == 4403


def test_unknown_project_is_closed_4403(client, owner):
    with client.websocket_connect("/ws/project/999999") as page:
        with pytest.raises(WebSocketDisconnect) as e:
            page.receive_json()
    assert e.value.code == 4403


def test_removed_member_is_closed_at_once(client, owner):
    owner_email, pid, _ = owner
    viewer = signup(client, "watcher")
    viewer_id, viewer_cookie = client.get("/api/auth/me").json()["id"], client.cookies["steer_session"]
    client.post("/api/auth/login", json={"email": owner_email, "password": "password123"})
    owner_cookie = client.cookies["steer_session"]
    client.post(f"/api/projects/{pid}/members", json={"email": viewer, "role": "viewer"})

    def as_(cookie):
        client.cookies.clear()
        client.cookies.set("steer_session", cookie)

    as_(viewer_cookie)
    with client.websocket_connect(f"/ws/project/{pid}") as page:
        as_(owner_cookie)
        assert client.delete(f"/api/projects/{pid}/members/{viewer_id}").status_code == 204
        with pytest.raises(WebSocketDisconnect) as e:
            page.receive_json()
    assert e.value.code == 4403
