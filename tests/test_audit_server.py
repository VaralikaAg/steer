"""Regression tests for the server findings in AUDIT.md (#1, #5, #6, #9, #10, #16 and the smaller ones)."""
import asyncio
import time

import httpx
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import event, func, select, update
from sqlalchemy.engine import Engine
from uvicorn.middleware.proxy_headers import ProxyHeadersMiddleware

from conftest import signup
from steer_server import api, auth, notify, ws as ws_module
from steer_server.agents import runtime
from steer_server.db import Metric, ProjectMember, SessionLocal, Suggestion, User
from steer_server.main import app
from test_server import _hello


@pytest.fixture(autouse=True)
def _quiet_agents(monkeypatch):
    monkeypatch.setattr(runtime, "agent_types", [])
    auth._email_attempts.clear()


def _uid(email):
    with SessionLocal() as db:
        return db.scalar(select(User.id).where(User.email == email))


def _login(c, email, ip, fake):
    return c.post("/api/auth/login", json={"email": email, "password": "wrong-password"},
                  headers={"X-Forwarded-For": f"{fake}, {ip}"}).status_code


# ---------- #1 login limit can't be reset with a fake X-Forwarded-For ----------

def test_login_limit_ignores_a_rotating_fake_forwarded_for(client, monkeypatch):
    """Like Render: uvicorn trusts every proxy, so request.client.host is the client-chosen leftmost hop."""
    monkeypatch.setattr(auth, "BEHIND_PROXY", True)
    email = signup(client)
    c = TestClient(ProxyHeadersMiddleware(app, trusted_hosts="*"))
    codes = [_login(c, email, "203.0.113.9", f"10.0.0.{i}") for i in range(6)]
    assert codes == [401] * 5 + [429]


def test_login_limit_per_email_across_ips(client, monkeypatch):
    monkeypatch.setattr(auth, "BEHIND_PROXY", True)
    email = signup(client)
    c = TestClient(ProxyHeadersMiddleware(app, trusted_hosts="*"))
    codes = [_login(c, email, f"203.0.113.{i}", "1.1.1.1") for i in range(auth.EMAIL_LIMIT + 1)]
    assert codes == [401] * auth.EMAIL_LIMIT + [429]


def _login_pw(c, email, password, ip):
    return c.post("/api/auth/login", json={"email": email, "password": password},
                  headers={"X-Forwarded-For": ip}).status_code


def test_successful_logins_do_not_use_up_the_login_limit(client, monkeypatch):
    monkeypatch.setattr(auth, "BEHIND_PROXY", True)
    email = signup(client)
    c = TestClient(ProxyHeadersMiddleware(app, trusted_hosts="*"))
    codes = [_login_pw(c, email, "password123", "203.0.113.9") for _ in range(auth.EMAIL_LIMIT + 5)]
    assert codes == [200] * (auth.EMAIL_LIMIT + 5)
    assert auth._email_attempts == {} and not any(email in k for k in auth._attempts)  # no empty deques left behind
    # Failures still count in full after the successes.
    assert [_login_pw(c, email, "wrong-password", "203.0.113.9") for _ in range(6)] == [401] * 5 + [429]


def test_failed_logins_lock_the_email_even_with_the_right_password_from_any_ip(client, monkeypatch):
    monkeypatch.setattr(auth, "BEHIND_PROXY", True)
    email = signup(client)
    c = TestClient(ProxyHeadersMiddleware(app, trusted_hosts="*"))
    assert [_login_pw(c, email, "wrong-password", f"203.0.113.{i}") for i in range(auth.EMAIL_LIMIT)] == \
        [401] * auth.EMAIL_LIMIT
    assert _login_pw(c, email, "password123", "198.51.100.7") == 429


def test_unknown_email_failures_count_like_known_ones(client):
    email = f"nobody-{time.time_ns()}@example.com"
    assert [_login_pw(client, email, "x", "1.1.1.1") for _ in range(6)] == [401] * 5 + [429]


def test_forwarded_for_is_ignored_without_a_proxy(client, monkeypatch):
    """Self-hosted with no proxy, the header is the client's own: the socket's address is what counts."""
    monkeypatch.setattr(auth, "BEHIND_PROXY", False)
    email = signup(client)
    codes = [_login(client, email, f"203.0.113.{i}", "x") for i in range(6)]
    assert codes == [401] * 5 + [429]


# ---------- signup: rate limit and the same email at the same moment ----------

def test_signup_is_rate_limited_per_ip(client):
    codes = [client.post("/api/auth/signup", json={"email": f"burst{i}-{time.time_ns()}@example.com",
                                                   "password": "password123"}).status_code
             for i in range(auth.SIGNUP_LIMIT + 1)]
    assert codes == [201] * auth.SIGNUP_LIMIT + [429]


def test_concurrent_signup_with_same_email_is_409(client, monkeypatch):
    email = f"race-{time.time_ns()}@example.com"
    real_hash = auth.hash_password

    def other_signup_lands_first(password):  # runs between the "email taken?" check and the insert
        with SessionLocal() as db:
            db.add(User(email=email, password_hash="x"))
            db.commit()
        return real_hash(password)
    monkeypatch.setattr(auth, "hash_password", other_signup_lands_first)
    r = client.post("/api/auth/signup", json={"email": email, "password": "password123"})
    assert r.status_code == 409 and "already exists" in r.json()["detail"]


# ---------- two owners demoting each other at the same moment ----------

def test_owners_demoting_each_other_at_once_leave_an_owner(client, owner, monkeypatch):
    me, pid, _ = owner
    other = signup(client, "other")  # now logged in as other
    client.post("/api/auth/login", json={"email": me, "password": "password123"})
    assert client.post(f"/api/projects/{pid}/members", json={"email": other, "role": "owner"}).status_code == 201

    def other_demotes_themself(session, *_):  # the other owner's request commits while ours is in flight
        with SessionLocal() as db:
            db.execute(update(ProjectMember).where(ProjectMember.project_id == pid,
                                                   ProjectMember.user_id == _uid(other)).values(role="viewer"))
            db.commit()
    event.listen(SessionLocal, "before_flush", other_demotes_themself, once=True)
    r = client.post(f"/api/projects/{pid}/members", json={"email": me, "role": "viewer"})
    assert r.status_code == 409
    with SessionLocal() as db:
        assert db.scalar(select(func.count()).where(ProjectMember.project_id == pid, ProjectMember.role == "owner")) == 1


# ---------- #5 malformed metric points ----------

def _dash_metrics(run_ws, dash):
    """The metrics message the dashboard got, or None (an event sent after it marks the end)."""
    run_ws.send_json({"type": "event", "step": 3, "kind": "info", "message": "end"})
    got = None
    while (m := dash.receive_json())["type"] != "event":
        got = m if m["type"] == "metrics" else got
    return got


def test_malformed_points_are_dropped_and_the_rest_normalised(client, owner):
    _, _, key = owner
    with client.websocket_connect("/ws/run", headers={"Authorization": f"Bearer {key}"}) as run_ws:
        run_id = _hello(run_ws)
        with client.websocket_connect(f"/ws/dash/{run_id}") as dash:
            run_ws.send_json({"type": "metrics", "step": 3, "points": [
                {"step": "2", "name": "loss", "value": 1.5},  # string step: kept, as an int
                {"step": None, "name": "loss", "value": 1.0},  # dropped
                "not a point",  # dropped
                {"name": "loss", "value": 1.0},  # no step: dropped
                {"step": 3, "name": "x" * 300, "value": 2},
                {"step": 3, "name": "acc", "value": "0.5"}]})  # not a number: dropped (as before)
            got = _dash_metrics(run_ws, dash)
    assert got is not None and got["points"] == [{"step": 2, "name": "loss", "value": 1.5}, {"step": 3, "name": "x" * 120, "value": 2.0}]
    assert client.get(f"/api/runs/{run_id}/metrics").json() == {"loss": [[2, 1.5]], "x" * 120: [[3, 2.0]]}


# ---------- #6 author_user_id from the SDK ----------

def _changes(client, run_id):
    return [c["author"] for c in client.get(f"/api/runs/{run_id}/changes").json()]


def test_author_is_kept_only_for_project_members(client, owner):
    me, _, key = owner
    stranger = signup(client, "stranger")
    client.post("/api/auth/login", json={"email": me, "password": "password123"})
    with client.websocket_connect("/ws/run", headers={"Authorization": f"Bearer {key}"}) as run_ws:
        run_id = _hello(run_ws)
        for i, uid in enumerate([_uid(stranger), 10**9, "1", _uid(me)]):
            run_ws.send_json({"type": "change_applied", "step": i, "name": "lr", "old": 0.1, "new": 0.2,
                              "author_user_id": uid, "author_agent": "sdk"})
        # still connected: a ping-like message still gets through
        run_ws.send_json({"type": "event", "step": 9, "kind": "info", "message": "still here"})
        for _ in range(50):
            if len(_changes(client, run_id)) == 4:
                break
            time.sleep(0.05)
    assert _changes(client, run_id) == ["sdk", "sdk", "sdk", me]
    assert any(j["message"] == "still here" for j in client.get(f"/api/runs/{run_id}/journal").json())


def test_integrity_error_skips_the_message_not_the_run(client, owner, monkeypatch):
    from sqlalchemy.exc import IntegrityError
    real, calls = ws_module._persist, []

    def flaky(run_id, msg):
        calls.append(msg["type"])
        if len(calls) == 1:
            raise IntegrityError("INSERT", {}, Exception("FOREIGN KEY constraint failed"))
        return real(run_id, msg)
    monkeypatch.setattr(ws_module, "_persist", flaky)
    with client.websocket_connect("/ws/run", headers={"Authorization": f"Bearer {owner[2]}"}) as run_ws:
        run_id = _hello(run_ws)
        run_ws.send_json({"type": "event", "step": 1, "kind": "info", "message": "bad"})
        run_ws.send_json({"type": "event", "step": 2, "kind": "info", "message": "good"})
        for _ in range(50):
            if len(calls) == 2:
                break
            time.sleep(0.05)
        assert client.get(f"/api/runs/{run_id}").json()["live"] is True
    assert [j["message"] for j in client.get(f"/api/runs/{run_id}/journal").json()] == ["good"]


# ---------- #9 no database work on the event loop ----------

@pytest.fixture
def ntfy(monkeypatch):
    """Phone alerts on, with every publish captured instead of sent."""
    sent = []

    async def fake_post(self, url, json=None, **kw):
        sent.append(json)
        return httpx.Response(200, request=httpx.Request("POST", url))
    monkeypatch.setattr(httpx.AsyncClient, "post", fake_post)
    monkeypatch.setenv("NTFY_TOPIC", "t")
    monkeypatch.setenv("STEER_PUBLIC_URL", "https://steer.example")
    monkeypatch.setenv("SECRET_KEY", "k")
    return sent


def test_socket_and_async_routes_keep_the_database_off_the_event_loop(client, owner, ntfy, monkeypatch):
    me, pid, key = owner
    other = signup(client, "member")
    client.post("/api/auth/login", json={"email": me, "password": "password123"})
    client.post(f"/api/projects/{pid}/members", json={"email": other, "role": "viewer"})
    on_loop = []

    def record(conn, cursor, statement, *_):
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return
        on_loop.append(statement.split()[0] + " " + statement[:80])
    event.listen(Engine, "before_cursor_execute", record)
    try:
        with client.websocket_connect("/ws/run", headers={"Authorization": f"Bearer {key}"}) as run_ws:
            run_id = _hello(run_ws)
            with client.websocket_connect(f"/ws/dash/{run_id}"):
                pass
            run_ws.send_json({"type": "change_applied", "step": 1, "name": "lr", "old": 0.1, "new": 0.2})
            assert client.post(f"/api/runs/{run_id}/commands", json={"type": "pause"}).status_code == 202
            while run_ws.receive_json()["type"] != "pause":
                pass
            change = client.get(f"/api/runs/{run_id}/changes").json()[-1]["id"]
            assert client.post(f"/api/runs/{run_id}/changes/{change}/undo").status_code == 202
            assert client.post(f"/api/runs/{run_id}/restart", json={}).status_code == 409  # not restartable
            client.post(f"/api/runs/{run_id}/ask")
            client.post(f"/api/runs/{run_id}/probe", json={"fixes": [{"param": "lr", "value": 0.01}]})
            with SessionLocal() as db:
                a = Suggestion(run_id=run_id, step=1, agent="doctor", action="pause", args={}, reason="r")
                b = Suggestion(run_id=run_id, step=1, agent="doctor", action="pause", args={}, reason="r")
                db.add_all([a, b])
                db.commit()
                a_id, b_id = a.id, b.id
            assert client.post(f"/api/runs/{run_id}/suggestions/{a_id}/apply").status_code == 200
            exp = int(time.time()) + 60
            client.post(f"/api/suggestions/{b_id}/dismiss/phone?exp={exp}&sig={notify.sign(b_id, 'dismiss', exp)}")
        assert client.delete(f"/api/projects/{pid}/members/{_uid(other)}").status_code == 204
        client.post(f"/api/projects/{pid}/llm-keys", json={"provider": "openai", "model": "m", "api_key": "k"})
    finally:
        event.remove(Engine, "before_cursor_execute", record)
    assert on_loop == []


# ---------- #10 full metric fetches are thinned ----------

def test_full_metric_fetch_is_thinned_but_keeps_first_last_min_max(client, owner):
    from test_share import _share
    with client.websocket_connect("/ws/run", headers={"Authorization": f"Bearer {owner[2]}"}) as run_ws:
        run_id = _hello(run_ws)
    n = 10_001
    values = {s: 5.0 + (s % 7) for s in range(n)}
    values[4_321], values[8_765] = -3.0, 99.0  # both off the stride
    with SessionLocal() as db:
        db.add_all([Metric(run_id=run_id, step=s, name="loss", value=v) for s, v in values.items()])
        db.add_all([Metric(run_id=run_id, step=s, name="acc", value=0.5) for s in range(10)])
        db.commit()
    token = _share(client, run_id)["token"]
    for url in (f"/api/runs/{run_id}/metrics", f"/api/share/{token}/metrics"):
        full = client.get(url).json()
        loss = full["loss"]
        assert len(loss) <= api.MAX_POINTS + 3 and loss == sorted(loss)
        assert loss[0] == [0, values[0]] and loss[-1] == [n - 1, values[n - 1]]
        assert [4_321, -3.0] in loss and [8_765, 99.0] in loss
        assert len(full["acc"]) == 10  # short metrics are untouched
        assert len(client.get(url, params={"after_step": 0}).json()["loss"]) == n - 1  # incremental: everything


# ---------- #16 share expiry carries its time zone ----------

def test_share_list_dates_are_timezone_aware(client, owner):
    from test_share import _share
    with client.websocket_connect("/ws/run", headers={"Authorization": f"Bearer {owner[2]}"}) as run_ws:
        run_id = _hello(run_ws)
    s = _share(client, run_id)
    client.delete(f"/api/runs/{run_id}/shares/{s['id']}")
    (row,) = client.get(f"/api/runs/{run_id}/shares").json()
    assert row["expires_at"].endswith("+00:00") and row["revoked_at"].endswith("+00:00")
