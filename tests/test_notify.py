import asyncio
import time
from urllib.parse import urlsplit

import httpx
import pytest

from steer_server import llm, notify
from steer_server.agents import Doctor, Watchdog, runtime
from test_agents import _connect, _propose, wait_for


@pytest.fixture
def posts(monkeypatch):
    """Captured ntfy publishes; no request leaves the test."""
    sent = []

    async def fake_post(self, url, json=None, **kw):
        sent.append((url, json))
        return httpx.Response(200, request=httpx.Request("POST", url))

    monkeypatch.setattr(httpx.AsyncClient, "post", fake_post)
    monkeypatch.setenv("NTFY_TOPIC", "steer-test")
    monkeypatch.setenv("NTFY_SERVER", "https://ntfy.example")
    monkeypatch.setenv("STEER_PUBLIC_URL", "https://steer.example/")
    monkeypatch.setenv("SECRET_KEY", "test-secret")
    return sent


def _park_suggestion(client, key, monkeypatch, posts):
    """The Doctor proposes one fix; approve mode (the default) parks it as a suggestion."""
    async def fake_chat(messages, tools=None, tool_choice=None):
        return _propose(0.05)

    monkeypatch.setattr(llm, "chat", fake_chat)
    monkeypatch.setattr(llm, "configured", lambda: True)
    monkeypatch.setattr(runtime, "agent_types", [Watchdog, Doctor])
    cm, run_ws, run_id = _connect(client, key)
    run_ws.send_json({"type": "event", "step": 10, "kind": "guardrail", "message": "Loss is nan"})
    wait_for(lambda: posts)
    return cm, run_ws, run_id


def _phone_path(url):
    parts = urlsplit(url)
    return f"{parts.path}?{parts.query}"


def test_phone_approve_applies_once(client, owner, monkeypatch, posts):
    cm, run_ws, run_id = _park_suggestion(client, owner[2], monkeypatch, posts)
    try:
        (s,) = client.get(f"/api/runs/{run_id}/suggestions").json()
        url, body = posts[0]
        assert url == "https://ntfy.example" and body["topic"] == "steer-test"
        assert body["title"] == "Steer: r needs you" and body["message"].startswith("Set lr to 0.05. lower lr")
        assert body["click"] == f"https://steer.example/#/runs/{run_id}"
        approve, veto = body["actions"]
        assert (approve["label"], veto["label"]) == ("Approve", "Veto")
        assert approve["url"].startswith(f"https://steer.example/api/suggestions/{s['id']}/apply/phone?exp=")
        assert f"/{s['id']}/dismiss/phone?" in veto["url"]

        client.cookies.clear()  # the signature alone is the auth
        r = client.post(_phone_path(approve["url"]))
        assert r.status_code == 200 and r.json()["status"] == "applied"
        cmd = run_ws.receive_json()
        assert cmd == {"type": "set_param", "name": "lr", "value": 0.05, "author_agent": "doctor via phone",
                       "suggestion_id": s["id"]}
        assert client.post(_phone_path(approve["url"])).status_code == 409  # single use
        assert client.post(_phone_path(veto["url"])).status_code == 409
    finally:
        cm.__exit__(None, None, None)


def test_phone_link_rejects_bad_or_expired_signature(client, owner, monkeypatch, posts):
    cm, _, run_id = _park_suggestion(client, owner[2], monkeypatch, posts)
    try:
        sid = posts[0][1]["actions"][0]["url"].split("/")[5]
        exp = int(time.time()) + 60
        good = notify.sign(int(sid), "apply", exp)
        assert client.post(f"/api/suggestions/{sid}/apply/phone?exp={exp}&sig={'0' * 64}").status_code == 403
        assert client.post(f"/api/suggestions/{sid}/dismiss/phone?exp={exp}&sig={good}").status_code == 403
        assert client.post(f"/api/suggestions/{sid}/apply/phone?exp={exp + 1}&sig={good}").status_code == 403
        old = int(time.time()) - 1
        assert client.post(f"/api/suggestions/{sid}/apply/phone?exp={old}&sig={notify.sign(int(sid), 'apply', old)}"
                           ).status_code == 403
        assert client.post(f"/api/suggestions/999999/apply/phone?exp={exp}&sig={notify.sign(999999, 'apply', exp)}"
                           ).status_code == 404
        assert client.get(f"/api/runs/{run_id}/suggestions").json()[0]["status"] == "pending"
    finally:
        cm.__exit__(None, None, None)


def test_no_topic_no_post(monkeypatch, posts):
    monkeypatch.delenv("NTFY_TOPIC")
    asyncio.run(notify.suggestion_created(1, {"id": 1, "action": "pause", "args": {}, "reason": "x"}))
    assert posts == []


def test_without_public_url_no_buttons_and_errors_swallowed(monkeypatch, posts):
    monkeypatch.delenv("STEER_PUBLIC_URL")
    asyncio.run(notify.suggestion_created(123456, {"id": 1, "action": "pause", "args": {}, "reason": "x"}))
    (_, body), = posts
    assert body["title"] == "Steer: run 123456 needs you" and "actions" not in body and "click" not in body

    async def boom(self, url, json=None, **kw):
        raise httpx.ConnectError("down")

    monkeypatch.setattr(httpx.AsyncClient, "post", boom)
    asyncio.run(notify.suggestion_created(1, {"id": 1, "action": "pause", "args": {}, "reason": "x"}))  # no raise
