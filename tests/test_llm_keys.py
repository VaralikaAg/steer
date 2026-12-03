"""F7: a project's own LLM keys, against a fake OpenAI-compatible server over real HTTP."""
import asyncio
import json
import logging
import socket
import threading
import time

import pytest
import uvicorn
from conftest import signup
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from test_agents import _connect, _journal, wait_for

from steer_server import llm, llm_keys
from steer_server.agents import Doctor, Scribe, runtime
from steer_server.db import LlmKey, SessionLocal

PROJECT_KEY = "sk-proj-0123456789abcd"
ENV_KEY = "sk-env-9999999999wxyz"


class Fake:
    """Records (key, model) per call. Keys in `bad` get a 401 that echoes the key, like a careless provider."""

    def __init__(self):
        self.seen: list[tuple[str, str]] = []
        self.bad: set[str] = set()
        self.app = FastAPI()
        self.app.post("/v1/chat/completions")(self.complete)
        self.app.post("/hop/v1/chat/completions")(self.redirect)

    async def redirect(self, request: Request):  # a public URL bouncing to an internal one (SSRF)
        return JSONResponse({}, status_code=307, headers={"location": "/v1/chat/completions"})

    async def complete(self, request: Request):
        key = request.headers["authorization"].removeprefix("Bearer ")
        body = await request.json()
        self.seen.append((key, body["model"]))
        if key in self.bad:
            return JSONResponse({"error": {"message": f"Incorrect API key provided: {key}"}}, status_code=401)
        msg: dict = {"role": "assistant", "content": "OK"}
        if body.get("tools"):
            args = {"diagnosis": "Fake diagnosis from the project key.", "fixes": []}
            msg = {"role": "assistant", "content": None, "tool_calls": [{"id": "c1", "type": "function", "function": {
                "name": "propose_fixes", "arguments": json.dumps(args)}}]}
        return {"id": "x", "object": "chat.completion", "created": 0, "model": body["model"],
                "choices": [{"index": 0, "message": msg, "finish_reason": "stop"}]}


@pytest.fixture(scope="module")
def fake():
    f = Fake()
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    server = uvicorn.Server(uvicorn.Config(f.app, host="127.0.0.1", port=port, log_level="warning"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    while not server.started:
        time.sleep(0.05)
    f.url = f"http://127.0.0.1:{port}/v1"
    yield f
    server.should_exit = True
    thread.join(5)


@pytest.fixture(autouse=True)
def setup(fake, monkeypatch):
    fake.seen.clear()
    fake.bad.clear()
    llm_keys._tests.clear()
    monkeypatch.setenv("STEER_SECRET_KEY", "test-secret")
    monkeypatch.delenv("STEER_BLOCK_PRIVATE_LLM_URLS", raising=False)


def _env_key(fake, monkeypatch):
    """The server's own key, pointed at the fake server."""
    monkeypatch.setenv("STEER_LLM", "openrouter:env-model")
    monkeypatch.setenv("OPENROUTER_API_KEY", ENV_KEY)
    monkeypatch.setitem(llm.PROVIDERS, "openrouter", (fake.url, "OPENROUTER_API_KEY", None))


def _add(client, pid, fake, key=PROJECT_KEY, model="proj-model", **kw):
    body = {"provider": "custom", "base_url": fake.url, "model": model, "api_key": key} | kw
    return client.post(f"/api/projects/{pid}/llm-keys", json=body)


def _keys(client, pid):
    return client.get(f"/api/projects/{pid}/llm-keys").json()["keys"]


def test_project_key_is_used_by_the_doctor_instead_of_the_env_key(client, owner, fake, monkeypatch):
    _, pid, sdk_key = owner
    _env_key(fake, monkeypatch)
    r = _add(client, pid, fake)
    assert r.status_code == 201, r.text
    assert fake.seen == [(PROJECT_KEY, "proj-model")]  # tested once before saving
    fake.seen.clear()

    monkeypatch.setattr(runtime, "agent_types", [Doctor])
    cm, run_ws, run_id = _connect(client, sdk_key)
    try:
        assert client.post(f"/api/runs/{run_id}/ask").status_code == 202
        wait_for(lambda: any(j["kind"] == "diagnosis" and "project key" in j["message"]
                             for j in _journal(client, run_id, "doctor")))
    finally:
        cm.__exit__(None, None, None)
    assert fake.seen == [(PROJECT_KEY, "proj-model")]
    (k,) = _keys(client, pid)
    assert k["last_used_at"] and k["last_error"] is None and k["last4"] == "abcd"


def test_scribe_postmortem_uses_the_project_key(client, owner, fake, monkeypatch):
    _, pid, sdk_key = owner
    assert _add(client, pid, fake).status_code == 201
    fake.seen.clear()
    monkeypatch.setattr(runtime, "agent_types", [Scribe])
    cm, run_ws, run_id = _connect(client, sdk_key)
    run_ws.send_json({"type": "bye", "step": 1, "status": "finished"})
    wait_for(lambda: [j for j in _journal(client, run_id, "scribe") if j["kind"] == "postmortem"])
    cm.__exit__(None, None, None)
    assert fake.seen == [(PROJECT_KEY, "proj-model")]


def test_bad_key_is_refused_on_save_without_echoing_it(client, owner, fake):
    _, pid, _ = owner
    fake.bad.add("sk-bad-key-000000zzzz")
    r = _add(client, pid, fake, key="sk-bad-key-000000zzzz")
    assert r.status_code == 400 and "refused" in r.json()["detail"]
    assert "Incorrect API key" in r.json()["detail"] and "sk-bad-key" not in r.text
    assert _keys(client, pid) == []


def _login(client, email):
    assert client.post("/api/auth/login", json={"email": email, "password": "password123"}).status_code == 200


def test_only_owners_can_see_add_or_remove_keys(client, owner, fake):
    owner_email, pid, _ = owner
    kid = _add(client, pid, fake).json()["id"]
    viewer, controller = signup(client, "viewer"), signup(client, "controller")
    _login(client, owner_email)
    for email, role in ((viewer, "viewer"), (controller, "controller")):
        assert client.post(f"/api/projects/{pid}/members", json={"email": email, "role": role}).status_code == 201
    for email, status in ((viewer, 403), (controller, 403), (None, 404)):
        _login(client, email) if email else signup(client, "stranger")  # signing up logs the stranger in
        assert client.get(f"/api/projects/{pid}/llm-keys").status_code == status
        assert _add(client, pid, fake).status_code == status
        assert client.delete(f"/api/projects/{pid}/llm-keys/{kid}").status_code == status
    _login(client, owner_email)
    assert len(_keys(client, pid)) == 1


def test_raw_key_never_in_responses_logs_or_errors(client, owner, fake, caplog):
    caplog.set_level(logging.DEBUG)
    _, pid, _ = owner
    responses = [_add(client, pid, fake), client.get(f"/api/projects/{pid}/llm-keys")]
    fake.bad.add(PROJECT_KEY)  # the provider now rejects it and echoes it back
    with pytest.raises(RuntimeError) as e:
        asyncio.run(llm.chat([{"role": "user", "content": "hi"}], project_id=pid))
    responses.append(client.get(f"/api/projects/{pid}/llm-keys"))
    assert "Incorrect API key" in responses[-1].json()["keys"][0]["last_error"]
    assert fake.seen[-1][0] == PROJECT_KEY  # it really was sent
    for text in [r.text for r in responses] + [str(e.value), caplog.text]:
        assert PROJECT_KEY not in text


def test_stored_key_is_encrypted(client, owner, fake):
    _, pid, _ = owner
    kid = _add(client, pid, fake).json()["id"]
    with SessionLocal() as db:
        stored = db.get(LlmKey, kid).key_encrypted
    assert PROJECT_KEY not in stored and "0123456789" not in stored
    assert llm.fernet().decrypt(stored.encode()).decode() == PROJECT_KEY


def test_deleting_the_project_deletes_its_keys(client, owner, fake):
    _, pid, _ = owner
    _add(client, pid, fake)
    assert client.delete(f"/api/projects/{pid}").status_code == 204
    with SessionLocal() as db:
        assert db.query(LlmKey).filter_by(project_id=pid).count() == 0


def test_delete_key(client, owner, fake):
    _, pid, _ = owner
    kid = _add(client, pid, fake).json()["id"]
    other = client.post("/api/projects", json={"name": "other"}).json()["id"]
    assert client.delete(f"/api/projects/{other}/llm-keys/{kid}").status_code == 404  # not that project's key
    assert client.delete(f"/api/projects/{pid}/llm-keys/{kid}").status_code == 204
    assert _keys(client, pid) == []


@pytest.mark.parametrize("url", ["http://127.0.0.1:1/v1", "http://localhost/v1", "http://10.1.2.3/v1",
                                 "http://169.254.169.254/latest", "http://[::1]/v1", "http://[::ffff:127.0.0.1]/v1",
                                 "http://0.0.0.0/v1", "http://100.100.100.200/v1", "http://100.64.1.1/v1"])
def test_private_urls_are_blocked_when_the_flag_is_set(client, owner, fake, monkeypatch, url):
    _, pid, _ = owner
    monkeypatch.setenv("STEER_BLOCK_PRIVATE_LLM_URLS", "1")
    r = _add(client, pid, fake, base_url=url)
    assert r.status_code == 422 and "private" in r.json()["detail"]
    assert _add(client, pid, fake).status_code == 422  # the fake server itself is on loopback
    assert fake.seen == []


def test_provider_never_follows_redirects(fake):
    provider = llm.OpenAICompatibleProvider(fake.url.replace("/v1", "/hop/v1"), PROJECT_KEY, "m")
    with pytest.raises(Exception):
        asyncio.run(provider.chat([{"role": "user", "content": "hi"}]))
    assert fake.seen == []  # the redirect target was never reached


def test_private_urls_are_allowed_without_the_flag_and_bad_schemes_never(client, owner, fake):
    _, pid, _ = owner
    assert _add(client, pid, fake).status_code == 201
    assert _add(client, pid, fake, base_url="file:///etc/passwd").status_code == 422


def test_fallback_order_project_keys_then_env_then_none(client, owner, fake, monkeypatch):
    _, pid, _ = owner
    first, second = "sk-first-00000000aaaa", "sk-second-0000000bbbb"
    _add(client, pid, fake, key=first, model="m1")
    _add(client, pid, fake, key=second, model="m2")
    _env_key(fake, monkeypatch)
    ask = lambda: asyncio.run(llm.chat([{"role": "user", "content": "hi"}], project_id=pid))  # noqa: E731

    fake.seen.clear()
    fake.bad.add(first)
    assert ask().text == "OK" and fake.seen == [(first, "m1"), (second, "m2")]
    fake.seen.clear()
    fake.bad.add(second)
    assert ask().text == "OK" and fake.seen == [(first, "m1"), (second, "m2"), (ENV_KEY, "env-model")]
    fake.bad.add(ENV_KEY)
    with pytest.raises(RuntimeError, match="No LLM answered"):
        ask()
    errors = [k["last_error"] for k in _keys(client, pid)]
    assert all(e and "Incorrect API key" in e for e in errors)

    # The agents pass the project through llm.PROJECT; with no keys and no env, nothing is configured.
    monkeypatch.setenv("STEER_LLM", "off")
    assert llm.configured(pid) and not llm.configured(pid + 1000) and not llm.configured()


def test_changed_secret_skips_the_key_and_says_why(client, owner, fake, monkeypatch):
    _, pid, _ = owner
    _add(client, pid, fake)
    _env_key(fake, monkeypatch)
    monkeypatch.setenv("STEER_SECRET_KEY", "rotated")
    fake.seen.clear()
    asyncio.run(llm.chat([{"role": "user", "content": "hi"}], project_id=pid))
    assert fake.seen == [(ENV_KEY, "env-model")]
    assert "STEER_SECRET_KEY changed" in _keys(client, pid)[0]["last_error"]


def test_missing_secret_returns_503_and_stores_nothing(client, owner, fake, monkeypatch):
    _, pid, _ = owner
    monkeypatch.delenv("STEER_SECRET_KEY")
    r = _add(client, pid, fake)
    assert r.status_code == 503 and "STEER_SECRET_KEY" in r.json()["detail"]
    assert _keys(client, pid) == [] and fake.seen == []


def test_key_tests_are_rate_limited_per_owner(client, owner, fake):
    _, pid, _ = owner
    fake.bad.add("sk-bad-key-000000zzzz")
    codes = [_add(client, pid, fake, key="sk-bad-key-000000zzzz").status_code for _ in range(6)]
    assert codes == [400] * 5 + [429] and len(fake.seen) == 5


def test_validation(client, owner, fake):
    _, pid, _ = owner
    assert _add(client, pid, fake, provider="nope").status_code == 422
    assert _add(client, pid, fake, key="").status_code == 422  # only Ollama runs without a key
    assert _add(client, pid, fake, model="").status_code == 422
