from datetime import timedelta

import pytest
from fastapi.testclient import TestClient

from conftest import signup
from steer_server.agents import runtime
from steer_server.db import Change, Journal, Metric, SessionLocal, ShareLink, Suggestion, now
from steer_server.main import app
from test_server import _hello


@pytest.fixture
def run(client, owner, monkeypatch):
    """A run with a person's change, an agent's change, and emails in a journal and a suggestion."""
    monkeypatch.setattr(runtime, "agent_types", [])
    email, pid, key = owner
    with client.websocket_connect("/ws/run", headers={"Authorization": f"Bearer {key}"}) as ws:
        run_id = _hello(ws)
    uid = client.get("/api/auth/me").json()["id"]
    with SessionLocal() as db:
        db.add_all([Metric(run_id=run_id, step=1, name="loss", value=2.0),
                    Change(run_id=run_id, step=1, param="lr", old_value=0.1, new_value=0.01, author_user_id=uid),
                    Change(run_id=run_id, step=2, param="lr", old_value=0.01, new_value=0.005, author_agent="doctor"),
                    Journal(run_id=run_id, step=2, agent="doctor", kind="info", message=f"{email} asked for a check-up.",
                            data={"fixes": [{"rationale": f"{email} asked to test it."}], "author_user_id": uid}),
                    Suggestion(run_id=run_id, step=2, agent="doctor", action="set_param",
                               args={"name": "lr", "value": 0.001}, reason=f"{email} asked to test it.")])
        db.commit()
    return email, pid, run_id


def _share(client, run_id, **body):
    r = client.post(f"/api/runs/{run_id}/share", json=body)
    assert r.status_code == 201, r.text
    return r.json()


def test_valid_link_shows_the_run_without_login(client, run):
    email, _, run_id = run
    link = _share(client, run_id)
    assert link["url_path"] == f"#/share/{link['token']}"
    public = TestClient(app)  # no cookie
    base = f"/api/share/{link['token']}"
    for path in ("", "/metrics", "/changes", "/journal", "/suggestions", "/probes"):
        priv, pub = client.get(f"/api/runs/{run_id}{path}"), public.get(base + path)
        assert pub.status_code == 200, (path, pub.text)
        assert pub.headers["x-robots-tag"] == "noindex" and pub.headers["referrer-policy"] == "no-referrer"
        assert email not in pub.text
        if path in ("", "/metrics", "/probes"):
            expected = {**priv.json(), "role": "viewer", "share_expires_at": link["expires_at"]} if path == "" else priv.json()
            assert pub.json() == expected
    assert public.get(base + "/metrics", params={"after_step": 1}).json() == {}
    assert public.get(base + "/metrics", params={"after_step": -2}).status_code == 422
    assert all(email in client.get(f"/api/runs/{run_id}/{p}").text for p in ("changes", "journal", "suggestions"))
    changes = public.get(base + "/changes").json()
    assert [c["author"] for c in changes] == ["a team member", "doctor"]
    assert changes[0].keys() == client.get(f"/api/runs/{run_id}/changes").json()[0].keys()
    journal = public.get(base + "/journal").json()[0]
    assert journal["message"] == "a team member asked for a check-up." and "author_user_id" not in journal["data"]
    assert public.get(base + "/suggestions").json()[0]["reason"] == "a team member asked to test it."


def test_expired_revoked_unknown_and_deleted_all_404(client, run):
    _, pid, run_id = run
    expired, revoked, deleted = (_share(client, run_id, days=7) for _ in range(3))
    with SessionLocal() as db:
        db.get(ShareLink, expired["id"]).expires_at = now() - timedelta(seconds=1)
        db.commit()
    assert client.delete(f"/api/runs/{run_id}/shares/{revoked['id']}").status_code == 204
    assert client.delete(f"/api/runs/{run_id}/shares/{revoked['id']}").status_code == 204  # idempotent
    public = TestClient(app)
    answers = [public.get(f"/api/share/{t}") for t in (expired["token"], revoked["token"], "nope")]
    assert public.get(f"/api/share/{deleted['token']}/changes").status_code == 200
    assert client.delete(f"/api/projects/{pid}").status_code == 204
    answers.append(public.get(f"/api/share/{deleted['token']}/changes"))
    assert {r.status_code for r in answers} == {404}
    assert {r.json()["detail"] for r in answers} == {"Link not found or expired"}


def test_roles_listing_and_revoking(client, run):
    owner_email, pid, run_id = run
    link = _share(client, run_id, days=90)
    assert client.post(f"/api/runs/{run_id}/share", json={"days": 5}).status_code == 422
    listed = client.get(f"/api/runs/{run_id}/shares")
    assert listed.json()[0]["created_by"] == owner_email and link["token"] not in listed.text
    assert "token" not in listed.json()[0]
    assert client.delete(f"/api/runs/{run_id}/shares/999999").status_code == 404
    viewer = signup(client, "viewer")
    client.post("/api/auth/login", json={"email": owner_email, "password": "password123"})
    client.post(f"/api/projects/{pid}/members", json={"email": viewer, "role": "viewer"})
    client.post("/api/auth/login", json={"email": viewer, "password": "password123"})
    assert client.post(f"/api/runs/{run_id}/share", json={}).status_code == 403
    assert client.get(f"/api/runs/{run_id}/shares").status_code == 403
    assert client.delete(f"/api/runs/{run_id}/shares/{link['id']}").status_code == 403


def test_share_token_cannot_write(client, run):
    _, _, run_id = run
    token = _share(client, run_id)["token"]
    public = TestClient(app)
    auth_header = {"Authorization": f"Bearer {token}"}
    assert public.post(f"/api/runs/{run_id}/commands", json={"type": "pause"}, headers=auth_header).status_code == 401
    as_cookie = TestClient(app, cookies={"steer_session": token})
    assert as_cookie.put(f"/api/runs/{run_id}/policy", json={}).status_code == 401
    assert public.post(f"/api/share/{token}", json={}).status_code == 405


def test_share_hides_paths_and_odd_emails(client, run):
    _, _, run_id = run
    with SessionLocal() as db:
        db.add_all([Journal(run_id=run_id, step=3, agent="sdk", kind="checkpoint",
                            message="Saved /home/alice.smith/secret/ckpt/r-step5.pt",
                            data={"path": "/home/alice.smith/secret/ckpt/r-step5.pt"}),
                    Journal(run_id=run_id, step=4, agent="steer", kind="restart",
                            message="john!doe@corp.com and o'brien@corp.com restarted it, see https://example.org/a/b",
                            data={"source": "C:\\Users\\alice\\ckpt\\r-step5.pt"})])
        db.commit()
    token = _share(client, run_id)["token"]
    text = TestClient(app).get(f"/api/share/{token}/journal").text
    for leak in ("alice", "secret", "john", "brien", "corp.com"):
        assert leak not in text, leak
    assert "r-step5.pt" in text and "https://example.org/a/b" in text  # file names and links still read fine
