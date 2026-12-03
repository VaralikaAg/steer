"""In-memory limiters and the sessions table don't grow forever on a long-lived server."""
from datetime import timedelta

import pytest
from fastapi import HTTPException
from sqlalchemy import select

from conftest import signup
from steer_server import auth, llm_keys
from steer_server.db import SessionLocal, User, UserSession, now


@pytest.fixture
def clock(monkeypatch):
    t = [1000.0]
    monkeypatch.setattr(auth.time, "monotonic", lambda: t[0])
    return t


@pytest.mark.parametrize("store, hit, limit, window", [
    (auth._attempts, lambda k: auth.check_rate_limit("1.2.3.4", k), auth.LOGIN_LIMIT, auth.LOGIN_WINDOW),
    (llm_keys._tests, llm_keys._rate_limit, llm_keys.TEST_LIMIT, llm_keys.TEST_WINDOW),
])
def test_limiter_forgets_keys_after_the_window(clock, store, hit, limit, window):
    store.clear()
    for k in range(3):
        hit(f"user{k}" if store is auth._attempts else k)
    assert len(store) == 3
    for _ in range(limit - 1):
        hit("user0" if store is auth._attempts else 0)
    with pytest.raises(HTTPException):  # still limited inside the window
        hit("user0" if store is auth._attempts else 0)
    clock[0] += window + 1
    hit("new" if store is auth._attempts else 99)
    assert len(store) == 1  # the three quiet keys are gone
    store.clear()


def test_login_deletes_expired_sessions(client):
    email = signup(client)
    with SessionLocal() as db:
        uid = db.scalar(select(User.id).where(User.email == email))
        db.add(UserSession(user_id=uid, token_hash="expired", expires_at=now() - timedelta(days=1)))
        db.add(UserSession(user_id=uid, token_hash="valid", expires_at=now() + timedelta(days=1)))
        db.commit()
    assert client.post("/api/auth/login", json={"email": email, "password": "password123"}).status_code == 200
    with SessionLocal() as db:
        hashes = set(db.scalars(select(UserSession.token_hash).where(UserSession.user_id == uid)))
    assert "expired" not in hashes and "valid" in hashes and len(hashes) == 3  # signup + login + valid


def test_login_limiter_is_thread_safe():
    """login is a sync route (threadpool): pruning while another thread inserts must not raise."""
    import sys
    import threading
    auth._attempts.clear()
    errors, old = [], sys.getswitchinterval()
    sys.setswitchinterval(1e-6)

    def hammer(i):
        for n in range(1500):
            try:
                auth.check_rate_limit(f"10.0.0.{i}", f"u{n}@x.com")
            except HTTPException:
                pass
            except Exception as e:
                errors.append(type(e).__name__)
    try:
        threads = [threading.Thread(target=hammer, args=(i,)) for i in range(8)]
        [t.start() for t in threads]
        [t.join() for t in threads]
    finally:
        sys.setswitchinterval(old)
        auth._attempts.clear()
    assert errors == []
