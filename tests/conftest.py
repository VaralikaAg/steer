import os
import sys
import tempfile
from pathlib import Path

# Must be set before steer_server is imported: it reads them at import time.
# TEST_DATABASE_URL (e.g. the Supabase pooler URL) runs the suite against Postgres in a throwaway schema.
os.environ["DATABASE_URL"] = os.getenv("TEST_DATABASE_URL") or f"sqlite:///{tempfile.mkdtemp()}/test.db"
os.environ["STEER_DB_SCHEMA"] = "steer_test"
os.environ["COOKIE_SECURE"] = "0"
os.environ["STEER_RECONNECT_GRACE"] = "0"
os.environ["STEER_LLM"] = "off"  # never call a real model from tests; agent tests mock llm.chat
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "server"))

import pytest  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from steer_server import auth  # noqa: E402
from steer_server.main import app  # noqa: E402


@pytest.fixture
def client():
    auth._attempts.clear()
    with TestClient(app) as c:
        yield c


_n = 0


def signup(client, name="u"):
    global _n
    _n += 1
    email = f"{name}{_n}@example.com"
    r = client.post("/api/auth/signup", json={"email": email, "password": "password123", "name": name})
    assert r.status_code == 201, r.text
    return email


@pytest.fixture
def owner(client):
    """Logged-in owner with a project and an SDK key: returns (email, project_id, api_key)."""
    email = signup(client, "owner")
    pid = client.post("/api/projects", json={"name": "cifar"}).json()["id"]
    key = client.post(f"/api/projects/{pid}/keys").json()["key"]
    return email, pid, key
