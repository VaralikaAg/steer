"""The MkDocs site is served by the app at /docs/ (Render builds it), and the API reference moved to /api/docs."""
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

CHECK = """
from fastapi.testclient import TestClient
from steer_server.main import app
c = TestClient(app)
home = c.get("/docs/")
assert home.status_code == 200 and "agent crew" in home.text and "<title>Steer</title>" in home.text, home.text[:300]
r = c.get("/docs", follow_redirects=False)
assert r.status_code == 307 and r.headers["location"] == "/docs/"  # relative links need the slash
assert "Benchmark" in c.get("/docs/benchmark/").text
assert c.get("/docs/no-such-page/").status_code == 404   # not swallowed by the dashboard's catch-all
assert "swagger" in c.get("/api/docs").text.lower()
assert c.get("/api/health").json() == {"ok": True}
"""


def test_mkdocs_site_is_served_at_docs(tmp_path):
    pytest.importorskip("mkdocs")
    subprocess.run([sys.executable, "-m", "mkdocs", "build", "-q"], cwd=ROOT, check=True)
    # A fresh interpreter: the app decides at import time whether site/ exists.
    env = {"DATABASE_URL": f"sqlite:///{tmp_path / 'd.db'}", "STEER_LLM": "off", "PATH": ""}
    r = subprocess.run([sys.executable, "-c", CHECK], cwd=ROOT / "server", env=env, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-2000:]
