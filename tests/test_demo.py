"""Try-a-demo: POST /api/demo starts a real training process in the caller's own Demo project."""
import os
import subprocess
import sys

import httpx
import pytest

from conftest import signup
from steer_server import demo
from test_sdk import live_server, wait_for  # noqa: F401  (live_server is a fixture)


@pytest.fixture(autouse=True)
def stop_demos():
    yield
    for proc in list(demo._demos.values()):
        proc.terminate()
    wait_for(lambda: not demo._demos)


def test_demo_needs_login(client):
    assert client.post("/api/demo").status_code == 401


def test_demo_reuses_own_demo_project_and_revokes_its_key(client, monkeypatch):
    monkeypatch.setattr(demo, "CMD", [sys.executable, "-c", "pass"])
    # someone else's project named Demo, where this user is only a viewer, is never used
    other = signup(client, "other")
    theirs = client.post("/api/projects", json={"name": "Demo"}).json()["id"]
    me = signup(client, "me")
    client.post("/api/auth/login", json={"email": other, "password": "password123"})
    client.post(f"/api/projects/{theirs}/members", json={"email": me, "role": "viewer"})
    client.post("/api/auth/login", json={"email": me, "password": "password123"})

    r = client.post("/api/demo")
    assert r.status_code == 201, r.text
    pid = r.json()["project_id"]
    assert pid != theirs
    wait_for(lambda: not demo._demos)  # the process exited
    keys = client.get(f"/api/projects/{pid}/keys").json()
    assert len(keys) == 1 and keys[0]["revoked_at"]

    assert client.post("/api/demo").json()["project_id"] == pid  # reused, not a second Demo
    wait_for(lambda: not demo._demos)
    assert [p["name"] for p in client.get("/api/projects").json()].count("Demo") == 2  # mine + theirs
    assert all(k["revoked_at"] for k in client.get(f"/api/projects/{pid}/keys").json())


def test_one_live_demo_per_user(client, monkeypatch):
    monkeypatch.setattr(demo, "CMD", [sys.executable, "-c", "import time; time.sleep(30)"])
    signup(client, "a")
    assert client.post("/api/demo").status_code == 201
    r = client.post("/api/demo")
    assert r.status_code == 409 and r.json()["detail"] == "A demo run is already running"
    signup(client, "b")  # another user still gets their own
    assert client.post("/api/demo").status_code == 201


def test_demo_run_trips_the_guardrail_and_recovers_after_an_lr_fix(live_server):
    """The real thing: a real server, the real demo process and SDK, the dashboard's REST routes."""
    web = httpx.Client(base_url=live_server)
    web.post("/api/auth/signup", json={"email": "demo-e2e@example.com", "password": "password123"})
    pid = web.post("/api/demo").json()["project_id"]
    run = wait_for(lambda: (r := web.get(f"/api/projects/{pid}/runs").json()) and r[0]["live"] and r[0], timeout=30)
    assert run["name"] == "demo: learning rate too high"
    assert run["model_family"] == "Quadratic"  # model= is passed, so probes (Experiments) can rewind it

    def journal(kind):
        return [j for j in web.get(f"/api/runs/{run['id']}/journal").json() if j["kind"] == kind]

    trip = wait_for(lambda: journal("guardrail"), timeout=60)[0]
    assert 150 < trip["step"] < 260 and "spiked" in trip["message"]

    assert web.post(f"/api/runs/{run['id']}/commands", json={"type": "set_param", "name": "lr", "value": 0.1}).status_code == 202
    assert web.post(f"/api/runs/{run['id']}/commands", json={"type": "resume"}).status_code == 202

    def recovered():
        loss = web.get(f"/api/runs/{run['id']}/metrics").json()["loss"]
        after = [v for s, v in loss if s > trip["step"] + 40]
        return after and max(after[-10:]) < 1.1
    wait_for(recovered, timeout=30)


def test_demo_run_can_be_probed_without_torch():
    """The demo is pure Python and the server may have no torch: a probe must still race and rewind it."""
    script = """
import subprocess
import sys
sys.modules["torch"] = None  # import torch raises: no torch installed
from steer import Param, _Run
from steer_server.demo import GradientDescent, Quadratic
model = Quadratic()
run = _Run(api_key="sk_x", server="http://127.0.0.1:9", run_name="t", model=model, optimizer=GradientDescent(),
           scheduler=None, guardrails=True, spike_factor=3.0, checkpoint_dir="unused")
lr = run.params["lr"] = Param("lr", 1.0, max=2.0)
def train(i):
    model.x = [x - lr.value * (2 * x + model.rng.gauss(0, 1e-4)) for x in model.x]
    run.step(i, {"loss": sum(x * x for x in model.x)})
for i in range(3):
    train(i)
before = model.state_dict()
run._handle({"type": "probe", "probe_id": 1, "steps": 4, "variants": [{"lr": 0.9}, {"lr": 0.1}]})
for i in range(3, 11):
    train(i)
result = [m for m in run.conn.outbox if m["type"] == "probe_result"][0]
assert "error" not in result, result
assert len(result["branches"]) == 2 and lr.value == 1.0
assert model.state_dict() == before  # rewound
run.finish("finished")
"""
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(demo.ROOT / "sdk"), str(demo.ROOT / "server")])}
    r = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=60, env=env)
    assert r.returncode == 0, r.stderr
