"""F6 end to end: the real SDK in a training thread, a real server, and the dashboard's REST restart route."""
import threading
import time

import httpx
import pytest
import torch

import steer
from test_sdk import live_server, wait_for  # noqa: F401  (live_server is a fixture)


def _journal(web, run_id, kind):
    return [j for j in web.get(f"/api/runs/{run_id}/journal").json() if j["kind"] == kind]


def test_restart_a_live_run_fresh_then_from_a_checkpoint(live_server, tmp_path):
    web = httpx.Client(base_url=live_server)
    web.post("/api/auth/signup", json={"email": "f6@example.com", "password": "password123"})
    pid = web.post("/api/projects", json={"name": "f6"}).json()["id"]
    key = web.post(f"/api/projects/{pid}/keys").json()["key"]

    torch.manual_seed(0)
    model = torch.nn.Linear(4, 1)
    opt = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9)
    steer.init(api_key=key, server=live_server, run_name="f6", model=model, optimizer=opt,
               checkpoint_dir=str(tmp_path))
    lr = steer.param("lr", 0.1, min=1e-6, max=1.0)
    stop, seen = threading.Event(), []  # (attempt, user step, weights, optimizer state size) before each step

    def train():
        for attempt in steer.attempts():
            with attempt:
                step = 0
                while not stop.is_set():
                    seen.append((attempt.number, step, model.weight.detach().clone(), len(opt.state)))
                    x = torch.randn(8, 4)
                    loss = model(x).pow(2).mean()
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
                    steer.step(step, loss=loss.item())
                    step += 1
                    time.sleep(0.005)

    trainer = threading.Thread(target=train)
    trainer.start()
    try:
        run = wait_for(lambda: (r := web.get(f"/api/projects/{pid}/runs").json()) and r[0]["live"] and r[0])
        rid = run["id"]
        wait_for(lambda: web.get(f"/api/runs/{rid}").json().get("restartable"))

        # a checkpoint to come back to later
        assert web.post(f"/api/runs/{rid}/commands", json={"type": "checkpoint"}).status_code == 202
        ckpt = wait_for(lambda: _journal(web, rid, "checkpoint"))[0]["data"]["path"]

        # 422s: unknown param, unknown checkpoint
        assert web.post(f"/api/runs/{rid}/restart", json={"source": "fresh", "params": {"nope": 1}}).status_code == 422
        assert web.post(f"/api/runs/{rid}/restart", json={"source": "/etc/passwd"}).status_code == 422

        wait_for(lambda: len(seen) > 50)
        before = seen[-1][2]
        r = web.post(f"/api/runs/{rid}/restart", json={"source": "fresh", "params": {"lr": 0.01}})
        assert r.status_code == 202, r.text
        a2 = wait_for(lambda: _journal(web, rid, "attempt"))[0]["data"]
        assert a2["number"] == 2 and a2["source"] == "fresh" and a2["param_changes"]["lr"][1] == 0.01
        first2 = wait_for(lambda: next((s for s in seen if s[0] == 2), None))
        assert first2[1] == 0  # the user's loop starts over at step 0
        assert not torch.equal(first2[2], before)  # fresh random weights
        assert lr.value == 0.01 and opt.param_groups[0]["lr"] == pytest.approx(0.01)
        assert first2[3] == 0  # optimizer state reset by default
        assert _journal(web, rid, "restart")  # the server's audit entry
        change = wait_for(lambda: [c for c in web.get(f"/api/runs/{rid}/changes").json() if c["new_value"] == 0.01])[0]
        assert change["step"] == a2["start_step"]

        # stored steps keep counting up: attempt 2's metrics sit at or after start_step
        wait_for(lambda: max(p[0] for p in web.get(f"/api/runs/{rid}/metrics").json()["loss"]) > a2["start_step"] + 5)

        # attempt 3 from the checkpoint taken in attempt 1: weights restored exactly
        saved = torch.load(ckpt, weights_only=False)["model"]["weight"]
        r = web.post(f"/api/runs/{rid}/restart", json={"source": ckpt, "reset_optimizer": False})
        assert r.status_code == 202, r.text
        a3 = wait_for(lambda: [j for j in _journal(web, rid, "attempt") if j["data"]["number"] == 3])[0]["data"]
        assert a3["source"] == ckpt and a3["start_step"] > a2["start_step"]
        first3 = wait_for(lambda: next((s for s in seen if s[0] == 3), None))
        assert first3[1] == 0 and torch.equal(first3[2], saved)
        assert first3[3] > 0  # reset_optimizer=False keeps (here: restores) the momentum state
        assert web.get(f"/api/runs/{rid}").json()["status"] == "running"
    finally:
        stop.set()
        trainer.join(10)
        steer.finish()
    assert wait_for(lambda: web.get(f"/api/runs/{rid}").json()["status"] == "finished")
    assert not web.get(f"/api/runs/{rid}").json().get("restartable")  # never offered on an ended run


def test_viewer_cannot_restart_and_script_without_attempts_is_not_restartable(live_server):
    web = httpx.Client(base_url=live_server)
    web.post("/api/auth/signup", json={"email": "f6b@example.com", "password": "password123"})
    pid = web.post("/api/projects", json={"name": "f6b"}).json()["id"]
    key = web.post(f"/api/projects/{pid}/keys").json()["key"]
    viewer = httpx.Client(base_url=live_server)
    viewer.post("/api/auth/signup", json={"email": "f6v@example.com", "password": "password123"})
    web.post(f"/api/projects/{pid}/members", json={"email": "f6v@example.com", "role": "viewer"})

    steer.init(api_key=key, server=live_server, run_name="plain", model=torch.nn.Linear(2, 1))
    try:
        for i in range(3):
            steer.step(i, loss=1.0)
        run = wait_for(lambda: (r := web.get(f"/api/projects/{pid}/runs").json()) and r[0]["live"] and r[0])
        assert web.get(f"/api/runs/{run['id']}").json().get("restartable") is False
        assert web.post(f"/api/runs/{run['id']}/restart", json={"source": "fresh"}).status_code == 409
        assert viewer.post(f"/api/runs/{run['id']}/restart", json={"source": "fresh"}).status_code == 403
    finally:
        steer.finish()
