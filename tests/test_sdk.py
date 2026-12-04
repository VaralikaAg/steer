import os
import socket
import threading
import time

import httpx
import pytest
import torch
import uvicorn

import steer
from steer import Param, _Run

OFFLINE = "http://127.0.0.1:9"  # nothing listens here


def make_run(**kw):
    model = torch.nn.Linear(2, 1)
    opt = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9)
    defaults = dict(api_key="sk_x", server=OFFLINE, run_name="t", model=model, optimizer=opt, scheduler=None,
                    guardrails=True, spike_factor=3.0, checkpoint_dir="unused")
    run = _Run(**(defaults | kw))
    return run, opt


def test_param_validation():
    p = Param("lr", 3e-4, min=1e-6, max=1e-2)
    assert p.validate(1e-3) == 1e-3
    with pytest.raises(Exception):
        p.validate(1.0)
    with pytest.raises(TypeError):
        Param("bad", [1, 2])
    assert p.schema == {"type": "number", "minimum": 1e-6, "maximum": 1e-2}


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
def test_unbounded_float_param_rejects_nan_and_inf(bad):
    with pytest.raises(Exception):  # it would poison the weights
        Param("wd", 0.1).validate(bad)


def test_dashboard_url():
    run, _ = make_run(server="https://steer.example.com/")
    run.conn.run_id = 7
    assert run.conn.dashboard_url() == "https://steer.example.com/#/runs/7"
    run, _ = make_run(server="http://localhost:8000")
    run.conn.run_id = 3
    assert run.conn.dashboard_url() == "http://localhost:8000/#/runs/3"


def test_overrides_replace_defaults_and_reach_the_optimizer(monkeypatch):
    run, opt = make_run()
    monkeypatch.setattr(steer, "_run", run)
    monkeypatch.setenv("STEER_OVERRIDES", '{"lr": 0.01, "momentum": 0.5, "typo": 1}')
    assert steer.param("lr", 0.1, min=1e-6, max=1.0).value == 0.01
    assert steer.param("momentum", 0.9, min=0.0, max=1.0).value == 0.5
    assert steer.param("untouched", 3).value == 3
    assert opt.param_groups[0]["lr"] == pytest.approx(0.01) and opt.param_groups[0]["momentum"] == 0.5
    steer.step(0, loss=1.0)  # warns about "typo" instead of ignoring it silently
    assert run.overrides_checked

    monkeypatch.setenv("STEER_OVERRIDES", '{"lr": 5.0}')
    with pytest.raises(ValueError, match="bad value for 'lr'"):
        steer.param("lr", 0.1, min=1e-6, max=1.0)
    monkeypatch.setenv("STEER_OVERRIDES", "{lr: 0.01}")
    with pytest.raises(ValueError, match="not valid JSON"):
        steer.param("lr", 0.1)
    monkeypatch.delenv("STEER_OVERRIDES")
    assert steer.param("lr", 0.1).value == 0.1


def test_lr_change_rescales_scheduler_and_survives_its_step():
    model = torch.nn.Linear(2, 1)
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 10))  # warmup
    run, _ = make_run(model=model, optimizer=opt, scheduler=sched)
    run.params["lr"] = Param("lr", 0.1)
    run.conn.commands.put({"type": "set_param", "name": "lr", "value": 0.01})
    run.step(0, {})
    assert sched.base_lrs == pytest.approx([0.01])
    sched.step()  # a naive `g["lr"] = new` would be overwritten here
    assert opt.param_groups[0]["lr"] == pytest.approx(0.01 * 2 / 10)
    run.finish("finished")


def test_lr_change_survives_one_cycle():
    model = torch.nn.Linear(2, 1)
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=0.1, total_steps=100)
    run, _ = make_run(model=model, optimizer=opt, scheduler=sched)
    run.params["lr"] = Param("lr", 0.1)
    run.conn.commands.put({"type": "set_param", "name": "lr", "value": 0.01})
    run.step(0, {})
    opt.step()
    sched.step()
    ref = torch.optim.SGD(torch.nn.Linear(2, 1).parameters(), lr=0.1)
    ref_sched = torch.optim.lr_scheduler.OneCycleLR(ref, max_lr=0.1, total_steps=100)
    ref.step()
    ref_sched.step()
    assert opt.param_groups[0]["lr"] == pytest.approx(ref.param_groups[0]["lr"] / 10)


def test_rejects_invalid_value_and_sets_other_optimizer_defaults():
    run, opt = make_run()
    run.params["momentum"] = Param("momentum", 0.9, min=0, max=1)
    run.conn.commands.put({"type": "set_param", "name": "momentum", "value": 5})
    run.conn.commands.put({"type": "set_param", "name": "momentum", "value": 0.5})
    run.step(0, {})
    sent = list(run.conn.outbox)
    assert [m.get("kind", m["type"]) for m in sent] == ["rejected", "change_applied"]
    assert opt.param_groups[0]["momentum"] == 0.5
    run.finish("finished")


def test_guardrail_checkpoints_on_nan_and_does_not_pause_when_offline(tmp_path):
    run, _ = make_run(checkpoint_dir=str(tmp_path))
    for i in range(25):
        run.step(i, {"loss": 1.0})
    run.step(25, {"loss": float("nan")})
    assert not run.paused
    assert [f.name for f in tmp_path.glob("t-*-step25.pt")] == [f"t-pid{os.getpid()}-step25.pt"]
    events = [m for m in run.conn.outbox if m["type"] == "event"]
    assert events[-1]["kind"] == "guardrail" and "not paused" in events[-1]["message"]
    run.step(26, {"loss": 50.0})  # window was reset, so this isn't judged against the old baseline
    assert sum(m.get("kind") == "guardrail" for m in run.conn.outbox) == 1
    run.finish("finished")


def test_spike_detection():
    run, _ = make_run(model=None)
    for i in range(20):
        run.step(i, {"loss": 1.0})
    run.step(20, {"loss": 10.0})
    assert any(m.get("kind") == "guardrail" and "spiked" in m["message"] for m in run.conn.outbox)
    run.finish("finished")


def test_small_loss_noise_is_not_a_spike():
    run, _ = make_run(model=None)
    tripped = lambda: any(m.get("kind") == "guardrail" for m in run.conn.outbox)
    for i in range(20):
        run.step(i, {"loss": 2.3})
    for i in range(20, 80):
        run.step(i, {"loss": 0.07})
    run.step(80, {"loss": 0.23})  # one hard batch late in training (the MNIST false alarm)
    assert not tripped() and not run.paused
    run.step(81, {"loss": 2.0})  # a real blow-up, back near the starting loss
    assert tripped()
    run.finish("finished")


def test_probe_divergence_ignores_one_noisy_last_batch():
    from steer import _branch_result
    assert not _branch_result({}, [(i, 0.05) for i in range(99)] + [(99, 0.3)])["diverged"]
    assert _branch_result({}, [(i, 0.05 + i * 0.01) for i in range(100)])["diverged"]


def test_param_change_rebaselines_spike_check():
    run, _ = make_run(model=None)
    run.params["w_mse"] = Param("w_mse", 0.0, min=0, max=10)
    for i in range(20):
        if i == 19:  # applied at the end of step 19, so step 20's loss includes the new term
            run.conn.commands.put({"type": "set_param", "name": "w_mse", "value": 0.5})
        run.step(i, {"loss": 1.0})
    run.step(20, {"loss": 10.0})  # the new loss term raised the level on purpose
    assert not any(m.get("kind") == "guardrail" for m in run.conn.outbox)
    run.finish("finished")


def test_backend_down_does_not_block_training():
    t = time.monotonic()
    steer.init(api_key="sk_x", server=OFFLINE)
    lr = steer.param("lr", 0.1)
    for i in range(200):
        steer.step(i, loss=1.0 / (i + 1))
    steer.finish()
    assert lr.value == 0.1 and time.monotonic() - t < 7  # finish() joins the thread for at most 5 s


# ---------- end to end: real server, real SDK ----------

@pytest.fixture
def live_server():
    from steer_server.main import app

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    while not server.started:
        time.sleep(0.05)
    yield f"http://127.0.0.1:{port}"
    server.should_exit = True
    thread.join(5)


def wait_for(fn, timeout=10):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if v := fn():
            return v
        time.sleep(0.1)
    raise AssertionError("timed out")


def test_end_to_end_change_lr_and_pause(live_server):
    web = httpx.Client(base_url=live_server)
    web.post("/api/auth/signup", json={"email": "e2e@example.com", "password": "password123"})
    pid = web.post("/api/projects", json={"name": "e2e"}).json()["id"]
    key = web.post(f"/api/projects/{pid}/keys").json()["key"]

    model = torch.nn.Linear(2, 1)
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    steer.init(api_key=key, server=live_server, run_name="e2e", model=model, optimizer=opt)
    lr = steer.param("lr", 0.1, min=1e-6, max=1.0)
    stop, steps = threading.Event(), [0]

    def train():
        while not stop.is_set():
            steer.step(steps[0], loss=1.0)
            steps[0] += 1
            time.sleep(0.01)

    trainer = threading.Thread(target=train)
    trainer.start()
    try:
        run = wait_for(lambda: (r := web.get(f"/api/projects/{pid}/runs").json()) and r[0]["live"] and r[0])
        assert web.post(f"/api/runs/{run['id']}/commands",
                        json={"type": "set_param", "name": "lr", "value": 0.01}).status_code == 202
        wait_for(lambda: lr.value == 0.01)
        assert opt.param_groups[0]["lr"] == pytest.approx(0.01)
        change = wait_for(lambda: web.get(f"/api/runs/{run['id']}/changes").json())[0]
        assert change["author"] == "e2e@example.com" and change["new_value"] == 0.01

        web.post(f"/api/runs/{run['id']}/commands", json={"type": "pause"})
        wait_for(lambda: web.get(f"/api/runs/{run['id']}").json()["status"] == "paused")
        frozen = steps[0]
        time.sleep(0.5)
        assert steps[0] == frozen  # training is held at the safe point
        web.post(f"/api/runs/{run['id']}/commands", json={"type": "resume"})
        wait_for(lambda: steps[0] > frozen)
        wait_for(lambda: web.get(f"/api/runs/{run['id']}/metrics").json().get("loss"))
    finally:
        stop.set()
        trainer.join(5)
        steer.finish()
    assert wait_for(lambda: web.get(f"/api/runs/{run['id']}").json()["status"] == "finished")


def test_param_registered_during_the_handshake_still_reaches_the_server(live_server, monkeypatch):
    """param() right after init() can land after the hello snapshot but before `connected` is set."""
    web = httpx.Client(base_url=live_server)
    web.post("/api/auth/signup", json={"email": "race@example.com", "password": "password123"})
    pid = web.post("/api/projects", json={"name": "race"}).json()["id"]
    key = web.post(f"/api/projects/{pid}/keys").json()["key"]
    original, raced = _Run.hello, threading.Event()

    def hello(self, run_id):
        msg = original(self, run_id)
        if not raced.is_set():  # first handshake: register a param in exactly that window
            raced.set()
            wait_for(lambda: steer._run is self)
            steer.param("lr", 0.1)
        return msg

    monkeypatch.setattr(_Run, "hello", hello)
    steer.init(api_key=key, server=live_server, run_name="race", model=torch.nn.Linear(2, 1))
    try:
        run = wait_for(lambda: (r := web.get(f"/api/projects/{pid}/runs").json()) and r[0]["live"] and r[0])
        wait_for(lambda: [p["name"] for p in web.get(f"/api/runs/{run['id']}").json()["params"]] == ["lr"], timeout=5)
    finally:
        steer.finish()
