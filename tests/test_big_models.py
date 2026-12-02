"""F8 (probe snapshots on CPU or disk) and F9 (DDP: rank 0 talks to Steer, every rank applies its commands)."""
import multiprocessing as mp
import os
import socket
import time
from pathlib import Path

import httpx
import pytest
import torch

import steer
from steer import Param
from test_probe import probe, same, sent
from test_sdk import live_server, make_run, wait_for  # noqa: F401  (live_server is a fixture)


# ---------- F8: probe snapshots ----------

def adam_run(mode):
    torch.manual_seed(0)
    model = torch.nn.Sequential(torch.nn.Linear(3, 4), torch.nn.BatchNorm1d(4), torch.nn.Linear(4, 1))
    opt = torch.optim.Adam(model.parameters(), lr=0.01)  # per-param exp_avg, exp_avg_sq and step tensors
    sched = torch.optim.lr_scheduler.StepLR(opt, step_size=2, gamma=0.5)
    run, _ = make_run(model=model, optimizer=opt, scheduler=sched, probe_snapshot=mode)
    run.params["lr"] = Param("lr", 0.01, max=1.0)

    def train(i):
        loss = model(torch.rand(8, 3)).pow(2).mean()  # torch.rand: the RNG must be rewound too
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        run.step(i, {"loss": loss.item()})

    return run, model, opt, sched, train


def state(model, opt, sched):
    return [{k: v.clone() for k, v in model.state_dict().items()}, _clone(opt.state_dict()), sched.state_dict(),
            torch.get_rng_state()]


def _clone(x):
    if isinstance(x, torch.Tensor):
        return x.clone()
    if isinstance(x, dict):
        return {k: _clone(v) for k, v in x.items()}
    if isinstance(x, list):
        return [_clone(v) for v in x]
    return x


def tensors(x):
    if isinstance(x, torch.Tensor):
        yield x
    elif isinstance(x, dict):
        for v in x.values():
            yield from tensors(v)
    elif isinstance(x, (list, tuple)):
        for v in x:
            yield from tensors(v)


@pytest.mark.parametrize("mode", ["cpu", "disk", "off"])
def test_probe_restores_bit_for_bit_from_snapshot(mode):
    run, model, opt, sched, train = adam_run(mode)
    for i in range(4):
        train(i)
    before = state(model, opt, sched)
    run._handle(probe(steps=3))
    if mode == "off":
        assert sent(run, "probe_result")[0]["error"].startswith("probes are off") and run._probe is None
    else:
        snap = run._probe["snap"]
        if mode == "cpu":
            assert all(t.device.type == "cpu" for t in tensors(snap))
            assert all(t.data_ptr() != s.data_ptr() for t, s in zip(tensors(snap["model"]), model.state_dict().values()))
        else:
            assert list(snap) == ["path"] and Path(snap["path"]).exists()
        for i in range(4, 10):
            train(i)  # both branches run and change the weights
        assert len(sent(run, "probe_result")[0]["branches"]) == 2 and run._probe is None
        if mode == "disk":
            assert not Path(snap["path"]).exists()
    after = state(model, opt, sched)
    assert all(torch.equal(a, b) for a, b in zip(tensors(before), tensors(after)))
    assert same(before, after)
    run.finish("finished")


def test_off_refuses_with_an_event_and_a_failed_probe_result():
    run, _ = make_run(probe_snapshot="off")
    run.params["lr"] = Param("lr", 0.1, max=1.0)
    run._handle(probe(probe_id=9))
    assert [m["probe_id"] for m in sent(run, "probe_result")] == [9]  # agents see a failed probe, not a hang
    ev = [m for m in sent(run, "event") if m["kind"] == "rejected"]
    assert len(ev) == 1 and "probes are off" in ev[0]["message"]
    assert not sent(run, "probe_started")
    with pytest.raises(ValueError, match="probe_snapshot"):
        make_run(probe_snapshot="gpu")


def test_disk_snapshot_is_deleted_when_the_probe_errors(monkeypatch):
    run, model, opt, sched, train = adam_run("disk")
    train(0)
    run._handle(probe(steps=2))
    path = Path(run._probe["snap"]["path"])
    assert path.exists()
    monkeypatch.setattr(model, "load_state_dict", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom")))
    train(1)
    train(2)  # end of branch 1: restoring for branch 2 fails
    result = sent(run, "probe_result")[0]
    assert "boom" in result["error"] and run._probe is None
    assert not path.exists()
    run.finish("finished")


def test_disk_snapshot_is_deleted_when_training_stops_mid_probe():
    run, model, opt, sched, train = adam_run("disk")
    train(0)
    before = state(model, opt, sched)
    run._handle(probe(steps=5))
    path = Path(run._probe["snap"]["path"])
    train(1)
    run.finish("crashed")  # e.g. the training loop raised
    assert not path.exists()
    assert same(before[:3], state(model, opt, sched)[:3])


def test_disk_snapshot_failure_refuses_the_probe_and_leaves_no_file(monkeypatch, tmp_path):
    run, model, opt, sched, train = adam_run("disk")
    monkeypatch.setattr(torch, "save", lambda *a, **k: (_ for _ in ()).throw(OSError("disk full")))
    monkeypatch.setattr("tempfile.tempdir", str(tmp_path))
    run._handle(probe())
    assert "disk full" in sent(run, "probe_result")[0]["error"] and run._probe is None
    assert list(tmp_path.iterdir()) == []
    run.finish("finished")


# ---------- F9: a real 2-process DDP run against a real Steer server ----------

def ddp_worker(rank, port, server, key, out_dir):
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    torch.distributed.init_process_group("gloo", rank=rank, world_size=2)
    torch.manual_seed(0)
    model = torch.nn.parallel.DistributedDataParallel(torch.nn.Linear(2, 1))
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    steer.init(api_key=key, server=server, run_name="ddp", model=model, optimizer=opt,
               checkpoint_dir=os.path.join(out_dir, f"ckpt{rank}"))
    steer.param("lr", 0.1, min=1e-6, max=1.0)
    stop = steer.param("stop", False)  # applied at the same step on every rank, so all ranks leave together
    with open(os.path.join(out_dir, f"rank{rank}.log"), "w", buffering=1) as log:
        i = 0
        while not stop.value and i < 5000:
            loss = model(torch.rand(4, 2)).pow(2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            steer.step(i, loss=loss.item())
            log.write(f"{i} {opt.param_groups[0]['lr']}\n")
            i += 1
            time.sleep(0.01)
    steer.finish()
    torch.distributed.destroy_process_group()


def read_log(path):
    if not path.exists():
        return []
    return [(int(s), float(lr)) for s, lr in (line.split() for line in path.read_text().splitlines() if line.strip())]


def test_ddp_two_ranks_share_one_run_and_apply_commands_at_the_same_step(live_server, tmp_path):
    web = httpx.Client(base_url=live_server)
    web.post("/api/auth/signup", json={"email": "ddp@example.com", "password": "password123"})  # logs in once
    pid = web.post("/api/projects", json={"name": "ddp"}).json()["id"]
    key = web.post(f"/api/projects/{pid}/keys").json()["key"]
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    ctx = mp.get_context("spawn")
    procs = [ctx.Process(target=ddp_worker, args=(r, port, live_server, key, str(tmp_path))) for r in (0, 1)]
    for p in procs:
        p.start()
    logs = [tmp_path / "rank0.log", tmp_path / "rank1.log"]
    last = lambda: [read_log(f)[-1][0] if read_log(f) else -1 for f in logs]
    try:
        run = wait_for(lambda: (r := web.get(f"/api/projects/{pid}/runs").json()) and r[0]["live"] and r[0], 30)
        rid = run["id"]
        wait_for(lambda: {p["name"] for p in web.get(f"/api/runs/{rid}").json()["params"]} == {"lr", "stop"})
        wait_for(lambda: min(last()) > 5, 30)

        assert web.post(f"/api/runs/{rid}/commands",
                        json={"type": "set_param", "name": "lr", "value": 0.01}).status_code == 202
        firsts = wait_for(lambda: all(any(lr == pytest.approx(0.01) for _, lr in read_log(f)) for f in logs)
                          and [next(s for s, lr in read_log(f) if lr == pytest.approx(0.01)) for f in logs])
        assert firsts[0] == firsts[1]  # same step on both ranks

        web.post(f"/api/runs/{rid}/commands", json={"type": "pause"})
        wait_for(lambda: web.get(f"/api/runs/{rid}").json()["status"] == "paused")
        time.sleep(0.3)  # let the steps already past the safe point finish
        frozen = last()
        time.sleep(1.0)
        assert last() == frozen and frozen[0] == frozen[1]  # both ranks held at the same step
        web.post(f"/api/runs/{rid}/commands", json={"type": "resume"})
        wait_for(lambda: all(a > b for a, b in zip(last(), frozen)))

        web.post(f"/api/runs/{rid}/commands", json={"type": "set_param", "name": "stop", "value": True})
        for p in procs:
            p.join(30)  # a deadlock fails here instead of hanging the suite
        assert [p.exitcode for p in procs] == [0, 0]
        assert last()[0] == last()[1] and last()[0] < 4999
        assert wait_for(lambda: web.get(f"/api/runs/{rid}").json()["status"] == "finished")
        assert len(web.get(f"/api/projects/{pid}/runs").json()) == 1  # rank 1 never opened a run
    finally:
        for p in procs:
            if p.is_alive():
                p.kill()
