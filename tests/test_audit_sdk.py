"""Regression tests for the SDK findings of AUDIT.md (2026-12-04): #2, #3, #4, #12, #14, #15, #19 and the small SDK
items (`__all__`, lr from 0, a failed probe's params)."""
import os
import subprocess
import sys
import types
from pathlib import Path

import numpy as np
import pytest
import torch

import steer
from steer import Param, integrations
from test_probe import probe, sent
from test_sdk import make_run


def events(run, kind):
    return [m for m in run.conn.outbox if m["type"] == "event" and m["kind"] == kind]


def offline(run):
    """Stop the connection thread so the outbox only changes when the test changes it."""
    run.conn.stopping.set()
    run.conn.join(5)
    return run.conn


# ---------- #2: a metric named `step` ----------

def test_a_metric_named_step_does_not_crash(monkeypatch):
    run, _ = make_run(model=None)
    monkeypatch.setattr(steer, "_run", run)
    steer.step(3, step=3.0, loss=1.0)  # what attach_wandb forwards for wandb.log({"step": s, "loss": l})
    assert {(p["step"], p["name"]) for p in run._points} == {(3, "step"), (3, "loss")}
    run.finish("finished")


# ---------- #3: numpy / tensor step numbers ----------

class FakeWS:
    """Records what _pump sends; stops _pump at its first recv. on_send(i) runs during the i-th send."""

    def __init__(self, conn, on_send=None):
        self.conn, self.on_send, self.sent = conn, on_send, []

    def send(self, data):
        if self.on_send:
            self.on_send(len(self.sent))
        self.sent.append(data)

    def recv(self, timeout):
        self.conn.stopping.set()
        raise TimeoutError


@pytest.mark.parametrize("kind", [np.int64, lambda i: torch.tensor(i)])
def test_numpy_and_tensor_steps_are_sent_as_plain_ints(kind):
    run, _ = make_run(model=None)
    conn = offline(run)
    for i in range(3):
        run.step(kind(i), {"loss": 1.0})
    run.flush_metrics()
    assert type(run.step_num) is int
    ws = FakeWS(conn)
    conn._pump(ws)
    assert len(ws.sent) == 1 and not conn.outbox


def test_a_message_that_isnt_json_is_dropped_not_retried_forever():
    run, _ = make_run(model=None)
    conn = offline(run)
    conn.send({"type": "event", "step": np.int64(1)})  # TypeError in json.dumps
    conn.send({"type": "event", "step": 2})
    ws = FakeWS(conn)
    conn._pump(ws)  # used to raise, which run() treats as a disconnect, then resend the same message forever
    assert ws.sent == ['{"type": "event", "step": 2}'] and not conn.outbox


# ---------- #4: a failed guardrail checkpoint ----------

def test_guardrail_still_pauses_when_the_checkpoint_fails(tmp_path, monkeypatch):
    run, _ = make_run(checkpoint_dir=str(tmp_path))
    offline(run).connected.set()
    monkeypatch.setattr(torch, "save", lambda *a, **k: (_ for _ in ()).throw(OSError("No space left on device")))
    run._check_loss(float("nan"))  # what step() runs; step() itself would then wait for a resume
    assert run.paused
    [ev] = events(run, "guardrail")
    assert ev["data"]["checkpoint"] is None and "paused" in ev["message"]
    run.finish("finished")


def test_checkpoint_creates_the_folder_a_slash_in_the_run_name_needs(tmp_path):
    run, _ = make_run(checkpoint_dir=str(tmp_path), run_name="sweep/a")
    path = run.checkpoint()
    assert path.exists() and path.parent == tmp_path / "sweep"
    run.finish("finished")


# ---------- #12: the offline buffer ----------

def metrics_msg(i, n=10):
    return {"type": "metrics", "step": i, "points": [{"step": i, "name": "loss", "value": 1.0}] * n}


def test_offline_buffer_caps_metric_points_and_keeps_control_messages(monkeypatch):
    monkeypatch.setattr(steer, "MAX_BUFFERED_POINTS", 100)
    run, _ = make_run(model=None)
    conn = offline(run)
    conn.send({"type": "change_applied", "name": "lr"})
    for i in range(50):
        conn.send(metrics_msg(i))
    conn.send({"type": "probe_result", "probe_id": 1})
    assert sum(len(m.get("points", ())) for m in conn.outbox) == conn._points <= 100
    kinds = [m["type"] for m in conn.outbox]
    assert kinds[0] == "change_applied" and kinds[-1] == "probe_result"
    assert [m["step"] for m in conn.outbox if m["type"] == "metrics"] == list(range(40, 50))  # the newest kept


def test_offline_buffer_caps_messages_dropping_metrics_before_control(monkeypatch):
    monkeypatch.setattr(steer, "MAX_BUFFERED_MESSAGES", 5)
    run, _ = make_run(model=None)
    conn = offline(run)
    conn.send(metrics_msg(0, 1))
    for i in range(5):
        conn.send({"type": "event", "step": i})
    assert [m["type"] for m in conn.outbox] == ["event"] * 5
    conn.send({"type": "event", "step": 5})
    assert [m["step"] for m in conn.outbox] == [1, 2, 3, 4, 5]


def test_pump_never_drops_an_unsent_message_when_the_buffer_evicts_during_a_send(monkeypatch):
    """While _pump sends the front message, the training thread fills the buffer and evicts that very message.
    _pump must not then popleft() the next message, which was never sent."""
    monkeypatch.setattr(steer, "MAX_BUFFERED_POINTS", 10)
    run, _ = make_run(model=None)
    conn = offline(run)
    conn.send(metrics_msg(0))
    conn.send({"type": "change_applied", "name": "lr"})
    ws = FakeWS(conn, on_send=lambda i: i == 0 and conn.send(metrics_msg(1)))  # evicts metrics 0
    conn._pump(ws)
    assert [m.split(",")[0] for m in ws.sent] == ['{"type": "metrics"', '{"type": "change_applied"',
                                                   '{"type": "metrics"']
    assert not conn.outbox and conn._points == 0


# ---------- #14: negative losses ----------

def test_negative_losses_never_trip_the_spike_guardrail_but_nan_still_does():
    run, _ = make_run(model=None)
    rng = np.random.default_rng(0)
    for i in range(200):
        run.step(i, {"loss": -0.1 + 0.1 * rng.standard_normal()})
    assert not events(run, "guardrail")
    run.step(200, {"loss": float("nan")})
    assert len(events(run, "guardrail")) == 1
    run.finish("finished")


# ---------- #15: checkpoint file names ----------

def test_checkpoint_names_differ_across_processes_and_runs(tmp_path):
    run, _ = make_run(checkpoint_dir=str(tmp_path))
    offline(run)
    assert run.checkpoint().name == f"t-pid{os.getpid()}-step0.pt"  # offline: the pid
    run.conn.run_id = 42
    path = run.checkpoint()
    assert path.name == "t-run42-step0.pt"
    assert str(path) in run._saved  # a restart from it is still allowed
    run.finish("finished")


# ---------- #19: Hugging Face callback ----------

def hf_callback(monkeypatch):
    """The real class, built on a stand-in TrainerCallback base (transformers isn't installed in the test venv)."""
    try:
        import transformers  # noqa: F401
    except ImportError:
        monkeypatch.setitem(sys.modules, "transformers", types.SimpleNamespace(TrainerCallback=object))
    return integrations._hf_callback()


def test_hf_callback_one_step_per_optimizer_step_with_the_logged_loss(monkeypatch):
    calls = []
    monkeypatch.setattr(steer, "step", lambda s, /, **m: calls.append((s, m)))
    cb = hf_callback(monkeypatch)()
    state = types.SimpleNamespace(global_step=0)
    for _ in range(4):  # the Trainer's order: on_step_end, then on_log on logging steps (here every 2nd)
        state.global_step += 1
        cb.on_step_end(None, state, None)
        if state.global_step % 2 == 0:
            cb.on_log(None, state, None, logs={"loss": 0.5, "epoch": 0.1, "train_runtime": 3.0})
    cb.on_train_end(None, state, None)
    assert calls == [(1, {}), (2, {}), (3, {"loss": 0.5, "epoch": 0.1}), (4, {}), (4, {"loss": 0.5, "epoch": 0.1})]


# ---------- small items ----------

def test_star_import_works_without_lightning_or_transformers():
    code = ("import sys; sys.modules['lightning'] = sys.modules['transformers'] = None; "  # as if not installed
            "from steer import *; assert init and step and attach_wandb")
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr[-800:]


def test_lr_from_zero_survives_the_scheduler():
    model = torch.nn.Linear(2, 1)
    opt = torch.optim.SGD(model.parameters(), lr=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 1.0)
    run, _ = make_run(model=model, optimizer=opt, scheduler=sched)
    run.params["lr"] = Param("lr", 0.0)
    run.conn.commands.put({"type": "set_param", "name": "lr", "value": 0.01})
    run.step(0, {})
    sched.step()  # used to put lr back to 0: base_lrs/initial_lr stayed 0
    assert opt.param_groups[0]["lr"] == pytest.approx(0.01)
    assert opt.param_groups[0]["initial_lr"] == pytest.approx(0.01) and sched.base_lrs == pytest.approx([0.01])
    run.finish("finished")


def test_failed_probe_puts_the_params_back_and_tells_the_server(monkeypatch):
    run, opt = make_run()
    offline(run).connected.set()
    run.params["lr"] = Param("lr", 0.1, max=1.0)
    run.step(0, {"loss": 1.0})
    restore, calls = run._restore, []

    def failing_restore(snap):
        calls.append(1)
        if len(calls) == 2:  # the second branch's rewind
            raise RuntimeError("boom")
        restore(snap)

    monkeypatch.setattr(run, "_restore", failing_restore)
    run._handle(probe(variants=[{"lr": 0.5}, {"lr": 0.01}], steps=2))
    for i in range(1, 3):
        run.step(i, {"loss": 1.0})
    assert run._probe is None and "boom" in sent(run, "probe_result")[0]["error"]
    assert run.params["lr"].value == 0.1 and opt.param_groups[0]["lr"] == pytest.approx(0.1)
    assert sent(run, "hello")[-1]["params"]["lr"]["value"] == 0.1
    run.finish("finished")


# ---------- small item: DDP broadcasts pickled commands only when there are some ----------

def ddp_sync_worker(rank, init_file, out_path):
    import json
    import threading
    import time

    import torch.distributed as dist

    dist.init_process_group("gloo", init_method=f"file://{init_file}", rank=rank, world_size=2)
    real, calls = dist.broadcast_object_list, []
    dist.broadcast_object_list = lambda *a, **k: (calls.append(1), real(*a, **k))[1]
    steer.init(api_key="sk_x", server="http://127.0.0.1:9", run_name="ddp-sync", checkpoint_dir=str(out_path) + "ck")
    x = steer.param("x", 1.0)
    run, held = steer._run, {}

    def resume_later():
        time.sleep(0.6)
        run.conn.commands.put({"type": "resume"})

    for i in range(30):
        if rank == 0 and i == 10:  # a dashboard command and a pause: the pickled path
            run.conn.commands.put({"type": "set_param", "name": "x", "value": 5.0})
            run.conn.commands.put({"type": "pause"})
            threading.Thread(target=resume_later).start()
        if rank == 0 and i == 20:  # a guardrail-style pause on rank 0 only: no command, just the flag
            run.paused = True
            threading.Thread(target=resume_later).start()
        t = time.monotonic()
        steer.step(i, loss=1.0)
        held[i] = time.monotonic() - t
        if i == 9:
            quiet = len(calls)
    out = {"quiet": quiet, "calls": len(calls), "x": x.value, "held10": held[10], "held20": held[20]}
    steer.finish()
    dist.destroy_process_group()
    Path(f"{out_path}{rank}.json").write_text(json.dumps(out))


def test_ddp_quiet_steps_skip_the_object_broadcast_but_commands_and_pauses_reach_every_rank(tmp_path):
    import json
    import multiprocessing as mp

    ctx = mp.get_context("spawn")
    args = (str(tmp_path / "init"), str(tmp_path / "out"))
    procs = [ctx.Process(target=ddp_sync_worker, args=(r, *args)) for r in (0, 1)]
    for p in procs:
        p.start()
    try:
        for p in procs:
            p.join(60)
            assert p.exitcode == 0  # None: the ranks fell out of step and hung
    finally:
        for p in procs:
            p.kill()
    for r in (0, 1):
        out = json.loads((tmp_path / f"out{r}.json").read_text())
        assert out["quiet"] == 0  # 10 steps with nothing pending: no pickled broadcast at all
        assert out["x"] == 5.0  # the command reached rank 1 too
        assert out["held10"] > 0.4 and out["held20"] > 0.4  # both pauses held every rank
        assert out["calls"] == 3  # set_param+pause, then each resume


# ---------- small item: Lightning sends per-step values that genuinely repeat ----------

def test_lightning_sends_a_repeated_step_value_every_step(monkeypatch):
    pytest.importorskip("lightning")
    import lightning.pytorch as pl
    from test_integrations import lightning_fit

    calls = []
    monkeypatch.setattr(steer, "step", lambda step, **m: calls.append((step, m)))
    monkeypatch.setattr(integrations, "_bind", lambda *a: False)

    class Tiny(pl.LightningModule):
        def __init__(self):
            super().__init__()
            self.lin = torch.nn.Linear(4, 1)

        def training_step(self, batch, _):
            self.log("train_acc", 1.0)  # the same value every step
            self.log("lr", 0.25)  # a constant lr
            self.log("epoch_acc", 0.5, on_step=False, on_epoch=True)  # an epoch-level value, kept afterwards
            return self.lin(batch[0]).pow(2).mean()

        def configure_optimizers(self):
            return torch.optim.SGD(self.parameters(), lr=0.1)

    lightning_fit(Tiny(), [integrations.SteerCallback()], 12)  # 8 batches an epoch
    assert [s for s, m in calls if m.get("train_acc") == 1.0 and m.get("lr") == 0.25] == list(range(1, 13))
    assert [s for s, m in calls if "epoch_acc" in m] == [9]  # once, on the first step after the epoch ends
