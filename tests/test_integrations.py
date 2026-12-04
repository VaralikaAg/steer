"""F4/F5: W&B listener, Lightning and HF callbacks, against the real libraries and a real local Steer server."""
import threading
import time

import httpx
import numpy as np
import pytest
import torch

import steer
from steer import integrations
from test_sdk import OFFLINE, live_server, wait_for  # noqa: F401 (live_server is a fixture)

_n = 0


@pytest.fixture(autouse=True)
def no_leftover_run():
    yield
    steer.finish()  # never leak the module-global run into other tests


@pytest.fixture
def account(live_server):  # noqa: F811
    """A logged-in web client (one login) plus a project and an SDK key: (web, project_id, key)."""
    global _n
    _n += 1
    web = httpx.Client(base_url=live_server)
    assert web.post("/api/auth/signup", json={"email": f"integ{_n}@example.com", "password": "password123"}).is_success
    pid = web.post("/api/projects", json={"name": "integ"}).json()["id"]
    return web, pid, web.post(f"/api/projects/{pid}/keys").json()["key"]


def live_run(web, pid):
    return wait_for(lambda: (r := web.get(f"/api/projects/{pid}/runs").json()) and r[0]["live"] and r[0])


def set_lr(web, run_id, value):
    r = web.post(f"/api/runs/{run_id}/commands", json={"type": "set_param", "name": "lr", "value": value})
    assert r.status_code == 202


def change_lr_when_live(web, pid, value):
    """In the background: wait for the run to go live, then send an lr change from the 'dashboard'."""
    out = {}

    def go():
        out["run"] = live_run(web, pid)
        set_lr(web, out["run"]["id"], value)

    t = threading.Thread(target=go, daemon=True)
    t.start()
    return out


# ---------- W&B ----------

@pytest.fixture
def wandb_run(tmp_path, monkeypatch):
    import wandb

    for k, v in {"WANDB_MODE": "offline", "WANDB_DIR": str(tmp_path), "WANDB_SILENT": "true"}.items():
        monkeypatch.setenv(k, v)
    run = wandb.init(project="steer-test", config={"lr": 0.1})
    yield run
    run.finish()


@pytest.fixture
def steps(monkeypatch):
    """Record every steer.step call (and still run it)."""
    calls, real = [], steer.step
    monkeypatch.setattr(steer, "step", lambda step, **m: (calls.append((step, m)), real(step, **m)))
    return calls


def test_wandb_edge_cases(wandb_run, steps):
    import wandb

    steer.init(api_key="sk_x", server=OFFLINE)
    integrations.attach_wandb()
    integrations.attach_wandb()  # a no-op: one log must still be one step
    wandb.log({"loss": 1.0, "hist": wandb.Histogram(np.arange(10)), "arr": np.zeros(3), "tag": "warmup",
               "val": {"acc": 0.5, "deep": {"x": 2}}, "t": torch.tensor(3.0), "np": np.float32(0.25)})
    assert steps == [(0, {"loss": 1.0, "val/acc": 0.5, "val/deep/x": 2.0, "t": 3.0, "np": 0.25})]

    steps.clear()
    wandb.log({"a": 1}, commit=False)  # buffered until the commit
    assert steps == []
    wandb_run.log({"b": 2})  # run.log is wrapped too, not just wandb.log
    assert steps == [(1, {"a": 1.0, "b": 2.0})]

    steps.clear()
    wandb.log({"c": 3}, commit=False)
    wandb.log({"d": 4}, step=10)  # the step moved on: the buffered row is committed at its own step first
    assert steps == [(2, {"c": 3.0}), (10, {"d": 4.0})]
    assert wandb_run.summary["c"] == 3 and wandb_run.step == 10  # the original log still ran


def test_wandb_needs_an_active_run_and_steer_init(tmp_path, monkeypatch):
    import wandb

    monkeypatch.setattr(wandb, "run", None)
    steer.init(api_key="sk_x", server=OFFLINE)
    with pytest.raises(RuntimeError, match="no active W&B run"):
        integrations.attach_wandb()
    steer.finish()
    with pytest.raises(RuntimeError, match="steer.init"):
        integrations.attach_wandb(run=object())


def test_wandb_end_to_end_metrics_and_lr_change_reach_optimizer_and_config(account, live_server, wandb_run):  # noqa: F811
    import wandb

    web, pid, key = account
    model = torch.nn.Linear(2, 1)
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    steer.init(api_key=key, server=live_server, run_name="wandb", model=model, optimizer=opt)
    lr = steer.param("lr", 0.1, min=1e-6, max=1.0)
    integrations.attach_wandb()
    change = change_lr_when_live(web, pid, 0.01)
    for i in range(1000):  # only wandb.log here: no steer.step in the loop
        wandb.log({"loss": 1.0 / (i + 1)})
        if lr.value == 0.01:
            break
        time.sleep(0.01)
    wandb.log({"loss": 0.0})  # commits the row the change marker joined
    assert opt.param_groups[0]["lr"] == pytest.approx(0.01)
    assert wandb_run.config["lr"] == 0.01
    assert wandb_run.summary["steer/lr"] == 0.01
    steer.finish()  # flushes the last buffered metrics
    wait_for(lambda: web.get(f"/api/runs/{change['run']['id']}/metrics").json().get("loss"))


# ---------- Lightning ----------

def lightning_module(lr):
    import lightning.pytorch as pl

    class Tiny(pl.LightningModule):
        def __init__(self):
            super().__init__()
            self.lin = torch.nn.Linear(4, 1)

        def training_step(self, batch, _):
            x, y = batch
            loss = torch.nn.functional.mse_loss(self.lin(x), y)
            self.log("train_loss", loss)
            return loss

        def validation_step(self, batch, _):
            self.log("val_loss", torch.tensor(5.0))

        def configure_optimizers(self):
            return torch.optim.SGD(self.parameters(), lr=lr)

    return Tiny()


def lightning_fit(module, callbacks, max_steps, ckpt_path=None, validate=False):
    import lightning.pytorch as pl

    data = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(torch.randn(64, 4), torch.randn(64, 1)),
                                       batch_size=8)
    trainer = pl.Trainer(accelerator="cpu", max_steps=max_steps, max_epochs=-1, logger=False,
                         enable_progress_bar=False, enable_model_summary=False, enable_checkpointing=False,
                         callbacks=callbacks, num_sanity_val_steps=0)
    trainer.fit(module, data, data if validate else None, ckpt_path=ckpt_path)
    return trainer


def test_lightning_metrics_arrive_and_lr_change_lands(account, live_server):  # noqa: F811
    import lightning.pytorch as pl

    web, pid, key = account
    change = change_lr_when_live(web, pid, 0.01)

    class StopWhenChanged(pl.Callback):
        def on_train_batch_end(self, trainer, *_):
            time.sleep(0.005)
            trainer.should_stop = trainer.optimizers[0].param_groups[0]["lr"] == pytest.approx(0.01)

    trainer = lightning_fit(lightning_module(0.1), [integrations.SteerCallback(api_key=key, server=live_server,
                                                                               run_name="pl"), StopWhenChanged()], 3000)
    assert trainer.optimizers[0].param_groups[0]["lr"] == pytest.approx(0.01)
    assert trainer.global_step < 3000
    assert steer._run is None  # the callback started the run, so it finished it
    run_id = change["run"]["id"]
    assert wait_for(lambda: web.get(f"/api/runs/{run_id}").json()["status"] == "finished")
    assert web.get(f"/api/runs/{run_id}/metrics").json().get("train_loss")


def test_lightning_reapplies_steer_values_after_checkpoint_load(tmp_path):
    first = lightning_fit(lightning_module(0.05), [], 4)
    first.save_checkpoint(tmp_path / "c.ckpt")  # its optimizer state says lr=0.05

    steer.init(api_key="sk_x", server=OFFLINE)  # a script that set lr itself, e.g. via STEER_OVERRIDES
    steer.param("lr", 0.01)
    seen = []

    class Record(integrations.SteerCallback):
        def on_train_batch_end(self, trainer, *a):
            seen.append(trainer.optimizers[0].param_groups[0]["lr"])
            super().on_train_batch_end(trainer, *a)

    lightning_fit(lightning_module(0.1), [Record()], 6, ckpt_path=tmp_path / "c.ckpt")
    assert seen and all(x == pytest.approx(0.01) for x in seen)
    assert steer._run is not None  # the script started the run; the callback leaves it open


def test_lightning_sends_a_stale_metric_once(steps):
    """callback_metrics keeps the last val_loss for every later train step; Steer must not chart it as new points."""
    lightning_fit(lightning_module(0.1), [integrations.SteerCallback(api_key="sk_x", server=OFFLINE)], 24,
                  validate=True)  # 3 epochs of 8 batches, a validation after each
    assert len([s for s, m in steps if "train_loss" in m]) == 24
    assert [s for s, m in steps if "val_loss" in m] == [9]  # first train step after the first validation


def test_lightning_rerun_override_applies_once(monkeypatch):
    monkeypatch.setenv("STEER_OVERRIDES", '{"lr": 0.01}')  # "Re-run with changes"
    trainer = lightning_fit(lightning_module(0.1), [integrations.SteerCallback(api_key="sk_x", server=OFFLINE)], 2)
    assert trainer.optimizers[0].param_groups[0]["lr"] == pytest.approx(0.01)  # not 0.001


# ---------- Hugging Face ----------

def test_hf_callback_events_with_warmup_schedule(account, live_server):  # noqa: F811
    """HF's own CallbackHandler drives the callback the way Trainer does, with a warmup schedule (lr starts at 0)."""
    from transformers import TrainerControl, TrainerState, get_linear_schedule_with_warmup
    from transformers.trainer_callback import CallbackHandler

    web, pid, key = account
    change = change_lr_when_live(web, pid, 0.01)
    model = torch.nn.Linear(4, 1)
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    sched = get_linear_schedule_with_warmup(opt, num_warmup_steps=10, num_training_steps=3000)
    cb = integrations.SteerTrainerCallback(api_key=key, server=live_server, run_name="hf-events")
    handler = CallbackHandler([cb], model, None, opt, sched)
    state, control = TrainerState(), TrainerControl()
    handler.on_train_begin(None, state, control)
    assert steer._run.params["lr"].value == 0.1  # the base lr, not the warmup's 0
    while state.global_step < 3000 and opt.param_groups[0]["initial_lr"] != pytest.approx(0.01):
        loss = model(torch.randn(8, 4)).pow(2).mean()
        loss.backward()
        opt.step()
        sched.step()
        opt.zero_grad()
        state.global_step += 1
        handler.on_step_end(None, state, control)
        handler.on_log(None, state, control, logs={"loss": loss.item(), "epoch": 0.1, "note": "x"})
        time.sleep(0.005)
    sched.step()  # the schedule keeps its shape, scaled to the new base lr
    assert sched.base_lrs == pytest.approx([0.01]) and 0 < opt.param_groups[0]["lr"] <= 0.01
    handler.on_train_end(None, state, control)
    assert steer._run is None
    run_id = change["run"]["id"]
    assert wait_for(lambda: web.get(f"/api/runs/{run_id}").json()["status"] == "finished")
    assert web.get(f"/api/runs/{run_id}/metrics").json().get("loss")


def test_hf_trainer_metrics_arrive_and_lr_change_lands(account, live_server, tmp_path):  # noqa: F811
    pytest.importorskip("accelerate")  # transformers' Trainer needs it (the `transformers[torch]` extra)
    from transformers import Trainer, TrainerCallback, TrainingArguments

    web, pid, key = account
    change = change_lr_when_live(web, pid, 0.01)

    class Tiny(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.lin = torch.nn.Linear(4, 1)

        def forward(self, x, labels):
            return {"loss": torch.nn.functional.mse_loss(self.lin(x), labels)}

    class StopWhenChanged(TrainerCallback):
        def on_step_end(self, args, state, control, optimizer=None, **kw):
            time.sleep(0.005)
            control.should_training_stop = optimizer.param_groups[0]["initial_lr"] == pytest.approx(0.01)

    data = [{"x": torch.randn(4), "labels": torch.randn(1)} for _ in range(64)]
    args = TrainingArguments(output_dir=str(tmp_path), max_steps=3000, per_device_train_batch_size=8,
                             learning_rate=0.1, logging_steps=1, report_to="none", save_strategy="no",
                             use_cpu=True, remove_unused_columns=False, disable_tqdm=True)
    trainer = Trainer(model=Tiny(), args=args, train_dataset=data,
                      callbacks=[integrations.SteerTrainerCallback(api_key=key, server=live_server, run_name="hf"),
                                 StopWhenChanged()])
    trainer.train()
    group = trainer.optimizer.param_groups[0]
    assert group["initial_lr"] == pytest.approx(0.01)
    assert 0 < group["lr"] <= 0.01  # the linear schedule kept its shape, scaled to the new base lr
    assert trainer.state.global_step < 3000
    assert steer._run is None
    run_id = change["run"]["id"]
    assert wait_for(lambda: web.get(f"/api/runs/{run_id}").json()["status"] == "finished")
    metrics = web.get(f"/api/runs/{run_id}/metrics").json()
    assert metrics.get("loss")
    # the Trainer's end-of-training summary is one-off numbers, not curves: charting them would clutter the run page
    assert not {"train_runtime", "total_flos", "train_samples_per_second", "train_steps_per_second"} & set(metrics)


def test_integrations_are_reachable_from_steer_without_importing_the_libraries():
    """`steer.attach_wandb()` (as the docs say) works, and plain `import steer` never loads wandb/lightning/HF."""
    import subprocess
    import sys
    code = ("import sys, steer; heavy = {'wandb', 'lightning', 'transformers'} & set(sys.modules); assert not heavy, heavy; "
            "from steer import integrations; "
            "assert steer.attach_wandb is integrations.attach_wandb; "
            "assert steer.SteerCallback is integrations.SteerCallback; "
            "assert steer.SteerTrainerCallback is integrations.SteerTrainerCallback; "
            "assert 'attach_wandb' in steer.__all__ and not {'SteerCallback', 'SteerTrainerCallback'} & set(steer.__all__)")
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr[-800:]
