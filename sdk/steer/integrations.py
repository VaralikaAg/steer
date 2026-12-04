"""Use Steer from W&B, PyTorch Lightning or the Hugging Face Trainer, each in one line.

    steer.init(...); steer.attach_wandb()                 # wandb.log also feeds Steer
    Trainer(callbacks=[SteerCallback()])                   # Lightning
    Trainer(..., callbacks=[SteerTrainerCallback()])       # Hugging Face

wandb, lightning and transformers are imported lazily, so `import steer` never needs them.
"""
from __future__ import annotations

import logging
import numbers
from typing import Any

import steer

log = logging.getLogger("steer")


# The Trainer's one-off end-of-training report: numbers, not curves, so they'd only add empty charts.
HF_SUMMARY = {"train_runtime", "train_samples_per_second", "train_steps_per_second", "total_flos", "train_loss"}


def _numeric(data: dict, prefix: str = ""):
    """(name, float) for each number in `data`, nested dicts flattened with '/'. Images, strings etc. are skipped."""
    for k, v in data.items():
        if isinstance(v, dict):
            yield from _numeric(v, f"{prefix}{k}/")
        elif isinstance(v, numbers.Real) or getattr(v, "shape", None) == ():  # Python/NumPy numbers, 0-d tensors
            yield f"{prefix}{k}", float(v)


# ----- W&B -----

def attach_wandb(run=None, *, write_config: bool = True) -> None:
    """Send the numbers in every `wandb.log` call (of the active W&B run, or `run`) to `steer.step` too.
    Call `steer.init()` first. With `write_config`, each change Steer applies is written to `wandb.config`
    and logged as `steer/<param>` in the W&B history. Attaching twice is a no-op."""
    import wandb

    run = run or wandb.run
    if run is None:
        raise RuntimeError("steer.attach_wandb(): no active W&B run; call wandb.init() first or pass run=")
    srun = steer._require_run()
    if getattr(run.log, "_steer", False):
        return
    original, pending, pending_step = run.log, {}, [None]

    def wrapped(data: dict[str, Any], step: int | None = None, commit: bool | None = None) -> None:
        s = run.step if step is None else step  # read before the call: the step this row lands on
        original(data, step=step, commit=commit)
        if pending and s != pending_step[0]:  # W&B commits a commit=False row once the step moves on
            steer.step(pending_step[0], **pending)
            pending.clear()
        pending.update(_numeric(data))
        pending_step[0] = s
        if commit is not False:
            steer.step(s, **pending)
            pending.clear()

    wrapped._steer = True
    if wandb.run is run and wandb.log == original:  # wandb.log is a copy of run.log bound at wandb.init
        wandb.log = wrapped
    run.log = wrapped

    if write_config:
        # Hook the run's outgoing "change_applied" message: it is sent exactly when a change lands.
        send = srun.conn.send

        def send_and_record(msg: dict) -> None:
            send(msg)
            if msg.get("type") == "change_applied":
                try:
                    run.config.update({msg["name"]: msg["new"]}, allow_val_change=True)
                    original({f"steer/{msg['name']}": msg["new"]}, commit=False)  # joins the next row
                except Exception as e:  # a closed W&B run must not break Steer
                    log.warning("steer: could not record the change in W&B (%s)", e)

        srun.conn.send = send_and_record


# ----- Lightning and Hugging Face -----

def _bind(model, optimizer, scheduler, init_kwargs: dict) -> bool:
    """Init Steer with the framework's objects, or fill them into a run the user already started. Registers `lr`
    from the optimizer unless the script did, then makes the optimizer match Steer's values (they win over a
    resumed checkpoint or the config). Returns True if this call started the run."""
    started = steer._run is None
    if started:
        steer.init(model=model, optimizer=optimizer, scheduler=scheduler, **init_kwargs)
    run = steer._run
    for attr, value in (("model", model), ("optimizer", optimizer), ("scheduler", scheduler)):
        if getattr(run, attr) is None:
            setattr(run, attr, value)
    if optimizer is not None:
        group = optimizer.param_groups[0]
        if "lr" not in run.params:  # initial_lr: a scheduler's warmup may have lr at 0 right now
            steer.param("lr", group.get("initial_lr", group["lr"]))
        for name, p in run.params.items():  # re-read lr each time: a STEER_OVERRIDES value is already applied
            run._apply_to_optimizer(name, group.get("initial_lr", group["lr"]) if name == "lr" else None, p.value)
    return started


def __getattr__(name: str):
    # The callback classes subclass the framework's base class, so they're only built when first asked for.
    if name == "SteerCallback":
        cls = _lightning_callback()
    elif name == "SteerTrainerCallback":
        cls = _hf_callback()
    else:
        raise AttributeError(name)
    globals()[name] = cls
    return cls


def _lightning_callback():
    from lightning.pytorch import Callback

    class SteerCallback(Callback):
        """PyTorch Lightning callback: connects the run to Steer and reports `self.log`ged metrics every step.
        Keyword arguments go to `steer.init` (api_key, server, run_name) when the script hasn't called it.
        Runs on every DDP rank: steer.step is a collective there, and the SDK lets only rank 0 talk to Steer."""

        def __init__(self, **init_kwargs):
            self.init_kwargs, self._started, self._last = init_kwargs, False, {}

        def on_train_start(self, trainer, pl_module):
            # Not on_fit_start: optimizers exist and a resumed checkpoint has loaded by now, so Steer's values win.
            sched = trainer.lr_scheduler_configs[0].scheduler if trainer.lr_scheduler_configs else None
            self._started = _bind(pl_module, trainer.optimizers[0], sched, self.init_kwargs)

        def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
            # callback_metrics keeps old entries (e.g. last epoch's val_loss) as the same tensor object, while each
            # step's self.log makes a new one: send by identity, so a value that genuinely repeats is still sent.
            # shortcut: relies on how Lightning builds callback_metrics (undocumented), re-check on a Lightning upgrade;
            # test_lightning_sends_a_repeated_step_value_every_step catches a change.
            metrics = trainer.callback_metrics
            fresh = {k: v for k, v in metrics.items() if self._last.get(k) is not v}
            self._last = dict(metrics)
            steer.step(trainer.global_step, **dict(_numeric(fresh)))

        def on_fit_end(self, trainer, pl_module):
            if self._started:
                steer.finish()

    return SteerCallback


def _hf_callback():
    from transformers import TrainerCallback

    class SteerTrainerCallback(TrainerCallback):
        """Hugging Face Trainer callback: connects the run to Steer, reports each `logs` dict, and gives Steer a
        safe point after every optimizer step. Keyword arguments go to `steer.init` when the script hasn't called it.
        The Trainer calls on_log after on_step_end, so logged values go out with the next step: exactly one
        steer.step per optimizer step, which is what a probe counts."""

        def __init__(self, **init_kwargs):
            self.init_kwargs, self._started, self._logs = init_kwargs, False, {}

        def on_train_begin(self, args, state, control, model=None, optimizer=None, lr_scheduler=None, **kwargs):
            # Unwrap accelerate's wrappers: Steer must scale the real scheduler's base_lrs.
            self._started = _bind(model, getattr(optimizer, "optimizer", optimizer),
                                  getattr(lr_scheduler, "scheduler", lr_scheduler), self.init_kwargs)

        def on_step_end(self, args, state, control, **kwargs):
            logs, self._logs = self._logs, {}
            steer.step(state.global_step, **logs)

        def on_log(self, args, state, control, logs=None, **kwargs):
            self._logs.update((k, v) for k, v in _numeric(logs or {}) if k not in HF_SUMMARY)

        def on_train_end(self, args, state, control, **kwargs):
            if self._logs:  # the last step's log came after its on_step_end
                self.on_step_end(args, state, control)
            if self._started:
                steer.finish()

    return SteerTrainerCallback
