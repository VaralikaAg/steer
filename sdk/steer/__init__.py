"""Steer SDK: live control of a PyTorch training loop.

    import steer
    steer.init(api_key="sk_...", server="http://localhost:8000", model=model, optimizer=opt, scheduler=sched)
    lr = steer.param("lr", 3e-4, min=1e-6, max=1e-2)
    for step, batch in enumerate(loader):
        loss = train_step(batch)
        steer.step(step, loss=loss)   # safe point: apply changes, pause, checkpoint, guardrails

Training never depends on the server: if it is unreachable, Steer retries in the background.

Multi-GPU (DDP): call steer.init() after torch.distributed.init_process_group() on every rank. Only rank 0 talks
to Steer; each steer.step() broadcasts its commands so every rank applies them at the same step. See docs/big-models.md.

OOM rescue: wrap the step in `with steer.oom_guard():` and register `steer.param("batch_size", ...)`; a CUDA
out-of-memory error then skips that step and halves batch_size instead of killing the run.

Restart a live run from the dashboard (fresh weights or a checkpoint): wrap the loop in attempts. See docs/restart.md.
    for attempt in steer.attempts():
        with attempt:
            for step, batch in enumerate(loader): ...
"""
from __future__ import annotations

import atexit
import copy
import json
import logging
import math
import os
import queue
import random
import signal
import sys
import tempfile
import threading
import time
from collections import deque
from contextlib import contextmanager
from pathlib import Path
from typing import Annotated, Any

from pydantic import Field, TypeAdapter, ValidationError
from websockets.exceptions import InvalidStatus
from websockets.sync.client import connect

log = logging.getLogger("steer")
# The callbacks stay out of __all__: `from steer import *` would build them and need lightning/transformers.
__all__ = ["init", "param", "step", "checkpoint", "finish", "oom_guard", "attempts", "Param", "attach_wandb"]
_INTEGRATIONS = {"attach_wandb", "SteerCallback", "SteerTrainerCallback"}

METRICS_FLUSH_SECONDS = 1.0
SPIKE_WINDOW, SPIKE_MIN_POINTS = 50, 20
# A spike must also reach this fraction of the run's starting loss: once the loss is small, one hard batch is
# easily 3x the recent mean (0.07 -> 0.23 on MNIST) and that's noise, not a blow-up.
SPIKE_FLOOR = 0.25
LR_KEYS = ("lr", "initial_lr", "max_lr", "min_lr")
PROBE_SNAPSHOTS = ("cpu", "disk", "off")
AUTHOR_FIELDS = ("author_user_id", "author_agent", "suggestion_id")
# Offline buffer limits: metric points go first (a long outage at a high step rate would fill the RAM),
# control messages (changes, probe results, events) only once the message cap is hit with no metrics left.
MAX_BUFFERED_POINTS, MAX_BUFFERED_MESSAGES = 200_000, 100_000


class _Restart(BaseException):
    """Raised by step() to unwind the user's loop to `with attempt:`. BaseException so `except Exception` misses it."""


class Param:
    """A live-controllable value. Read `.value` each step; Steer updates it at safe points."""

    def __init__(self, name: str, default: Any, min: float | None = None, max: float | None = None):
        kind = type(default)
        if kind not in (int, float, bool, str):
            raise TypeError(f"steer.param {name!r}: default must be int, float, bool or str")
        bounds = {} if kind in (bool, str) else {"ge": min, "le": max}
        if kind is float:
            bounds["allow_inf_nan"] = False  # a NaN/inf value would poison the weights
        self._adapter = TypeAdapter(Annotated[kind, Field(**bounds)])
        self.name = name
        self.value = self._adapter.validate_python(default)
        self.schema = self._adapter.json_schema()

    def validate(self, value: Any) -> Any:
        return self._adapter.validate_python(value)

    def __repr__(self) -> str:
        return f"Param({self.name}={self.value!r})"


class _Connection(threading.Thread):
    """Background thread owning the WebSocket. Reconnects with backoff; buffers while offline."""

    def __init__(self, run: _Run, url: str, api_key: str):
        super().__init__(name="steer-connection", daemon=True)
        self.owner, self.url, self.api_key = run, url, api_key
        self.outbox: deque[dict] = deque()
        self._lock = threading.Lock()  # send() may drop a message while _pump is sending the front one
        self._points = 0  # metric points in the outbox
        self.commands: queue.Queue[dict] = queue.Queue()
        self.connected = threading.Event()
        self.stopping = threading.Event()
        self.run_id: int | None = None

    def send(self, msg: dict) -> None:
        with self._lock:
            self.outbox.append(msg)
            self._points += len(msg.get("points", ()))
            while self.outbox and (self._points > MAX_BUFFERED_POINTS or len(self.outbox) > MAX_BUFFERED_MESSAGES):
                old = next((m for m in self.outbox if "points" in m), self.outbox[0])  # oldest metrics first
                self.outbox.remove(old)  # messages before `old` have no points, so none of them equals it
                self._points -= len(old.get("points", ()))

    def dashboard_url(self) -> str:
        return f"{self.url.replace('ws', 'http', 1).removesuffix('/ws/run')}/#/runs/{self.run_id}"

    def run(self) -> None:
        backoff, final = 1.0, False
        while final or not self.stopping.is_set():
            try:
                with connect(self.url, additional_headers={"Authorization": f"Bearer {self.api_key}"},
                             open_timeout=10, close_timeout=2) as ws:
                    hello = self.owner.hello(self.run_id)
                    ws.send(json.dumps(hello))
                    first, self.run_id = self.run_id is None, json.loads(ws.recv(timeout=10))["run_id"]
                    if first:  # print(), not log: most scripts never configure logging, so log.info would be hidden
                        print(f"steer: watch this run live at {self.dashboard_url()}", file=sys.stderr, flush=True)
                    self.connected.set()
                    # A param() during the handshake missed the hello and saw `connected` unset, so it didn't re-send.
                    if self.owner.params.keys() != hello["params"].keys():
                        self.send(self.owner.hello(self.run_id))
                    backoff = 1.0
                    log.info("steer: connected, run %s", self.run_id)
                    self._pump(ws)
            except InvalidStatus as e:
                if e.response.status_code in (401, 403):
                    log.error("steer: server rejected the API key; continuing without Steer")
                    return
                log.warning("steer: connection refused (%s); retrying in %.0fs", e, backoff)
            except Exception as e:  # network errors must never reach the training loop
                log.warning("steer: disconnected (%s); retrying in %.0fs", e, backoff)
            self.connected.clear()
            if final or self.stopping.wait(backoff):
                if final or not self.outbox:
                    return
                final = True  # finish() came while offline: one last try to deliver the metrics and the bye
                continue
            backoff = min(backoff * 2, 30.0)

    def _pump(self, ws) -> None:
        while True:
            while self.outbox:
                msg = self.outbox[0]
                try:
                    data = json.dumps(msg)
                except (TypeError, ValueError):  # one bad message must not block everything behind it
                    log.exception("steer: dropped a message that can't be sent as JSON")
                    data = None
                if data is not None:
                    ws.send(data)
                with self._lock:  # only drop after a successful send, and only that message
                    if self.outbox and self.outbox[0] is msg:
                        self.outbox.popleft()
                        self._points -= len(msg.get("points", ()))
            if self.stopping.is_set():
                return
            try:
                self.commands.put(json.loads(ws.recv(timeout=0.2)))
            except TimeoutError:
                pass


class _Run:
    def __init__(self, *, api_key: str, server: str, run_name: str, model, optimizer, scheduler,
                 guardrails: bool, spike_factor: float, checkpoint_dir: str, probe_snapshot: str = "cpu",
                 probe_metric: str | None = None):
        if probe_snapshot not in PROBE_SNAPSHOTS:
            raise ValueError(f"steer.init(): probe_snapshot must be one of {PROBE_SNAPSHOTS}, not {probe_snapshot!r}")
        if probe_metric is not None and not isinstance(probe_metric, str):
            raise TypeError(f"steer.init(): probe_metric must be a metric name (str) or None, not {probe_metric!r}")
        self.name, self.model, self.optimizer, self.scheduler = run_name, model, optimizer, scheduler
        self.probe_snapshot, self.probe_metric = probe_snapshot, probe_metric
        self._seen: set[str] = set()  # metric names reported so far (for the probe metric check)
        # sys.modules, not import: a script that never imported torch.distributed can't be running DDP
        dist = sys.modules.get("torch.distributed")
        self._dist = dist if dist and dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1 else None
        self.rank = self._dist.get_rank() if self._dist else 0
        self.guardrails, self.spike_factor = guardrails and self.rank == 0, spike_factor  # rank 0 decides pauses
        self.checkpoint_dir = Path(checkpoint_dir)
        self.params: dict[str, Param] = {}
        self.overrides_checked = False
        self.step_num = 0
        self.paused = False
        self.status = "finished"  # what finish() reports by default (a SIGTERM makes it "crashed")
        self._points: list[dict] = []
        self._last_flush = time.monotonic()
        self._losses: deque[float] = deque(maxlen=SPIKE_WINDOW)
        self._first_losses: list[float] = []  # the run's first SPIKE_MIN_POINTS losses, never cleared
        self._probe: dict | None = None
        self._offset = 0  # reported step = user step - offset (probes consume user steps; attempts restart them)
        self.attempt, self.restartable = 1, False  # restartable only inside `with attempt:`
        self._restart: dict | None = None  # an accepted restart, carried out once the user's loop has unwound
        self._initial: dict | None = None  # optimizer/scheduler/params when the first attempt began
        self._saved: set[str] = set()  # checkpoints this process wrote: the only files a restart may load
        url = server.rstrip("/").replace("http", "ws", 1) + "/ws/run"
        self.conn = _Connection(self, url, api_key)
        if self.rank == 0:
            self.conn.start()
        else:  # other DDP ranks never connect; whatever they would send is dropped
            self.conn.outbox = deque(maxlen=0)

    # ----- messages -----
    def hello(self, run_id: int | None) -> dict:
        return {"type": "hello", "run_id": run_id, "name": self.name,
                "model_family": type(self.model).__name__ if self.model is not None else None,
                "optimizer": type(self.optimizer).__name__ if self.optimizer is not None else None,
                "gpu_info": _gpu_info(), "paused": self.paused,
                "restartable": self.restartable, "attempt": self.attempt,
                "params": {n: {"value": p.value, "schema": p.schema} for n, p in self.params.items()}}

    def rehello(self) -> None:
        if self.conn.connected.is_set():  # otherwise the next handshake's hello carries the new state
            self.conn.send(self.hello(self.conn.run_id))

    def event(self, kind: str, message: str, **data) -> None:
        log.info("steer [%s] step %s: %s", kind, self.step_num, message)
        self.conn.send({"type": "event", "step": self.step_num, "kind": kind, "message": message,
                        "data": data or None})

    def flush_metrics(self) -> None:
        if self._points:
            self.conn.send({"type": "metrics", "step": self.step_num, "points": self._points})
            self._points = []
        if (p := self._probe) and p["points"]:
            self.conn.send({"type": "probe_metrics", "probe_id": p["id"], "branch": len(p["branches"]),
                            "points": p["points"]})
            p["points"] = []
        self._last_flush = time.monotonic()

    # ----- safe point -----
    def step(self, step: int, metrics: dict[str, Any]) -> None:
        step = int(step)  # a numpy/tensor step can't be sent as JSON
        values = {}
        for name, value in metrics.items():
            try:
                values[name] = float(value)
            except (TypeError, ValueError):
                log.warning("steer: metric %r is not a number; skipped", name)
        if self._probe is not None:
            try:
                self._probe_step(step, values)
            except Exception as e:
                self._abort_probe(e)
        else:
            self.step_num = step - self._offset
            self._seen.update(values)
            self._points += [{"step": self.step_num, "name": n, "value": v} for n, v in values.items()]
            if self.guardrails and "loss" in values:
                self._check_loss(values["loss"])
        if time.monotonic() - self._last_flush >= METRICS_FLUSH_SECONDS:
            self.flush_metrics()
        cmds = self._sync_commands(block=False)
        while True:
            for cmd in cmds:
                self._handle(cmd)
            if self._restart is not None:
                raise _Restart
            if not self.paused:
                return
            self.flush_metrics()
            cmds = self._sync_commands(block=True)

    def _sync_commands(self, block: bool) -> list[dict]:
        """The pending commands. Under DDP, rank 0's commands and pause state, broadcast to every rank: each pass
        through step()'s loop makes the same broadcasts on every rank, and the loop exits on the same pass
        everywhere because `paused` is shared, so the ranks can't fall out of step."""
        cmds = []
        if self.rank == 0:
            try:
                if block:
                    cmds.append(self.conn.commands.get(timeout=0.5))
                while True:
                    cmds.append(self.conn.commands.get_nowait())
            except queue.Empty:
                pass
        if self._dist is None:
            return cmds
        # Two ints first, so the common step (nothing pending) skips pickling; every rank sees the same count, so
        # every rank makes the same calls. NCCL only broadcasts GPU tensors.
        torch = sys.modules["torch"]
        dev = f"cuda:{torch.cuda.current_device()}" if self._dist.get_backend() == "nccl" else "cpu"
        head = torch.tensor([len(cmds), self.paused], dtype=torch.int64, device=dev)
        self._dist.broadcast(head, src=0)
        n, paused = head.tolist()
        self.paused = bool(paused)  # rank 0's pause state: a guardrail trip there holds every rank
        if n:
            box = [cmds]
            self._dist.broadcast_object_list(box, src=0)
            cmds = box[0]
        return cmds

    def _handle(self, cmd: dict) -> None:
        if self._restart is not None:  # commands after a restart apply to the new attempt, in arrival order
            return self._restart["after"].append(cmd)
        kind = cmd.get("type")
        if kind == "probe":
            return self._start_probe(cmd)
        if self._probe is not None:  # applied right after the probe, in arrival order
            return self._probe["deferred"].append(cmd)
        if kind == "set_param":
            self._set_param(cmd)
        elif kind == "pause" and not self.paused:
            self.paused = True
            self.event("paused", f"Paused by the {by} agent" if (by := cmd.get("author_agent")) else "Paused from dashboard")
        elif kind == "resume" and self.paused:
            self.paused = False
            self.event("resumed", f"Resumed by the {by} agent" if (by := cmd.get("author_agent")) else "Resumed")
        elif kind == "checkpoint":
            self.checkpoint()
        elif kind == "restart":
            self._accept_restart(cmd)

    def _set_param(self, cmd: dict) -> None:
        name = cmd.get("name")
        p = self.params.get(name)
        if p is None:
            return self.event("rejected", f"Unknown parameter {name!r}")
        try:
            new = p.validate(cmd.get("value"))
        except ValidationError as e:
            return self.event("rejected", f"{name}: {e.errors()[0]['msg']}", param=name, value=cmd.get("value"))
        old = self._assign(name, new)
        self._losses.clear()  # a deliberate change (e.g. a loss weight) moves the loss level; not a spike
        self.conn.send({"type": "change_applied", "step": self.step_num, "name": name, "old": old, "new": new,
                        "author_user_id": cmd.get("author_user_id"), "author_agent": cmd.get("author_agent"),
                        "suggestion_id": cmd.get("suggestion_id")})

    def _assign(self, name: str, new: Any) -> Any:
        p = self.params[name]
        old, p.value = p.value, new
        self._apply_to_optimizer(name, old, new)
        return old

    def _apply_to_optimizer(self, name: str, old: Any, new: Any) -> None:
        opt = self.optimizer
        if opt is None:
            return
        if name == "lr":
            # Scale rather than overwrite, so a scheduler's shape (warmup, cosine...) is kept and its
            # next step() doesn't silently undo the change. From 0 there is nothing to scale: set them.
            scale = (lambda v: v * new / old) if old else (lambda v: new)
            for g in opt.param_groups:
                for key in LR_KEYS if old else LR_KEYS[:3]:  # initial_lr/max_lr/min_lr: what schedulers read
                    if key in g:
                        g[key] = scale(g[key])
            if self.scheduler is not None and hasattr(self.scheduler, "base_lrs"):
                self.scheduler.base_lrs = [scale(b) for b in self.scheduler.base_lrs]
        elif name in opt.defaults:
            for g in opt.param_groups:
                g[name] = new

    # ----- speculative probing: try variants for a few steps from one snapshot, then rewind -----
    def _start_probe(self, cmd: dict) -> None:
        steps, variants = cmd.get("steps"), cmd.get("variants") or []
        try:
            if self.probe_snapshot == "off":
                raise ValueError("probes are off for this run (steer.init(probe_snapshot=\"off\"))")
            if self._dist is not None:
                raise ValueError("probes aren't supported on multi-GPU (DDP) runs yet")
            if self.model is None or self.optimizer is None:
                raise ValueError("probing needs model= and optimizer= in steer.init()")
            if self._probe is not None:
                raise ValueError("a probe is already running")
            if not isinstance(steps, int) or steps < 1 or not variants:
                raise ValueError("a probe needs steps >= 1 and at least one variant")
            if unknown := {n for v in variants for n in v} - self.params.keys():
                raise ValueError(f"Unknown parameter(s) {sorted(unknown)}")
            variants = [{n: self.params[n].validate(x) for n, x in v.items()} for v in variants]
            if self._seen and self._probe_metric_name(self._seen) is None:  # e.g. only "acc": higher is better
                raise ValueError(f"probes compare a loss (lower is better), and this run reports "
                                 f"{', '.join(sorted(self._seen))}: pass steer.init(probe_metric=...) with one")
        except ValueError as e:  # pydantic's ValidationError is a ValueError
            msg = e.errors()[0]["msg"] if isinstance(e, ValidationError) else str(e)
            self.event("rejected", f"Probe refused: {msg}", probe_id=cmd.get("probe_id"))
            return self.conn.send({"type": "probe_result", "probe_id": cmd.get("probe_id"),
                                   "step": self.step_num, "error": msg})
        try:
            snap = self._snapshot()
        except Exception as e:  # e.g. disk full: refuse the probe, keep training
            log.exception("steer: probe snapshot failed")
            return self.conn.send({"type": "probe_result", "probe_id": cmd.get("probe_id"),
                                   "step": self.step_num, "error": f"snapshot failed: {e}"})
        self._probe = {"id": cmd.get("probe_id"), "steps": steps, "variants": variants, "snap": snap,
                       "s0": self.step_num, "paused": self.paused, "deferred": [], "branches": [],
                       "before": {n: p.value for n, p in self.params.items()},
                       "points": [], "curve": [], "k": 0}
        self.paused = False  # a paused run still probes; the pause is re-established afterwards
        self.conn.send({"type": "probe_started", "probe_id": self._probe["id"], "step": self.step_num,
                        "steps": steps, "variants": variants})
        log.info("steer: probe %s started at step %s: %d variants x %d steps",
                 self._probe["id"], self.step_num, len(variants), steps)
        try:
            self._begin_branch()
        except Exception as e:
            self._abort_probe(e)

    def _snapshot(self) -> dict:
        """Everything a probe rewinds, kept off the training device: CPU copies, or a temp file on disk."""
        state = {"model": self.model.state_dict(), "optimizer": self.optimizer.state_dict(),
                 "scheduler": self.scheduler.state_dict() if self.scheduler is not None else None,
                 "params": {n: p.value for n, p in self.params.items()}, **_rng_state()}
        if self.probe_snapshot == "cpu":
            return _cpu_copy(state)
        import torch

        fd, path = tempfile.mkstemp(prefix="steer-probe-", suffix=".pt")
        os.close(fd)
        try:
            torch.save(state, path)  # copies GPU tensors to the file one storage at a time
        except BaseException:
            os.unlink(path)
            raise
        return {"path": path}

    @staticmethod
    def _drop_snapshot(snap: dict) -> None:
        if "path" in snap:
            Path(snap["path"]).unlink(missing_ok=True)

    def _abort_probe(self, err: Exception) -> None:
        """A probe step failed: report it as a failed probe and free the snapshot. The model is left as it is, but
        the params go back to their pre-probe values, which the dashboard still shows."""
        log.error("steer: probe failed (%s)", err, exc_info=err)
        p, self._probe = self._probe, None
        self._drop_snapshot(p["snap"])
        self.paused = p["paused"]
        for name, value in p["before"].items():
            if self.params[name].value != value:
                self._assign(name, value)
        self.rehello()
        self.conn.send({"type": "probe_result", "probe_id": p["id"], "step": p["s0"], "error": f"probe failed: {err}"})
        for cmd in p["deferred"]:
            self._handle(cmd)

    def _begin_branch(self) -> None:
        p = self._probe
        self._restore(p["snap"])
        for name, value in p["variants"][len(p["branches"])].items():
            self._assign(name, value)
        p["curve"], p["k"] = [], 0

    def _restore(self, snap: dict) -> None:
        if "path" in snap:  # our own file, so weights_only=False is safe (it also holds the numpy RNG state)
            import torch

            snap = torch.load(snap["path"], map_location="cpu", weights_only=False)
        self.model.load_state_dict(snap["model"])
        # load_state_dict may keep references to the tensors it's given, so never hand it the snapshot itself
        self.optimizer.load_state_dict(copy.deepcopy(snap["optimizer"]))
        if snap["scheduler"] is not None:
            self.scheduler.load_state_dict(copy.deepcopy(snap["scheduler"]))
        _set_rng_state(snap)
        for name, value in snap["params"].items():
            self.params[name].value = value

    def _probe_metric_name(self, names) -> str | None:
        """The metric probes score on (lower is better): probe_metric, else "loss", else a name ending in "loss"."""
        return self.probe_metric or ("loss" if "loss" in names else next((n for n in names if n.endswith("loss")), None))

    def _probe_step(self, step: int, values: dict[str, float]) -> None:
        p = self._probe
        k, p["k"] = p["k"], p["k"] + 1
        name = self._probe_metric_name(values)
        if name in values:
            p["curve"].append((k, values[name]))
        p["points"] += [{"step": k, "name": n, "value": v} for n, v in values.items() if math.isfinite(v)]
        if p["k"] < p["steps"]:
            return
        self.flush_metrics()  # before the branch index advances
        p["branches"].append(_branch_result(p["variants"][len(p["branches"])], p["curve"]))
        if len(p["branches"]) < len(p["variants"]):
            return self._begin_branch()
        try:
            self._restore(p["snap"])
        finally:
            self._drop_snapshot(p["snap"])
        self._probe, self._offset, self.paused = None, step - p["s0"], p["paused"]
        scores = {i: b["score"] for i, b in enumerate(p["branches"]) if b["score"] is not None}
        winner = min(scores, key=scores.get, default=None)
        self.conn.send({"type": "probe_result", "probe_id": p["id"], "step": p["s0"],
                        "branches": p["branches"], "winner": winner})
        log.info("steer: probe %s finished, winner %s", p["id"], winner)
        for cmd in p["deferred"]:
            self._handle(cmd)

    def _check_loss(self, loss: float) -> None:
        if not math.isfinite(loss):
            return self._trip(f"Loss is {loss}", loss)
        window, first = self._losses, self._first_losses
        if len(first) < SPIKE_MIN_POINTS:
            first.append(loss)
        floor = SPIKE_FLOOR * sum(first) / len(first)
        mean = sum(window) / len(window) if window else 0.0
        # The ratio test only means something for positive losses (not NLL/ELBO, which can go below 0).
        if len(window) >= SPIKE_MIN_POINTS and mean > 0 and floor > 0 and loss > max(self.spike_factor * mean, floor):
            return self._trip(f"Loss spiked to {loss:.4g} (>{self.spike_factor}x the recent mean "
                              f"{sum(window) / len(window):.4g})", loss)
        window.append(loss)

    def _trip(self, message: str, loss: float) -> None:
        self._losses.clear()  # re-baseline after a trip so one spike doesn't re-fire every step
        try:
            path = self.checkpoint(announce=False)
        except Exception:  # e.g. disk full: still pause, and under DDP still reach this step's broadcast
            log.exception("steer: guardrail checkpoint failed")
            path = None
        connected = self.conn.connected.is_set()
        if connected:
            self.paused = True
        suffix = "; paused, resume from the dashboard" if connected else "; not paused (server offline)"
        self.event("guardrail", message + suffix, loss=loss if math.isfinite(loss) else str(loss),
                   checkpoint=str(path) if path else None)
        self.flush_metrics()

    def rescue_oom(self, halve: str) -> bool:
        """After a CUDA out-of-memory error: free what we can and halve the `halve` param. False if it can't go lower."""
        import torch

        if self.optimizer is not None:
            self.optimizer.zero_grad(set_to_none=True)
        torch.cuda.empty_cache()
        p = self.params.get(halve)
        try:
            new = p.validate(p.value // 2) if p is not None and type(p.value) is int and p.value > 1 else None
        except ValidationError:  # below the param's min
            new = None
        if new is None:
            self.event("oom", f"Out of GPU memory, and {halve} can't be halved; stopping the run")
            self.flush_metrics()
            return False
        old = self._assign(halve, new)
        self.conn.send({"type": "change_applied", "step": self.step_num, "name": halve, "old": old, "new": new,
                        "author_agent": "oom_rescue"})
        self.event("oom", f"Out of GPU memory: skipped the step and halved {halve} from {old} to {new}",
                   param=halve, old=old, new=new)
        self.flush_metrics()
        return True

    def checkpoint(self, announce: bool = True) -> Path | None:
        if self.rank != 0:  # one copy per DDP run; the ranks hold the same weights
            return None
        if self.model is None:
            if announce:
                self.event("info", "Checkpoint skipped: pass model= to steer.init()")
            return None
        import torch

        # The run id (or the pid while offline) keeps same-named runs sharing a folder from overwriting each other.
        rid = self.conn.run_id
        tag = f"run{rid}" if rid is not None else f"pid{os.getpid()}"
        path = self.checkpoint_dir / f"{self.name}-{tag}-step{self.step_num}.pt"
        path.parent.mkdir(parents=True, exist_ok=True)  # run_name="sweep/a" needs checkpoints/sweep/
        state = {"step": self.step_num, "model": self.model.state_dict(),
                 "params": {n: p.value for n, p in self.params.items()}, **_rng_state()}
        if self.optimizer is not None:
            state["optimizer"] = self.optimizer.state_dict()
        if self.scheduler is not None:
            state["scheduler"] = self.scheduler.state_dict()
        tmp = path.with_suffix(".tmp")
        torch.save(state, tmp)
        os.replace(tmp, path)  # never leave a half-written checkpoint
        self._saved.add(str(path))
        if announce:
            self.event("checkpoint", f"Saved {path}", path=str(path))
        return path

    # ----- restart: a new attempt from fresh weights or a checkpoint, on the same run page -----
    def begin_attempt(self) -> None:
        if self._initial is None:
            opt, sched = self.optimizer, self.scheduler
            self._initial = {"optimizer": _cpu_copy(opt.state_dict()) if opt is not None else None,
                             "scheduler": _cpu_copy(sched.state_dict()) if sched is not None else None,
                             "params": {n: p.value for n, p in self.params.items()}}
        if self._dist is None and not self.restartable:
            self.restartable = True
            self.rehello()

    def end_attempt(self) -> None:
        self.restartable = False
        self.rehello()

    def _accept_restart(self, cmd: dict) -> None:
        """Check everything before touching the weights; the reset itself runs after the loop unwinds."""
        source, edits = cmd.get("source", "fresh"), cmd.get("params") or {}
        ckpt = None
        try:
            if self._dist is not None:
                raise ValueError("restart isn't supported on multi-GPU (DDP) runs yet")
            if not self.restartable:
                raise ValueError("the script isn't inside `with attempt:` (see steer.attempts())")
            if cmd.get("attempt") != self.attempt:
                raise ValueError(f"it was meant for attempt {cmd.get('attempt')}, and this is attempt {self.attempt}")
            if self.model is None:
                raise ValueError("restarting needs model= in steer.init()")
            if not isinstance(edits, dict) or (unknown := set(edits) - self.params.keys()):
                raise ValueError(f"Unknown parameter(s) {sorted(unknown) if isinstance(edits, dict) else edits}")
            edits = {n: self.params[n].validate(v) for n, v in edits.items()}
            if source != "fresh":
                if not isinstance(source, str) or source not in self._saved:
                    raise ValueError(f"unknown checkpoint {source!r}: only checkpoints this run saved can be loaded")
                import torch

                # shortcut: trusts the file on disk is still the one we wrote; hash it at save time if
                # checkpoint_dir can be shared with untrusted users (e.g. a world-writable /tmp)
                try:  # our own file, so weights_only=False is safe (it holds the RNG states)
                    ckpt = torch.load(source, map_location="cpu", weights_only=False)
                except Exception as e:
                    raise ValueError(f"couldn't load checkpoint {source}: {e}") from None
        except ValueError as e:  # pydantic's ValidationError is a ValueError
            msg = e.errors()[0]["msg"] if isinstance(e, ValidationError) else str(e)
            self.event("info", f"Restart refused: {msg}")
            return self.rehello()  # the server stopped offering Restart when it sent this one
        self._restart = {"cmd": cmd, "source": source, "edits": edits, "ckpt": ckpt, "after": []}

    def restart(self) -> None:
        r, self._restart = self._restart, None
        cmd, edits = r["cmd"], r["edits"]
        reset_opt = bool(cmd.get("reset_optimizer", True))
        snap = r["ckpt"] or self._initial
        before = {n: p.value for n, p in self.params.items()}
        note = ""
        if r["ckpt"] is None:
            covered, model = set(), self.model
            for m in model.modules():
                if callable(getattr(m, "reset_parameters", None)):
                    m.reset_parameters()
                    covered |= {id(t) for t in m.parameters(recurse=False)}
            if missed := [n for n, t in model.named_parameters() if id(t) not in covered]:
                note = f"; kept {', '.join(missed)} (no reset_parameters() in their layer)"
        else:
            self.model.load_state_dict(snap["model"])
            _set_rng_state(snap)
        if self.optimizer is not None:
            sd = copy.deepcopy(snap.get("optimizer") or self._initial["optimizer"])  # its lr matches the scheduler's
            if reset_opt:
                sd["state"] = copy.deepcopy(self._initial["optimizer"]["state"])
            elif r["ckpt"] is None:  # keep: fresh weights keep the current state, a checkpoint keeps its own
                sd["state"] = self.optimizer.state_dict()["state"]
            self.optimizer.load_state_dict(sd)
        if self.scheduler is not None:
            self.scheduler.load_state_dict(copy.deepcopy(snap.get("scheduler") or self._initial["scheduler"]))
        # The optimizer now holds the values in `snap`; move it to the current values plus the edits.
        for name, p in self.params.items():
            p.value = snap["params"].get(name, before[name])
            if (new := edits.get(name, before[name])) != p.value:
                self._assign(name, new)
        self._losses.clear()
        self._first_losses.clear()
        self.paused = False
        self.flush_metrics()
        self.attempt += 1
        self.step_num = start = self.step_num + 1
        self._offset = -start
        authors = {k: cmd[k] for k in AUTHOR_FIELDS if cmd.get(k) is not None}
        changes = {n: [before[n], v] for n, v in edits.items()}
        origin = "fresh weights" if r["ckpt"] is None else f"checkpoint {r['source']}"
        msg = f"Attempt {self.attempt} started from {origin}" + "".join(
            f"; {n} {old} → {new}" for n, (old, new) in changes.items()) + (
            "" if reset_opt else "; optimizer state kept") + note
        self.event("attempt", msg, number=self.attempt, start_step=start, source=r["source"],
                   param_changes=changes, reset_optimizer=reset_opt, **authors)
        for n, (old, new) in changes.items():
            self.conn.send({"type": "change_applied", "step": start, "name": n, "old": old, "new": new,
                            "restart": True, **{k: cmd.get(k) for k in AUTHOR_FIELDS}})
        self.rehello()
        for c in r["after"]:
            self._handle(c)

    def finish(self, status: str) -> None:
        if (p := self._probe) is not None:  # the loop ended mid-probe: don't leave the model in a branch's state
            self._probe = None
            try:
                self._restore(p["snap"])
            finally:
                self._drop_snapshot(p["snap"])
        self.flush_metrics()
        self.conn.send({"type": "bye", "step": self.step_num, "status": status})
        self.conn.stopping.set()
        if self.conn.ident is not None:  # never started on DDP ranks other than 0
            self.conn.join(timeout=5)


def _cpu_copy(x):
    """A deep copy with every tensor on the CPU (state dicts keep their type and _metadata)."""
    torch = sys.modules.get("torch")  # absent for a torch-free model (e.g. the pure-Python demo)
    if torch is not None and isinstance(x, torch.Tensor):
        return x.detach().to("cpu", copy=True)
    if isinstance(x, dict):
        out = type(x)((k, _cpu_copy(v)) for k, v in x.items())
        if hasattr(x, "_metadata"):
            out._metadata = copy.deepcopy(x._metadata)
        return out
    if isinstance(x, (list, tuple)):
        return type(x)(_cpu_copy(v) for v in x)
    return copy.deepcopy(x)


def _rng_state() -> dict:
    torch, np = sys.modules.get("torch"), sys.modules.get("numpy")
    return {"py_rng": random.getstate(), "torch_rng": torch.get_rng_state() if torch is not None else None,
            "cuda_rng": torch.cuda.get_rng_state_all() if torch is not None and torch.cuda.is_available() else None,
            "np_rng": np.random.get_state() if np is not None else None}


def _set_rng_state(snap: dict) -> None:
    torch = sys.modules.get("torch")
    random.setstate(snap["py_rng"])
    if snap["torch_rng"] is not None:
        torch.set_rng_state(snap["torch_rng"])
    if snap["cuda_rng"] is not None:
        torch.cuda.set_rng_state_all(snap["cuda_rng"])
    if snap["np_rng"] is not None:
        sys.modules["numpy"].random.set_state(snap["np_rng"])


def _branch_result(params: dict, curve: list[tuple[int, float]]) -> dict:
    losses = [loss for _, loss in curve]
    k = max(1, len(losses) // 10)  # compare averages of the ends: single batches are too noisy
    diverged = any(not math.isfinite(x) for x in losses) or bool(losses) and sum(losses[-k:]) > 3 * sum(losses[:k])
    tail = losses[len(losses) // 2:]
    finite = [[k, loss] for k, loss in curve if math.isfinite(loss)]
    return {"params": params, "score": None if diverged or not tail else sum(tail) / len(tail),
            "final_loss": losses[-1] if losses and math.isfinite(losses[-1]) else None,
            "diverged": diverged, "curve": finite[::len(finite) // 100 + 1]}


def _gpu_info() -> dict | None:
    torch = sys.modules.get("torch")
    if torch is None or not torch.cuda.is_available():
        return None
    props = torch.cuda.get_device_properties(0)
    return {"name": props.name, "memory_gb": round(props.total_memory / 2**30, 1),
            "count": torch.cuda.device_count()}


_run: _Run | None = None


def init(api_key: str | None = None, server: str | None = None, run_name: str | None = None, *,
         model=None, optimizer=None, scheduler=None, guardrails: bool = True, spike_factor: float = 3.0,
         checkpoint_dir: str = "checkpoints", probe_snapshot: str = "cpu", probe_metric: str | None = None) -> None:
    """Connect this process to Steer. Pass model/optimizer/scheduler to enable checkpoints and lr control.
    probe_snapshot: where a probe keeps its rewind point: "cpu" (default), "disk" (a temp file) or "off" (no probes).
    probe_metric: the metric (lower is better) probes compare; default "loss", else a name ending in "loss",
    else the first metric reported.
    Under DDP, call this after torch.distributed.init_process_group() on every rank."""
    global _run
    api_key = api_key or os.getenv("STEER_API_KEY")
    if not api_key:
        raise ValueError("steer.init(): pass api_key= or set STEER_API_KEY")
    if _run is not None:  # a notebook re-running its init cell after a failed or interrupted training cell
        log.warning("steer: init() called again; closing run %s as crashed and starting a new one", _run.conn.run_id)
        finish("crashed")
    _run = _Run(api_key=api_key, server=server or os.getenv("STEER_SERVER", "http://localhost:8000"),
                run_name=run_name or time.strftime("run-%Y%m%d-%H%M%S"), model=model, optimizer=optimizer,
                scheduler=scheduler, guardrails=guardrails, spike_factor=spike_factor,
                checkpoint_dir=checkpoint_dir, probe_snapshot=probe_snapshot, probe_metric=probe_metric)
    atexit.unregister(finish)  # a re-init must not stack hooks
    atexit.register(finish)
    _install_sigterm()
    if getattr(sys.excepthook, "_steer", False):
        return
    previous_hook = sys.excepthook

    def _crash_hook(*exc_info):
        finish("crashed")
        previous_hook(*exc_info)

    _crash_hook._steer = True
    sys.excepthook = _crash_hook


def _install_sigterm() -> None:
    """Close the run as crashed on SIGTERM (e.g. a Slurm time limit) instead of leaving it "disconnected"."""
    if threading.current_thread() is not threading.main_thread():
        return  # signal.signal only works in the main thread
    previous = signal.getsignal(signal.SIGTERM)
    if previous is signal.SIG_IGN or getattr(previous, "_steer", False):
        return

    def _on_sigterm(signum, frame):
        if _run is not None:
            _run.event("info", "stopped by SIGTERM (e.g. a Slurm time limit)")
        if callable(previous):
            try:
                previous(signum, frame)
            except BaseException:  # the script's handler exits (sys.exit, KeyboardInterrupt...)
                finish("crashed")
                raise
            if _run is not None:  # it returned: the script stops gracefully (e.g. Lightning) and closes the run
                _run.status = "crashed"  # later, still as cut short, even if it exits 0
            return
        finish("crashed")
        signal.signal(signal.SIGTERM, signal.SIG_DFL)  # die of the signal, so the exit status is the usual one
        os.kill(os.getpid(), signal.SIGTERM)

    _on_sigterm._steer = True
    signal.signal(signal.SIGTERM, _on_sigterm)


def _require_run() -> _Run:
    if _run is None:
        raise RuntimeError("call steer.init() first")
    return _run


def _overrides() -> dict:
    """Param values for a re-run, from the STEER_OVERRIDES env var: a JSON object like {"lr": 0.001}."""
    raw = os.getenv("STEER_OVERRIDES")
    if not raw:
        return {}
    try:
        out = json.loads(raw)
    except json.JSONDecodeError as e:
        raise ValueError(f"STEER_OVERRIDES is not valid JSON ({e}); expected something like {{\"lr\": 0.001}}") from None
    if not isinstance(out, dict):
        raise ValueError('STEER_OVERRIDES must be a JSON object, like {"lr": 0.001}')
    return out


def param(name: str, default: Any, *, min: float | None = None, max: float | None = None) -> Param:
    """Register a live-controllable parameter. Call before the training loop. STEER_OVERRIDES (a JSON object)
    replaces `default` for a re-run, checked against the same bounds as a live change."""
    run = _require_run()
    p = run.params[name] = Param(name, default, min=min, max=max)
    if name in (overrides := _overrides()):
        try:
            new = p.validate(overrides[name])
        except ValidationError as e:
            raise ValueError(f"STEER_OVERRIDES: bad value for {name!r}: {e.errors()[0]['msg']}") from None
        run._assign(name, new)  # same path as a live change, so the optimizer and scheduler follow
        run.event("override", f"{name} = {new} (from STEER_OVERRIDES; the script's default is {default})")
    run.rehello()  # registers the new param on the server
    return p


def step(step: int, /, **metrics: Any) -> None:
    """The safe point. Logs metrics, applies queued changes, honours pause, runs guardrails."""
    run = _require_run()
    try:
        if not run.overrides_checked:  # by the first step every param is registered, so leftovers are typos
            run.overrides_checked = True
            if unknown := sorted(set(_overrides()) - set(run.params)):
                run.event("override", f"STEER_OVERRIDES names params this script doesn't register: {', '.join(unknown)}")
        run.step(step, metrics)
    except Exception:  # a bug in Steer must never kill the user's training
        log.exception("steer: internal error in step(); training continues")


def checkpoint() -> Path | None:
    return _require_run().checkpoint()


class Attempt:
    """One try at the training loop. `with attempt:` lets a restart from the dashboard end it early."""

    def __init__(self, run: _Run):
        self._run, self.number = run, run.attempt

    def __enter__(self) -> Attempt:
        self._run.begin_attempt()
        return self

    def __exit__(self, kind, exc, tb) -> bool:
        if kind is _Restart:
            return True  # the generator resets and yields the next attempt
        self._run.end_attempt()
        return False


def attempts():
    """Yield attempts until one ends without a restart. Build the data loader inside the loop:
        for attempt in steer.attempts():
            with attempt:
                for step, batch in enumerate(loader): ...
    Under DDP, restarts aren't supported and this yields once."""
    run = _require_run()
    while True:
        yield Attempt(run)
        if run._restart is None:
            return
        run.restart()


@contextmanager
def oom_guard(halve: str = "batch_size"):
    """Wrap one training step. A CUDA out-of-memory error skips the step and halves the `halve` param (read its
    .value when building the batch); if it can't be halved, the error is raised as usual."""
    torch = sys.modules.get("torch")
    oom = None
    try:
        yield
    except Exception as e:
        if torch is None or not isinstance(e, torch.cuda.OutOfMemoryError):
            raise
        oom = str(e)
    # Outside the except block, so the traceback (and the tensors its frames hold) is gone before empty_cache().
    if oom is not None and not _require_run().rescue_oom(halve):
        raise torch.cuda.OutOfMemoryError(oom)


def finish(status: str | None = None) -> None:
    """End the run: "finished" by default, or "crashed" after a SIGTERM."""
    global _run
    run, _run = _run, None
    if run is not None:
        try:
            run.finish(status or run.status)
        except Exception:
            log.exception("steer: error while finishing")


def __getattr__(name: str):  # optional integrations: wandb/lightning/transformers load only when one is used
    if name in _INTEGRATIONS:
        from . import integrations
        return getattr(integrations, name)
    raise AttributeError(f"module 'steer' has no attribute {name!r}")
