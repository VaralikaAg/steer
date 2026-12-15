"""One training run: a setup, a seed, with or without Steer. Writes a JSON result.

    python train_one.py --setup lr_spike --seed 0 --mode baseline --out r.json
    python train_one.py --setup lr_spike --seed 0 --mode steer --out r.json   # needs STEER_API_KEY, STEER_SERVER

mode: baseline (the broken run, no Steer), healthy (the fault removed, no Steer), steer (the broken run under Steer).
Under Steer, every iteration of the same budget counts, probe branches included, so both arms get equal compute.
A run that Steer pauses and nothing resumes is stopped after --pause-grace seconds and reported as "paused".
"""
import argparse
import json
import math
import os
import sys
import threading
import time
import urllib.request

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from setups import BATCH, SETUPS, corrupt, lr_schedule, make_data, make_model, make_optimizer  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--setup", required=True, choices=sorted(SETUPS))
p.add_argument("--seed", type=int, default=0)
p.add_argument("--mode", required=True, choices=["baseline", "healthy", "steer"])
p.add_argument("--iters", type=int, default=3000)
p.add_argument("--sleep", type=float, default=0.01, help="seconds per step under Steer, standing in for GPU time")
p.add_argument("--pause-grace", type=float, default=25.0)
p.add_argument("--policy", default='{"autonomy": "auto", "lr_may_increase": true}')
p.add_argument("--condition", default=None, help="label stored in the result")
p.add_argument("--out", required=True)
a = p.parse_args()

setup = SETUPS[a.setup]
torch.manual_seed(a.seed)
x, y, xv, yv = make_data()
model = make_model()
lr0 = setup.healthy_lr if a.mode == "healthy" else setup.lr
opt = make_optimizer(setup, model, lr0)
sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_schedule(setup) if a.mode != "healthy" else (lambda s: 1.0))
use_steer = a.mode == "steer"
faulty = a.mode != "healthy"

mainline: list[dict] = []   # one entry per main-line step: what the run's own curve shows
probe_iters = 0
t0 = time.monotonic()
done = threading.Event()
lock = threading.Lock()


def evaluate() -> dict:
    with torch.no_grad():
        logits = model(xv)
        loss = torch.nn.functional.cross_entropy(logits, yv).item()
        acc = (logits.argmax(1) == yv).float().mean().item() if math.isfinite(loss) else 0.1
    return {"val_loss": loss if math.isfinite(loss) else None, "val_acc": acc}


def api(path: str):
    """GET from the Steer server as the benchmark's user (cookie from the runner)."""
    req = urllib.request.Request(os.environ["STEER_SERVER"] + path,
                                 headers={"Cookie": os.environ.get("BENCH_COOKIE", "")})
    with urllib.request.urlopen(req, timeout=10) as r:
        return json.loads(r.read())


def finish(status: str, iters_done: int) -> None:
    with lock:
        if done.is_set():
            return
        done.set()
    out = {"setup": a.setup, "seed": a.seed, "mode": a.mode, "condition": a.condition or a.mode,
           "status": status, "iters_budget": a.iters, "iters_done": iters_done, "probe_iters": probe_iters,
           "wall_s": round(time.monotonic() - t0, 2), "mainline": mainline, **evaluate()}
    if use_steer:
        rid = steer._run.conn.run_id
        out["run_id"] = rid
        try:
            out["journal"] = [{k: j.get(k) for k in ("step", "agent", "kind", "message")}
                              for j in api(f"/api/runs/{rid}/journal")]
            out["changes"] = api(f"/api/runs/{rid}/changes")
            out["probes"] = api(f"/api/runs/{rid}/probes")
            out["suggestions"] = api(f"/api/runs/{rid}/suggestions")
        except Exception as e:  # report what we have
            out["api_error"] = str(e)
    with open(a.out, "w") as f:
        json.dump(out, f)


if use_steer:
    import steer
    steer.init(run_name=f"{a.setup}-s{a.seed}", model=model, optimizer=opt, scheduler=sched,
               checkpoint_dir=os.path.join(os.environ.get("BENCH_CKPT", "/tmp/steer-bench-ckpt"),
                                          f"{a.condition}-{a.setup}-s{a.seed}"))
    steer.param("lr", lr0, min=1e-6, max=10.0)
    clip = steer.param("grad_clip", 0.0, min=0.0, max=100.0)  # 0 = off
    deadline = time.monotonic() + 15
    while steer._run.conn.run_id is None and time.monotonic() < deadline:
        time.sleep(0.05)
    rid = steer._run.conn.run_id
    if rid is None:
        sys.exit("could not connect to the Steer server")
    req = urllib.request.Request(f"{os.environ['STEER_SERVER']}/api/runs/{rid}/policy", method="PUT",
                                 data=a.policy.encode(), headers={"Content-Type": "application/json",
                                                                  "Cookie": os.environ["BENCH_COOKIE"]})
    urllib.request.urlopen(req, timeout=10).read()

    def watch_pause() -> None:
        """A run Steer paused and nothing resumed: stop and report it (steer.step blocks while paused)."""
        since = None
        while not done.is_set():
            paused = steer._run.paused and steer._run._probe is None
            since = (since or time.monotonic()) if paused else None
            if since and time.monotonic() - since > a.pause_grace:
                finish("paused", len(mainline) + probe_iters)
                os._exit(0)
            time.sleep(0.2)

    threading.Thread(target=watch_pause, daemon=True).start()

nan_streak = 0
for it in range(a.iters):
    data_step = sched.last_epoch  # restored by Steer's probes, so faults land on the same main-line steps
    idx = torch.randint(0, len(x), (BATCH,))
    xb = corrupt(setup, data_step, x[idx]) if faulty else x[idx]
    logits = model(xb)
    loss = torch.nn.functional.cross_entropy(logits, y[idx])
    opt.zero_grad(set_to_none=True)
    loss.backward()
    max_norm = (clip.value or math.inf) if use_steer else math.inf
    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm).item()
    opt.step()
    sched.step()
    lv = loss.item()
    acc = (logits.argmax(1) == y[idx]).float().mean().item()
    lr_now = opt.param_groups[0]["lr"]
    if use_steer:
        in_probe = steer._run._probe is not None
        if in_probe:
            probe_iters += 1
        else:
            mainline.append({"loss": lv if math.isfinite(lv) else None, "lr": lr_now, "grad_norm": grad_norm,
                             "clip": clip.value})
        steer.step(it, loss=lv, acc=acc, grad_norm=grad_norm, lr=lr_now)
        time.sleep(a.sleep)
    else:
        mainline.append({"loss": lv if math.isfinite(lv) else None, "lr": lr_now, "grad_norm": grad_norm,
                         "clip": 0.0})
        nan_streak = nan_streak + 1 if not math.isfinite(lv) else 0
        if nan_streak >= 50:  # the weights are NaN; nothing more will happen to this run
            mainline += [{"loss": None, "lr": lr_now, "grad_norm": None, "clip": 0.0}] * (a.iters - it - 1)
            break

finish("finished", a.iters)
if use_steer:
    steer.finish()
