"""Tiny CPU run for manually testing Steer features in seconds, no dataset download.

    STEER_API_KEY=sk_... STEER_SERVER=http://localhost:8010 python examples/toy.py

Env knobs: LR (0.05), OPT (sgd|adam|adamw), STEPS (3000), SLEEP (0.05 s/step, so you can click things),
NAN_AT / SPIKE_AT (step to inject a NaN loss or a 20x spike), NAME (run name).
"""
import os
import time

import torch

import steer

torch.manual_seed(0)
x = torch.randn(4096, 32)
y = (x @ torch.randn(32, 1)).squeeze(1).gt(0).long()  # linearly separable 2-class problem
model = torch.nn.Sequential(torch.nn.Linear(32, 64), torch.nn.ReLU(), torch.nn.Linear(64, 2))

LR, OPT = float(os.getenv("LR", "0.05")), os.getenv("OPT", "sgd")
optimizer = {"sgd": lambda: torch.optim.SGD(model.parameters(), lr=LR, momentum=0.9, weight_decay=1e-4),
             "adam": lambda: torch.optim.Adam(model.parameters(), lr=LR),
             "adamw": lambda: torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-2)}[OPT]()
STEPS, SLEEP = int(os.getenv("STEPS", "3000")), float(os.getenv("SLEEP", "0.05"))
NAN_AT, SPIKE_AT = int(os.getenv("NAN_AT", "-1")), int(os.getenv("SPIKE_AT", "-1"))

steer.init(run_name=os.getenv("NAME", f"toy-{OPT}-lr{LR}"), model=model, optimizer=optimizer)
steer.param("lr", LR, min=1e-6, max=max(10.0, LR))
steer.param("weight_decay", optimizer.defaults["weight_decay"], min=0.0, max=0.1)
clip = steer.param("grad_clip", 0.0, min=0.0, max=100.0)  # 0 = off
w_l2 = steer.param("w_logit_l2", 0.0, min=0.0, max=1.0)  # live weight of an extra loss term
bs = steer.param("batch_size", 128, min=8, max=4096)

for step in range(STEPS):
    idx = torch.randint(0, len(x), (bs.value,))
    logits = model(x[idx])
    ce = torch.nn.functional.cross_entropy(logits, y[idx])
    loss = ce + w_l2.value * logits.pow(2).mean()
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), clip.value or float("inf"))
    optimizer.step()
    reported = loss.item() * (float("nan") if step == NAN_AT else 20.0 if step == SPIKE_AT else 1.0)
    steer.step(step, loss=reported, ce=ce.item(), grad_norm=grad_norm.item(), lr=optimizer.param_groups[0]["lr"])
    time.sleep(SLEEP)
steer.finish()
