"""A script that logs only with wandb.log, handed to Steer with one line. CPU, a few seconds.

    STEER_API_KEY=sk_... STEER_SERVER=http://localhost:8010 python examples/wandb_example.py

W&B runs offline unless you set WANDB_MODE=online. Change lr from the dashboard: it reaches the optimizer, and
the new value shows up in wandb.config and as `steer/lr` in the W&B history.
"""
import os
import time

import torch
import wandb

import steer
from steer.integrations import attach_wandb

torch.manual_seed(0)
x = torch.randn(2048, 16)
y = x @ torch.randn(16, 1)
model = torch.nn.Linear(16, 1)
optimizer = torch.optim.SGD(model.parameters(), lr=0.05)

wandb.init(project="steer-demo", config={"lr": 0.05}, mode=os.getenv("WANDB_MODE", "offline"))
steer.init(run_name="wandb-example", model=model, optimizer=optimizer)
steer.param("lr", 0.05, min=1e-5, max=1.0)
attach_wandb()  # the only new line: every wandb.log below also goes to Steer

for step in range(300):
    idx = torch.randint(0, len(x), (64,))
    loss = torch.nn.functional.mse_loss(model(x[idx]), y[idx])
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    wandb.log({"loss": loss.item(), "train": {"lr": optimizer.param_groups[0]["lr"]}})
    time.sleep(0.01)
steer.finish()
wandb.finish()
