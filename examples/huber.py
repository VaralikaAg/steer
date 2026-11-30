"""Regression with Huber loss whose delta and loss weights you change live from the dashboard. CPU, seconds.

    STEER_API_KEY=sk_... STEER_SERVER=http://localhost:8010 python examples/huber.py

loss = w_huber * huber(pred, y, delta=huber_delta) + w_mse * mse(pred, y). The targets have 5% outliers, so
lowering huber_delta (more L1-like) or w_mse (less outlier pull) visibly changes the fit; `huber` and `mse`
are logged unweighted so you can tell a weight change from a real improvement.
"""
import os
import time

import torch
import torch.nn.functional as F

import steer

torch.manual_seed(0)
x = torch.randn(4096, 16)
y = x @ torch.randn(16) + 0.1 * torch.randn(4096)
y[torch.rand(4096) < 0.05] += 20.0  # outliers: where Huber beats MSE
model = torch.nn.Sequential(torch.nn.Linear(16, 64), torch.nn.ReLU(), torch.nn.Linear(64, 1))
optimizer = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9)
STEPS, SLEEP = int(os.getenv("STEPS", "3000")), float(os.getenv("SLEEP", "0.05"))

steer.init(run_name=os.getenv("NAME", "huber"), model=model, optimizer=optimizer)
steer.param("lr", 0.01, min=1e-6, max=1.0)
delta = steer.param("huber_delta", 1.0, min=0.01, max=10.0)
w_huber = steer.param("w_huber", 1.0, min=0.0, max=10.0)
w_mse = steer.param("w_mse", 0.0, min=0.0, max=10.0)

for step in range(STEPS):
    idx = torch.randint(0, len(x), (128,))
    pred = model(x[idx]).squeeze(1)
    huber = F.huber_loss(pred, y[idx], delta=delta.value)
    mse = F.mse_loss(pred, y[idx])
    loss = w_huber.value * huber + w_mse.value * mse
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()
    steer.step(step, loss=loss.item(), huber=huber.item(), mse=mse.item())
    time.sleep(SLEEP)
steer.finish()
