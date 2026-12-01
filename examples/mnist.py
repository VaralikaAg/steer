"""Kaggle Digit Recognizer (MNIST, 42k labelled digits) under Steer: a small CNN, about 10 s per epoch on a T4/P100.

    STEER_API_KEY=sk_... STEER_SERVER=https://your-steer python examples/mnist.py

MNIST_CSV: path to the competition's train.csv (default: found under /kaggle/input). Without one (e.g. on Slurm),
torchvision's MNIST is used from MNIST_ROOT (default ./data), downloaded on first use.
MNIST_MAX_LR=3.0 warms up to a far-too-high learning rate for the agents to catch. MNIST_EPOCHS (default 15).
MNIST_WIDTH (default 64) scales the conv channels: raise it if epochs are much faster than 10 s, lower it if slower.
"""
import glob
import os
import time

import numpy as np
import pandas as pd
import torch
from torch import nn

import steer


def load_digits() -> tuple[torch.Tensor, torch.Tensor]:
    """(images as float [N, 1, 28, 28] in 0..1, labels)."""
    found = sorted(glob.glob("/kaggle/input/**/digit-recognizer/train.csv", recursive=True))
    if csv := os.getenv("MNIST_CSV") or (found[0] if found else None):
        df = pd.read_csv(csv)
        images = torch.tensor(df.drop(columns="label").to_numpy(np.float32) / 255.0).view(-1, 1, 28, 28)
        return images, torch.tensor(df["label"].to_numpy(), dtype=torch.long)
    import torchvision
    ds = torchvision.datasets.MNIST(os.getenv("MNIST_ROOT", "data"), train=True, download=True)
    return ds.data.float().div(255).unsqueeze(1), ds.targets


device = "cuda" if torch.cuda.is_available() else "cpu"
EPOCHS = int(os.getenv("MNIST_EPOCHS", "15"))
MAX_LR = float(os.getenv("MNIST_MAX_LR", "0.05"))
WIDTH = int(os.getenv("MNIST_WIDTH", "64"))
BATCH = 64

x, y = load_digits()
x = (x - 0.1307) / 0.3081
# The whole dataset fits on the GPU, so batches are index slices: no DataLoader overhead.
x, y = x.to(device), y.to(device)
gen = torch.Generator().manual_seed(0)
order = torch.randperm(len(x), generator=gen)
val_idx, train_idx = order[:2000].to(device), order[2000:].to(device)
steps_per_epoch = len(train_idx) // BATCH


def block(c_in: int, c_out: int) -> nn.Sequential:
    return nn.Sequential(nn.Conv2d(c_in, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU())


w = WIDTH
model = nn.Sequential(
    block(1, w), block(w, w), nn.MaxPool2d(2),            # 28 -> 14
    block(w, 2 * w), block(2 * w, 2 * w), nn.MaxPool2d(2),  # 14 -> 7
    block(2 * w, 4 * w), nn.AdaptiveAvgPool2d(1), nn.Flatten(),
    nn.Dropout(0.1), nn.Linear(4 * w, 10),
).to(device)
dropout = model[-2]
optimizer = torch.optim.SGD(model.parameters(), lr=MAX_LR, momentum=0.9, weight_decay=5e-4)
scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=MAX_LR, total_steps=EPOCHS * steps_per_epoch)

steer.init(run_name="mnist-cnn", model=model, optimizer=optimizer, scheduler=scheduler)
steer.param("lr", MAX_LR, min=1e-6, max=max(1.0, MAX_LR))  # applied to the optimizer + scheduler automatically
steer.param("weight_decay", 5e-4, min=0.0, max=1e-2)
clip = steer.param("grad_clip", 0.0, min=0.0, max=100.0)  # 0 = off
drop = steer.param("dropout", 0.1, min=0.0, max=0.8)

step = 0
for epoch in range(EPOCHS):
    model.train()
    started = time.time()
    perm = train_idx[torch.randperm(len(train_idx), device=device)]
    for i in range(steps_per_epoch):
        idx = perm[i * BATCH:(i + 1) * BATCH]
        dropout.p = drop.value
        logits = model(x[idx])
        loss = nn.functional.cross_entropy(logits, y[idx])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        grad_norm = nn.utils.clip_grad_norm_(model.parameters(), clip.value or float("inf"))
        optimizer.step()
        scheduler.step()
        metrics = {"loss": loss.item(), "acc": (logits.argmax(1) == y[idx]).float().mean().item(),
                   "lr": optimizer.param_groups[0]["lr"], "grad_norm": grad_norm.item(), "epoch": epoch}
        if i == steps_per_epoch - 1:  # end of epoch: add held-out accuracy
            model.eval()
            with torch.no_grad():
                metrics["val_acc"] = (model(x[val_idx]).argmax(1) == y[val_idx]).float().mean().item()
            model.train()
        steer.step(step, **metrics)
        step += 1
    print(f"epoch {epoch + 1}/{EPOCHS}: {time.time() - started:.1f}s, loss {metrics['loss']:.4f}, "
          f"val_acc {metrics['val_acc']:.4f}", flush=True)
steer.finish()
