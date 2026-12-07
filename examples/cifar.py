"""CIFAR-10 ResNet-18 under Steer. Change lr from the dashboard and watch the loss bend, or let the agents do it.

    pip install steer-ml torch torchvision datasets
    STEER_API_KEY=sk_... STEER_SERVER=http://localhost:8000 python examples/cifar.py

CIFAR_MAX_LR=3.0 reproduces a classic bug (warming up to a far-too-high learning rate) for the agents to catch.
"""
import os
import sys

import torch
import torchvision
import torchvision.transforms as T
from datasets import load_dataset

import steer

device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
augment = T.Compose([T.RandomCrop(32, padding=4), T.RandomHorizontalFlip(), T.ToTensor(),
                     T.Normalize((0.4914, 0.4822, 0.4465), (0.247, 0.243, 0.261))])
# Hugging Face mirror: the original cs.toronto.edu host is slow and rate-limits.
data = load_dataset("uoft-cs/cifar10", split="train").with_transform(
    lambda b: {"x": [augment(img) for img in b["img"]], "y": b["label"]})
loader = torch.utils.data.DataLoader(data, batch_size=128, shuffle=True, drop_last=True,
                                     num_workers=2 if sys.platform == "linux" else 0)  # spawn (macOS/Windows) can't pickle the lambda

model = torchvision.models.resnet18(num_classes=10).to(device)
EPOCHS = 10
MAX_LR = float(os.getenv("CIFAR_MAX_LR", "0.1"))
optimizer = torch.optim.SGD(model.parameters(), lr=MAX_LR, momentum=0.9, weight_decay=5e-4)
scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=MAX_LR, total_steps=EPOCHS * len(loader))

MAX_STEPS = int(os.getenv("CIFAR_STEPS", "0"))  # 0 = all epochs; else stop after this many loop steps (probe steps count too)
steer.init(run_name=os.getenv("NAME", "cifar-resnet18"), model=model, optimizer=optimizer, scheduler=scheduler,
           guardrails=os.getenv("GUARDRAILS", "1") != "0")  # GUARDRAILS=0: a baseline nothing steps in on
steer.param("lr", MAX_LR, min=1e-6, max=max(1.0, MAX_LR))  # applied to the optimizer + scheduler automatically
steer.param("weight_decay", 5e-4, min=0.0, max=1e-2)
clip = steer.param("grad_clip", 0.0, min=0.0, max=100.0)  # 0 = off; examples/agents/grad_clip.py turns it on

step = 0
for epoch in range(EPOCHS):
    for batch in loader:
        x, y = batch["x"].to(device), batch["y"].to(device)
        logits = model(x)
        loss = torch.nn.functional.cross_entropy(logits, y)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), clip.value or float("inf"))
        optimizer.step()
        scheduler.step()
        acc = (logits.argmax(1) == y).float().mean()
        steer.step(step, loss=loss.item(), acc=acc.item(), lr=optimizer.param_groups[0]["lr"], epoch=epoch,
                   grad_norm=grad_norm.item())
        step += 1
        if step == MAX_STEPS:
            break
    if step == MAX_STEPS:
        break
steer.finish()
