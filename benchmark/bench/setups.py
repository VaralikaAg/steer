"""The broken training setups. Each is a small, CPU-only classification run with one deliberate fault.

The task: a fixed random "teacher" (a linear map plus a small nonlinear term) labels Gaussian inputs into 10 classes; a student MLP learns it.
Every setup uses the same data and model; only the fault differs. `healthy` is the same run with the fault removed,
used as the reference for "recovered".
"""
from dataclasses import dataclass, field

import torch

IN, HID, CLASSES = 32, 128, 10
N_TRAIN, N_VAL, BATCH = 16384, 4096, 128


@dataclass
class Setup:
    name: str
    title: str
    fault: str              # one line, for the table
    optimizer: str          # "sgd" or "adam"
    lr: float               # the configured (possibly broken) learning rate
    healthy_lr: float       # what a sensible person would have used
    fault_step: int = 0     # when the fault starts (0 = from the start)
    lr_mult_after: float = 1.0      # schedule bug: lr is multiplied by this from fault_step on
    outlier_every: int = 0  # corrupt batches: every Nth batch after fault_step has inputs scaled by outlier_scale
    outlier_scale: float = 1.0
    notes: list[str] = field(default_factory=list)


SETUPS = {
    "lr_too_high": Setup(
        "lr_too_high", "Learning rate far too high", "SGD lr 1.0 from step 0 (healthy: 0.05)",
        optimizer="sgd", lr=1.0, healthy_lr=0.05),
    "lr_spike": Setup(
        "lr_spike", "Learning-rate spike mid-run", "a schedule bug multiplies lr by 30 at step 600",
        optimizer="sgd", lr=0.05, healthy_lr=0.05, fault_step=600, lr_mult_after=30.0),
    "exploding_grads": Setup(
        "exploding_grads", "Exploding gradients from bad batches",
        "from step 600, every 25th batch has inputs scaled x100 (a corrupt shard)",
        optimizer="sgd", lr=0.05, healthy_lr=0.05, fault_step=600, outlier_every=25, outlier_scale=100.0),
    "lr_too_low": Setup(
        "lr_too_low", "Stalled run: learning rate far too low", "Adam lr 1e-6 from step 0 (healthy: 1e-3)",
        optimizer="adam", lr=1e-6, healthy_lr=1e-3),
}


def make_data(device: str = "cpu"):
    """Same data for every run and seed (seed 1234), so seeds only change init and batch order."""
    g = torch.Generator().manual_seed(1234)
    teacher_w1 = torch.randn(IN, 64, generator=g)
    teacher_w2 = torch.randn(64, CLASSES, generator=g)
    x = torch.randn(N_TRAIN + N_VAL, IN, generator=g)
    y = (x @ teacher_w1[:, :CLASSES] + 0.5 * torch.tanh(x @ teacher_w1) @ teacher_w2).argmax(1)
    return x[:N_TRAIN], y[:N_TRAIN], x[N_TRAIN:], y[N_TRAIN:]


def make_model():
    return torch.nn.Sequential(torch.nn.Linear(IN, HID), torch.nn.ReLU(), torch.nn.Linear(HID, HID),
                               torch.nn.ReLU(), torch.nn.Linear(HID, CLASSES))


def make_optimizer(setup: Setup, model, lr: float):
    if setup.optimizer == "sgd":
        return torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=1e-4)
    return torch.optim.Adam(model.parameters(), lr=lr)


def lr_schedule(setup: Setup):
    """Multiplier per step: 1 until fault_step, then lr_mult_after (the schedule bug in lr_spike)."""
    return lambda step: setup.lr_mult_after if (setup.lr_mult_after != 1.0 and step >= setup.fault_step) else 1.0


def corrupt(setup: Setup, step: int, xb):
    if setup.outlier_every and step >= setup.fault_step and step % setup.outlier_every == 0:
        return xb * setup.outlier_scale
    return xb
