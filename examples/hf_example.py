"""Hugging Face Trainer with Steer: one callback. CPU, a few seconds, no downloads.

    STEER_API_KEY=sk_... STEER_SERVER=http://localhost:8010 python examples/hf_example.py

Needs `pip install 'transformers[torch]'` (the Trainer needs accelerate). The Trainer's logs show live in Steer,
and an lr change from the dashboard lands between steps, keeping the linear schedule's shape.
"""
import time

import torch
from transformers import Trainer, TrainerCallback, TrainingArguments

from steer.integrations import SteerTrainerCallback

torch.manual_seed(0)
w = torch.randn(16, 1)
data = [{"x": (x := torch.randn(16)), "labels": x @ w} for _ in range(2048)]


class Regressor(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.lin = torch.nn.Linear(16, 1)

    def forward(self, x, labels):
        return {"loss": torch.nn.functional.mse_loss(self.lin(x), labels)}


class Slow(TrainerCallback):  # slow enough to click things in the dashboard
    def on_step_end(self, *args, **kwargs):
        time.sleep(0.01)


args = TrainingArguments(output_dir="hf-example-out", max_steps=300, per_device_train_batch_size=64,
                         learning_rate=0.05, logging_steps=5, report_to="none", save_strategy="no",
                         use_cpu=True, remove_unused_columns=False)
Trainer(model=Regressor(), args=args, train_dataset=data,
        callbacks=[SteerTrainerCallback(run_name="hf-example"), Slow()]).train()
