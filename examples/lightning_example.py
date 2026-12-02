"""PyTorch Lightning with Steer: one callback. CPU, a few seconds.

    STEER_API_KEY=sk_... STEER_SERVER=http://localhost:8010 python examples/lightning_example.py

Everything you `self.log` shows live in Steer, and an lr change from the dashboard lands on the next step.
"""
import time

import lightning.pytorch as pl
import torch

from steer.integrations import SteerCallback

torch.manual_seed(0)
x = torch.randn(2048, 16)
y = x @ torch.randn(16, 1)


class Regressor(pl.LightningModule):
    def __init__(self):
        super().__init__()
        self.lin = torch.nn.Linear(16, 1)

    def training_step(self, batch, _):
        loss = torch.nn.functional.mse_loss(self.lin(batch[0]), batch[1])
        self.log("loss", loss)
        time.sleep(0.01)  # slow enough to click things in the dashboard
        return loss

    def configure_optimizers(self):
        return torch.optim.SGD(self.parameters(), lr=0.05)


data = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(x, y), batch_size=64, shuffle=True)
trainer = pl.Trainer(accelerator="cpu", max_steps=300, logger=False, enable_checkpointing=False,
                     callbacks=[SteerCallback(run_name="lightning-example")])
trainer.fit(Regressor(), data)
