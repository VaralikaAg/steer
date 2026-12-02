# Integrations: W&B, PyTorch Lightning, Hugging Face

Already use one of these? Add one line and your run shows up live in Steer, with live control and the agents.
None of these libraries is needed by `import steer`. Install the one you use:
`pip install "steer-ml[wandb]"`, `"steer-ml[lightning]"` or `"steer-ml[hf]"`.

All three read `STEER_API_KEY` and `STEER_SERVER` from the environment, like `steer.init()`.

## Weights & Biases

Keep logging to W&B. `attach_wandb()` also sends the numbers in every `wandb.log` call to Steer.

```python
import steer, wandb

wandb.init(project="cifar")
steer.init(model=model, optimizer=optimizer)
steer.param("lr", 3e-4, min=1e-6, max=1e-2)
steer.attach_wandb()           # the only new line

for step, batch in enumerate(loader):
    ...
    wandb.log({"loss": loss})  # unchanged: goes to W&B and to Steer
```

- Call `steer.init()` first: `attach_wandb()` raises if it hasn't been called, or if there is no active W&B run
  (pass `run=` to use a specific one).
- Each `wandb.log` call is also Steer's safe point, so you don't need `steer.step()` in the loop.
- **Steps:** Steer uses W&B's step: your `step=` if you pass it, otherwise W&B's own counter.
- **`commit=False`:** values are held back and sent together with the next committed call.
- **What gets sent:** numbers (Python, NumPy, 0-d tensors). Images, histograms, tables and strings stay in W&B only.
  Nested dicts are flattened with `/`: `{"val": {"acc": 0.9}}` becomes `val/acc`.
- **Changes go back to W&B** (`write_config=True`, the default): each change Steer applies, from the dashboard
  or an agent, updates `wandb.config` and is logged as `steer/<param>` (for example `steer/lr`) in the W&B
  history. Turn this off with `steer.attach_wandb(write_config=False)`.
- Calling `attach_wandb()` twice does nothing the second time. It works in W&B offline mode too.

Example: `examples/wandb_example.py`.

## PyTorch Lightning

```python
from steer import SteerCallback

trainer = pl.Trainer(callbacks=[SteerCallback()])
trainer.fit(model, data)
```

- Everything you `self.log(...)` is sent to Steer every training step. A value that hasn't changed since the last
  step (for example last epoch's `val_loss`) isn't sent again.
- The callback starts the Steer run when training starts, with your model, optimizer and scheduler, and finishes it
  when `fit` ends. Pass `steer.init` arguments to it if you need them: `SteerCallback(run_name="resnet", server=...)`.
- `lr` is registered for you from the optimizer. To set bounds or add more params, call `steer.init()` and
  `steer.param(...)` yourself before `fit`: the callback then uses your run and leaves it open.
- **Resuming from a checkpoint:** Lightning restores the old learning rate from the checkpoint. The callback
  re-applies Steer's current values afterwards, so a re-run with changes keeps its new `lr`.
- Multi-GPU (DDP): the callback runs on every rank; only rank 0 talks to Steer, and every rank applies each change at the same step.

Example: `examples/lightning_example.py`.

## Hugging Face Trainer

```python
from steer import SteerTrainerCallback

trainer = Trainer(model=model, args=args, train_dataset=ds, callbacks=[SteerTrainerCallback()])
trainer.train()
```

- Every `logs` dict the Trainer produces (`loss`, `grad_norm`, `learning_rate`...) is sent to Steer.
- Steer gets a safe point after every optimizer step: pause, checkpoints and changes happen there.
- HF callbacks can't change the training loop, so Steer applies changes straight to the optimizer between
  steps. An `lr` change scales the scheduler too, so warmup and decay keep their shape around the new value.
- `lr` is registered for you (the base learning rate, not the warmup's current value). As with Lightning, you can
  call `steer.init()` and `steer.param(...)` yourself first.
- Multi-GPU (DDP): the same as Lightning, every rank applies each change at the same step.

Example: `examples/hf_example.py` (needs `pip install "transformers[torch]"`).
