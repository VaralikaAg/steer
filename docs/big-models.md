# Big models: probe memory and multi-GPU

## Probe snapshots (`probe_snapshot`)

A probe tries a few settings for some steps each, then rewinds the run to where it started. To rewind, Steer keeps a
snapshot of the model, optimizer, scheduler and RNG state. Choose where that snapshot is kept:

```python
steer.init(..., model=model, optimizer=opt, probe_snapshot="cpu")  # the default
```

| Value | Snapshot kept in | Use it when |
|-------|------------------|-------------|
| `"cpu"` (default) | CPU memory (a copy of every tensor) | The model and optimizer state fit in RAM. |
| `"disk"` | A temp file written with `torch.save`, deleted when the probe ends | RAM is tight. The file goes to the system temp folder; set `TMPDIR` to put it somewhere bigger. |
| `"off"` | Nothing | You don't want probes at all. |

- The snapshot never sits on the GPU, so a probe doesn't double GPU memory.
- The restore is exact, bit for bit, including the optimizer state (Adam moments and step counts) and the RNG state.
  After the probe, training continues exactly as if the probe had never run.
- With `"disk"`, the temp file is deleted when the probe ends. It is also deleted if the probe fails or the training
  loop stops mid-probe.
- With `"off"`, a probe request is refused. The run shows a "Probe refused" event, and agents get a failed probe
  result, so nothing waits for a probe that will never run.

## Multi-GPU (DDP)

Call `steer.init()` on **every rank**, after `torch.distributed.init_process_group()`, and register the same params
in the same order on every rank:

```python
import torch.distributed as dist
import steer

dist.init_process_group("nccl")                      # first
torch.cuda.set_device(local_rank)
model = DDP(net.to(local_rank), device_ids=[local_rank])
opt = torch.optim.AdamW(model.parameters(), lr=3e-4)

steer.init(api_key="sk_...", model=model, optimizer=opt)   # every rank
lr = steer.param("lr", 3e-4, min=1e-6, max=1e-2)           # every rank, same params

for step, batch in enumerate(loader):
    loss = train_step(batch)
    steer.step(step, loss=loss.item())               # every rank, every step

steer.finish()                                        # every rank
```

How it works:

- Only rank 0 connects to Steer, so the dashboard shows one run. Metrics and the loss guardrail come from rank 0.
  The other ranks open no socket and send nothing.
- At each `steer.step`, rank 0 broadcasts its pending commands with `torch.distributed.broadcast_object_list`, and
  every rank applies them. A change made from the dashboard or by an agent (for example `lr`) lands on all ranks at
  the same step.
- Pause holds every rank at the same step, and resume releases them together.
- Checkpoints are saved by rank 0 only. `steer.checkpoint()` returns `None` on the other ranks.
- Probes are refused on DDP runs for now, with a "Probe refused" event.

Rules to follow:

- Every rank must call `steer.step` the same number of times. It is a collective call, like any other in
  `torch.distributed`.
- If a rank crashes, the others wait at their next `steer.step`, as they would at any collective, until the process
  group times out.
- If `torch.distributed` isn't initialized, or the world size is 1, nothing changes: Steer runs as a single process
  with no broadcast.
- FSDP isn't supported yet.
