# steer-ml

**Steer is an agent crew that lives inside your training run.** It watches the run, diagnoses problems, and runs its own short experiments from the current checkpoint. It applies the winning fix and remembers what worked, all within limits you set.

This package is the Python SDK. It connects your training loop to a Steer server, which runs the agents and the live dashboard.

- **Live demo:** https://steer-kzir.onrender.com
- **Docs:** https://steer-kzir.onrender.com/docs/
- **Source and server:** https://github.com/VaralikaAg/steer
- **Benchmark:** https://github.com/VaralikaAg/steer/tree/main/benchmark

## Install

```bash
pip install steer-ml                 # the SDK (needs only websockets and pydantic)
pip install "steer-ml[mcp]"          # plus `steer mcp`, to drive runs from Claude or any MCP client
```

## Use it

Sign up on a Steer server (the live demo above, or your own), create a project and an API key, then:

```python
import steer

steer.init(model=model, optimizer=opt, scheduler=sched)   # reads STEER_API_KEY and STEER_SERVER
lr = steer.param("lr", 3e-4, min=1e-6, max=1e-2)          # change it live from the dashboard
for step, batch in enumerate(loader):
    loss = train_step(batch)
    steer.step(step, loss=loss)    # safe point: apply changes, pause, checkpoint, guardrails, probes
```

```bash
STEER_API_KEY=sk_... STEER_SERVER=https://steer-kzir.onrender.com python train.py
```

The SDK prints a link to the run's live dashboard. Training never waits on the server: if it's unreachable, the SDK buffers and retries in the background.

## What the agents do

| Agent | What it does |
|---|---|
| **Watchdog** | Rules, no model. Pauses the run when the loss rises or a guardrail trips (NaN, loss spike), and raises an alert when it flattens. |
| **Doctor** | An LLM (Groq, Anthropic, OpenAI, OpenRouter or Ollama, with your key) reads the curves and proposes up to 4 fixes, each checked against the param's bounds. |
| **Experimenter** | Trains each fix for up to 100 steps from the same snapshot, rewinds, and applies the winner. |
| **Scribe** | Keeps a plain-language journal, turns each change into a lesson for later runs, and writes a post-mortem. |

Every action goes through a policy you set per run: suggest only, approve parameter changes yourself (default), or let it act within bounds. Restarts always need a person.

## Also in the SDK

- `steer.attempts()`: restart a live run from fresh weights or a checkpoint, in the same process.
- `steer.oom_guard()`: on CUDA out-of-memory, skip the step and halve the batch size.
- `STEER_OVERRIDES='{"lr": 0.001}' python train.py`: re-run with changed params.
- Integrations: PyTorch Lightning (`steer.SteerCallback`), Hugging Face Trainer (`steer.SteerTrainerCallback`), W&B (`steer.attach_wandb()`), DDP, Colab, Kaggle and Slurm.

MIT licensed.
