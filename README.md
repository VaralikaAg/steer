# Steer

**Steer is an agent crew that lives inside your training run.** It watches the run, diagnoses problems, and runs its own short experiments from the current checkpoint. It applies the winning fix and remembers what worked, all within limits you set. You can write a new agent in about 20 lines.

![Steer demo: live charts, a learning-rate change, then the Activity tab](docs/demo.gif)

**New here?** The [60-second quickstart](docs/quickstart.md) gets a live run on your dashboard. Full docs live in [`docs/`](docs/index.md); preview them with `pip install mkdocs && mkdocs serve`.

![Architecture](docs/architecture.svg)

## Quickstart

```bash
# 1. Install the server and SDK, build the dashboard, start the server
python -m venv .venv
.venv/bin/pip install -r server/requirements.txt -e sdk
(cd web && npm install && npm run build)          # the server serves web/dist
cp .env.example .env                              # COOKIE_SECURE=0 for local http; add an LLM key
.venv/bin/uvicorn steer_server.main:app --app-dir server --port 8000
```

2. Open http://localhost:8000 and sign up with an email and a password of at least 8 characters.
3. Create a project and an API key on the project page. The key (`sk_…`) is shown once.
4. Run the example (CIFAR-10 ResNet-18; `pip install torch torchvision datasets`):

```bash
STEER_API_KEY=sk_... STEER_SERVER=http://localhost:8000 .venv/bin/python examples/cifar.py
# CIFAR_MAX_LR=3.0 reproduces a far-too-high learning rate for the agents to catch
```

On Colab, see `examples/cifar_colab.ipynb`. The server must be publicly reachable for Colab to connect, for example through a deployed URL or `cloudflared tunnel --url http://localhost:8000`.

### Instrumenting your own loop

Install the SDK anywhere you train (Colab, Kaggle, a terminal or a Slurm job) with `pip install steer-ml`.

```python
import steer
steer.init(model=model, optimizer=opt, scheduler=sched)       # reads STEER_API_KEY / STEER_SERVER
lr = steer.param("lr", 3e-4, min=1e-6, max=1e-2)              # applied to optimizer + scheduler automatically
for step, batch in enumerate(loader):
    loss = train_step(batch)
    steer.step(step, loss=loss)    # safe point: apply changes, pause, checkpoint, guardrails, probes
```

Once connected, the SDK prints the run's dashboard link (`steer: watch this run live at https://…/#/runs/12`). Training never waits on the server. If the server is unreachable, the SDK buffers and keeps retrying in the background. If the job gets SIGTERM (e.g. a Slurm time limit), the run is closed as crashed with that reason instead of being left "disconnected"; a SIGTERM handler your script already set still runs.

### Re-running with changes

Steer can't restart a process that has ended. On a run that crashed, finished or disconnected, the **Re-run with changes** panel on the run page builds the command for you (Terminal, Slurm or Colab/Kaggle) from the run's last param values plus your edits:

```bash
STEER_OVERRIDES='{"lr":0.001,"weight_decay":0.0005}' python train.py    # or: ... sbatch train.sh
```

`steer.param()` replaces its default with the override, checked against the same bounds as a live change, and applies it to the optimizer the same way. A bad value stops the script at startup, and a name the script never registers is logged as a warning. The `rerun_command` MCP tool returns the same commands.

### Restarting a live run

A run that is still running or paused can start over in the same process, on the same run page, from fresh weights or one of its checkpoints, with optional param edits. Wrap the loop in attempts and build the data loader inside it:

```python
for attempt in steer.attempts():
    with attempt:                               # a Restart from the dashboard ends the attempt here
        for step, batch in enumerate(loader):
            ...
            steer.step(step, loss=loss)
```

Each attempt counts its steps from 0, and the chart draws one line per attempt. A restart always needs a person's approval. Under DDP, `attempts()` runs once and the Restart button stays hidden. See [docs/restart.md](docs/restart.md).

## The agent crew

| Agent | Woken by | What it does |
|---|---|---|
| **Watchdog** | every metrics batch, SDK guardrail events | Rules, no model. If the mean of the last 100 loss points is 1.5× the 100 before, it pauses the run and wakes the Doctor. If the loss is flat (change under 0.5% across 400 points), it raises an alert and wakes the Doctor. When the SDK guardrail trips (NaN, or a loss above 3× the recent mean that also reaches a quarter of the run's starting loss; the SDK checkpoints and pauses), it wakes the Doctor. |
| **Doctor** | Watchdog, or **Ask** on the dashboard | An LLM reads the curves, params, optimizer, recent journal and lessons from earlier runs. It calls `propose_fixes` with a diagnosis and up to 4 fixes. Fixes are checked against each param's schema; an invalid answer is retried once and never applied. Automatic wakes less than 200 steps apart are ignored. |
| **Experimenter** | the Doctor proposing more than one fix | Probes the fixes: the current settings and each fix train for up to 100 steps from the same snapshot, then the run rewinds. The variant with the lowest mean loss over the second half of its branch wins and is applied through the policy. A branch counts as diverged if its loss goes non-finite, or if the mean of its last tenth is above 3× the mean of its first tenth. |
| **Scribe** | changes, probe results, metrics, run end | Writes a plain-language journal. Turns each numeric param change into a **lesson** by comparing 100 loss points before and after. Writes a post-mortem at run end, using an LLM if one is configured and a template otherwise. |

The Doctor needs an LLM key. Without one, it says it's off and the other agents still work.

### Policy

Every agent action goes through `policy.check()` (`server/steer_server/policy.py`). Set it per run on the dashboard:

- `autonomy`:
  - `suggest`: every action becomes a suggestion card for a person.
  - `approve` (default): `pause`, `checkpoint` and probes within budget run on their own. Parameter changes wait for a person.
  - `auto`: anything inside the limits runs on its own.
- `bounds` per param. `lr_may_increase` (default false). `max_actions_per_hour` (default 4). `probe_budget_steps`: the most extra training steps one probe may cost (default 600).

A blocked action becomes a suggestion card on the dashboard and, if alerts are set up, a phone notification. Applying one card dismisses that agent's other pending cards.

### Speculative probing

The SDK snapshots the model, optimizer, scheduler, RNG state and params. It trains each variant for M steps, restores the snapshot, and reports per-branch curves. The dashboard shows these as a probe race. The probe runs inside your one process on your one GPU, and the run's step counter continues from where the probe started. Branches are compared on `loss` (lower is better); pick another metric with `steer.init(probe_metric="val_ce")`. Without one, a metric ending in `loss` is used, else the first metric the run reports.

### Memory (lessons)

Lessons (symptom, fix, `outcome_delta` = relative change in loss) are stored per project. The Doctor's prompt includes lessons from the project's other runs: same model and optimizer first, then same optimizer, then the rest. They're listed on the project page.

### Phone alerts

When an agent creates a suggestion card, it's sent through [ntfy](https://ntfy.sh). To set this up, set `NTFY_TOPIC` and subscribe to that topic in the ntfy app. The notification gets a link to the run, and Approve/Veto buttons, once `STEER_PUBLIC_URL` and `SECRET_KEY` are also set. The buttons are HMAC-signed, valid for 2 hours, and work once (a suggestion can only be resolved while pending). Only the run name and the proposal are sent to the topic.

### OOM rescue

```python
bs = steer.param("batch_size", 256, min=8)
for batch in loader:
    with steer.oom_guard():                # halves "batch_size" by default; oom_guard(halve="micro_batch")
        train_on(batch[: bs.value])
```

If CUDA runs out of memory, the step is skipped and the param is halved. This is logged as a change by `oom_rescue`. If the param can't go lower (below its `min`, or already 1), the error is raised as usual. Other exceptions pass through untouched.

### Impact counter

A fix counts when an agent applied it, or when a person applied an agent's suggestion. Each one counts as a **restart avoided**: without it, the run would have been killed and restarted, losing the time trained so far. **GPU time saved** is, for each such fix, the time from run start to the fix. **$ saved** is GPU time × `STEER_GPU_USD_PER_HOUR`. Probe overhead isn't subtracted. Projects and runs report these numbers.

### Write your own agent / drive runs from Claude

- [docs/plugins.md](docs/plugins.md): the plugin API, and the 20-line `GradClipAgent` (`examples/agents/grad_clip.py`).
- [docs/mcp.md](docs/mcp.md): `steer mcp`, which exposes your runs as MCP tools for Claude Code, Claude Desktop or any MCP client.

## Configuration

Server (`.env` in the directory you start it from):

| Variable | Default | Purpose |
|---|---|---|
| `DATABASE_URL` | `sqlite:///./steer.db` | SQLite locally. For Postgres or Supabase, use the pooler URL; `postgres://` is rewritten to psycopg 3. |
| `STEER_DB_SCHEMA` | `steer` | Postgres schema for Steer's tables (kept out of Supabase's exposed `public`). |
| `COOKIE_SECURE` | `1` | Set `0` for local http; keep `1` behind https. |
| `STEER_LLM` | auto | Fallback chain, e.g. `groq:openai/gpt-oss-120b,anthropic:claude-sonnet-5-5`. Providers: `groq`, `anthropic`, `openai`, `openrouter`, `ollama`. If unset, any provider whose key is set is used. `off` disables the LLM. |
| `GROQ_API_KEY`, `ANTHROPIC_API_KEY`, `OPENAI_API_KEY`, `OPENROUTER_API_KEY` | | LLM provider keys. |
| `STEER_AGENTS` | | Comma-separated plugin `.py` paths or module names, loaded next to the built-in agents. |
| `STEER_GPU_USD_PER_HOUR` | `0.35` | Price used by the impact counter (default: a T4 on demand). |
| `STEER_RECONNECT_GRACE` | `30` | Seconds the agents keep a run's state after its socket drops, waiting for a reconnect. |
| `NTFY_TOPIC` | | Turns on phone alerts. Use a long random secret: anyone who knows the topic can read alerts and tap Approve. |
| `NTFY_SERVER` | `https://ntfy.sh` | ntfy server. |
| `STEER_PUBLIC_URL` | | Public dashboard URL, used for the alert's link and buttons. |
| `SECRET_KEY` | | Signs the phone Approve/Veto links (`python -c "import secrets; print(secrets.token_urlsafe(32))"`). |

SDK and `steer mcp`: `STEER_API_KEY`, `STEER_SERVER` (default `http://localhost:8000`), and for `steer mcp` also `STEER_EMAIL` and `STEER_PASSWORD`.

## Tests

```bash
.venv/bin/python -m pytest -q tests/              # SQLite; LLM forced off and mocked
TEST_DATABASE_URL=postgresql://... .venv/bin/python -m pytest -q tests/   # same suite on Postgres (schema steer_test)
cd web && npm run build && npm run lint
```

## Layout

`sdk/steer/` is the SDK and `steer mcp`. `server/steer_server/` is the FastAPI app: `agents/`, `policy.py`, `memory.py`, `notify.py`, `llm.py`, `ws.py`, `api.py`. `web/` is the React + Vite dashboard. `examples/` holds the CIFAR script, the Colab notebook and the GradClip plugin.

## Roadmap / not built yet

- No email verification or password reset yet. GitHub/Google login is planned (an `oauth_accounts` table).
- The event bus and login rate limiter live in one process. Scaling out needs Postgres LISTEN/NOTIFY or Redis.
- There's no `steer agent add` CLI. Plugins are loaded with `STEER_AGENTS`.
- `steer mcp` logs in with email and password. There are no scoped MCP tokens.
- Multi-GPU is DDP only (rank 0 talks to Steer and broadcasts each command). Probes are off under DDP, and FSDP isn't supported yet. See [Big models](docs/big-models.md).
- Planned: a cross-machine fork daemon, fleet-wide agents, shared community memory, and an RL-learned autopilot policy.

## License

MIT. See [LICENSE](LICENSE).
