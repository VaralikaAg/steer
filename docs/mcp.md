# `steer mcp`: let Claude babysit your training

`steer mcp` exposes your Steer runs as MCP tools over stdio. It logs in with your email and password and calls the same REST API as the dashboard. Your project role (viewer, controller or owner) and each run's agent policy apply unchanged.

## Install

```bash
pip install -e "sdk[mcp]"        # needs mcp>=2 and httpx
claude mcp add steer \
  -e STEER_SERVER=https://your-steer-server \
  -e STEER_EMAIL=you@example.com \
  -e STEER_PASSWORD=... \
  -- steer mcp
```

`python -m steer mcp` works too. For a local http server, start the server with `COOKIE_SECURE=0`; otherwise the session cookie isn't sent over http.

## Tools

| Tool | What it does |
|---|---|
| `list_runs()` | Every run in your projects: id, name, status, step, whether it's connected, model, optimizer, and agent fixes. |
| `run_status(run_id)` | Status, live params with bounds, agent policy, pending suggestions, and each metric's first, min and last value over its last 200 steps. |
| `get_metrics(run_id, name="loss", last=500)` | `[[step, value], ...]` for one metric, at most 100 points over the last `last` steps. |
| `read_journal(run_id, last=30)` | What the agents saw, thought and did, plus events from the training process. |
| `set_param(run_id, name, value)` | Changes a live parameter. It applies at the next step; the training process validates it against its bounds. |
| `pause(run_id)` / `resume(run_id)` | Pauses or resumes training at the next step. |
| `probe(run_id, param, values)` | Races up to 4 values against the current setting from the same snapshot, then rewinds. The winner is applied if the policy allows. Skipped if a probe is already running. |
| `ask_doctor(run_id)` | Asks the Doctor to diagnose the run now. Its diagnosis and fixes show up in `read_journal`. |
| `decide_suggestion(run_id, suggestion_id, apply)` | Applies or dismisses a pending agent suggestion. |
| `rerun_command(run_id, changes)` | For an ended run: returns `STEER_OVERRIDES` and Terminal/Slurm/notebook commands that start the script again with its last params plus `changes`. Steer can't start the process; the user runs it. |

API errors (for example "Run is not connected" or "Requires controller role") are returned to the model as tool errors.

## Example prompts

- "How's my CIFAR run doing? Fix it if it's diverging."
- "Read the journal for run 12 and tell me what the agents changed and why."
- "Probe lr 0.01, 0.003 and 0.001 on run 12 and tell me which won."
- "Approve the Doctor's pending suggestion on my latest run."
