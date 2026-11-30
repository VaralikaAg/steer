# Writing a Steer agent

Plugin agents use the same API as the built-in agents (`server/steer_server/agents/`), and they run in the same runtime.

## The whole example

`examples/agents/grad_clip.py`:

```python
from steer_server.agents import Agent, on

LIMIT = 50.0  # grad norm that counts as exploding


class GradClipAgent(Agent):
    name = "grad_clip"
    fired = False  # once per run; the policy still decides whether it applies or becomes a card

    @on("metrics")
    async def check(self, msg, run):
        norm = run.latest("grad_norm", 0.0)
        if norm > LIMIT and not self.fired:
            self.fired = True
            await run.act(self.name, "set_param", f"Gradient norm hit {norm:.0f} (limit {LIMIT:.0f}).",
                          name="grad_clip", value=1.0)
```

It needs two things from the training script (`examples/cifar.py` does both):

```python
clip = steer.param("grad_clip", 0.0, min=0.0, max=100.0)          # 0 = off
grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), clip.value or float("inf"))
steer.step(step, loss=loss.item(), grad_norm=grad_norm.item())
```

Load it when you start the server:

```bash
STEER_AGENTS=examples/agents/grad_clip.py .venv/bin/uvicorn steer_server.main:app --app-dir server
```

`STEER_AGENTS` takes comma-separated `.py` paths or importable module names. Every `Agent` subclass defined in that module is added. If a file is missing, fails to import, or defines no agent, the server refuses to start rather than running without the agent.

## API

**`Agent`**: subclass it and set `name`; that name is what the journal, suggestions and change log show. Each run gets fresh instances, so instance attributes are per-run state.

**`@on(event)`**: marks an `async def handler(self, msg, run)`. Events (bus messages for this run):

| Event | `msg` |
|---|---|
| `metrics` | `{"step", "points": [{"step", "name", "value"}]}` |
| `event` | SDK events: `{"kind": "guardrail" \| "paused" \| "resumed" \| "checkpoint" \| "oom" \| "rejected" \| "info", "message", "data"}` |
| `change_applied` | `{"step", "name", "old", "new", "author_agent" \| "author_user_id", "suggestion_id"}` |
| `status` | `{"status": "running" \| "paused" \| "finished" \| "crashed" \| "disconnected", "live"}` |
| `probe_started`, `probe_metrics`, `probe_result` | probe progress and per-branch results |
| `wake` | sent by another agent through `run.wake(name, reason, **data)`, as `{"reason", ...data}` |

Handlers run as separate tasks. An exception is logged to the agent feed and doesn't stop the other agents.

**`run` (`RunContext`)**:

| Member | |
|---|---|
| `run.step`, `run.status` | latest step and status |
| `run.history[name]` | deque of `(step, value)`, the last 5000 points per metric |
| `run.latest(name, default)` | the most recent value |
| `run.loss_name()` | `"loss"`, or the first metric ending in `loss` |
| `run.snapshot()` | blocking DB read: params and schemas, policy, recent changes and journal, lessons. Call it as `await asyncio.to_thread(run.snapshot)`. |
| `await run.say(agent, message, kind="thought")` | writes to the agent feed (journal + live dashboards) |
| `await run.act(agent, action, reason, **args)` | `set_param` (`name`, `value`), `pause`, `resume`, `checkpoint`, `probe`. Returns `True` if applied. |
| `await run.suggest(agent, action, reason, **args)` | always parks it as a card for a person |
| `await run.wake(agent, reason, **data)` | wakes another agent (e.g. `"doctor"`) |

## Every action goes through the policy

`run.act()` calls `policy.check()` with the run's policy, the current params and how many actions this run took automatically in the last hour. If the action is allowed and the run is connected, it's sent to the training process and journaled as an action. Otherwise it becomes a suggestion card, with a phone alert if those are set up. So in the default `approve` mode, `GradClipAgent`'s `set_param` waits for a person; in `auto` it applies right away (within `bounds` and `max_actions_per_hour`). A `set_param` sent while the run is paused also resumes it.
