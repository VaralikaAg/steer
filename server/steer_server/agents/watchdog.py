"""Watchdog: cheap rules on every metrics batch. Pauses a diverging run and wakes the Doctor.

NaN and single-step spikes are caught in the training process by the SDK guardrail (which also
checkpoints); the Watchdog reacts to that event and adds the trends only a longer window shows.
"""
from statistics import fmean

from .base import Agent, on

WINDOW = 100        # points per comparison window
RISE_FACTOR = 1.5   # recent window mean vs the one before it
PLATEAU_GAIN = 0.005
COOLDOWN = 500      # steps before the same rule may fire again


class Watchdog(Agent):
    name = "watchdog"

    def __init__(self) -> None:
        super().__init__()
        self.reset()

    def reset(self) -> None:
        self.fired: dict[str, int] = {}  # rule -> step it last fired at
        self.since = -1  # trends only compare points after the latest parameter change

    def _ready(self, rule: str, step: int) -> bool:
        if step - self.fired.get(rule, -COOLDOWN) < COOLDOWN:
            return False
        self.fired[rule] = step  # claim before awaiting, so concurrent batches don't double-fire
        return True

    @on("change_applied")
    async def rebaseline(self, msg, run):
        self.since = int(msg.get("step") or 0)

    @on("event")
    async def guardrail(self, msg, run):
        if msg.get("kind") == "guardrail":
            await run.wake("doctor", f"The training process tripped its guardrail: {msg.get('message')}", urgent=True)

    @on("metrics")
    async def trends(self, msg, run):
        name = run.loss_name()
        if name is None or run.status != "running":
            return
        values = [v for s, v in run.history[name] if s > self.since]
        if len(values) < 2 * WINDOW:
            return
        recent, before = fmean(values[-WINDOW:]), fmean(values[-2 * WINDOW:-WINDOW])
        if before > 0 and recent > RISE_FACTOR * before and self._ready("rising", run.step):
            reason = (f"The {name} curve is rising: the last {WINDOW} steps average {recent:.4g}, "
                      f"up from {before:.4g} in the {WINDOW} before.")
            await run.act(self.name, "pause", reason)
            await run.wake("doctor", reason, urgent=True)
            return
        acc = next((n for n in run.history if "acc" in n), None)
        accs = [v for s, v in run.history[acc] if s > self.since] if acc else []
        if len(accs) >= 4 * WINDOW:
            recent, first = fmean(accs[-WINDOW:]), fmean(accs[:WINDOW])
            margin = 0.01 if 0 <= min(accs) and max(accs) <= 1 else 1  # fraction vs percent scale
            if recent <= first + margin and self._ready("dead", run.step):
                reason = (f"{acc} hasn't improved: the last {WINDOW} steps average {recent:.3g}, "
                          f"vs {first:.3g} in the first {WINDOW} after step {max(self.since, 0)}.")
                await run.act(self.name, "pause", reason)
                await run.wake("doctor", reason, urgent=True)
                return
        if len(values) >= 4 * WINDOW:
            recent, before = fmean(values[-2 * WINDOW:]), fmean(values[-4 * WINDOW:-2 * WINDOW])
            gain = (before - recent) / abs(before) if before else 0.0
            if abs(gain) < PLATEAU_GAIN and self._ready("plateau", run.step):
                reason = (f"The {name} curve has flattened: {gain:+.1%} over the last {2 * WINDOW} steps "
                          f"({before:.4g} to {recent:.4g}).")
                await run.say(self.name, reason, kind="alert")
                await run.wake("doctor", reason)
