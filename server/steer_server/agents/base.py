"""Agent runtime: one observe -> think -> act loop per live run.

    class GradClipAgent(Agent):
        name = "grad_clip"

        @on("metrics")
        async def check(self, msg, run):
            if run.latest("grad_norm", 0) > 50:
                await run.act(self.name, "set_param", "grad norm exploding", name="grad_clip", value=1.0)

Handlers get every bus message of their event type ("metrics", "event", "change_applied", "status") plus
"wake" when another agent calls `run.wake(name, reason)`. Every action goes through `policy.check()`:
allowed actions reach the training process, the rest become suggestion cards for a person. When the run
restarts (an `attempt` event), its history is cleared and every agent's `reset()` drops per-attempt state.
"""
import asyncio
import logging
import math
import os
import time
from collections import defaultdict, deque
from pathlib import PureWindowsPath
from typing import Any

from sqlalchemy import select

from .. import memory, notify, policy
from ..bus import bus, commands_for, restartable, send_to_run
from ..db import Change, Journal, Metric, Param, Run, SessionLocal, Suggestion

log = logging.getLogger("steer.agents")

HISTORY_POINTS = 5000  # per metric, what agents can look back over
# Bus message types handed to agents (plus "wake", sent agent to agent).
DISPATCHED = ("metrics", "event", "change_applied", "status", "probe_started", "probe_metrics", "probe_result")
RECONNECT_GRACE = float(os.getenv("STEER_RECONNECT_GRACE", "30"))  # seconds agents outlive a dropped socket
TASK_GRACE = 120.0  # seconds in-flight agent work (a diagnosis, a post-mortem) may finish after the run ends


def on(event: str):
    """Mark an async method as the handler for one event type."""
    def mark(fn):
        fn._steer_event = event
        return fn
    return mark


class Agent:
    name = "agent"

    def __init__(self) -> None:
        self.handlers: dict[str, list] = defaultdict(list)
        for attr in dir(type(self)):
            fn = getattr(type(self), attr, None)
            if event := getattr(fn, "_steer_event", None):
                self.handlers[event].append(getattr(self, attr))

    def reset(self) -> None:
        """The run restarted (a new attempt): drop state about the old attempt, e.g. cooldowns."""


def fmt(v: Any) -> str:
    return f"{v:.4g}" if isinstance(v, float) else str(v)


def restart_source(source: str) -> str:
    return "fresh weights" if source == "fresh" else f"checkpoint {PureWindowsPath(source).name}"  # either separator


def describe(action: str, args: dict, done: bool, resume: bool = False) -> str:
    if action == "restart":
        edits = ", ".join(f"{k} {fmt(v)}" for k, v in args["params"].items())
        return (f"{'Restarted' if done else 'Restart'} the run from {restart_source(args['source'])}"
                + (f" with {edits}" if edits else ""))
    if action == "set_param":
        text = f"Set {args['name']} to {fmt(args['value'])}"
        return text + " and resumed the run" if resume else text
    if action == "probe":  # done means sent: the result arrives later
        text = f"{len(args['variants'])} variants for {args['steps']} steps each"
        return f"Started testing {text}" if done else f"Test {text}"
    return {"pause": ("Pause the run", "Paused the run"), "resume": ("Resume the run", "Resumed the run"),
            "checkpoint": ("Save a checkpoint", "Saved a checkpoint")}[action][done]


class RunContext:
    """What an agent sees of one run (`run` in handlers), and the only way it can act on it."""

    def __init__(self, run_id: int, agents: list[Agent]):
        self.run_id = run_id
        self.agents = agents
        self.step = 0
        self.status = "running"
        self.history: dict[str, deque[tuple[int, float]]] = defaultdict(lambda: deque(maxlen=HISTORY_POINTS))
        self._applied: deque[float] = deque()  # monotonic times of automatic actions, for the hourly limit
        self._tasks: set[asyncio.Task] = set()
        self.task: asyncio.Task | None = None
        self.closing: asyncio.Task | None = None
        self.queue: asyncio.Queue | None = None

    # ----- observe -----
    @property
    def attempt(self) -> int | None:
        """The run's current attempt, or None if it can't restart."""
        return restartable.get(self.run_id)

    def latest(self, metric: str, default: float | None = None) -> float | None:
        h = self.history.get(metric)
        return h[-1][1] if h else default

    def loss_name(self) -> str | None:
        names = [n for n in self.history if n == "loss" or n.endswith("loss")]
        return "loss" if "loss" in names else (sorted(names) or [None])[0]

    def snapshot(self) -> dict:
        """Run facts from the database (blocking; call through asyncio.to_thread)."""
        with SessionLocal() as db:
            run = db.get(Run, self.run_id)
            params = db.scalars(select(Param).where(Param.run_id == self.run_id).order_by(Param.name)).all()
            changes = db.scalars(select(Change).where(Change.run_id == self.run_id)
                                 .order_by(Change.id.desc()).limit(10)).all()
            journal = db.scalars(select(Journal).where(Journal.run_id == self.run_id)
                                 .order_by(Journal.id.desc()).limit(15)).all()
            return {
                "project_id": run.project_id, "lessons": memory.lessons_for(db, run),
                "name": run.name, "model_family": run.model_family, "optimizer": run.optimizer,
                "status": run.status, "step": run.current_step, "policy": policy.load(run.policy),
                "attempt": self.attempt,
                "params": {p.name: {"value": p.current_value, "schema": p.json_schema} for p in params},
                "changes": [{"step": c.step, "param": c.param, "old": c.old_value, "new": c.new_value,
                             "by": c.author_agent or "a person"} for c in reversed(changes)],
                "journal": [{"step": j.step, "agent": j.agent, "kind": j.kind, "message": j.message}
                            for j in reversed(journal)],
            }

    # ----- act -----
    async def say(self, agent: str, message: str, kind: str = "thought", data: dict | None = None) -> None:
        """Write to the agent feed (journal + live dashboards)."""
        def write():
            with SessionLocal() as db:
                j = Journal(run_id=self.run_id, step=self.step, agent=agent, kind=kind, message=message[:2000],
                            data=data)
                db.add(j)
                db.commit()
                return {"id": j.id, "step": j.step, "agent": agent, "kind": kind, "message": j.message,
                        "data": data, "created_at": j.created_at.isoformat()}
        bus.publish(self.run_id, {"type": "agent", "entry": await asyncio.to_thread(write)})

    async def suggest(self, agent: str, action: str, reason: str, why: str | None = None, announce: bool = True,
                      **args) -> None:
        """Put a card in front of a person instead of acting. announce=False skips the feed entry."""
        def write():
            with SessionLocal() as db:
                s = Suggestion(run_id=self.run_id, step=self.step, agent=agent, action=action, args=args,
                               reason=reason[:2000])
                db.add(s)
                db.commit()
                return suggestion_out(s)
        out = await asyncio.to_thread(write)
        bus.publish(self.run_id, {"type": "suggestion", "suggestion": out})
        await notify.suggestion_created(self.run_id, out)
        if not announce:
            return
        note = f" Waiting for a person: {why}." if why else ""
        await self.say(agent, f"Suggested: {describe(action, args, False)}. {reason}{note}", kind="suggestion")

    async def act(self, agent: str, action: str, reason: str, **args) -> bool:
        """Apply the action if the policy allows it, otherwise suggest it. True if applied."""
        snap = await asyncio.to_thread(self.snapshot)
        now = time.monotonic()
        while self._applied and now - self._applied[0] > 3600:
            self._applied.popleft()
        current = {n: p["value"] for n, p in snap["params"].items()}
        why = policy.check(snap["policy"], action, args, current, len(self._applied))
        resume = action == "set_param" and snap["status"] == "paused"  # a fix for a paused run also resumes it
        if why is None:
            self._applied.append(now)  # reserve the slot before awaiting, so concurrent agents can't overshoot
            if not await send_to_run(self.run_id, commands_for(action, args, resume, author_agent=agent)):
                self._applied.remove(now)
                why = "the run isn't connected"
        if why is None:
            await self.say(agent, f"{describe(action, args, True, resume)}. {reason}", kind="action",
                           data={"action": action, "args": args})
            return True
        await self.suggest(agent, action, reason, why, **args)
        return False

    async def apply_fixes(self, agent: str, fixes: list[dict]) -> None:
        """Act on the best of several fixes ({param, value, rationale}); leave the alternatives to a person."""
        for i, f in enumerate(fixes):
            args = {"name": f["param"], "value": f["value"]}
            if i == 0:
                await self.act(agent, "set_param", f["rationale"], **args)
            else:  # the diagnosis entry already lists them, so no feed line each
                await self.suggest(agent, "set_param", f["rationale"], announce=False, **args)

    async def wake(self, agent: str, reason: str, **data) -> None:
        self.dispatch("wake", {"type": "wake", "reason": reason, **data}, only=agent)

    # ----- loop -----
    def dispatch(self, event: str, msg: dict, only: str | None = None) -> None:
        for agent in self.agents:
            if only and agent.name != only:
                continue
            for handler in agent.handlers.get(event, ()):
                task = asyncio.create_task(self._guard(agent, handler, msg))
                self._tasks.add(task)
                task.add_done_callback(self._tasks.discard)

    async def _guard(self, agent: Agent, handler, msg: dict) -> None:
        try:
            await handler(msg, self)
        except asyncio.CancelledError:
            raise
        except Exception as e:  # one broken agent must not stop the others
            log.exception("agent %s failed", agent.name)
            await self.say(agent.name, f"Hit an error and skipped this event: {e}", kind="error")

    def _load_history(self) -> None:
        with SessionLocal() as db:
            run = db.get(Run, self.run_id)
            self.step, self.status = run.current_step, run.status
            # only the current attempt: an older attempt's tail would look like a jump (e.g. a false "rising")
            start = db.scalar(select(Journal.step).where(Journal.run_id == self.run_id, Journal.agent == "sdk",
                                                         Journal.kind == "attempt").order_by(Journal.id.desc()).limit(1))
            rows = db.execute(select(Metric.name, Metric.step, Metric.value)
                              .where(Metric.run_id == self.run_id,
                                     Metric.step > max(run.current_step - HISTORY_POINTS, (start or 0) - 1))
                              .order_by(Metric.step))
            for name, step, value in rows:
                self.history[name].append((step, value))

    async def loop(self) -> None:
        q = self.queue = bus.subscribe(self.run_id)  # before loading history, so nothing falls in between
        try:
            await asyncio.to_thread(self._load_history)
            while True:
                msg = await q.get()
                try:
                    self._observe(msg)
                except Exception:  # one malformed message must not silence every agent for the rest of the run
                    log.exception("run %s: skipped a malformed %s message", self.run_id, msg.get("type"))
        finally:
            bus.unsubscribe(self.run_id, q)
            for t in list(self._tasks):
                t.cancel()

    def _observe(self, msg: dict) -> None:
        kind = msg.get("type")
        if kind == "metrics":
            for p in msg["points"]:
                h = self.history[p["name"]]
                if (not h or p["step"] > h[-1][0]) and math.isfinite(p["value"]):
                    h.append((p["step"], p["value"]))
        elif kind == "status":
            self.status = msg["status"]
        elif kind == "event" and msg.get("kind") == "attempt":  # a restart: nothing carries over
            self.history.clear()
            for agent in self.agents:
                agent.reset()
        if kind != "probe_metrics":  # those count branch steps from 0
            self.step = max(self.step, int(msg.get("step") or 0))
        if kind in DISPATCHED:
            self.dispatch(kind, msg)


def suggestion_out(s: Suggestion) -> dict:
    """JSON-ready (it also goes over the bus, where datetimes aren't serialisable)."""
    return {"id": s.id, "step": s.step, "agent": s.agent, "action": s.action, "args": s.args, "reason": s.reason,
            "status": s.status, "created_at": s.created_at.isoformat(),
            "resolved_at": s.resolved_at.isoformat() if s.resolved_at else None}


class Runtime:
    def __init__(self, agent_types: list[type[Agent]]):
        self.agent_types = agent_types
        self.runs: dict[int, RunContext] = {}

    def start(self, run_id: int) -> None:
        if ctx := self.runs.get(run_id):  # the SDK reconnected; keep the agents' state
            if ctx.closing:
                ctx.closing.cancel()
                ctx.closing = None
            return
        ctx = self.runs[run_id] = RunContext(run_id, [t() for t in self.agent_types])
        ctx.task = asyncio.create_task(ctx.loop())

    def stop(self, run_id: int, ended: bool = False) -> None:
        """The SDK socket closed. Agents wait RECONNECT_GRACE for a reconnect (not if the run ended), then
        get TASK_GRACE to finish what they are doing (e.g. the Scribe's post-mortem) before they are stopped."""
        ctx = self.runs.get(run_id)
        if ctx and not ctx.closing:
            ctx.closing = asyncio.create_task(self._close(run_id, ctx, ended))

    async def _close(self, run_id: int, ctx: RunContext, ended: bool) -> None:
        if not ended:
            await asyncio.sleep(RECONNECT_GRACE)  # start() cancels this task on reconnect
        for _ in range(100):  # let the loop dispatch what is already queued (e.g. the final status)
            if ctx.queue is not None and ctx.queue.empty():
                break
            await asyncio.sleep(0.02)
        await asyncio.sleep(0)
        if ctx._tasks:
            await asyncio.wait(set(ctx._tasks), timeout=TASK_GRACE)
        if self.runs.get(run_id) is ctx:
            del self.runs[run_id]
        ctx.task.cancel()

    async def wake(self, run_id: int, agent: str, reason: str, **data) -> bool:
        ctx = self.runs.get(run_id)
        if ctx is None:
            return False
        await ctx.wake(agent, reason, **data)
        return True
