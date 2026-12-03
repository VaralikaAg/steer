"""Doctor: when woken, reads the run (curves, params, optimizer, recent history), asks an LLM for a diagnosis
and up to 4 candidate fixes, validates them against the run's parameter schemas, then acts through the policy.
"""
import asyncio
import json
from typing import Annotated, Any

from pydantic import Field, TypeAdapter, ValidationError

from .. import llm
from ..db import Run, SessionLocal
from .base import Agent, fmt, on

MIN_STEPS_BETWEEN = 200  # automatic wakes closer together than this are ignored; asking always works
MAX_FIXES = 4
PY_TYPES = {"number": float, "integer": int, "boolean": bool, "string": str}

SYSTEM = """You are the Doctor in Steer, a crew of agents that supervises live PyTorch training runs.
You get a summary of one run. Diagnose what is happening to it, citing the numbers, then propose up to
four candidate fixes as changes to its live parameters, best first. Only use parameters listed as live,
and keep every value inside its allowed range. Consider the optimizer: SGD tolerates far higher learning
rates than Adam/AdamW. If lessons from earlier runs apply, use them and say so. If the run looks healthy, say so
and propose no fixes. Only if the summary says the run can restart, and it can't recover in place, set restart.
Call propose_fixes exactly once."""


def _tool(param_names: list[str]) -> dict:
    return {"type": "function", "function": {
        "name": "propose_fixes",
        "description": "Report the diagnosis and candidate fixes, best first.",
        "parameters": {"type": "object", "required": ["diagnosis", "fixes"], "properties": {
            "diagnosis": {"type": "string", "description": "One to three sentences: what is wrong and why."},
            "fixes": {"type": "array", "maxItems": MAX_FIXES, "items": {
                "type": "object", "required": ["param", "value", "rationale"], "properties": {
                    "param": {"type": "string", "enum": param_names},
                    "value": {"description": "The new value, inside the parameter's allowed range."},
                    "rationale": {"type": "string", "description": "One sentence on why this should help."}}}},
            "restart": {"type": "boolean", "description": "True only if the run can't recover in place (e.g. the "
                        "network is dead) and should start over from fresh weights with the first fix."}}}}}


def _adapter(schema: dict) -> TypeAdapter:
    kind = PY_TYPES.get(schema.get("type"), str)
    bounds = {"ge": schema.get("minimum"), "le": schema.get("maximum")} if kind in (int, float) else {}
    finite = {"allow_inf_nan": False} if kind is float else {}  # an LLM's JSON can carry NaN
    return TypeAdapter(Annotated[kind, Field(strict=kind is not float, **bounds, **finite)])


def validate(args: dict, params: dict[str, dict]) -> tuple[str, list[dict]]:
    """The LLM's propose_fixes arguments, checked against the run's schemas. Raises ValueError."""
    diagnosis = args.get("diagnosis")
    fixes = args.get("fixes")
    if not isinstance(diagnosis, str) or not diagnosis.strip() or not isinstance(fixes, list):
        raise ValueError("diagnosis must be a non-empty string and fixes a list")
    out = []
    for i, f in enumerate(fixes[:MAX_FIXES]):
        name = f.get("param") if isinstance(f, dict) else None
        if name not in params:
            raise ValueError(f"fixes[{i}]: {name!r} is not a live parameter; use one of {sorted(params)}")
        try:
            value = _adapter(params[name]["schema"]).validate_python(f.get("value"))
        except ValidationError as e:
            raise ValueError(f"fixes[{i}] {name}: {e.errors()[0]['msg']}") from None
        if value == params[name]["value"]:
            continue  # not a change
        out.append({"param": name, "value": value, "rationale": str(f.get("rationale") or "").strip()})
    return diagnosis.strip(), out


def curve(points: list[tuple[int, float]]) -> str:
    """A compact text picture of one metric: endpoints, extremes, recent slope, ~24 samples."""
    n = len(points)
    steps, values = zip(*points)
    lo = min(range(n), key=values.__getitem__)
    tail = points[-min(n, 200):]
    slope = 0.0
    if len(tail) > 1:  # least squares, per 100 steps
        xs, ys = [s for s, _ in tail], [v for _, v in tail]
        mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
        var = sum((x - mx) ** 2 for x in xs)
        slope = 100 * sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / var if var else 0.0
    samples = ", ".join(f"{steps[i]}:{values[i]:.4g}" for i in range(0, n, max(1, n // 24)))
    return (f"{n} points, steps {steps[0]}-{steps[-1]}; first {values[0]:.4g}, last {values[-1]:.4g}, "
            f"min {values[lo]:.4g} at step {steps[lo]}; slope over the last {len(tail)} points "
            f"{slope:+.3g} per 100 steps.\n  samples (step:value): {samples}")


def prompt(snap: dict, history: dict, trigger: str) -> str:
    lines = [f"Run {snap['name']!r}: model {snap['model_family'] or 'unknown'}, optimizer "
             f"{snap['optimizer'] or 'unknown'}, at step {snap['step']}, status {snap['status']}.",
             f"Why you were called: {trigger}"]
    if snap.get("attempt"):
        lines.append(f"This is attempt {snap['attempt']}; the run can restart from fresh weights.")
    lines += ["", "Live parameters (name = value, allowed range):"]
    for name, p in snap["params"].items():
        s = p["schema"]
        lines.append(f"- {name} = {fmt(p['value'])} ({s.get('type')}, min {s.get('minimum')}, max {s.get('maximum')})")
    lines += ["", "Metrics:"] + [f"- {name}: {curve(list(h))}" for name, h in history.items() if h]
    if snap["changes"]:
        lines += ["", "Recent parameter changes:"] + [
            f"- step {c['step']}: {c['param']} {fmt(c['old'])} -> {fmt(c['new'])} by {c['by']}" for c in snap["changes"]]
    if snap.get("lessons"):
        lines += ["", "Lessons from earlier runs in this project (outcome = relative loss change after the fix):"] + [
            f"- {le['model_family'] or '?'}/{le['optimizer'] or '?'}: {le['symptom']} -> {le['fix'].get('param')} "
            f"{fmt(le['fix'].get('old'))} -> {fmt(le['fix'].get('new'))}"
            + (f", outcome {le['outcome_delta']:+.0%}" if le.get("outcome_delta") is not None else "")
            for le in snap["lessons"]]
    if snap["journal"]:
        lines += ["", "Recent events:"] + [f"- step {j['step']} [{j['agent']}/{j['kind']}] {j['message']}"
                                           for j in snap["journal"]]
    return "\n".join(lines)


def _project_of(run_id: int) -> int:
    with SessionLocal() as db:
        return db.get(Run, run_id).project_id


class Doctor(Agent):
    name = "doctor"

    def __init__(self) -> None:
        super().__init__()
        self.lock = asyncio.Lock()
        self.said_off = False
        self.reset()

    def reset(self) -> None:
        self.last_step = -MIN_STEPS_BETWEEN

    @on("wake")
    async def diagnose(self, msg, run):
        # Automatic wakes are dropped while busy or too soon after the last diagnosis. Asking, and a run that was
        # just paused (urgent: nobody else will resume it), wait their turn instead.
        if not (msg.get("asked") or msg.get("urgent")) and (self.lock.locked()
                                                            or run.step - self.last_step < MIN_STEPS_BETWEEN):
            return
        llm.PROJECT.set(await asyncio.to_thread(_project_of, run.run_id))  # this run's project keys first
        if not await asyncio.to_thread(llm.configured):
            if msg.get("asked") or not self.said_off:
                self.said_off = True
                await run.say(self.name, "I'm off: add a key under AI provider on the project page, or set "
                                         "GROQ_API_KEY, OPENAI_API_KEY or ANTHROPIC_API_KEY on the server.", kind="info")
            return
        async with self.lock:
            self.last_step = run.step
            await run.say(self.name, f"Looking into it. {msg['reason']}", kind="thought")
            snap = await asyncio.to_thread(run.snapshot)
            if not snap["params"]:
                return await run.say(self.name, "This run has no live parameters, so I can't change anything.",
                                     kind="info")
            diagnosis, fixes, restart = await self._ask(snap, run.history, msg["reason"])
            await run.say(self.name, diagnosis, kind="diagnosis", data={"fixes": fixes})
            if restart and (attempt := run.attempt):  # always a card for a person (see policy.check)
                params = {fixes[0]["param"]: fixes[0]["value"]} if fixes else {}
                return await run.act(self.name, "restart", diagnosis, attempt=attempt, source="fresh",
                                     params=params, reset_optimizer=True)
            if len(fixes) > 1 and any(a.name == "experimenter" for a in run.agents):
                # Several candidates: let the Experimenter test them from the current state instead of guessing.
                return await run.wake("experimenter", diagnosis, fixes=fixes, diagnosis=diagnosis)
            if not fixes and run.status == "paused":  # healthy, but stopped: don't leave it waiting silently
                return await run.act(self.name, "resume", diagnosis)
            await run.apply_fixes(self.name, fixes)

    async def _ask(self, snap: dict, history: dict, trigger: str) -> tuple[str, list[dict], bool]:
        messages: list[dict[str, Any]] = [{"role": "system", "content": SYSTEM},
                                          {"role": "user", "content": prompt(snap, history, trigger)}]
        tool = _tool(list(snap["params"]))
        for attempt in range(2):  # invalid output is retried once, never applied
            reply = await llm.chat(messages, [tool], tool_choice="propose_fixes")
            call = next((args for name, args in reply.calls if name == "propose_fixes"), None)
            try:
                if call is None:
                    raise ValueError("you did not call propose_fixes")
                return *validate(call, snap["params"]), call.get("restart") is True
            except ValueError as e:
                if attempt:
                    raise RuntimeError(f"the model's answer was invalid twice ({e})") from None
                messages.append({"role": "user", "content": f"Your propose_fixes call was invalid: {e}. "
                                 f"You sent: {json.dumps(call)[:1500]}. Call propose_fixes again, correctly."})
