"""Experimenter: when the Doctor has several candidate fixes, tests them instead of guessing. One probe trains the
current settings (the control) and each fix for M steps from the same snapshot, then the SDK rewinds; the winner
is applied through the policy like any other fix.
"""
import asyncio

from ..db import Probe, SessionLocal
from .base import Agent, fmt, on

DEFAULT_STEPS = 100  # per branch
MIN_STEPS = 20  # shorter branches say too little to beat the Doctor's own ranking


def probe_out(p: Probe) -> dict:
    """JSON-ready (it also goes over the bus)."""
    return {"id": p.id, "step": p.step, "agent": p.agent, "steps": p.steps, "variants": p.variants,
            "status": p.status, "results": p.results, "winner": p.winner, "created_at": p.created_at.isoformat(),
            "finished_at": p.finished_at.isoformat() if p.finished_at else None}


def _create(run_id: int, step: int, agent: str, steps: int, variants: list[dict]) -> int:
    with SessionLocal() as db:
        p = Probe(run_id=run_id, step=step, agent=agent, steps=steps, variants=variants)
        db.add(p)
        db.commit()
        return p.id


def _settings(params: dict) -> str:
    return ", ".join(f"{k} {fmt(v)}" for k, v in params.items())


def _compare(won: dict, control: dict) -> str:
    w, c = won.get("final_loss"), control.get("final_loss")
    if w is None:
        return "."
    if c is None or control.get("diverged"):
        return f": loss {w:.3g}, while the current settings diverged."
    lower = f" ({(c - w) / c:.0%} lower)" if c > 0 else ""
    return f": loss {w:.3g} vs {c:.3g} for the current settings{lower}."


class Experimenter(Agent):
    name = "experimenter"

    def __init__(self) -> None:
        super().__init__()
        self.lock = asyncio.Lock()
        # shortcut: an SDK that dies mid-probe never reports back and blocks new probes; expire on disconnect if seen
        self.live: set[int] = set()  # probes sent to the SDK that haven't reported back
        self.fixes: dict[int, list[dict]] = {}  # probe id -> the Doctor's fixes, to fall back on

    @on("wake")
    async def probe(self, msg, run):
        fixes = msg.get("fixes") or []
        if not fixes:
            return
        if self.lock.locked() or self.live:  # one probe at a time
            if msg.get("diagnosis"):  # the Doctor handed its fixes over: don't drop them (a paused run would wait)
                await self.fallback(run, fixes, "A probe is already running, so I'm going with the Doctor's "
                                                "first choice.")
            return
        async with self.lock:
            snap = await asyncio.to_thread(run.snapshot)
            current = {n: p["value"] for n, p in snap["params"].items()}
            variants = [{f["param"]: current[f["param"]] for f in fixes}] + [{f["param"]: f["value"]} for f in fixes]
            budget = snap["policy"].probe_budget_steps
            steps = min(DEFAULT_STEPS, budget // len(variants))
            if steps < MIN_STEPS:
                return await self.fallback(run, fixes, f"Testing {len(fixes)} fixes needs at least "
                                           f"{MIN_STEPS * len(variants)} extra steps, over the probe budget of "
                                           f"{budget}, so I'm going with the Doctor's first choice.")
            pid = await asyncio.to_thread(_create, run.run_id, run.step, self.name, steps, variants)
            self.fixes[pid] = fixes
            self.live.add(pid)  # before sending: the result can arrive before act() returns
            reason = (f"Trying the Doctor's {len(fixes)} fixes against the current settings from step "
                      f"{run.step:,} (about {steps * len(variants):,} extra steps); the run rewinds afterwards.")
            sent = False
            try:
                sent = await run.act(self.name, "probe", reason, probe_id=pid, steps=steps, variants=variants)
            finally:
                if not sent:  # a suggestion card; it starts if a person applies it
                    self.live.discard(pid)

    @on("probe_started")
    async def started(self, msg, run):
        self.live.add(msg["probe_id"])

    @on("probe_result")
    async def judge(self, msg, run):
        pid = msg["probe_id"]
        self.live.discard(pid)
        fixes = self.fixes.pop(pid, [])
        if err := msg.get("error"):
            return await self.fallback(run, fixes, f"The probe failed ({err}), so I'm going with the Doctor's "
                                                   "first choice.", kind="error")
        branches, winner = msg.get("branches") or [], msg.get("winner")
        if winner is None:
            await run.say(self.name, "Every variant in the probe diverged, so I left the settings as they are.",
                          kind="info", data={"probe_id": pid})
            if run.status == "paused":  # nothing is known to be safe: a person decides whether to resume
                await run.suggest(self.name, "resume", "Every probe variant diverged; resume only if you accept that.")
            return
        if winner == 0:
            text = f"The current settings ({_settings(branches[0]['params'])}) beat every fix in the probe"
            if run.status == "paused":  # a paused run would otherwise wait forever: nothing else resumes it
                return await run.act(self.name, "resume", f"{text}, so I'm keeping them.")
            return await run.say(self.name, f"{text}, so I'm keeping them.", kind="info", data={"probe_id": pid})
        won = branches[winner]["params"]
        reason = f"{_settings(won)} won the probe{_compare(branches[winner], branches[0])}"
        for name, value in won.items():
            await run.act(self.name, "set_param", reason, name=name, value=value)

    async def fallback(self, run, fixes: list[dict], note: str, kind: str = "info") -> None:
        """The Doctor's behaviour without a probe: act on its best fix, leave the rest to a person."""
        await run.say(self.name, note, kind=kind)
        await run.apply_fixes(self.name, fixes)
