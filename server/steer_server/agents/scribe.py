"""Scribe: a plain-language run journal, lessons (what a change did to the loss) and a post-mortem at run end.

Journal lines are written as decisions land (change_applied, probe_result). A numeric parameter change becomes a
lesson once W loss points have arrived after it: outcome_delta compares the W points before and after.
"""
import asyncio
import logging
import math
import re
from statistics import fmean

from sqlalchemy import and_, or_, select

from .. import llm, memory
from ..db import Journal, Param, Run, SessionLocal, User
from .base import Agent, fmt, on

log = logging.getLogger("steer.agents")

W = 100               # loss points compared before and after a change
MIN_POINTS = 20       # fewest points a lesson may be measured on (run ended or another change came first)
CAUSE_WINDOW = 1000   # steps back a diagnosis/alert may be from and still explain a change
MAX_WORDS = 150

SYSTEM = f"""You are the Scribe in Steer, a crew of agents that supervises live PyTorch training runs.
Write the post-mortem of one finished run in at most {MAX_WORDS} words of plain sentences: no markdown, headers
or lists. Say what happened, what the agents and people changed and the measured effect, the final loss and
metrics, and end with one concrete recommendation for the next run. Use only the facts given."""


def _brief(text: str, n: int = 140) -> str:
    text = " ".join(text.split())
    return text if len(text) <= n else text[:n - 1].rstrip() + "…"


NUMBER = re.compile(r"\d+(?:,\d{3})*(?:\.\d+)?(?:[eE][-+]?\d+)?")  # unsigned: "-0.5" and "0.5" check alike


def _numbers(text: str) -> list[tuple[float, int | None]]:
    """Each number in `text` with the decimals it shows (None in scientific notation)."""
    out = []
    for t in NUMBER.findall(text):
        plain = t.replace(",", "")
        out.append((float(plain), None if "e" in plain.lower() else len(plain.partition(".")[2])))
    return out


def _numbers_ok(text: str, facts: list[str]) -> bool:
    """Whether every number in `text` (bar counts 0-10) appears in `facts`, allowing rounding to the shown precision."""
    known = [f for f, _ in _numbers("\n".join(facts))]
    # Accepting round(fact, shown decimals) lets "0.031" stand for 0.0312 but still rejects 0.3 for 0.03 or 3.
    return all(n <= 10 and n == int(n) or any(
        math.isclose(n, f, rel_tol=1e-3, abs_tol=1e-12) or (d is not None and math.isclose(n, round(f, d), abs_tol=1e-12))
        for f in known) for n, d in _numbers(text))


def _numeric(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _effect(delta: float | None, metric: str) -> str:
    if delta is None:
        return f"{metric} change unknown"
    return f"{metric} {abs(delta):.0%} {'lower' if delta >= 0 else 'higher'}"


def _cause_and_author(run_id: int, step: int, user_id: int | None) -> tuple[tuple[str, str] | None, str | None]:
    """The latest diagnosis/alert that explains a change at `step`, and the person who made it (if one did)."""
    with SessionLocal() as db:
        cause = db.scalars(select(Journal).where(
            Journal.run_id == run_id, Journal.step <= step, Journal.step >= step - CAUSE_WINDOW,
            or_(and_(Journal.agent == "doctor", Journal.kind == "diagnosis"),
                and_(Journal.agent == "watchdog", Journal.kind.in_(("alert", "action")))))
            .order_by(Journal.id.desc()).limit(1)).first()
        user = db.get(User, user_id) if user_id else None
        return ((cause.agent, cause.message) if cause else None), (user.email if user else None)  # email: share links hide it, a display name they can't spot


def _current_params(run_id: int) -> dict:
    with SessionLocal() as db:
        return {p.name: p.current_value for p in db.scalars(select(Param).where(Param.run_id == run_id))}


def _save_lesson(run_id: int, symptom: str, fix: dict, delta: float | None) -> dict:
    with SessionLocal() as db:
        return memory.save_lesson(db, db.get(Run, run_id), symptom, fix, delta)


def metric_summary(history: dict) -> list[str]:
    out = []
    for name, h in history.items():
        if h:
            best = min(h, key=lambda p: p[1])
            out.append(f"{name}: started at {fmt(h[0][1])}, best {fmt(best[1])} at step {best[0]:,}, "
                       f"ended at {fmt(h[-1][1])}")
    return out


class Scribe(Agent):
    name = "scribe"

    def __init__(self) -> None:
        super().__init__()
        self.reset()
        self.lessons: list[dict] = []
        self.lines: list[str] = []     # journal and lesson lines, for the post-mortem
        self.ended = False

    def reset(self) -> None:
        # shortcut: a change still being measured when the run restarts makes no lesson
        self.pending: list[dict] = []  # numeric changes waiting for their W after-points

    async def _write(self, run, text: str, kind: str, data: dict | None = None) -> None:
        self.lines.append(text)
        await run.say(self.name, text, kind=kind, data=data)

    # ----- journal -----
    @on("change_applied")
    async def change(self, msg, run):
        if msg.get("restart"):  # the SDK's attempt entry already says it; reset() dropped the open measurements
            return
        step, param, old, new = int(msg.get("step") or 0), msg.get("name"), msg.get("old"), msg.get("new")
        loss = run.loss_name()
        points = list(run.history[loss]) if loss else []
        # A newer change ends the measurement of the older ones (claimed synchronously: handlers run concurrently).
        older, self.pending = self.pending, []
        for p in older:
            await self._finalize(run, p, [v for s, v in points if p["step"] < s <= step])
        cause, person = await asyncio.to_thread(_cause_and_author, run.run_id, step, msg.get("author_user_id"))
        who = person or (msg["author_agent"].capitalize() if msg.get("author_agent") else "a person")
        why = f", after the {cause[0].capitalize()}: {_brief(cause[1], 100)}" if cause else ""
        await self._write(run, f"step {step:,}: {param} {fmt(old)} → {fmt(new)} ({who}{why})", "journal",
                          {"param": param, "old": old, "new": new})
        before = [v for s, v in points if s <= step][-W:]
        if loss and _numeric(old) and _numeric(new) and len(before) >= MIN_POINTS:
            symptom = _brief(cause[1], 300) if cause else "manual change"
            self.pending.append({"step": step, "param": param, "old": old, "new": new, "loss": loss,
                                 "before": fmean(before), "symptom": symptom})
            await self.measure(None, run)  # the after-points may already be here

    @on("probe_result")
    async def probe(self, msg, run):
        step = int(msg.get("step") or 0)
        if msg.get("error"):
            return await self._write(run, f"step {step:,}: a probe failed: {_brief(str(msg['error']))}", "journal")
        branches = msg.get("branches") or []
        if not branches:
            return
        keys = sorted({k for b in branches for k in (b.get("params") or {})})
        label = (lambda ps: fmt(ps.get(keys[0]))) if len(keys) == 1 else \
            (lambda ps: ", ".join(f"{k} {fmt(ps[k])}" for k in keys if k in ps))
        current = await asyncio.to_thread(_current_params, run.run_id)
        cur = {k: current.get(k) for k in keys}
        base = next((b for b in branches if (b.get("params") or {}) == cur), None)
        tried = " / ".join(label(b.get("params") or {}) for b in branches if b is not base)
        against = f" against the current {label(cur)}" if any(v is not None for v in cur.values()) else ""
        text = f"step {step:,}: tried {keys[0] + ' ' if len(keys) == 1 else ''}{tried}{against}; "
        win = msg.get("winner")
        winner = branches[win] if isinstance(win, int) and 0 <= win < len(branches) else None
        if winner is None:
            text += "no setting won"
        elif winner is base:
            text += "the current settings won"
        else:
            text += f"{label(winner.get('params') or {})} won"
            wl, bl = winner.get("final_loss"), base.get("final_loss") if base else None
            if base and base.get("diverged"):  # a blown-up baseline makes any % read as "100% lower"
                text += f" with final loss {fmt(wl)}, while the current settings diverged" if _numeric(wl) else \
                    ", while the current settings diverged"
            elif _numeric(wl) and _numeric(bl) and bl:
                text += (f", loss {abs(bl - wl) / abs(bl):.0%} {'lower' if wl <= bl else 'higher'} "
                         "than the current settings")
            elif _numeric(wl):
                text += f" with final loss {fmt(wl)}"
        diverged = sum(bool(b.get("diverged")) for b in branches)
        await self._write(run, text + (f" ({diverged} diverged)" if diverged else ""), "journal")

    # ----- lessons -----
    @on("metrics")
    async def measure(self, msg, run):
        for p in list(self.pending):
            after = [v for s, v in run.history[p["loss"]] if s > p["step"]]
            if len(after) >= W and p in self.pending:
                self.pending.remove(p)
                await self._finalize(run, p, after[:W])

    async def _finalize(self, run, p: dict, after: list[float]) -> None:
        if len(after) < MIN_POINTS:
            return
        delta = (p["before"] - fmean(after)) / abs(p["before"]) if p["before"] else None
        fix = {"param": p["param"], "old": p["old"], "new": p["new"]}
        lesson = await asyncio.to_thread(_save_lesson, run.run_id, p["symptom"], fix, delta)
        self.lessons.append(lesson)
        text = (f"Lesson saved: {p['param']} {fmt(p['old'])} → {fmt(p['new'])} when '{_brief(p['symptom'], 80)}' "
                f"— {_effect(delta, p['loss'])} afterwards.")
        await self._write(run, text, "lesson", lesson)

    # ----- post-mortem -----
    @on("status")
    async def postmortem(self, msg, run):
        if msg.get("status") not in ("finished", "crashed") or self.ended:
            return
        self.ended = True  # the server announces the end twice (bye, then the socket closing)
        loss = run.loss_name()
        pending, self.pending = self.pending, []
        for p in pending:
            await self._finalize(run, p, [v for s, v in run.history[p["loss"]] if s > p["step"]][:W])
        snap = await asyncio.to_thread(run.snapshot)
        facts = self._facts(snap, msg["status"], run)
        text = None
        llm.PROJECT.set(snap["project_id"])  # this run's project keys first
        if await asyncio.to_thread(llm.configured):
            shown = facts + ["", "Recent events:"] + [
                f"step {j['step']} [{j['agent']}/{j['kind']}] {_brief(j['message'])}" for j in snap["journal"]]
            try:
                reply = await llm.chat([{"role": "system", "content": SYSTEM},
                                        {"role": "user", "content": "\n".join(shown)}])
                text = reply.text.strip() or None
            except Exception as e:  # the template below says the same facts
                log.warning("scribe post-mortem LLM failed: %s", e)
            if text and not _numbers_ok(text, shown):
                log.warning("scribe post-mortem LLM stated numbers not in the facts, using the template: %s", text)
                text = None
        text = text or self._template(snap, msg["status"], run, loss)
        words = text.split()
        if len(words) > MAX_WORDS:
            text = " ".join(words[:MAX_WORDS]) + "…"
        await run.say(self.name, text, kind="postmortem")

    def _facts(self, snap: dict, status: str, run) -> list[str]:
        lines = [f"Run {snap['name']!r}: model {snap.get('model_family') or 'unknown'}, optimizer "
                 f"{snap.get('optimizer') or 'unknown'}, {status} at step {run.step:,}."]
        lines += metric_summary(run.history) or ["No metrics were logged."]
        lines += [f"Change at step {c['step']:,}: {c['param']} {fmt(c['old'])} → {fmt(c['new'])} by {c['by']}"
                  for c in snap["changes"]] or ["No parameters were changed."]
        if snap["params"]:
            lines.append("Final settings: " + ", ".join(f"{k} {fmt(p['value'])}" for k, p in snap["params"].items()))
        return lines + self.lines

    def _template(self, snap: dict, status: str, run, loss: str | None) -> str:
        h = run.history.get(loss) if loss else None
        parts = [f"Run {snap['name']!r} {status} at step {run.step:,}."]
        parts += [f"{line}." for line in metric_summary({loss: h})] if h else ["No loss was logged."]
        changes = snap["changes"]
        if changes:
            listed = "; ".join(f"{c['param']} {fmt(c['old'])} → {fmt(c['new'])} at step {c['step']:,} by {c['by']}"
                               for c in changes[-3:])
            more = f" and {len(changes) - 3} more" if len(changes) > 3 else ""
            parts.append(f"{len(changes)} parameter change{'s' if len(changes) > 1 else ''}: {listed}{more}.")
        else:
            parts.append("No parameters were changed.")
        parts += [f"{le['fix']['param']} {fmt(le['fix']['old'])} → {fmt(le['fix']['new'])} left "
                  f"{_effect(le['outcome_delta'], loss or 'loss')}." for le in self.lessons[-3:]]
        good = [le for le in self.lessons if (le["outcome_delta"] or 0) > 0]
        if good:
            le = max(good, key=lambda x: x["outcome_delta"])
            rec = f"start with {le['fix']['param']} = {fmt(le['fix']['new'])}, which helped here."
        elif status == "crashed":
            rec = "find what crashed it before rerunning, and save checkpoints more often."
        elif h and h[-1][1] > 1.1 * min(v for _, v in h):
            best_step = min(h, key=lambda p: p[1])[0]
            rec = f"stop or lower the learning rate around step {best_step:,}, where {loss} was lowest."
        else:
            rec = "reuse these settings as the baseline."
        return " ".join(parts + [f"Next run: {rec}"])
