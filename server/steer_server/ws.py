"""WebSockets: /ws/run for training processes (API key), /ws/dash/{run_id} and /ws/project/{project_id} for
dashboards (session cookie).

SDK -> server: hello, metrics, change_applied, event, bye, probe_started, probe_metrics, probe_result
               (hello carries restartable/attempt; it is re-sent mid-connection when they change)
server -> SDK:  welcome, set_param, pause, resume, checkpoint, probe, restart
server -> dash: every SDK message after persistence, run status updates, and agent/suggestion/policy/probe messages
server -> project page: {"type": "run", "run": {id, status, live}} when a run connects or changes status
"""
import asyncio
import json
import logging
import math

from fastapi import APIRouter, WebSocket, WebSocketDisconnect
from sqlalchemy import select
from sqlalchemy.exc import DataError, IntegrityError

from . import auth
from .agents import runtime, suggestion_out
from .agents.experimenter import probe_out
from .bus import KICKED, bus, live_runs, restart_pending, restartable, watchers
from .db import Change, Journal, Metric, Param, Probe, ProjectMember, Run, SessionLocal, Suggestion, now

router = APIRouter()
log = logging.getLogger("steer.ws")

# Journal kinds that move the run's status.
STATUS_FOR_EVENT = {"paused": "paused", "resumed": "running", "guardrail": "paused", "attempt": "running"}


def _track_restartable(run_id: int, hello: dict) -> bool:
    restart_pending.discard(run_id)
    """Remember the run's attempt while its SDK says it can restart. Old SDKs never say so."""
    attempt = hello.get("attempt", 1)
    if hello.get("restartable") is True and type(attempt) is int and attempt > 0:
        restartable[run_id] = attempt
    else:
        restartable.pop(run_id, None)
    return run_id in restartable


def _hello(project_id: int, msg: dict) -> tuple[int, str]:
    """Create the run, or reattach to it when the SDK reconnects with its run_id."""
    with SessionLocal() as db:
        run = db.get(Run, msg["run_id"]) if isinstance(msg.get("run_id"), int) else None
        if run is None or run.project_id != project_id:
            # Lengths match the columns: SQLite ignores them, Postgres rejects the whole row.
            run = Run(project_id=project_id, name=str(msg.get("name") or "run")[:120],
                      model_family=_short(msg.get("model_family")), optimizer=_short(msg.get("optimizer")),
                      gpu_info=msg.get("gpu_info"))
            db.add(run)
            db.flush()
        run.status = "paused" if msg.get("paused") else "running"  # an SDK reconnects from inside its pause loop
        params = msg.get("params")
        for name, p in (params.items() if isinstance(params, dict) else ()):
            if not isinstance(p, dict) or len(name) > 120:  # shortcut: an over-long name isn't controllable
                continue
            db.merge(Param(run_id=run.id, name=name, current_value=p.get("value"),
                           json_schema=p.get("schema") or {}))
        db.commit()
        return run.id, run.status


def _loads(raw: str):
    """NaN/Infinity become null: stored, they would break every JSON response that includes them."""
    return json.loads(raw, parse_constant=lambda _: None)


def _short(value, n: int = 120) -> str | None:
    return None if value is None else str(value)[:n]


def _persist(run_id: int, msg: dict) -> tuple[str | None, dict | None, list[dict]]:
    """Store one SDK message. Returns the run's new status if it changed, the probe row if one changed, and the
    suggestions it dismissed."""
    kind, step = msg.get("type"), int(msg.get("step") or 0)
    status = probe = None
    dismissed: list = []
    with SessionLocal() as db:
        run = db.get(Run, run_id)
        run.current_step = max(run.current_step, step)
        if kind == "metrics":
            # NaN/inf arrive as null (see _loads); the guardrail event records them. The cleaned points go on to the
            # agents too, so one odd point (a string step) is dropped here instead of breaking them.
            points, msg["points"] = msg.get("points") or [], []
            for p in points:
                try:
                    if isinstance(p.get("value"), (int, float)) and math.isfinite(p["value"]):
                        msg["points"].append({"step": int(p["step"]), "name": str(p["name"])[:120],
                                              "value": float(p["value"])})
                except (AttributeError, KeyError, TypeError, ValueError, OverflowError):
                    continue
            for p in msg["points"]:
                db.add(Metric(run_id=run_id, **p))
        elif kind == "change_applied":
            if "author_user_id" in msg:  # anyone with the API key sends this: only a member of the project counts
                uid = msg["author_user_id"]
                ok = type(uid) is int and db.get(ProjectMember, (run.project_id, uid))
                msg["author_user_id"] = uid if ok else None
            db.add(Change(run_id=run_id, step=step, param=str(msg["name"])[:120], old_value=msg.get("old"),
                          new_value=msg.get("new"), author_user_id=msg.get("author_user_id"),
                          author_agent=msg.get("author_agent"), suggestion_id=msg.get("suggestion_id")))
            if param := db.get(Param, (run_id, msg["name"])):
                param.current_value = msg.get("new")
        elif kind == "event":
            ev = str(msg.get("kind") or "info")[:32]
            db.add(Journal(run_id=run_id, step=step, agent="sdk", kind=ev,
                           message=str(msg.get("message", ""))[:2000], data=msg.get("data")))
            status = STATUS_FOR_EVENT.get(ev)
            if ev == "attempt":  # a restart: the old attempt's open suggestions no longer apply
                for s in db.scalars(select(Suggestion).where(Suggestion.run_id == run_id,
                                                             Suggestion.status == "pending")):
                    s.status, s.resolved_at = "dismissed", now()
                    dismissed.append(s)
        elif kind == "bye":
            status = "crashed" if msg.get("status") == "crashed" else "finished"
            run.ended_at = now()
            for p in db.scalars(select(Probe).where(Probe.run_id == run_id, Probe.status.in_(("pending", "running")))):
                p.status, p.results, p.finished_at = "failed", {"error": "The run ended before the probe finished"}, now()
                db.flush()
                probe = probe_out(p)
        elif kind in ("probe_started", "probe_result"):  # probe_metrics are live-only
            p = db.get(Probe, msg["probe_id"]) if isinstance(msg.get("probe_id"), int) else None
            if p and p.run_id == run_id:
                if kind == "probe_started":
                    p.status, p.step = "running", step
                else:
                    error = msg.get("error")
                    p.results = {"error": str(error)} if error else {"branches": msg.get("branches") or []}
                    p.winner = None if error else msg.get("winner")
                    p.status, p.finished_at = "failed" if error else "done", now()
                db.flush()
                probe = probe_out(p)
        if status:
            run.status = status
        db.commit()
        return status, probe, [suggestion_out(s) for s in dismissed]


def _disconnected(run_id: int) -> str:
    """Returns the run's status after its SDK went away."""
    with SessionLocal() as db:
        run = db.get(Run, run_id)
        if run.status in ("running", "paused"):
            run.status = "disconnected"
            db.commit()
        return run.status


def _project_for_key(key: str) -> int | None:
    with SessionLocal() as db:
        return auth.project_for_key(db, key)


def project_channel(project_id: int) -> tuple[str, int]:
    """The bus key for a project page; a tuple can't collide with a run id."""
    return ("project", project_id)


def _publish_status(project_id: int, run_id: int, msg: dict) -> None:
    """A run's status change goes to its run page and, as a `run` message, to its project page."""
    bus.publish(run_id, msg)
    bus.publish(project_channel(project_id), {"type": "run", "run": {"id": run_id, "status": msg["status"],
                                                                     "live": msg["live"]}})


def _project_access(project_id: int, token: str | None) -> tuple[int, int] | None:
    with SessionLocal() as db:
        user = auth.user_from_token(db, token)
        return (project_id, user.id) if user and auth.role_in(db, user.id, project_id) else None


def _dash_access(run_id: int, token: str | None) -> tuple[int, int] | None:
    """(project_id, user_id) if this session cookie's user is a member of the run's project."""
    with SessionLocal() as db:
        user = auth.user_from_token(db, token)
        run = db.get(Run, run_id)
        return (run.project_id, user.id) if user and run and auth.role_in(db, user.id, run.project_id) else None


@router.websocket("/ws/run")
async def run_socket(ws: WebSocket):
    key = ws.headers.get("authorization", "").removeprefix("Bearer ").strip()
    project_id = await asyncio.to_thread(_project_for_key, key)
    if project_id is None:
        await ws.close(code=4401, reason="Invalid or revoked API key")
        return
    await ws.accept()
    run_id = None
    try:
        try:
            hello = _loads(await ws.receive_text())
        except ValueError:
            hello = None
        if not isinstance(hello, dict) or hello.get("type") != "hello":
            await ws.close(code=4400, reason="Expected hello")
            return
        run_id, status = await asyncio.to_thread(_hello, project_id, hello)
        old, live_runs[run_id] = live_runs.get(run_id), ws  # register first, so the old socket's cleanup skips
        if old is not None:  # a stale socket from before a reconnect
            await old.close()
        await ws.send_json({"type": "welcome", "run_id": run_id})
        _publish_status(project_id, run_id, {"type": "status", "status": status, "live": True,
                                             "restartable": _track_restartable(run_id, hello)})
        runtime.start(run_id)
        while True:
            raw = await ws.receive_text()
            try:
                msg = _loads(raw)
                if msg.get("type") == "hello":  # params registered after connecting
                    _, status = await asyncio.to_thread(_hello, project_id, {**msg, "run_id": run_id})
                    _publish_status(project_id, run_id, {"type": "status", "status": status, "live": True,
                                                         "restartable": _track_restartable(run_id, msg)})
                    continue
                status, probe, dismissed = await asyncio.to_thread(_persist, run_id, msg)
            except (ValueError, TypeError, KeyError, AttributeError, OverflowError, DataError, IntegrityError) as e:
                # One malformed message (an old or buggy SDK) must not cut off the whole run: skip it.
                log.warning("run %s: skipped a malformed message (%s: %s)", run_id, type(e).__name__, e)
                continue
            bus.publish(run_id, msg)
            if probe:
                bus.publish(run_id, {"type": "probe", "probe": probe})
            for s in dismissed:
                bus.publish(run_id, {"type": "suggestion", "suggestion": s})
            if status:
                _publish_status(project_id, run_id, {"type": "status", "status": status,
                                                     "live": msg.get("type") != "bye"})
            if msg.get("type") == "bye":
                await ws.close()
                break
    except WebSocketDisconnect:
        pass
    finally:
        if run_id is not None and live_runs.get(run_id) is ws:
            del live_runs[run_id]
            restartable.pop(run_id, None)
            restart_pending.discard(run_id)
            status = await asyncio.to_thread(_disconnected, run_id)
            runtime.stop(run_id, ended=status in ("finished", "crashed"))
            _publish_status(project_id, run_id, {"type": "status", "status": status, "live": False,
                                                 "restartable": False})


@router.websocket("/ws/dash/{run_id}")
async def dash_socket(ws: WebSocket, run_id: int):
    await _watch(ws, run_id, await asyncio.to_thread(_dash_access, run_id, ws.cookies.get(auth.COOKIE)))


@router.websocket("/ws/project/{project_id}")
async def project_socket(ws: WebSocket, project_id: int):
    """A project page's live list: a `run` message whenever one of its runs starts or changes status."""
    watcher = await asyncio.to_thread(_project_access, project_id, ws.cookies.get(auth.COOKIE))
    await _watch(ws, project_channel(project_id), watcher)


async def _watch(ws: WebSocket, channel, watcher: tuple[int, int] | None):
    """Forward one bus channel to a browser until it leaves or the watcher is removed from the project."""
    await ws.accept()  # accept first: a close before accept reaches browsers as 1006, not 4403
    if watcher is None:
        await ws.close(code=4403)
        return
    q = bus.subscribe(channel)
    watchers[watcher].add(q)
    # Forward bus messages; the receive task only exists to notice the browser going away.
    receiver = asyncio.create_task(ws.receive_text())
    try:
        while True:
            getter = asyncio.create_task(q.get())
            done, _ = await asyncio.wait({getter, receiver}, return_when=asyncio.FIRST_COMPLETED)
            if receiver in done:
                getter.cancel()
                break
            msg = getter.result()
            if msg is KICKED:  # removed from the project
                await ws.close(code=4403)
                break
            await ws.send_json(msg)
    except WebSocketDisconnect:
        pass
    finally:
        receiver.cancel()
        bus.unsubscribe(channel, q)
        watchers[watcher].discard(q)
        if not watchers[watcher]:
            del watchers[watcher]
