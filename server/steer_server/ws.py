"""WebSockets: /ws/run for training processes (API key), /ws/dash/{run_id} for dashboards (session cookie).

SDK -> server: hello, metrics, change_applied, event, bye, probe_started, probe_metrics, probe_result
server -> SDK:  welcome, set_param, pause, resume, checkpoint, probe
server -> dash: every SDK message after persistence, run status updates, and agent/suggestion/policy/probe messages
"""
import asyncio
import math

from fastapi import APIRouter, WebSocket, WebSocketDisconnect
from sqlalchemy import select

from . import auth
from .agents import runtime
from .agents.experimenter import probe_out
from .bus import bus, live_runs
from .db import Change, Journal, Metric, Param, Probe, Run, SessionLocal, now

router = APIRouter()

# Journal kinds that move the run's status.
STATUS_FOR_EVENT = {"paused": "paused", "resumed": "running", "guardrail": "paused"}


def _hello(project_id: int, msg: dict) -> int:
    """Create the run, or reattach to it when the SDK reconnects with its run_id."""
    with SessionLocal() as db:
        run = db.get(Run, msg["run_id"]) if msg.get("run_id") else None
        if run is None or run.project_id != project_id:
            run = Run(project_id=project_id, name=str(msg.get("name") or "run")[:120],
                      model_family=msg.get("model_family"), optimizer=msg.get("optimizer"),
                      gpu_info=msg.get("gpu_info"))
            db.add(run)
            db.flush()
        run.status = "running"
        for name, p in (msg.get("params") or {}).items():
            db.merge(Param(run_id=run.id, name=name, current_value=p.get("value"),
                           json_schema=p.get("schema") or {}))
        db.commit()
        return run.id


def _persist(run_id: int, msg: dict) -> tuple[str | None, dict | None]:
    """Store one SDK message. Returns the run's new status if it changed, and the probe row if one changed."""
    kind, step = msg.get("type"), int(msg.get("step") or 0)
    status = probe = None
    with SessionLocal() as db:
        run = db.get(Run, run_id)
        run.current_step = max(run.current_step, step)
        if kind == "metrics":
            # NaN/inf aren't valid JSON for browsers or storable; the guardrail event records them.
            msg["points"] = [p for p in msg.get("points", []) if math.isfinite(float(p["value"]))]
            for p in msg["points"]:
                db.add(Metric(run_id=run_id, step=int(p["step"]), name=str(p["name"])[:120], value=float(p["value"])))
        elif kind == "change_applied":
            db.add(Change(run_id=run_id, step=step, param=msg["name"], old_value=msg.get("old"),
                          new_value=msg.get("new"), author_user_id=msg.get("author_user_id"),
                          author_agent=msg.get("author_agent"), suggestion_id=msg.get("suggestion_id")))
            if param := db.get(Param, (run_id, msg["name"])):
                param.current_value = msg.get("new")
        elif kind == "event":
            ev = msg.get("kind", "info")
            db.add(Journal(run_id=run_id, step=step, agent="sdk", kind=ev,
                           message=str(msg.get("message", ""))[:2000], data=msg.get("data")))
            status = STATUS_FOR_EVENT.get(ev)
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
    return status, probe


def _disconnected(run_id: int) -> None:
    with SessionLocal() as db:
        run = db.get(Run, run_id)
        if run.status in ("running", "paused"):
            run.status = "disconnected"
            db.commit()


@router.websocket("/ws/run")
async def run_socket(ws: WebSocket):
    key = ws.headers.get("authorization", "").removeprefix("Bearer ").strip()
    with SessionLocal() as db:
        project_id = auth.project_for_key(db, key)
    if project_id is None:
        await ws.close(code=4401, reason="Invalid or revoked API key")
        return
    await ws.accept()
    run_id = None
    try:
        hello = await ws.receive_json()
        if hello.get("type") != "hello":
            await ws.close(code=4400, reason="Expected hello")
            return
        run_id = await asyncio.to_thread(_hello, project_id, hello)
        if (old := live_runs.get(run_id)) is not None:  # a stale socket from before a reconnect
            await old.close()
        live_runs[run_id] = ws
        await ws.send_json({"type": "welcome", "run_id": run_id})
        bus.publish(run_id, {"type": "status", "status": "running", "live": True})
        runtime.start(run_id)
        while True:
            msg = await ws.receive_json()
            if msg.get("type") == "hello":  # params registered after connecting
                await asyncio.to_thread(_hello, project_id, {**msg, "run_id": run_id})
                continue
            status, probe = await asyncio.to_thread(_persist, run_id, msg)
            bus.publish(run_id, msg)
            if probe:
                bus.publish(run_id, {"type": "probe", "probe": probe})
            if status:
                bus.publish(run_id, {"type": "status", "status": status, "live": msg.get("type") != "bye"})
            if msg.get("type") == "bye":
                await ws.close()
                break
    except WebSocketDisconnect:
        pass
    finally:
        if run_id is not None and live_runs.get(run_id) is ws:
            del live_runs[run_id]
            await asyncio.to_thread(_disconnected, run_id)
            with SessionLocal() as db:
                status = db.get(Run, run_id).status
            runtime.stop(run_id, ended=status in ("finished", "crashed"))
            bus.publish(run_id, {"type": "status", "status": status, "live": False})


@router.websocket("/ws/dash/{run_id}")
async def dash_socket(ws: WebSocket, run_id: int):
    with SessionLocal() as db:
        user = auth.user_from_token(db, ws.cookies.get(auth.COOKIE))
        run = db.get(Run, run_id)
        allowed = user and run and auth.role_in(db, user.id, run.project_id)
    await ws.accept()  # accept first: a close before accept reaches browsers as 1006, not 4403
    if not allowed:
        await ws.close(code=4403)
        return
    q = bus.subscribe(run_id)
    # Forward bus messages; the receive task only exists to notice the browser going away.
    receiver = asyncio.create_task(ws.receive_text())
    try:
        while True:
            getter = asyncio.create_task(q.get())
            done, _ = await asyncio.wait({getter, receiver}, return_when=asyncio.FIRST_COMPLETED)
            if receiver in done:
                getter.cancel()
                break
            await ws.send_json(getter.result())
    except WebSocketDisconnect:
        pass
    finally:
        receiver.cancel()
        bus.unsubscribe(run_id, q)
