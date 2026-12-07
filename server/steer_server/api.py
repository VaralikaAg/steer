"""REST API for the dashboard. All routes are cookie-authenticated and role-checked per project."""
import asyncio
import math
import os
from collections import defaultdict
from typing import Annotated, Any, Literal

from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response
from pydantic import AfterValidator, BaseModel, EmailStr, Field
from sqlalchemy import delete, func, select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from . import auth, policy
from .agents import runtime, suggestion_out
from .agents.base import fmt, restart_source
from .agents.experimenter import probe_out
from .bus import bus, commands_for, kick, live_runs, restart_pending, restartable, send_to_run
from .db import (ApiKey, Change, Journal, Metric, Param, Probe, Project, ProjectMember, Run, Suggestion,
                 User, UserSession, get_db, now)

router = APIRouter(prefix="/api")
GPU_USD_PER_HOUR = float(os.getenv("STEER_GPU_USD_PER_HOUR", "0.35"))  # default: a T4 on demand


def impact_by_run(db: Session, *where) -> dict[int, dict]:
    """Per run: fixes that came from an agent (applied by it, or by a person from its suggestion), and the GPU
    minutes they saved. Each fix counts as a restart avoided: without it, the run would have been killed and
    restarted, throwing away the time trained so far. shortcut: probe overhead isn't subtracted."""
    rows = db.execute(select(Change.run_id, Run.project_id, Change.created_at, Run.started_at)
                      .join(Run, Run.id == Change.run_id).where((Change.author_agent.is_not(None)) | (Change.suggestion_id.is_not(None)), *where))
    out: dict[int, dict] = {}
    for run_id, project_id, at, started in rows:
        out.setdefault(run_id, {"project_id": project_id, "fixes": 0, "gpu_minutes": 0.0})["fixes"] += 1
        out[run_id]["gpu_minutes"] += max(0.0, (auth.aware(at) - auth.aware(started)).total_seconds() / 60)
    return out


def total_impact(per_run) -> dict:
    minutes = sum(r["gpu_minutes"] for r in per_run)
    return {"restarts_avoided": sum(r["fixes"] for r in per_run), "runs_rescued": len(per_run),
            "gpu_minutes_saved": round(minutes, 1), "usd_saved": round(minutes / 60 * GPU_USD_PER_HOUR, 2),
            "usd_per_gpu_hour": GPU_USD_PER_HOUR}


# ---------- auth ----------

class SignupIn(BaseModel):
    email: EmailStr
    password: str = Field(min_length=8, max_length=256)
    name: str = Field(default="", max_length=120)


class LoginIn(BaseModel):
    email: EmailStr
    password: str = Field(max_length=256)


def _user_out(u: User) -> dict:
    return {"id": u.id, "email": u.email, "name": u.name}


def _start_session(db: Session, user: User, response: Response) -> None:
    token = auth.create_session(db, user)
    response.set_cookie(auth.COOKIE, token, max_age=auth.SESSION_DAYS * 86400, httponly=True,
                        secure=auth.COOKIE_SECURE, samesite="lax", path="/")


@router.post("/auth/signup", status_code=201)
def signup(body: SignupIn, request: Request, response: Response, db: Session = Depends(get_db)):
    auth.check_signup_limit(auth.client_ip(request))
    email = body.email.lower()
    taken = HTTPException(409, "An account with this email already exists")
    if db.scalar(select(User).where(User.email == email)):
        raise taken
    user = User(email=email, password_hash=auth.hash_password(body.password), name=body.name)
    db.add(user)
    try:
        db.commit()
    except IntegrityError:  # the same email signed up in between
        db.rollback()
        raise taken from None
    _start_session(db, user, response)
    return _user_out(user)


@router.post("/auth/login")
def login(body: LoginIn, request: Request, response: Response, db: Session = Depends(get_db)):
    email = body.email.lower()
    ip = auth.client_ip(request)
    auth.check_rate_limit(ip, email)
    user = db.scalar(select(User).where(User.email == email))
    if not auth.verify_password(user, body.password):
        raise HTTPException(401, "Invalid email or password")
    auth.refund_login(ip, email)
    _start_session(db, user, response)
    return _user_out(user)


@router.post("/auth/logout", status_code=204)
def logout(request: Request, response: Response, db: Session = Depends(get_db)):
    token = request.cookies.get(auth.COOKIE)
    if token:
        s = db.scalar(select(UserSession).where(UserSession.token_hash == auth.sha256(token)))
        if s:
            db.delete(s)
            db.commit()
    response.delete_cookie(auth.COOKIE, path="/")


@router.get("/auth/me")
def me(user: User = Depends(auth.current_user)):
    return _user_out(user)


# ---------- projects, members, keys ----------

class ProjectIn(BaseModel):
    name: str = Field(min_length=1, max_length=120, pattern=r"\S")  # not blank or only spaces


class MemberIn(BaseModel):
    email: EmailStr
    role: Literal["owner", "controller", "viewer"]


@router.get("/projects")
def list_projects(user: User = Depends(auth.current_user), db: Session = Depends(get_db)):
    rows = db.execute(
        select(Project, ProjectMember.role, func.count(Run.id), func.max(Run.started_at))
        .join(ProjectMember, ProjectMember.project_id == Project.id)
        .outerjoin(Run, Run.project_id == Project.id)
        .where(ProjectMember.user_id == user.id)
        .group_by(Project.id, ProjectMember.role)
        .order_by(Project.created_at.desc())
    ).all()
    by_project = defaultdict(list)
    for imp in impact_by_run(db, Run.project_id.in_([p.id for p, *_ in rows])).values():
        by_project[imp["project_id"]].append(imp)
    return [{"id": p.id, "name": p.name, "role": role, "run_count": n, "last_activity": last,
             "impact": total_impact(by_project[p.id])} for p, role, n, last in rows]


@router.post("/projects", status_code=201)
def create_project(body: ProjectIn, user: User = Depends(auth.current_user), db: Session = Depends(get_db)):
    p = Project(name=body.name, owner_id=user.id)
    db.add(p)
    db.flush()
    db.add(ProjectMember(project_id=p.id, user_id=user.id, role="owner"))
    db.commit()
    return {"id": p.id, "name": p.name, "role": "owner", "run_count": 0, "last_activity": None,
            "impact": total_impact([])}


@router.get("/projects/{project_id}")
def get_project(project_id: int, user: User = Depends(auth.current_user), db: Session = Depends(get_db)):
    role = auth.require_role(db, user, project_id, "viewer")
    p = db.get(Project, project_id)
    return {"id": p.id, "name": p.name, "role": role,
            "impact": total_impact(impact_by_run(db, Run.project_id == project_id).values())}


@router.delete("/projects/{project_id}", status_code=204)
def delete_project(project_id: int, user: User = Depends(auth.current_user), db: Session = Depends(get_db)):
    auth.require_role(db, user, project_id, "owner")
    run_ids = db.scalars(select(Run.id).where(Run.project_id == project_id)).all()
    if any(r in live_runs for r in run_ids):
        raise HTTPException(409, "Stop this project's live runs before deleting it")
    db.execute(delete(Project).where(Project.id == project_id))  # the DB cascades runs, metrics, keys, members, lessons
    db.commit()


@router.get("/projects/{project_id}/members")
def list_members(project_id: int, user: User = Depends(auth.current_user), db: Session = Depends(get_db)):
    auth.require_role(db, user, project_id, "viewer")
    rows = db.execute(select(User, ProjectMember.role).join(ProjectMember, ProjectMember.user_id == User.id)
                      .where(ProjectMember.project_id == project_id).order_by(User.email))
    return [{"user_id": u.id, "email": u.email, "name": u.name, "role": role} for u, role in rows]


@router.post("/projects/{project_id}/members", status_code=201)
def add_member(project_id: int, body: MemberIn, user: User = Depends(auth.current_user),
               db: Session = Depends(get_db)):
    auth.require_role(db, user, project_id, "owner")
    target = db.scalar(select(User).where(User.email == body.email.lower()))
    if not target:
        raise HTTPException(404, "No user with that email; they need to sign up first")
    db.get(Project, project_id, with_for_update=True)  # Postgres: one membership change per project at a time
    db.merge(ProjectMember(project_id=project_id, user_id=target.id, role=body.role))
    _keep_an_owner(db, project_id)
    db.commit()
    return {"user_id": target.id, "email": target.email, "role": body.role}


def _keep_an_owner(db: Session, project_id: int) -> None:
    """Call after a demotion or removal, before commit: counting after the change also catches two owners demoting
    each other at the same moment. Refuses to leave no owner: nobody could manage keys or members after."""
    db.flush()
    if not db.scalar(select(func.count()).where(ProjectMember.project_id == project_id, ProjectMember.role == "owner")):
        db.rollback()
        raise HTTPException(409, "A project needs at least one owner; make someone else owner first")


@router.delete("/projects/{project_id}/members/{user_id}", status_code=204)
async def remove_member(project_id: int, user_id: int, user: User = Depends(auth.current_user),
                        db: Session = Depends(get_db)):
    def remove() -> None:
        auth.require_role(db, user, project_id, "owner")
        m = db.get(ProjectMember, (project_id, user_id))
        if not m:
            raise HTTPException(404, "Not a member of this project")
        db.get(Project, project_id, with_for_update=True)
        db.delete(m)
        _keep_an_owner(db, project_id)
        db.commit()
    await asyncio.to_thread(remove)
    kick(project_id, user_id)  # close their open dashboards now (on the event loop: asyncio queues)


@router.get("/projects/{project_id}/keys")
def list_keys(project_id: int, user: User = Depends(auth.current_user), db: Session = Depends(get_db)):
    auth.require_role(db, user, project_id, "owner")
    keys = db.scalars(select(ApiKey).where(ApiKey.project_id == project_id).order_by(ApiKey.id.desc()))
    return [{"id": k.id, "prefix": k.prefix, "created_at": k.created_at, "last_used_at": k.last_used_at,
             "revoked_at": k.revoked_at} for k in keys]


@router.post("/projects/{project_id}/keys", status_code=201)
def create_key(project_id: int, user: User = Depends(auth.current_user), db: Session = Depends(get_db)):
    auth.require_role(db, user, project_id, "owner")
    key, prefix, key_hash = auth.new_api_key()
    k = ApiKey(project_id=project_id, prefix=prefix, key_hash=key_hash, created_by=user.id)
    db.add(k)
    db.commit()
    return {"id": k.id, "prefix": prefix, "key": key}  # the only time the plaintext key is returned


@router.delete("/projects/{project_id}/keys/{key_id}", status_code=204)
def revoke_key(project_id: int, key_id: int, user: User = Depends(auth.current_user),
               db: Session = Depends(get_db)):
    auth.require_role(db, user, project_id, "owner")
    k = db.get(ApiKey, key_id)
    if not k or k.project_id != project_id:
        raise HTTPException(404, "Key not found")
    k.revoked_at = k.revoked_at or now()
    db.commit()


# ---------- runs ----------

def _run_out(r: Run, impact: dict | None = None) -> dict:
    return {"agent_fixes": impact["fixes"] if impact else 0,
            "gpu_minutes_saved": round(impact["gpu_minutes"], 1) if impact else 0.0,"id": r.id, "project_id": r.project_id, "name": r.name, "status": r.status,
            "model_family": r.model_family, "optimizer": r.optimizer, "gpu_info": r.gpu_info,
            "current_step": r.current_step, "started_at": r.started_at, "ended_at": r.ended_at,
            "live": r.id in live_runs}


def _get_run(db: Session, user: User, run_id: int, minimum: str = "viewer") -> Run:
    run = db.get(Run, run_id)
    if not run:
        raise HTTPException(404, "Run not found")
    auth.require_role(db, user, run.project_id, minimum)
    return run


@router.get("/projects/{project_id}/runs")
def list_runs(project_id: int, user: User = Depends(auth.current_user), db: Session = Depends(get_db)):
    auth.require_role(db, user, project_id, "viewer")
    runs = db.scalars(select(Run).where(Run.project_id == project_id).order_by(Run.started_at.desc()))
    impact = impact_by_run(db, Run.project_id == project_id)
    return [_run_out(r, impact.get(r.id)) for r in runs]


# Read helpers shared by these routes and the public share routes (share.py), so both return the same shapes.

def run_detail(db: Session, run: Run, role: str | None) -> dict:
    params = db.scalars(select(Param).where(Param.run_id == run.id).order_by(Param.name))
    return {**_run_out(run, impact_by_run(db, Run.id == run.id).get(run.id)), "role": role,
            "policy": policy.load(run.policy).model_dump(),
            "params": [{"name": p.name, "value": p.current_value, "schema": p.json_schema} for p in params],
            "restartable": run.id in restartable and run.id not in restart_pending}


MAX_POINTS = 4000  # per metric on a full fetch: a chart can't show more than it has pixels


def _thin(points: list) -> list:
    """Every k-th point, plus the first, last, lowest and highest (Compare reads the best value from these)."""
    if len(points) <= MAX_POINTS:
        return points
    keep = set(range(0, len(points), math.ceil(len(points) / MAX_POINTS))) | {len(points) - 1}
    keep |= {min(range(len(points)), key=lambda i: points[i][1]), max(range(len(points)), key=lambda i: points[i][1])}
    return [points[i] for i in sorted(keep)]


def metrics_of(db: Session, run: Run, after_step: int) -> dict[str, list]:
    """Returns {name: [[step, value], ...]}, thinned on a full fetch (after_step -1); incremental fetches get all.
    shortcut: thins in Python after loading every row; sample in SQL if long runs make this slow."""
    rows = db.execute(select(Metric.name, Metric.step, Metric.value)
                      .where(Metric.run_id == run.id, Metric.step > after_step)
                      .order_by(Metric.name, Metric.step))
    out: dict[str, list] = {}
    for name, step, value in rows:
        out.setdefault(name, []).append([step, value])
    return {name: _thin(points) for name, points in out.items()} if after_step == -1 else out


def changes_of(db: Session, run: Run) -> list[dict]:
    rows = db.execute(select(Change, User.email).outerjoin(User, User.id == Change.author_user_id)
                      .where(Change.run_id == run.id).order_by(Change.step, Change.id))
    return [{"id": c.id, "step": c.step, "param": c.param, "old_value": c.old_value,
             "new_value": c.new_value, "author": email or c.author_agent, "created_at": c.created_at}
            for c, email in rows]


def journal_of(db: Session, run: Run) -> list[dict]:
    rows = db.scalars(select(Journal).where(Journal.run_id == run.id).order_by(Journal.id))
    return [{"id": j.id, "step": j.step, "agent": j.agent, "kind": j.kind, "message": j.message,
             "data": j.data, "created_at": j.created_at} for j in rows]


def suggestions_of(db: Session, run: Run) -> list[dict]:
    return [suggestion_out(s) for s in db.scalars(select(Suggestion).where(Suggestion.run_id == run.id)
                                                  .order_by(Suggestion.id.desc()))]


def probes_of(db: Session, run: Run) -> list[dict]:
    return [probe_out(p) for p in db.scalars(select(Probe).where(Probe.run_id == run.id).order_by(Probe.id.desc()))]


AfterStep = Annotated[int, Query(ge=-1, le=2**62)]


@router.get("/runs/{run_id}")
def get_run(run_id: int, user: User = Depends(auth.current_user), db: Session = Depends(get_db)):
    run = _get_run(db, user, run_id)
    return run_detail(db, run, auth.role_in(db, user.id, run.project_id))


@router.get("/runs/{run_id}/metrics")
def get_metrics(run_id: int, after_step: AfterStep = -1, user: User = Depends(auth.current_user),
                db: Session = Depends(get_db)):
    return metrics_of(db, _get_run(db, user, run_id), after_step)


@router.get("/runs/{run_id}/changes")
def get_changes(run_id: int, user: User = Depends(auth.current_user), db: Session = Depends(get_db)):
    return changes_of(db, _get_run(db, user, run_id))


@router.get("/runs/{run_id}/journal")
def get_journal(run_id: int, user: User = Depends(auth.current_user), db: Session = Depends(get_db)):
    return journal_of(db, _get_run(db, user, run_id))


def _finite(v: Any) -> Any:
    """Python's JSON parser accepts NaN/Infinity: they'd poison the model, and can't be sent back as JSON."""
    if isinstance(v, float) and not math.isfinite(v):
        raise ValueError("must be a finite number")
    return v


ParamValue = Annotated[Any, AfterValidator(_finite)]


class CommandIn(BaseModel):
    type: Literal["set_param", "pause", "resume", "checkpoint"]
    name: str | None = None
    value: ParamValue = None


@router.post("/runs/{run_id}/commands", status_code=202)
async def send_command(run_id: int, body: CommandIn, user: User = Depends(auth.current_user),
                       db: Session = Depends(get_db)):
    def check() -> None:
        _get_run(db, user, run_id, "controller")
        if body.type == "set_param" and not db.get(Param, (run_id, body.name or "")):
            raise HTTPException(422, f"Unknown parameter {body.name!r}")
    await asyncio.to_thread(check)
    # the SDK validates the value against its schema
    args = {"name": body.name, "value": body.value} if body.type == "set_param" else {}
    if not await send_to_run(run_id, commands_for(body.type, args, author_user_id=user.id)):
        raise HTTPException(409, "Run is not connected")
    return {"queued": True}


@router.post("/runs/{run_id}/changes/{change_id}/undo", status_code=202)
async def undo_change(run_id: int, change_id: int, user: User = Depends(auth.current_user),
                      db: Session = Depends(get_db)):
    def check() -> tuple[Run, Change]:
        run = _get_run(db, user, run_id, "controller")
        c = db.get(Change, change_id)
        if not c or c.run_id != run_id:
            raise HTTPException(404, "Change not found")
        latest = db.scalar(select(func.max(Change.id)).where(Change.run_id == run_id, Change.param == c.param))
        if latest != c.id:
            raise HTTPException(409, f"A newer change to {c.param} exists; undo that one first")
        return run, c
    run, c = await asyncio.to_thread(check)
    # the SDK re-validates the old value and reports change_applied as usual
    if not await send_to_run(run_id, commands_for("set_param", {"name": c.param, "value": c.old_value},
                                                  author_user_id=user.id)):
        raise HTTPException(409, "Run is not connected")
    await _audit(db, run, "undo", f"{user.email} undid change #{c.id}: {c.param} {c.new_value} → {c.old_value}",
           {"change_id": c.id})
    return {"queued": True}


async def _audit(db: Session, run: Run, kind: str, message: str, data: dict) -> None:
    """A journal entry for something a person did, also shown live on the dashboards."""
    j = Journal(run_id=run.id, step=run.current_step, agent="steer", kind=kind, message=message, data=data)
    db.add(j)
    await asyncio.to_thread(db.commit)
    bus.publish(run.id, {"type": "agent", "entry": {
        "id": j.id, "step": j.step, "agent": j.agent, "kind": j.kind, "message": j.message, "data": j.data,
        "created_at": j.created_at.isoformat()}})


class RestartIn(BaseModel):
    source: str = Field("fresh", min_length=1, max_length=1000)  # "fresh" or a checkpoint path from the journal
    params: dict[str, ParamValue] = {}
    reset_optimizer: bool = True


def _restart_attempt(db: Session, run_id: int, attempt: int | None = None) -> int:
    """The run's current attempt if it can restart now (409 otherwise). `attempt`: what a suggestion was made for."""
    if run_id not in live_runs:
        raise HTTPException(409, "Run is not connected")
    if run_id in restart_pending:
        raise HTTPException(409, "A restart is already on its way")
    current = restartable.get(run_id)
    if current is None:
        raise HTTPException(409, "This run can't restart: its training loop isn't inside steer.attempts()")
    if attempt is not None and attempt != current:
        raise HTTPException(409, f"This restart was suggested for attempt {attempt}; the run is on attempt {current}")
    if db.scalar(select(Probe.id).where(Probe.run_id == run_id, Probe.status.in_(("pending", "running"))).limit(1)):
        raise HTTPException(409, "A probe is running; restart after it finishes")
    return current


_SCHEMA_TYPES = {"number": (int, float), "integer": (int,), "boolean": (bool,), "string": (str,)}


def _schema_error(value: Any, schema: dict) -> str | None:
    """Why the SDK's param schema (type, minimum, maximum) would refuse this value, or None."""
    types = _SCHEMA_TYPES.get(schema.get("type"))
    if types and (not isinstance(value, types) or isinstance(value, bool) != (bool in types)):
        return f"must be of type {schema['type']}"
    lo, hi = schema.get("minimum"), schema.get("maximum")
    if isinstance(value, (int, float)) and not isinstance(value, bool) and \
            ((lo is not None and value < lo) or (hi is not None and value > hi)):
        return f"{fmt(value)} is outside [{lo}, {hi}]"
    return None


@router.post("/runs/{run_id}/restart", status_code=202)
async def restart_run(run_id: int, body: RestartIn, user: User = Depends(auth.current_user),
                      db: Session = Depends(get_db)):
    def check() -> tuple[Run, int]:
        run = _get_run(db, user, run_id, "controller")
        attempt = _restart_attempt(db, run_id)
        for name, value in body.params.items():
            if not (param := db.get(Param, (run_id, name))):
                raise HTTPException(422, f"Unknown parameter {name!r}")
            if error := _schema_error(value, param.json_schema or {}):
                raise HTTPException(422, f"{name}: {error}")  # the SDK would refuse it after the audit said "restarted"
        if body.source != "fresh" and not any(
                isinstance(j.data, dict) and body.source in (j.data.get("path"), j.data.get("checkpoint"))
                for j in db.scalars(select(Journal).where(Journal.run_id == run_id,
                                                          Journal.kind.in_(("checkpoint", "guardrail"))))):
            raise HTTPException(422, "Unknown checkpoint: restart from fresh weights or one of this run's checkpoints")
        return run, attempt
    run, attempt = await asyncio.to_thread(check)
    args = {"attempt": attempt, "source": body.source, "params": body.params, "reset_optimizer": body.reset_optimizer}
    if not await send_to_run(run_id, commands_for("restart", args, author_user_id=user.id)):
        raise HTTPException(409, "Run is not connected")
    restart_pending.add(run_id)
    edits = "".join(f", {k} → {fmt(v)}" for k, v in body.params.items())
    keep = "" if body.reset_optimizer else ", keeping the optimizer state"
    await _audit(db, run, "restart", f"{user.email} restarted the run: attempt {attempt + 1} from "
                               f"{restart_source(body.source)}{edits}{keep}", args)
    return {"queued": True}


# ---------- agents ----------

@router.put("/runs/{run_id}/policy")
def set_policy(run_id: int, body: policy.Policy, user: User = Depends(auth.current_user),
               db: Session = Depends(get_db)):
    run = _get_run(db, user, run_id, "controller")
    for name, (lo, hi) in body.bounds.items():
        if lo is not None and hi is not None and lo > hi:
            raise HTTPException(422, f"Bounds for {name}: the minimum {lo:g} is above the maximum {hi:g}")
    run.policy = body.model_dump()
    db.commit()
    bus.publish(run_id, {"type": "policy", "policy": run.policy})
    return run.policy


@router.post("/runs/{run_id}/ask", status_code=202)
async def ask_doctor(run_id: int, user: User = Depends(auth.current_user), db: Session = Depends(get_db)):
    await asyncio.to_thread(_get_run, db, user, run_id, "controller")
    if not await runtime.wake(run_id, "doctor", f"{user.email} asked for a check-up.", asked=True):
        raise HTTPException(409, "Run is not connected")
    return {"queued": True}


class FixIn(BaseModel):
    param: str
    value: ParamValue


class ProbeIn(BaseModel):
    fixes: list[FixIn] = Field(min_length=1, max_length=4)


@router.post("/runs/{run_id}/probe", status_code=202)
async def request_probe(run_id: int, body: ProbeIn, user: User = Depends(auth.current_user),
                        db: Session = Depends(get_db)):
    """Ask the Experimenter to race these values against the current settings (skipped if a probe is running)."""
    def check() -> None:
        _get_run(db, user, run_id, "controller")
        for f in body.fixes:
            if not db.get(Param, (run_id, f.param)):
                raise HTTPException(422, f"Unknown parameter {f.param!r}")
    await asyncio.to_thread(check)
    fixes = [{"param": f.param, "value": f.value, "rationale": f"{user.email} asked to test it."} for f in body.fixes]
    # agents outlive a dropped socket for a while, but a probe needs the training process
    if run_id not in live_runs or not await runtime.wake(run_id, "experimenter", f"{user.email} asked for a probe.", fixes=fixes):
        raise HTTPException(409, "Run is not connected")
    return {"queued": True}


@router.get("/runs/{run_id}/suggestions")
def list_suggestions(run_id: int, user: User = Depends(auth.current_user), db: Session = Depends(get_db)):
    return suggestions_of(db, _get_run(db, user, run_id))


@router.post("/runs/{run_id}/suggestions/{suggestion_id}/{decision}")
async def resolve_suggestion(run_id: int, suggestion_id: int, decision: Literal["apply", "dismiss"],
                             user: User = Depends(auth.current_user), db: Session = Depends(get_db)):
    def check() -> tuple[Run, Suggestion]:
        run = _get_run(db, user, run_id, "controller")
        s = db.get(Suggestion, suggestion_id)
        if not s or s.run_id != run_id:
            raise HTTPException(404, "Suggestion not found")
        return run, s
    run, s = await asyncio.to_thread(check)
    return await resolve(db, run, s, decision, user.id, author_user_id=user.id)


async def resolve(db: Session, run: Run, s: Suggestion, decision: str, resolved_by: int | None, **author) -> dict:
    """Apply or dismiss a pending suggestion (dashboard and phone buttons). `author` attributes the SDK command."""
    def claim() -> None:
        if decision == "apply" and s.action == "restart":  # before claiming: a refused restart stays pending
            _restart_attempt(db, run.id, s.args.get("attempt", 0))
        # Claim it atomically first, so a phone tap and a dashboard click can't both apply it.
        claimed = db.execute(update(Suggestion).where(Suggestion.id == s.id, Suggestion.status == "pending").values(
            status="applied" if decision == "apply" else "dismissed", resolved_by=resolved_by, resolved_at=now()))
        db.commit()
        db.refresh(s)
        if not claimed.rowcount:
            raise HTTPException(409, f"Already {s.status}")
    await asyncio.to_thread(claim)
    resolved = [s]
    if decision == "apply":
        resume = s.action == "set_param" and run.status == "paused"
        if not await send_to_run(run.id, commands_for(s.action, s.args, resume, **author, suggestion_id=s.id)):
            s.status, s.resolved_by, s.resolved_at = "pending", None, None
            await asyncio.to_thread(db.commit)
            raise HTTPException(409, "Run is not connected")
        if s.action == "restart":
            restart_pending.add(run.id)

    def close_the_rest() -> list[Probe]:
        if decision == "apply":
            # The agent's other open suggestions were alternatives to this one, or are now out of date.
            others = db.scalars(select(Suggestion).where(Suggestion.run_id == run.id, Suggestion.agent == s.agent,
                                                         Suggestion.status == "pending")).all()
            for r in others:
                r.status, r.resolved_by, r.resolved_at = "dismissed", resolved_by, now()
            resolved.extend(others)
        probes = []
        for r in resolved:  # a dismissed probe card means that probe will never run
            p = db.get(Probe, r.args.get("probe_id")) if r.action == "probe" and r.status == "dismissed" else None
            if p and p.status == "pending":
                p.status, p.results, p.finished_at = "failed", {"error": "Dismissed"}, now()
                probes.append(p)
        db.commit()
        return probes
    probes = await asyncio.to_thread(close_the_rest)
    for r in resolved:
        bus.publish(run.id, {"type": "suggestion", "suggestion": suggestion_out(r)})
    for p in probes:
        bus.publish(run.id, {"type": "probe", "probe": probe_out(p)})
    return suggestion_out(s)


@router.get("/runs/{run_id}/probes")
def list_probes(run_id: int, user: User = Depends(auth.current_user), db: Session = Depends(get_db)):
    return probes_of(db, _get_run(db, user, run_id))
