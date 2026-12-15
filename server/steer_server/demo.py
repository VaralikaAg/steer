"""Try-a-demo: a short real training process (the real SDK, pure Python) whose learning rate is too high.

POST /api/demo starts it in the caller's own "Demo" project with a fresh key, which is revoked when it exits.
Run directly (`python -m steer_server.demo`) it is the training script itself.
"""
import os
import random
import subprocess
import sys
import threading
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException, Request
from sqlalchemy import select
from sqlalchemy.orm import Session

from . import auth
from .db import ApiKey, Project, ProjectMember, SessionLocal, User, get_db, now

router = APIRouter(prefix="/api")
ROOT = Path(__file__).resolve().parents[2]
CMD = [sys.executable, "-m", "steer_server.demo"]  # tests swap in a shorter process
MAX_SECONDS = 600  # a demo left paused forever is stopped (SIGTERM: the SDK closes it as crashed)
_demos: dict[int, subprocess.Popen] = {}  # user id -> their live demo process
_lock = threading.Lock()


def _reap(user_id: int, proc: subprocess.Popen, key_id: int) -> None:
    try:
        proc.wait(timeout=MAX_SECONDS)
    except subprocess.TimeoutExpired:
        proc.terminate()
        proc.wait()
    with SessionLocal() as db:
        db.get(ApiKey, key_id).revoked_at = now()
        db.commit()
    with _lock:
        if _demos.get(user_id) is proc:
            del _demos[user_id]


@router.post("/demo", status_code=201)
def start_demo(request: Request, user: User = Depends(auth.current_user), db: Session = Depends(get_db)):
    with _lock:
        if user.id in _demos:
            raise HTTPException(409, "A demo run is already running")
        project = db.scalars(select(Project).join(ProjectMember, ProjectMember.project_id == Project.id)
                             .where(ProjectMember.user_id == user.id, ProjectMember.role == "owner",
                                    Project.name == "Demo").order_by(Project.id)).first()
        if project is None:
            project = Project(name="Demo", owner_id=user.id)
            db.add(project)
            db.flush()
            db.add(ProjectMember(project_id=project.id, user_id=user.id, role="owner"))
        key, prefix, key_hash = auth.new_api_key()
        k = ApiKey(project_id=project.id, prefix=prefix, key_hash=key_hash, created_by=user.id)
        db.add(k)
        db.commit()
        path = os.pathsep.join([str(ROOT / "sdk"), str(ROOT / "server"), os.environ.get("PYTHONPATH", "")])
        env = {**os.environ, "STEER_API_KEY": key, "STEER_SERVER": str(request.base_url).rstrip("/"),
               "PYTHONPATH": path}
        proc = subprocess.Popen(CMD, env=env, stdout=subprocess.DEVNULL)
        _demos[user.id] = proc
    threading.Thread(target=_reap, args=(user.id, proc, k.id), daemon=True).start()
    return {"project_id": project.id}


class Quadratic:  # the state a probe rewinds, with torch's state_dict API so the SDK can snapshot it
    def __init__(self):
        self.x, self.rng = [3.0] * 9 + [1e-3], random.Random(0)

    def state_dict(self):
        return {"x": list(self.x), "rng": self.rng.getstate()}

    def load_state_dict(self, sd):
        self.x = list(sd["x"])
        self.rng.setstate(sd["rng"])


class GradientDescent:  # plain gradient descent: no optimizer state; lr is read from steer.param each step
    param_groups, defaults = [], {}

    def state_dict(self):
        return {}

    def load_state_dict(self, sd):
        pass


def train(steps: int = 1800, sleep: float = 0.1) -> None:
    """Noisy gradient descent on 1 + 0.5·Σ h·x² with lr 1.0. Nine directions settle, so the loss falls from 3.1 to
    about 1. One direction (h = 2.04) is unstable at this lr, so from about step 120 the loss climbs ~8% a step until
    the SDK guardrail pauses the run (step 191, loss ~8, about 19 s in). Any lr below 0.98 brings it back to 1."""
    import tempfile
    import time

    import steer

    model = Quadratic()
    steer.init(run_name="demo: learning rate too high", model=model, optimizer=GradientDescent(),
               checkpoint_dir=tempfile.gettempdir())  # not the server's working folder
    lr = steer.param("lr", 1.0, min=1e-4, max=2.0)
    h = [0.02 + 0.01 * i for i in range(9)] + [2.04]
    for step in range(steps):
        model.x = [xi - lr.value * (hi * xi + model.rng.gauss(0, 1e-4)) for xi, hi in zip(model.x, h)]
        steer.step(step, loss=1.0 + 0.5 * sum(hi * xi * xi for xi, hi in zip(model.x, h)))
        time.sleep(sleep)
    steer.finish()


if __name__ == "__main__":
    train()
