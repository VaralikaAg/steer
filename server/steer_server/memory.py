"""Cross-run memory: lessons (symptom -> fix -> outcome) per project. The Scribe writes them, the Doctor reads them."""
from fastapi import APIRouter, Depends
from sqlalchemy import and_, case, false, select
from sqlalchemy.orm import Session

from . import auth
from .db import Lesson, Run, User, get_db

router = APIRouter(prefix="/api")


def _out(le: Lesson, run_name: str | None) -> dict:
    return {"id": le.id, "symptom": le.symptom, "fix": le.fix, "outcome_delta": le.outcome_delta,
            "model_family": le.model_family, "optimizer": le.optimizer, "run_id": le.run_id, "run_name": run_name,
            "created_at": le.created_at.isoformat()}


def _query(project_id: int):
    return (select(Lesson, Run.name).outerjoin(Run, Run.id == Lesson.run_id)
            .where(Lesson.project_id == project_id))


def lessons_for(db: Session, run: Run, limit: int = 8) -> list[dict]:
    """Lessons from this project's other runs: same model family and optimizer first, then same optimizer,
    then the rest; best outcome, then newest, within each group."""
    # An unknown model family/optimizer matches nothing (NULL == NULL would otherwise rank it first).
    same_opt = Lesson.optimizer == run.optimizer if run.optimizer else false()
    same_family = Lesson.model_family == run.model_family if run.model_family else false()
    rank = case((and_(same_family, same_opt), 0), (same_opt, 1), else_=2)
    rows = db.execute(_query(run.project_id).where(Lesson.run_id.is_distinct_from(run.id))
                      .order_by(rank, Lesson.outcome_delta.desc().nulls_last(), Lesson.created_at.desc(),
                                Lesson.id.desc()).limit(limit))
    return [_out(le, name) for le, name in rows]


def save_lesson(db: Session, run: Run, symptom: str, fix: dict, outcome_delta: float | None) -> dict:
    le = Lesson(project_id=run.project_id, run_id=run.id, model_family=run.model_family, optimizer=run.optimizer,
                symptom=symptom, fix=fix, outcome_delta=outcome_delta)
    db.add(le)
    db.commit()
    return _out(le, run.name)


@router.get("/projects/{project_id}/lessons")
def list_lessons(project_id: int, user: User = Depends(auth.current_user), db: Session = Depends(get_db)):
    auth.require_role(db, user, project_id, "viewer")
    rows = db.execute(_query(project_id).order_by(Lesson.created_at.desc(), Lesson.id.desc()))
    return [_out(le, name) for le, name in rows]
