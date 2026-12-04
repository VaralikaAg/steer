"""Expiring, read-only share links: anyone with the link sees one run, without logging in."""
import re
import secrets
from datetime import timedelta
from typing import Any, Literal

from fastapi import APIRouter, Depends, HTTPException, Response
from pydantic import BaseModel
from sqlalchemy import select
from sqlalchemy.orm import Session

from . import api, auth
from .db import Run, ShareLink, User, get_db, now

router = APIRouter(prefix="/api")
PUBLIC_HEADERS = {"X-Robots-Tag": "noindex", "Referrer-Policy": "no-referrer"}
ANON = "a team member"
# Emails reach run data through free text (e.g. "{email} asked for a check-up." in journals and suggestion reasons).
EMAIL = re.compile(r"[^\s@]+@[\w-]+(\.[\w-]+)+")
# Absolute file paths (a checkpoint's) would show the machine's user name and folders: keep only the file name.
# Not after ":", "/" or a word character, so links (https://host/a/b) and "a/b" fractions stay intact.
PATH = re.compile(r"(?<![:/\w])(?:[A-Za-z]:)?(?:[\\/][^\s\\/]+)+[\\/]([^\s\\/]+)")
USER_ID_KEYS = {"user_id", "author_user_id", "resolved_by"}


class ShareIn(BaseModel):
    days: Literal[7, 30, 90] = 30


@router.post("/runs/{run_id}/share", status_code=201)
def create_share(run_id: int, body: ShareIn = ShareIn(), user: User = Depends(auth.current_user),
                 db: Session = Depends(get_db)):
    api._get_run(db, user, run_id, "controller")
    token = secrets.token_urlsafe(32)
    link = ShareLink(run_id=run_id, token_hash=auth.sha256(token), created_by=user.id,
                     expires_at=now() + timedelta(days=body.days))
    db.add(link)
    db.commit()
    # the only time the token is returned
    return {"id": link.id, "token": token, "url_path": f"#/share/{token}", "expires_at": link.expires_at}


@router.get("/runs/{run_id}/shares")
def list_shares(run_id: int, user: User = Depends(auth.current_user), db: Session = Depends(get_db)):
    api._get_run(db, user, run_id, "owner")
    rows = db.execute(select(ShareLink, User.email).outerjoin(User, User.id == ShareLink.created_by)
                      .where(ShareLink.run_id == run_id).order_by(ShareLink.id.desc()))
    return [{"id": s.id, "created_at": s.created_at, "expires_at": auth.aware(s.expires_at),
             "revoked_at": s.revoked_at and auth.aware(s.revoked_at), "created_by": email} for s, email in rows]


@router.delete("/runs/{run_id}/shares/{share_id}", status_code=204)
def revoke_share(run_id: int, share_id: int, user: User = Depends(auth.current_user), db: Session = Depends(get_db)):
    api._get_run(db, user, run_id, "owner")
    s = db.get(ShareLink, share_id)
    if not s or s.run_id != run_id:
        raise HTTPException(404, "Share link not found")
    s.revoked_at = s.revoked_at or now()
    db.commit()


# ---------- public, no login ----------

def shared_link(token: str, response: Response, db: Session = Depends(get_db)) -> ShareLink:
    response.headers.update(PUBLIC_HEADERS)
    link = db.scalar(select(ShareLink).where(ShareLink.token_hash == auth.sha256(token)))
    if not link or link.revoked_at or auth.aware(link.expires_at) < now() or not db.get(Run, link.run_id):
        raise HTTPException(404, "Link not found or expired", headers=PUBLIC_HEADERS)  # same answer for every case
    return link


def shared_run(link: ShareLink = Depends(shared_link), db: Session = Depends(get_db)) -> Run:
    return db.get(Run, link.run_id)  # already loaded by shared_link, so no second query


def scrub(v: Any) -> Any:
    """Hide people: emails become ANON, user ids are dropped, file paths shrink to their name. Agent names stay."""
    if isinstance(v, str):
        return PATH.sub(r"\1", EMAIL.sub(ANON, v))
    if isinstance(v, dict):
        return {k: scrub(x) for k, x in v.items() if k not in USER_ID_KEYS}
    if isinstance(v, list):
        return [scrub(x) for x in v]
    return v


@router.get("/share/{token}")
def shared_detail(link: ShareLink = Depends(shared_link), run: Run = Depends(shared_run), db: Session = Depends(get_db)):
    # restartable: a link's readers can't restart, so the page shouldn't offer it
    return {**scrub(api.run_detail(db, run, "viewer")), "restartable": False,
            "share_expires_at": auth.aware(link.expires_at)}


@router.get("/share/{token}/metrics")
def shared_metrics(after_step: api.AfterStep = -1, run: Run = Depends(shared_run), db: Session = Depends(get_db)):
    return api.metrics_of(db, run, after_step)  # numbers only, nothing to scrub


@router.get("/share/{token}/changes")
def shared_changes(run: Run = Depends(shared_run), db: Session = Depends(get_db)):
    return scrub(api.changes_of(db, run))


@router.get("/share/{token}/journal")
def shared_journal(run: Run = Depends(shared_run), db: Session = Depends(get_db)):
    return scrub(api.journal_of(db, run))


@router.get("/share/{token}/suggestions")
def shared_suggestions(run: Run = Depends(shared_run), db: Session = Depends(get_db)):
    return scrub(api.suggestions_of(db, run))


@router.get("/share/{token}/probes")
def shared_probes(run: Run = Depends(shared_run), db: Session = Depends(get_db)):
    return scrub(api.probes_of(db, run))
