"""Email+password auth with DB-backed session cookies, SDK API keys and project role checks."""
import hashlib
import os
import secrets
import threading
import time
from collections import deque
from datetime import datetime, timedelta, timezone

from argon2 import PasswordHasher
from argon2.exceptions import VerifyMismatchError
from fastapi import Depends, HTTPException, Request
from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from .db import ApiKey, ProjectMember, User, UserSession, get_db, now

COOKIE = "steer_session"
SESSION_DAYS = 30
COOKIE_SECURE = os.getenv("COOKIE_SECURE", "1") != "0"
ROLES = {"viewer": 0, "controller": 1, "owner": 2}

_hasher = PasswordHasher()
# Hash compared against when the email is unknown, so both failure paths cost the same.
_DUMMY_HASH = _hasher.hash("not-a-real-password")


def sha256(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


def hash_password(password: str) -> str:
    return _hasher.hash(password)


def verify_password(user: User | None, password: str) -> bool:
    try:
        return _hasher.verify(user.password_hash if user else _DUMMY_HASH, password) and user is not None
    except VerifyMismatchError:
        return False


# shortcut: in-memory per-process limiter; move to the DB/Redis if the server ever runs >1 instance.
_attempts: dict[str, deque] = {}
_email_attempts: dict[str, deque] = {}  # per target email, whatever IP the guesses come from
LOGIN_LIMIT, LOGIN_WINDOW, EMAIL_LIMIT, SIGNUP_LIMIT = 5, 60.0, 20, 10
# Set behind a proxy that appends the connecting IP to X-Forwarded-For (Render). Elsewhere the header is the client's.
BEHIND_PROXY = os.getenv("STEER_BEHIND_PROXY") == "1"


_limit_lock = threading.Lock()  # login is a sync route, so threadpool threads share these stores


def rate_limit(store: dict, key, limit: int, window: float, error: str) -> None:
    """Sliding window per key. Each call drops keys with nothing left in the window, so the store only holds the
    last window's keys (a long-lived server doesn't grow forever)."""
    with _limit_lock:
        t = time.monotonic()
        for k in [k for k, q in store.items() if t - q[-1] > window]:  # every stored deque is non-empty
            del store[k]
        q = store.setdefault(key, deque())
        while q and t - q[0] > window:
            q.popleft()
        if len(q) >= limit:
            raise HTTPException(429, error)
        q.append(t)


def client_ip(request: Request) -> str:
    """The rightmost X-Forwarded-For hop is the one our proxy added; the hops left of it are whatever the client sent."""
    xff = request.headers.get("x-forwarded-for") if BEHIND_PROXY else None
    return xff.rsplit(",", 1)[-1].strip() if xff else (request.client.host if request.client else "?")


def check_rate_limit(ip: str, email: str) -> None:
    error = "Too many login attempts, try again in a minute"
    rate_limit(_attempts, f"{ip}|{email}", LOGIN_LIMIT, LOGIN_WINDOW, error)
    rate_limit(_email_attempts, email, EMAIL_LIMIT, LOGIN_WINDOW, error)


def refund_login(ip: str, email: str) -> None:
    """A successful login gives back the slot check_rate_limit took, so only failures count. Taking the slot up front
    (not recording after a wrong password) keeps a burst of parallel guesses from all passing the check at once."""
    with _limit_lock:
        for store, key in ((_attempts, f"{ip}|{email}"), (_email_attempts, email)):
            q = store.get(key)
            if q:
                q.pop()
            if q is not None and not q:
                del store[key]  # rate_limit's pruning assumes every stored deque is non-empty


def check_signup_limit(ip: str) -> None:
    """Each signup hashes a password (argon2, deliberately slow): don't let one client keep the CPU busy."""
    rate_limit(_attempts, f"signup|{ip}", SIGNUP_LIMIT, LOGIN_WINDOW, "Too many signups, try again in a minute")


def create_session(db: Session, user: User) -> str:
    token = secrets.token_urlsafe(32)
    db.execute(delete(UserSession).where(UserSession.expires_at < now()))  # nothing else ever removes them
    db.add(UserSession(user_id=user.id, token_hash=sha256(token), expires_at=now() + timedelta(days=SESSION_DAYS)))
    db.commit()
    return token


def aware(dt: datetime) -> datetime:
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)  # SQLite drops tzinfo


def user_from_token(db: Session, token: str | None) -> User | None:
    if not token:
        return None
    s = db.scalar(select(UserSession).where(UserSession.token_hash == sha256(token)))
    if not s or aware(s.expires_at) < now():
        return None
    return db.get(User, s.user_id)


def current_user(request: Request, db: Session = Depends(get_db)) -> User:
    user = user_from_token(db, request.cookies.get(COOKIE))
    if not user:
        raise HTTPException(401, "Not logged in")
    return user


def role_in(db: Session, user_id: int, project_id: int) -> str | None:
    m = db.get(ProjectMember, (project_id, user_id))
    return m.role if m else None


def require_role(db: Session, user: User, project_id: int, minimum: str) -> str:
    role = role_in(db, user.id, project_id)
    if role is None:
        raise HTTPException(404, "Project not found")  # don't reveal projects you can't see
    if ROLES[role] < ROLES[minimum]:
        raise HTTPException(403, f"Requires {minimum} role")
    return role


def new_api_key() -> tuple[str, str, str]:
    """Returns (plaintext key shown once, prefix for display, hash to store)."""
    key = "sk_" + secrets.token_urlsafe(32)
    return key, key[:10], sha256(key)


def project_for_key(db: Session, key: str | None) -> int | None:
    if not key:
        return None
    k = db.scalar(select(ApiKey).where(ApiKey.key_hash == sha256(key), ApiKey.revoked_at.is_(None)))
    if not k:
        return None
    k.last_used_at = now()
    db.commit()
    return k.project_id
