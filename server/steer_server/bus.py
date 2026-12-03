"""In-process event bus and live-run registry. Dashboards (and Phase 2 agents) subscribe per run.

shortcut: single-process only; swap for Postgres LISTEN/NOTIFY or Redis if the server is scaled out.
"""
import asyncio
from collections import defaultdict

from fastapi import WebSocket


class EventBus:
    def __init__(self) -> None:
        self._subs: dict[int, set[asyncio.Queue]] = defaultdict(set)

    def subscribe(self, run_id: int) -> asyncio.Queue:
        q: asyncio.Queue = asyncio.Queue(maxsize=1000)
        self._subs[run_id].add(q)
        return q

    def unsubscribe(self, run_id: int, q: asyncio.Queue) -> None:
        self._subs[run_id].discard(q)
        if not self._subs[run_id]:
            del self._subs[run_id]

    def publish(self, run_id: int, msg: dict) -> None:
        for q in list(self._subs.get(run_id, ())):
            if q.full():  # a stalled subscriber drops its oldest message rather than blocking training
                q.get_nowait()
            q.put_nowait(msg)


bus = EventBus()
# (project_id, user_id) -> that user's open dashboard queues, so removing a member can close them at once.
watchers: dict[tuple[int, int], set[asyncio.Queue]] = defaultdict(set)
KICKED = {"type": "kicked"}  # never sent to the browser: the dashboard socket closes on it


def kick(project_id: int, user_id: int) -> None:
    """Call on the event loop (asyncio queues aren't thread-safe)."""
    for q in watchers.pop((project_id, user_id), ()):
        if q.full():
            q.get_nowait()
        q.put_nowait(KICKED)


# run_id -> the SDK's live WebSocket
live_runs: dict[int, WebSocket] = {}
# run_id -> its current attempt, while the SDK says it can restart (inside `with attempt:`, not DDP); set by hello
restartable: dict[int, int] = {}
restart_pending: set[int] = set()  # a restart was sent; cleared by the SDK's next hello


def commands_for(action: str, args: dict, resume: bool = False, **author) -> list[dict]:
    """SDK messages for one action. `resume` also resumes a paused run once a fix is applied."""
    if action == "set_param":
        msgs = [{"type": "set_param", "name": args["name"], "value": args["value"], **author}]
        return msgs + [{"type": "resume", **author}] if resume else msgs
    return [{"type": action, **args, **author}]  # e.g. probe carries probe_id, steps, variants


async def send_to_run(run_id: int, msgs: list[dict]) -> bool:
    """False if the run isn't connected."""
    ws = live_runs.get(run_id)
    if ws is None:
        return False
    for m in msgs:
        await ws.send_json(m)
    return True
