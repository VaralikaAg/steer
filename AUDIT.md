# Steer: Code Audit

**Date:** 2026-12-04 · **Commit audited:** `882be21` (latest `main`, plus the uncommitted edits in `examples/cifar.py`, `experimenter.py` and `test_experimenter.py`). **This report changed no code.**

**What this repo does:** Steer runs agents alongside a live ML training job. The Python SDK (`sdk/steer`) streams metrics from the training loop to a FastAPI server (`server/steer_server`). On the server, agents (Watchdog, Doctor, Experimenter, Scribe) diagnose problems, run short probe experiments and apply parameter changes. A React dashboard (`web/`) shows the run live, and runs can be shared through public links.

**Load assumed:** the hosted Render deployment (`render.yaml`, Postgres) with a few teams. Each team has several live runs, the SDK sends metrics about once a second, and long runs reach 100k–500k steps. The SDK sits on the training hot path, so its per-step cost counts.

**Tests:** `.venv/bin/python -m pytest -q tests/` gave **191 passed, 7 failed, 2 errors, 1 skipped**. All 9 failures and errors are `ModuleNotFoundError` for `wandb`, `lightning` and `transformers`, which aren't installed in `.venv`. None of them is a code bug. `cd web && npm run build && npm run lint` passed (bundle: 367 kB JS, 117 kB gzip). Lint was clean.

Findings marked **(reproduced)** were confirmed by running a script against the real code. The rest come from reading the code.

---

## Must fix

1. **Anyone can get around the login rate limit** (`render.yaml:11`, `server/steer_server/api.py:82`, `server/steer_server/auth.py:66-67`)
   - **What this is:** The login limiter counts failed attempts per client IP address.
   - **Problem:** Render starts uvicorn with `--forwarded-allow-ips '*'`, so uvicorn trusts *any* `X-Forwarded-For` header and uses its leftmost value as the client IP. An attacker sends a different fake IP with every guess, so each guess gets a fresh counter.
   - **Fix:** Key the limiter on the rightmost `X-Forwarded-For` hop, which Render adds. Also add a second limit per target email, about 20 per minute.
   - **If we skip it:** An attacker can guess passwords for any account on the hosted server with no limit.

2. **A metric named `step` crashes training** (`sdk/steer/__init__.py:800`, reached from `sdk/steer/integrations.py:58,63`) **(reproduced)**
   - **What this is:** `steer.step(step, **metrics)` is called on every training step.
   - **Problem:** If the user logs a metric named `step`, Python raises `TypeError: got multiple values for argument 'step'`. This happens at the call, before the SDK's protective `try`. The `attach_wandb()` integration forwards `wandb.log({"step": s, "loss": l})` this way, so the user's training dies.
   - **Fix:** `def step(step: int, /, **metrics: Any)`. One character.
   - **If we skip it:** W&B users who log a `step` key crash on their first log call.

3. **A numpy or tensor step number blocks all sending for the rest of the run** (`sdk/steer/__init__.py:233`, `:141-143`) **(reproduced)**
   - **What this is:** The SDK keeps the step number and puts messages in a queue that a background thread sends.
   - **Problem:** `for step in np.arange(N)` stores an `int64`. `json.dumps` fails on the message at the front of the queue. The SDK treats that as a disconnect, reconnects, and fails on the same message again, forever. The run shows "disconnected" and receives no metrics.
   - **Fix:** `self.step_num = int(step) - self._offset`. In `_pump`, catch `TypeError`/`ValueError` from `json.dumps`, then log and drop that one message.
   - **If we skip it:** One unusual step type silently disables Steer for the whole run.

4. **When a checkpoint save fails, the NaN guardrail doesn't pause, and DDP can hang** (`sdk/steer/__init__.py:471-480`, `:515-525`) **(reproduced)**
   - **What this is:** When the loss is NaN or spikes, `_trip` saves a checkpoint and then pauses the run.
   - **Problem:** The save comes first. If it raises (disk full, or `run_name="sweep/a"`, where the `checkpoints/sweep/` folder doesn't exist), the error is caught higher up, so the pause and the guardrail event never happen. Under DDP (multi-GPU training), rank 0 then skips that step's broadcast while the other ranks wait for it. The job hangs until the NCCL timeout.
   - **Fix:** Wrap the `checkpoint()` call in `_trip` in try/except (`log.exception`, `path = None`). In `checkpoint()`, call `path.parent.mkdir(parents=True, exist_ok=True)`.
   - **If we skip it:** The safety net fails exactly when the disk is full, and multi-GPU jobs deadlock.

5. **One bad metric point turns off every agent for the run until the server restarts** (`server/steer_server/ws.py:83-86`, `server/steer_server/agents/base.py:236-238`) **(reproduced)**
   - **What this is:** The server saves metric points and passes the *raw* message on to the agent loop.
   - **Problem:** `_persist` converts the step with `int(p["step"])` only for the database row. The agent loop gets the original. A point like `{"step": "2", ...}` raises `TypeError` in `RunContext.loop`, and the loop task dies. The dead context stays in `runtime.runs`, so on reconnect `start()` returns early. Watchdog, Doctor and Scribe stay silent, and the dashboard shows nothing wrong.
   - **Fix:** In `_persist`, write the cleaned points back:
     ```python
     msg["points"] = [{"step": int(p["step"]), "name": str(p["name"])[:120], "value": float(p["value"])} for p in ...]
     ```
   - **If we skip it:** A buggy or old SDK silently disables the product's main feature for that run.

6. **The SDK can set any user as the author of a change, and a bad id cuts the run's connection** (`server/steer_server/ws.py:88-90`, `:172`) **(reproduced)**
   - **What this is:** A `change_applied` message from the SDK carries `author_user_id`, which is saved and shown in the change history.
   - **Problem:** The server trusts that id. Anyone holding a project API key can send any user id. The change history and the Scribe journal then show that user's email, even when that user isn't in the project. Doing this with many ids lists users' emails, and it fakes the audit trail. An id that doesn't exist raises `IntegrityError`, which the socket's `except` tuple doesn't catch, so the live run disconnects.
   - **Fix:** In `_persist`, keep `author_user_id` only if that user is a member of the run's project. Add `IntegrityError` to the except tuple.
   - **If we skip it:** Emails leak to API-key holders, change history can be forged, and one message can cut off a live run.

7. **The Compare page goes blank on long runs** (`web/src/pages/Compare.tsx:143`, `web/src/ProbeRace.tsx:31-32`)
   - **What this is:** Compare finds each run's best value with `Math.min(...ys)` / `Math.max(...ys)`.
   - **Problem:** Spreading an array into function arguments has a size limit. Above about 150k points it throws "Maximum call stack size exceeded" (checked in node with 200k points). The app has no error boundary, so the whole page goes blank. ProbeRace can hit the same limit with a probe budget of up to 100k steps.
   - **Fix:** `ys.reduce((a, b) => Math.min(a, b))` (and the same for max).
   - **If we skip it:** Compare fails on exactly the long runs people most want to compare.

8. **Anyone who can read the phone-alert topic can approve a restart** (`server/steer_server/notify.py:47-58`, `:65-75`)
   - **What this is:** Alerts go to an ntfy.sh topic, with signed Approve/Veto buttons.
   - **Problem:** The code itself notes that the topic is readable by anyone who guesses its name. Anyone subscribed to a guessed name such as `steer-alerts` receives the signed approve URL and can POST it. For a `restart` suggestion, that wipes the run back to fresh weights. CLAUDE.md says restart always needs a person's approval, and this lets a stranger give it.
   - **Fix:** Leave out the action buttons when `suggestion["action"] == "restart"`. Document that the topic name must be secret.
   - **If we skip it:** A stranger can throw away hours of GPU training.

## Should fix

9. **Blocking database calls freeze the whole server** (`server/steer_server/ws.py:139-140`, `:194-205`; `api.py` async routes `remove_member`, `send_command`, `undo_change`, `restart_run`, `ask_doctor`, `request_probe`, `resolve`; `llm_keys.add_llm_key`; `notify.resolve_from_phone`)
   - **What this is:** The server runs these async functions on one event loop (the single thread that serves every socket and request).
   - **Problem:** These functions call the database directly, which blocks that thread. On Render (Singapore) talking to Supabase (Tokyo), each query blocks for at least one network round trip. During it, metrics ingest, every dashboard socket and all agent work stop.
   - **Fix:** Wrap the database parts in `await asyncio.to_thread(...)`, which `_hello` and `_persist` already do. Start with the socket paths.
   - **If we skip it:** Pauses across the whole server that get worse as more users join.

10. **Metrics endpoints return every point, including on public share links** (`server/steer_server/api.py:270-278`, `server/steer_server/share.py:94-96`)
    - **What this is:** The run page fetches the metric history on load.
    - **Problem:** 10 metrics × 100k steps means about 1M rows and tens of MB of JSON per page load. The share route needs no login, so anyone holding the link can repeat the request.
    - **Fix:** When `after_step == -1`, stride-sample to about 4k points per metric.
    - **If we skip it:** Memory and CPU spikes that an unauthenticated user can trigger.

11. **Charts get slower the longer a run lasts** (`web/src/Chart.tsx:182-189`, `web/src/metrics.ts:8-23,45-53`)
    - **What this is:** On each metrics message (about once a second), every chart copies, smooths, sorts and redraws *all* its points.
    - **Problem:** At 500k steps × 5 metrics, the browser re-sorts 500k values and smooths 2.5M every second. The page lags and hover stutters.
    - **Fix:** In `Chart`, stride-sample to about 4k points before `smooth`, `clippedRange` and `setData`. The chart can't draw more points than it has pixels anyway. This pairs with finding 10.
    - **If we skip it:** The dashboard is slowest on the long runs that matter most.

12. **The offline buffer can run out of memory and drop important messages** (`sdk/steer/__init__.py:94`, `:209-212`, `:141-143`)
    - **What this is:** While the server is unreachable, messages wait in `deque(maxlen=10_000)`.
    - **Problem:** The limit counts messages, not their size. Each message holds one second's worth of metric points, so a 3-hour outage at 500 steps/s × 5 metrics holds about 25M dicts, several GB of RAM. When the queue is full, it drops the oldest message of *any* kind, including `probe_result` and `change_applied`. There is also a race: if the training thread adds a message to a full queue while `_pump` is sending, `_pump`'s `popleft()` removes a message that was never sent.
    - **Fix:** Cap the metric points per flush while disconnected. Keep control messages in a separate small queue.
    - **If we skip it:** A long outage can crash the user's training host, and the records of probes and changes are lost.

13. **The Doctor's fixes are dropped while a probe is running** (`server/steer_server/agents/doctor.py:158-160`, `server/steer_server/agents/experimenter.py:55-57`)
    - **What this is:** The Doctor diagnoses a problem and asks the Experimenter to test its fixes.
    - **Problem:** If a probe is already running, the Experimenter just `return`s. Nothing is applied and no suggestion card appears. If the Watchdog had paused the run, it stays paused with only a diagnosis line in the journal.
    - **Fix:** When busy and `msg.get("diagnosis")` is set, call `await self.fallback(run, fixes, "A probe is already running, so …")`.
    - **If we skip it:** Runs stay paused, with a diagnosis nobody acts on.

14. **The spike guardrail falsely trips on negative losses** (`sdk/steer/__init__.py:459-469`) **(reproduced)**
    - **What this is:** The guardrail compares the loss with `spike_factor × mean`.
    - **Problem:** That test only makes sense for positive losses. With a negative loss (NLL, ELBO), a stable loss of −0.1 ± 0.1 tripped 6 times in 200 steps, and each trip pauses the run. No test covers negative losses.
    - **Fix:** Skip the spike test when the mean or the floor is ≤ 0, and keep the NaN/inf check.
    - **If we skip it:** Users with negative losses see their runs pause themselves for no reason.

15. **Runs with the same name overwrite each other's checkpoints, and restart can load the wrong weights** (`sdk/steer/__init__.py:516`, `:563`)
    - **What this is:** A checkpoint file is named `{run_name}-step{n}.pt`.
    - **Problem:** Two processes with the same name in the same folder overwrite each other's files. The examples hard-code `run_name="cifar-resnet18"`, and a Slurm array can start several jobs within the same second. A later "restart from checkpoint" then loads the other run's weights.
    - **Fix:** Add the server `run_id` to the file name, or `os.getpid()` when offline.
    - **If we skip it:** Weights from different runs get silently swapped during sweeps.

16. **Share-link expiry is read in the wrong time zone** (`server/steer_server/share.py:48`, `web/src/pages/Run.tsx:588`)
    - **What this is:** The Share tab lists links that haven't expired.
    - **Problem:** SQLite returns `expires_at` with no time zone, and `new Date(...)` reads it as local time. In UTC+5:30, a link vanishes from the list 5.5 hours early while it still works, so it can't be revoked from the UI.
    - **Fix:** On the server, use `auth.aware(s.expires_at)` (and the same for `revoked_at`). On the web, use the existing `parseDate` from `format.ts`.
    - **If we skip it:** Users can't revoke public links that still work.

17. **Every run page load downloads all data twice** (`web/src/pages/Run.tsx:159-176`)
    - **What this is:** The page calls `refresh()` on mount, and the socket's `onopen` calls it again.
    - **Problem:** The socket usually opens before the first metrics response arrives, so `lastStep` is still −1. The second call downloads the full history again, along with the changes, journal, suggestions and probes.
    - **Fix:** Call `refresh()` in `onopen` only on reconnects, not on the first connect.
    - **If we skip it:** Twice the load on the server and on the user's network, for every page view.

18. **The Restart dialog can quietly undo an agent's live change** (`web/src/Restart.tsx:59-74`)
    - **What this is:** The dialog copies `run.params` into drafts when it opens, and sends any draft that differs from the live value.
    - **Problem:** Suppose the Doctor changes lr from 1e-3 to 5e-4 while the dialog is open. The untouched draft (1e-3) now differs from the live value, so the restart sends `lr: 0.001` and reverts the fix.
    - **Fix:** Compare each draft with the value it started from (keep it in a ref), not with the live value.
    - **If we skip it:** Restarts silently undo agent fixes.

19. **Probes on Hugging Face runs usually pick no winner** (`sdk/steer/integrations.py:156-160`, `sdk/steer/__init__.py:433-441`)
    - **What this is:** The HF callback calls `steer.step` from both `on_step_end` and `on_log`.
    - **Problem:** On logging steps, one probe step is counted twice. The loss arrives only every `logging_steps` (500 by default), so a 20-step probe sees no loss. Every branch scores None, and the GPU time is wasted. There is no test for this.
    - **Fix:** Have `on_log` store its values and send them with the next `on_step_end`, one `steer.step` per optimizer step.
    - **If we skip it:** The Experimenter does nothing useful on HF Trainer runs.

20. **A parameter row gets stuck on "Sent. Waiting…"** (`web/src/pages/Run.tsx:449-528`)
    - **What this is:** `ParamRow` clears its "sent" state only when the row remounts, and it remounts only when the value changes.
    - **Problem:** If the SDK rejects the value, or the user sends the value it already has, no change ever arrives. The row stays greyed out, and Apply stays disabled until the page is reloaded.
    - **Fix:** `setState({})` on Cancel and when the editor opens.
    - **If we skip it:** Users think the control is broken.

---

## Smaller items left out (17)

These are real, but less important. One line each so they aren't lost.

- **Web:**
  - `case 'agent'` appends without checking for the same id, so rows can repeat after a reconnect (`Run.tsx:112`). Filter by id, as the `suggestion` case already does.
  - Change-history refetches can be applied out of order (`Run.tsx:97`).
  - The Compare metric and the ProbeRace probe choice aren't in the URL, so reload and shared links reset them (CLAUDE.md rule).
  - Extra `/api/auth/me` fetch in `MembersSection` (`Project.tsx:476`). Pass `user` down from `App`.
- **Server:**
  - Two owners demoting each other at the same moment can leave a project with no owner (`api.py:171-189`).
  - The "don't raise lr" policy checks only a param named `lr`, not `max_lr`/`initial_lr` (`policy.py:50`).
  - Two signups for the same email at the same moment give a 500 instead of a 409, and signup has no rate limit, so it can be used to load the CPU with argon2 (`api.py:67-76`).
  - The hourly action cap can be exceeded by agents acting at the same moment (`agents/base.py:166-179`).
  - A new `AsyncOpenAI` client is created for every LLM call and never closed (`llm.py:128-148`).
- **SDK:**
  - `from steer import *` fails without lightning or transformers installed (`__all__`, `__init__.py:48-50`).
  - Changing lr from 0 back to non-zero is undone by the scheduler (`__init__.py:317-329`).
  - A probe that fails partway leaves the variant's params live, and the dashboard isn't told (`__init__.py:398-412`).
  - DDP runs `broadcast_object_list` on every step even when nothing is pending (`__init__.py:264-269`). Broadcast one int first.
  - The Lightning callback drops values that genuinely repeat (`integrations.py:122-125`).

## Lean (duplication worth merging)

- **One chart setup, copied three times:** the uPlot create, resize and destroy code is repeated in `Chart.tsx:129-189`, `Compare.tsx:13-60` and `ProbeRace.tsx:37-98`. Merge into one `useUplot` hook, about −60 lines.
- **Two copies of the param editor that have already drifted apart:** `Run.tsx:616-672` (`RerunPanel`) and `Restart.tsx:59-167`. Restart shows the allowed range and Rerun doesn't. Make one shared field component, about −40 lines. Also, the check `schema.type === 'number' || 'integer'` appears 6 times; one `isNumeric` helper in `format.ts` replaces them.
- **Columns written but never read:** `Project.owner_id` and `UserSession.user_agent` (`db.py:34,41`). `owner_id` keeps pointing at the creator even after that person is removed, so it is misleading. Stop writing them, and drop them when a migration happens.

---

**Verdict:** The core works and the tests are green. Fix the security pair first (1 rate limit, 6 author spoofing, 8 phone approval of restarts). Then fix the SDK hot-path crashes (2, 3, 4), which can break or silently disable a user's training run.

**Lean:** about −100 lines possible, no dependencies to remove (every web and server dependency is used).

**Not checked:**
- The integration tests didn't run, because wandb, lightning and transformers aren't installed.
- Findings 1, 8 and 9 weren't checked on a live Render or Postgres deployment.
- The UI wasn't driven in a browser.
- Read only lightly: the notebooks, `examples/agents/`, `docs/`, `web/src/pages/Projects.tsx` and `web/src/pages/Login.tsx`.
- The planning directory named in CLAUDE.md (`/Users/varalikaagarwal/.../MarkdownFiles`) doesn't exist on this machine, so no plan was checked against.

---

## Fix status (2026-12-04, uncommitted)

| # | Status |
|---|--------|
| 1 | Fixed. Rate-limit IP = rightmost `X-Forwarded-For` hop when `STEER_BEHIND_PROXY=1` (set in `render.yaml`), plus 20/min per email. Only failed attempts count (a successful login gives its slot back). Trade-off: 20 bad guesses still lock an email out for a minute. |
| 2, 3, 4 | Fixed (`step` is positional-only; steps cast with `int()`; a message that can't be serialised is dropped; a failed checkpoint still pauses the run; the checkpoint folder is created). |
| 5, 6 | Fixed. Points are cleaned before agents see them; `author_user_id` is kept only for project members; `IntegrityError` is caught. Also, the agent loop now survives a bad message. |
| 7 | Fixed (`extent()` loop instead of spread). |
| 8 | **Documented, behaviour kept.** Approving from the phone is a tested feature. The README, `.env.example` and `render.yaml` now say the ntfy topic must be a long random secret. |
| 9 | Fixed. Database work in async socket and route code runs in `asyncio.to_thread`. |
| 10, 11 | Fixed. The server thins full fetches to about 4k points per metric (keeps first, last, min and max); charts sample to 4k points, keeping each bucket's min and max so a one-step spike stays visible. |
| 12–20 | Fixed. |
| Smaller items | Fixed. DDP sends a 2-int header and pickles only when commands are pending (real 2-process gloo test). Lightning sends values that genuinely repeat (`shortcut:` comment: relies on undocumented `callback_metrics` behaviour). `Project.owner_id` is still written, because the column is NOT NULL. |
| Lean | `useUplot` hook and shared `ParamField` in place (web: −71 lines net in the files touched); `UserSession.user_agent` is no longer written. |

Regression tests: `tests/test_audit_server.py`, `tests/test_audit_sdk.py`, `tests/test_audit_agents.py`. Each one was shown to fail with its fix undone.
