# Restart a live run

A run that is still **running or paused** can start over without stopping the script: same process, same GPU, same
run page. Pick where to start from and, optionally, change some params. Runs that already ended keep
**Re-run with changes** instead.

## The change in your script

`steer.attempts()` is newer than `steer-ml` 0.1.1 on PyPI: until the next release, install the SDK from this repo
(`pip install -e sdk`).

Wrap the loop in attempts, and create the data loader **inside** it so each attempt starts a fresh epoch:

```python
steer.init(model=model, optimizer=opt, scheduler=sched)
lr = steer.param("lr", 3e-4, min=1e-6, max=1e-2)

for attempt in steer.attempts():
    with attempt:                                   # a restart ends the attempt here
        loader = DataLoader(train_set, batch_size=64, shuffle=True)
        for step, batch in enumerate(loader):
            loss = train_step(batch)
            steer.step(step, loss=loss)
```

- It takes two lines because Python can't catch an exception inside a `for` body from the generator: the `with`
  block catches the restart, and the loop starts the next attempt.
- `attempt.number` is 1 for the first attempt, 2 after the first restart, and so on.
- When the inner loop ends normally, `attempts()` ends too. Any other exception passes through unchanged.
- The restart is raised from `steer.step()` as an internal exception that `except Exception:` in your loop does not
  catch.
- Scripts without `attempts()` keep working; the dashboard just hides the Restart button.

## What a restart does

The **Restart** button (controllers and owners) asks for three things, then a confirmation:

| Choice | Options |
|--------|---------|
| Start from | **Fresh weights** (default): `reset_parameters()` on every layer that has it. Or a **checkpoint** this run saved. |
| Params | Optional edits, checked against each param's bounds. They apply before step 0 of the new attempt. |
| Optimizer state | **Reset** (default): back to how it was when the first attempt began. **Keep**: from fresh weights, the current state; from a checkpoint, the checkpoint's own state. |

Then the SDK:

- resets the scheduler (or loads the checkpoint's), the guardrail baselines and a pause;
- from a checkpoint, also restores the RNG state (torch, CUDA, Python `random`, NumPy), so training continues bit for
  bit as it did after that checkpoint;
- names any parameters whose layer has no `reset_parameters()` (they keep their values) in the attempt's journal entry;
- journals "Attempt 2 started from fresh weights; lr 0.1 → 0.01", and each param edit as a change.

Params keep their current values across a restart unless you edit them.

## Steps

Each attempt counts its own steps from 0, and the chart draws one line per attempt, labelled "attempt 2 · step 150".
Behind the scenes the stored step keeps counting up: attempt 2's step 0 is stored as the step after the last one of
attempt 1. Probes work inside any attempt.

## When a restart is refused

The run shows an info event saying why, and training carries on:

- the request was made for an earlier attempt (someone else restarted first);
- the checkpoint isn't one this process saved (Steer never loads other files);
- a param value is unknown or out of bounds (checked before anything is touched);
- the script isn't inside `with attempt:`;
- the run uses multi-GPU (DDP): every rank would have to restart in lockstep, which isn't supported yet.

A restart that arrives during a probe waits until the probe ends. Commands that arrive right after a restart apply to the
new attempt. A restart is never automatic in any autonomy mode: an agent can only suggest one.
