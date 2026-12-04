"""F6, SDK half: steer.attempts() and the `restart` command. Commands are injected into the SDK's queue and the
messages it would send are read from its outbox (the server half is tested in test_restart_e2e.py)."""
import random
import threading

import numpy as np
import pytest
import torch

import steer
from steer import Param
from test_probe import probe, same, sent
from test_sdk import make_run


def restart(attempt=1, **kw):
    return {"type": "restart", "attempt": attempt, "source": "fresh", "params": {}, "reset_optimizer": True} | kw


def events(run, kind):
    return [m for m in run.conn.outbox if m["type"] == "event" and m["kind"] == kind]


def connected(run):
    """Stop the (offline) connection thread and mark it connected, so re-sent hellos land in the outbox."""
    run.conn.stopping.set()
    run.conn.join(5)
    run.conn.connected.set()


def make(monkeypatch, tmp_path):
    torch.manual_seed(0)
    model = torch.nn.Sequential(torch.nn.Linear(3, 4), torch.nn.BatchNorm1d(4), torch.nn.Linear(4, 1))
    opt = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9)
    sched = torch.optim.lr_scheduler.StepLR(opt, step_size=2, gamma=0.5)
    run, _ = make_run(model=model, optimizer=opt, scheduler=sched, checkpoint_dir=str(tmp_path))
    run.params["lr"] = Param("lr", 0.1, max=1.0)
    connected(run)
    monkeypatch.setattr(steer, "_run", run)
    return run, model, opt, sched


@pytest.fixture
def setup(monkeypatch, tmp_path):
    run, model, opt, sched = make(monkeypatch, tmp_path)
    yield run, model, opt, sched
    run.finish("finished")


def train(run, model, opt, sched, steps=8, at=None, log=None):
    """The documented loop. at(attempt_number, user_step) runs before each training step (to inject commands)."""
    log = [] if log is None else log
    for attempt in steer.attempts():
        with attempt:
            for i in range(steps):
                if at:
                    at(attempt.number, i)
                loss = model(torch.rand(8, 3)).pow(2).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
                sched.step()
                steer.step(i, loss=loss.item())
                log.append((attempt.number, i, run.step_num))
    return log


def weights(model):
    return {k: v.clone() for k, v in model.state_dict().items()}


def test_restart_starts_attempt_two_at_the_next_stored_step_with_fresh_weights(setup):
    run, model, opt, sched = setup
    seen = {}

    def at(n, i):
        if (n, i) == (1, 5):
            seen["before"] = weights(model)
            run.conn.commands.put(restart(author_user_id=7, suggestion_id=3))
        if (n, i) == (2, 0):
            seen["after"] = weights(model)
            seen["sched"] = sched.last_epoch

    log = train(run, model, opt, sched, at=at)
    assert log[:5] == [(1, i, i) for i in range(5)]  # step 5 is stored, then its steer.step() raises
    assert log[5:] == [(2, i, 6 + i) for i in range(8)]  # user step 0 of attempt 2 is stored as step 6
    assert run.attempt == 2 and not run.restartable
    for k in ("0.weight", "2.weight", "0.bias"):
        assert not torch.equal(seen["before"][k], seen["after"][k])
    assert torch.equal(seen["after"]["1.running_mean"], torch.zeros(4))  # BatchNorm stats reset too
    assert seen["sched"] == 0
    [ev] = events(run, "attempt")
    assert ev["step"] == 6 and ev["message"] == "Attempt 2 started from fresh weights"
    assert ev["data"] == {"number": 2, "start_step": 6, "source": "fresh", "param_changes": {},
                          "reset_optimizer": True, "author_user_id": 7, "suggestion_id": 3}
    run.flush_metrics()
    steps = [p["step"] for m in run.conn.outbox if m["type"] == "metrics" for p in m["points"]]
    assert steps == list(range(14))  # stored steps keep counting up


def test_messages_are_sent_in_contract_order_and_hello_tracks_the_attempt(setup):
    run, model, opt, sched = setup
    assert run.hello(None)["restartable"] is False and run.hello(None)["attempt"] == 1

    def at(n, i):
        if (n, i) == (1, 3):
            run.conn.commands.put(restart(params={"lr": 0.01}, author_agent="doctor"))

    train(run, model, opt, sched, at=at)
    out = list(run.conn.outbox)
    hellos = [(m["restartable"], m["attempt"]) for m in out if m["type"] == "hello"]
    assert hellos == [(True, 1), (True, 2), (False, 2)]  # block starts, restart, block ends
    i = next(k for k, m in enumerate(out) if m.get("kind") == "attempt")
    assert out[i - 1]["type"] == "metrics" and out[i - 1]["points"][-1]["step"] == 3  # flushed first
    assert out[i + 1] == {"type": "change_applied", "step": 4, "name": "lr", "old": 0.1, "new": 0.01,
                          "restart": True, "author_user_id": None, "author_agent": "doctor", "suggestion_id": None}
    assert out[i + 2]["type"] == "hello" and out[i + 2]["attempt"] == 2 and not out[i + 2]["paused"]
    assert out[i]["message"] == "Attempt 2 started from fresh weights; lr 0.1 → 0.01"
    assert out[i]["data"]["param_changes"] == {"lr": [0.1, 0.01]} and out[i]["data"]["author_agent"] == "doctor"


def test_param_edits_land_before_step_zero_of_the_new_attempt(setup):
    run, model, opt, sched = setup
    lrs = {}

    def at(n, i):
        if (n, i) == (1, 4):  # lr was halved twice by StepLR by now
            run.conn.commands.put(restart(params={"lr": 0.01}))
        if n == 2 and i < 3:
            lrs[i] = opt.param_groups[0]["lr"]

    train(run, model, opt, sched, at=at)
    assert run.params["lr"].value == 0.01
    assert lrs[0] == pytest.approx(0.01) and lrs[2] == pytest.approx(0.005)  # the schedule restarted too
    assert sched.base_lrs == pytest.approx([0.01])


def test_checkpoint_restart_restores_model_optimizer_scheduler_and_rng_exactly(setup):
    run, model, opt, sched = setup
    seen = {}

    def at(n, i):
        if (n, i) == (1, 4):
            seen["path"] = str(steer.checkpoint())
            seen["state"] = [weights(model), _clone(opt.state_dict()), sched.state_dict()]
            rng = torch.get_rng_state(), random.getstate(), np.random.get_state()
            seen["next"] = torch.rand(3), random.random(), np.random.rand()
            torch.set_rng_state(rng[0]), random.setstate(rng[1]), np.random.set_state(rng[2])
        if (n, i) == (1, 7):
            run.conn.commands.put(restart(source=seen["path"], reset_optimizer=False))
        if (n, i) == (2, 0):
            assert same(seen["state"], [weights(model), opt.state_dict(), sched.state_dict()])
            assert torch.equal(torch.rand(3), seen["next"][0])
            assert (random.random(), np.random.rand()) == seen["next"][1:]

    log = train(run, model, opt, sched, at=at)
    assert (2, 0, 8) in log
    [ev] = events(run, "attempt")
    assert ev["data"]["source"] == seen["path"] and seen["path"] in ev["message"]
    assert "optimizer state kept" in ev["message"]


def _clone(x):
    if isinstance(x, torch.Tensor):
        return x.clone()
    if isinstance(x, dict):
        return {k: _clone(v) for k, v in x.items()}
    if isinstance(x, list):
        return [_clone(v) for v in x]
    return x


@pytest.mark.parametrize("reset, from_checkpoint", [(True, False), (False, False), (True, True)])
def test_reset_optimizer_clears_momentum_or_keeps_it(setup, reset, from_checkpoint):
    run, model, opt, sched = setup
    seen = {}
    opt.register_step_post_hook(lambda *_: seen.update(
        momentum=[opt.state[p]["momentum_buffer"].clone() for p in model.parameters()]))

    def at(n, i):
        if (n, i) == (1, 2):
            seen["path"] = str(steer.checkpoint())  # saved with momentum buffers
        if (n, i) == (1, 3):
            run.conn.commands.put(restart(reset_optimizer=reset, source=seen["path"] if from_checkpoint else "fresh"))
        if (n, i) == (2, 0):
            seen["state"] = {k: v for k, v in opt.state.items() if v}

    train(run, model, opt, sched, at=at)
    if reset:
        assert seen["state"] == {}  # as it was when the first attempt began, even from a checkpoint
    else:
        assert all(torch.equal(seen["state"][p]["momentum_buffer"], m)
                   for p, m in zip(model.parameters(), seen["momentum"]))


def test_layers_without_reset_parameters_are_named(monkeypatch):
    class Scale(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.scale = torch.nn.Parameter(torch.ones(1))

        def forward(self, x):
            return x * self.scale

    model = torch.nn.Sequential(torch.nn.Linear(3, 2), torch.nn.Linear(2, 1), Scale())
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    run, _ = make_run(model=model, optimizer=opt)
    monkeypatch.setattr(steer, "_run", run)
    for attempt in steer.attempts():
        with attempt:
            if attempt.number == 1:
                run.conn.commands.put(restart())
            steer.step(0, loss=1.0)
    assert events(run, "attempt")[0]["message"] == ("Attempt 2 started from fresh weights; "
                                                     "kept 2.scale (no reset_parameters() in their layer)")
    run.finish("finished")


@pytest.mark.parametrize("cmd, why", [
    (restart(attempt=2), "meant for attempt 2, and this is attempt 1"),
    (restart(source="elsewhere.pt"), "unknown checkpoint 'elsewhere.pt'"),
    (restart(params={"lr": 5.0}), "less than or equal to 1"),
    (restart(params={"nope": 1}), "Unknown parameter(s) ['nope']"),
])
def test_bad_restarts_are_refused_and_training_continues(monkeypatch, tmp_path, cmd, why):
    run, model, opt, sched = make(monkeypatch, tmp_path)
    train(run, model, opt, sched)
    reference = weights(model)
    run.finish("finished")

    run, model, opt, sched = make(monkeypatch, tmp_path)
    if cmd["source"] != "fresh":  # a real checkpoint file, but not one this process saved: never torch.load it
        torch.save({"model": {}}, tmp_path / "elsewhere.pt")
    log = train(run, model, opt, sched, at=lambda n, i: (n, i) == (1, 3) and run.conn.commands.put(cmd))
    run.finish("finished")
    assert [n for n, _, _ in log] == [1] * 8 and run.attempt == 1
    assert same(reference, weights(model)) and run.params["lr"].value == 0.1  # nothing was touched
    [ev] = events(run, "info")
    assert ev["message"].startswith("Restart refused: ") and why in ev["message"]
    # the server stops offering Restart while one is on its way: a refusal offers it again
    after = list(run.conn.outbox)[list(run.conn.outbox).index(ev) + 1:]
    assert next(m for m in after if m["type"] == "hello")["restartable"] is True


def test_restart_outside_an_attempt_is_refused(setup):
    run, model, opt, sched = setup
    run.conn.commands.put(restart())
    for i in range(3):
        steer.step(i, loss=1.0)
    assert "isn't inside `with attempt:`" in events(run, "info")[0]["message"] and run.attempt == 1
    assert run.step_num == 2


def test_ddp_runs_are_never_restartable(setup):
    run, model, opt, sched = setup

    class FakeDist:  # rank 0 of a 2-rank group: broadcasting to itself changes nothing
        def broadcast_object_list(self, box, src):
            pass

        broadcast = broadcast_object_list

        def get_backend(self):
            return "gloo"

    run._dist = FakeDist()
    log = train(run, model, opt, sched, at=lambda n, i: (n, i) == (1, 2) and run.conn.commands.put(restart()))
    assert len(log) == 8 and run.attempt == 1
    assert "DDP" in events(run, "info")[0]["message"]
    assert not any(m["type"] == "hello" and m["restartable"] for m in run.conn.outbox)


def test_restart_while_paused_resumes(setup):
    run, model, opt, sched = setup

    def at(n, i):
        if (n, i) == (1, 2):
            run.conn.commands.put({"type": "pause"})
            threading.Timer(0.3, run.conn.commands.put, [restart()]).start()  # arrives while step() is held

    log = train(run, model, opt, sched, at=at)
    assert log[1:3] == [(1, 1, 1), (2, 0, 3)] and not run.paused
    kinds = [m["kind"] for m in run.conn.outbox if m["type"] == "event"]
    assert kinds == ["paused", "attempt"]


def test_commands_after_a_restart_in_the_same_batch_apply_to_the_new_attempt(setup):
    run, model, opt, sched = setup

    def at(n, i):
        if (n, i) == (1, 2):
            run.conn.commands.put({"type": "set_param", "name": "lr", "value": 0.2})  # before: attempt 1
            run.conn.commands.put(restart())
            run.conn.commands.put({"type": "set_param", "name": "lr", "value": 0.05})  # after: attempt 2
            run.conn.commands.put(restart())  # now stale: attempt 1 is over

    train(run, model, opt, sched, at=at)
    changes = [(m["step"], m["new"]) for m in sent(run, "change_applied")]
    assert changes == [(2, 0.2), (3, 0.05)] and run.params["lr"].value == 0.05
    assert run.attempt == 2 and "meant for attempt 1, and this is attempt 2" in events(run, "info")[0]["message"]


def test_restart_during_a_probe_waits_for_the_probe_to_end(setup):
    run, model, opt, sched = setup

    def at(n, i):
        if (n, i) == (1, 2):
            run.conn.commands.put(probe(steps=2))  # starts after stored step 2, uses user steps 3..6
        if (n, i) == (1, 3):
            run.conn.commands.put(restart())

    log = train(run, model, opt, sched, at=at)
    out = list(run.conn.outbox)
    result = next(k for k, m in enumerate(out) if m["type"] == "probe_result")
    attempt = next(k for k, m in enumerate(out) if m.get("kind") == "attempt")
    assert result < attempt and "error" not in out[result]
    assert out[attempt]["data"]["start_step"] == 3 and (2, 0, 3) in log


def test_probe_inside_attempt_two_reports_stored_steps(setup):
    run, model, opt, sched = setup

    def at(n, i):
        if (n, i) == (1, 3):
            run.conn.commands.put(restart())
        if (n, i) == (2, 2):
            run.conn.commands.put(probe(steps=2))  # starts after user step 2 (stored 6); uses user steps 3..6

    log = train(run, model, opt, sched, at=at)
    assert sent(run, "probe_started")[0]["step"] == 6 and sent(run, "probe_result")[0]["step"] == 6
    assert log[-1] == (2, 7, 7)
    run.flush_metrics()
    steps = [p["step"] for m in sent(run, "metrics") for p in m["points"]]
    assert steps == list(range(8))


def test_other_exceptions_propagate_and_end_the_attempt(setup):
    run, model, opt, sched = setup
    with pytest.raises(ValueError, match="user bug"):
        for attempt in steer.attempts():
            with attempt:
                steer.step(0, loss=1.0)
                raise ValueError("user bug")
    assert not run.restartable and sent(run, "hello")[-1]["restartable"] is False


def test_user_except_exception_does_not_swallow_a_restart(setup):
    run, model, opt, sched = setup
    swallowed, done = [], []
    for attempt in steer.attempts():
        with attempt:
            for i in range(3):
                if (attempt.number, i) == (1, 1):
                    run.conn.commands.put(restart())
                try:
                    steer.step(i, loss=1.0)
                except Exception as e:  # what a defensive training loop does
                    swallowed.append(e)
                done.append((attempt.number, i))
    assert done == [(1, 0), (2, 0), (2, 1), (2, 2)] and swallowed == []  # the loop unwound at once
