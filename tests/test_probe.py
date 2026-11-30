import threading

import torch

from steer import Param
from test_sdk import make_run, wait_for


def probe(probe_id=1, steps=3, variants=({"lr": 0.5}, {"lr": 0.01})):
    return {"type": "probe", "probe_id": probe_id, "steps": steps, "variants": list(variants),
            "author_agent": "experimenter"}


def sent(run, kind):
    return [m for m in run.conn.outbox if m["type"] == kind]


def same(a, b):
    if isinstance(a, torch.Tensor):
        return torch.equal(a, b)
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    return a == b


def trajectory(with_probe: bool):
    torch.manual_seed(0)
    model = torch.nn.Linear(2, 1)
    opt = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 1 / (s + 1))
    run, _ = make_run(model=model, optimizer=opt, scheduler=sched)
    run.params["lr"] = Param("lr", 0.1, max=1.0)

    def train(i):
        loss = (model(torch.rand(4, 2)) - 1).pow(2).mean()  # torch.rand: the RNG must be rewound too
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        run.step(i, {"loss": loss.item()})

    for i in range(5):
        train(i)
    if with_probe:
        run._handle(probe())
        for i in range(5, 11):
            train(i)
        assert len(sent(run, "probe_result")[0]["branches"]) == 2
        assert run.params["lr"].value == 0.1
    for i in range(11, 14):
        train(i)
    run.finish("finished")
    return model.state_dict(), opt.state_dict(), sched.state_dict(), torch.rand(3)


def test_probe_restores_training_state_exactly():
    plain, probed = trajectory(False), trajectory(True)
    for a, b in zip(plain, probed):
        assert same(a, b)


def test_probe_picks_lowest_loss_and_flags_divergence():
    run, _ = make_run()
    lr = run.params["lr"] = Param("lr", 0.1, max=1.0)
    run._handle(probe(variants=[{"lr": 0.03}, {"lr": 0.01}, {"lr": 0.5}], steps=4))
    for i in range(12):
        run.step(i, {"loss": (lr.value / 0.05) ** (i % 4), "acc": 0.5})
    result = sent(run, "probe_result")[0]
    b = result["branches"]
    assert result["winner"] == 1 and result["step"] == 0
    assert b[0]["score"] > b[1]["score"] and not b[0]["diverged"]
    assert b[2]["diverged"] and b[2]["score"] is None and b[2]["final_loss"] == 1000.0
    assert [k for k, _ in b[1]["curve"]] == [0, 1, 2, 3] and b[1]["params"] == {"lr": 0.01}
    assert lr.value == 0.1 and run.optimizer.param_groups[0]["lr"] == 0.1
    assert not any(m.get("kind") == "guardrail" for m in run.conn.outbox)  # suppressed while probing
    run.finish("finished")


def test_main_stream_continues_from_probe_start():
    run, _ = make_run()
    run.params["lr"] = Param("lr", 0.1, max=1.0)
    for i in range(3):
        run.step(i, {"loss": 1.0})
    run._handle(probe(steps=2))
    for i in range(3, 9):
        run.step(i, {"loss": 1.0})
    run.flush_metrics()
    assert run.step_num == 4
    assert [p["step"] for m in sent(run, "metrics") for p in m["points"]] == [0, 1, 2, 3, 4]
    pm = sent(run, "probe_metrics")
    assert {m["branch"] for m in pm} == {0, 1}
    assert all([p["step"] for p in m["points"]] == [0, 1] for m in pm)
    assert sent(run, "probe_started")[0]["step"] == 2 and sent(run, "probe_result")[0]["step"] == 2
    run.finish("finished")


def test_paused_run_probes_then_stays_paused_and_applies_deferred_change():
    run, opt = make_run()
    run.params["lr"] = Param("lr", 0.1, max=1.0)
    run.conn.commands.put({"type": "pause"})
    t = threading.Thread(target=run.step, args=(0, {"loss": 1.0}))
    t.start()
    wait_for(lambda: run.paused)
    run.conn.commands.put(probe(steps=2))  # handled by the paused wait loop
    run.conn.commands.put({"type": "set_param", "name": "lr", "value": 0.02})
    t.join(5)
    assert not t.is_alive() and run._probe is not None
    for i in range(1, 4):
        run.step(i, {"loss": 1.0})
    t = threading.Thread(target=run.step, args=(4, {"loss": 1.0}))  # last probe step: blocks paused again
    t.start()
    wait_for(lambda: sent(run, "change_applied"))
    assert run.paused and t.is_alive()
    change = sent(run, "change_applied")[0]
    assert change["step"] == 0 and change["old"] == 0.1 and change["new"] == 0.02
    assert opt.param_groups[0]["lr"] == 0.02
    run.conn.commands.put({"type": "resume"})
    t.join(5)
    assert not t.is_alive() and not run.paused
    run.finish("finished")


def test_probe_errors():
    run, _ = make_run()
    run.params["lr"] = Param("lr", 0.1, max=1.0)
    run._handle(probe(variants=[{"momentum": 0.5}]))
    run._handle(probe(probe_id=2, variants=[{"lr": 5.0}]))
    run._handle(probe(probe_id=3, steps=0))
    no_model, _ = make_run(model=None)
    no_model._handle(probe(probe_id=4))
    errors = sent(run, "probe_result") + sent(no_model, "probe_result")
    assert [e["probe_id"] for e in errors] == [1, 2, 3, 4] and all("error" in e for e in errors)
    assert "momentum" in errors[0]["error"] and "model=" in errors[3]["error"]
    assert run._probe is None and not sent(run, "probe_started")
    run._handle(probe(probe_id=5))
    run._handle(probe(probe_id=6))
    assert "already running" in sent(run, "probe_result")[-1]["error"]
    run.finish("finished")
    no_model.finish("finished")
