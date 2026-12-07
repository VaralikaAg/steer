"""Regression tests for the AUDIT.md findings in the agents, the policy and the LLM client."""
import asyncio

from test_llm_keys import PROJECT_KEY, fake  # noqa: F401  (fake: the OpenAI-compatible server over real HTTP)

from steer_server import llm
from steer_server.agents import base
from steer_server.agents.base import Agent, RunContext, on
from steer_server.agents.experimenter import Experimenter
from steer_server.bus import bus
from steer_server.policy import Policy, check

FIXES = [{"param": "lr", "value": 0.05, "rationale": "a"}, {"param": "lr", "value": 0.01, "rationale": "b"}]


class FakeRun:
    def __init__(self):
        self.said, self.applied = [], []

    async def say(self, agent, message, kind="thought", data=None):
        self.said.append(message)

    async def apply_fixes(self, agent, fixes):
        self.applied.append(fixes)


def test_doctors_fixes_fall_back_while_a_probe_runs():  # audit #13
    exp, run = Experimenter(), FakeRun()
    exp.live.add(7)
    asyncio.run(exp.probe({"type": "wake", "reason": "d", "fixes": FIXES, "diagnosis": "d"}, run))
    assert run.applied == [FIXES] and "already running" in run.said[0]
    other = FakeRun()  # a wake without the Doctor's diagnosis is still just skipped
    asyncio.run(exp.probe({"type": "wake", "reason": "x", "fixes": FIXES}, other))
    assert other.applied == [] and other.said == []


def test_policy_blocks_raising_every_lr_name():
    for name in ("lr", "initial_lr", "max_lr", "min_lr"):
        why = check(Policy(autonomy="auto"), "set_param", {"name": name, "value": 0.2}, {name: 0.1}, 0)
        assert why == f"the policy doesn't allow raising {name}"
        assert check(Policy(autonomy="auto", lr_may_increase=True), "set_param", {"name": name, "value": 0.2},
                     {name: 0.1}, 0) is None
    assert check(Policy(autonomy="auto"), "set_param", {"name": "momentum", "value": 0.95}, {"momentum": 0.9}, 0) is None


LOWER = ("set_param", "r")


def _ctx(monkeypatch, sent: list, ok=True):
    ctx = RunContext(1, [])
    ctx.snapshot = lambda: {"params": {"lr": {"value": 0.1}}, "status": "running", "policy": Policy(autonomy="auto", max_actions_per_hour=1)}
    ctx.suggestions = []

    async def send(run_id, msgs):
        await asyncio.sleep(0.01)  # concurrent agents interleave here
        sent.append(msgs)
        return ok

    async def say(*a, **k):
        pass

    async def suggest(agent, action, reason, why=None, **args):
        ctx.suggestions.append(why)

    monkeypatch.setattr(base, "send_to_run", send)
    ctx.say, ctx.suggest = say, suggest
    return ctx


def test_hourly_cap_holds_for_concurrent_agents(monkeypatch):
    sent = []
    ctx = _ctx(monkeypatch, sent)

    async def both():
        return await asyncio.gather(ctx.act("a", *LOWER, name="lr", value=0.01), ctx.act("b", *LOWER, name="lr", value=0.01))

    assert sorted(asyncio.run(both())) == [False, True]
    assert len(sent) == 1 and len(ctx._applied) == 1 and "limit" in ctx.suggestions[0]


def test_failed_send_frees_the_reserved_slot(monkeypatch):
    ctx = _ctx(monkeypatch, [], ok=False)
    assert asyncio.run(ctx.act("a", *LOWER, name="lr", value=0.01)) is False
    assert len(ctx._applied) == 0 and ctx.suggestions == ["the run isn't connected"]


def test_agent_loop_survives_a_malformed_message(monkeypatch):
    seen = []

    class Recorder(Agent):
        name = "rec"

        @on("metrics")
        async def got(self, msg, run):
            seen.append(msg["step"])

    ctx = RunContext(424242, [Recorder()])
    monkeypatch.setattr(ctx, "_load_history", lambda: None)

    async def go():
        ctx.task = asyncio.create_task(ctx.loop())
        await asyncio.sleep(0.05)
        bus.publish(ctx.run_id, {"type": "metrics", "step": 1, "points": [{"name": "loss"}]})  # no value
        bus.publish(ctx.run_id, {"type": "metrics", "step": 2, "points": [{"step": 2, "name": "loss", "value": 1.0}]})
        await asyncio.sleep(0.1)
        alive = not ctx.task.done()
        ctx.task.cancel()
        return alive

    assert asyncio.run(go())
    assert seen == [2] and list(ctx.history["loss"]) == [(2, 1.0)]


def test_llm_client_is_closed_after_each_call(fake, monkeypatch):  # noqa: F811
    clients = []

    class Spy(llm.AsyncOpenAI):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            clients.append(self)

    monkeypatch.setattr(llm, "AsyncOpenAI", Spy)
    provider = llm.OpenAICompatibleProvider(fake.url, PROJECT_KEY, "m")
    for _ in range(2):
        assert asyncio.run(provider.chat([{"role": "user", "content": "hi"}])).text == "OK"
    assert len(clients) == 2 and all(c.is_closed() for c in clients)
