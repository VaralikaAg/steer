import asyncio

from conftest import signup
from test_agents import _connect, _journal, wait_for

from steer_server import llm, memory
from steer_server.agents import Scribe, Watchdog, runtime
from steer_server.db import Run, SessionLocal
from steer_server.llm import Reply


def _pts(start, stop, value):
    return [{"step": s, "name": "loss", "value": value} for s in range(start, stop)]


def _scribe(client, run_id, kind):
    return [j for j in _journal(client, run_id, "scribe") if j["kind"] == kind]


def test_change_becomes_journal_line_and_lesson_the_next_run_sees(client, owner, monkeypatch):
    email, pid, key = owner
    monkeypatch.setattr(runtime, "agent_types", [Watchdog, Scribe])
    uid = client.get("/api/auth/me").json()["id"]
    cm, run_ws, run_id = _connect(client, key)
    try:
        # Rising loss: the Watchdog pauses; a person lowers lr; the loss then drops to a quarter.
        run_ws.send_json({"type": "metrics", "step": 200, "points": _pts(1, 101, 1.0) + _pts(101, 201, 2.0)})
        assert run_ws.receive_json()["type"] == "pause"
        wait_for(lambda: _journal(client, run_id, "watchdog"))
        run_ws.send_json({"type": "change_applied", "step": 200, "name": "lr", "old": 0.1, "new": 0.01,
                          "author_user_id": uid})
        line = wait_for(lambda: _scribe(client, run_id, "journal"))[0]["message"]
        assert line.startswith(f"step 200: lr 0.1 → 0.01 ({email}, after the Watchdog:") and "rising" in line
        run_ws.send_json({"type": "metrics", "step": 300, "points": _pts(201, 301, 0.5)})
        lesson = wait_for(lambda: _scribe(client, run_id, "lesson"))[0]
        assert "Lesson saved: lr 0.1 → 0.01" in lesson["message"] and "75% lower" in lesson["message"]
    finally:
        cm.__exit__(None, None, None)

    (saved,) = client.get(f"/api/projects/{pid}/lessons").json()
    assert saved["fix"] == {"param": "lr", "old": 0.1, "new": 0.01} and abs(saved["outcome_delta"] - 0.75) < 1e-9
    assert "rising" in saved["symptom"] and saved["run_id"] == run_id and saved["optimizer"] == "SGD"

    cm, _, run2 = _connect(client, key)
    try:
        assert [le["id"] for le in runtime.runs[run2].snapshot()["lessons"]] == [saved["id"]]  # what the Doctor reads
        with SessionLocal() as db:
            assert memory.lessons_for(db, db.get(Run, run_id)) == []  # a run doesn't learn from itself
    finally:
        cm.__exit__(None, None, None)


def test_lessons_rank_same_setup_first_and_stay_in_their_project(client, owner):
    _, pid, _ = owner
    with SessionLocal() as db:
        runs = [Run(project_id=pid, name=f"r{i}", model_family=fam, optimizer=opt)
                for i, (fam, opt) in enumerate([("resnet", "SGD"), ("vit", "SGD"), ("resnet", "AdamW"),
                                                ("resnet", "SGD")])]
        db.add_all(runs)
        db.commit()
        fix = {"param": "lr", "old": 0.1, "new": 0.01}
        other = memory.save_lesson(db, runs[2], "other optimizer", fix, 0.9)
        same_opt = memory.save_lesson(db, runs[1], "same optimizer", fix, 0.9)
        weak = memory.save_lesson(db, runs[0], "same setup, small gain", fix, 0.1)
        strong = memory.save_lesson(db, runs[0], "same setup, big gain", fix, 0.5)
        ranked = [le["id"] for le in memory.lessons_for(db, runs[3])]
    assert ranked == [strong["id"], weak["id"], same_opt["id"], other["id"]]

    client.post("/api/auth/logout")
    signup(client, "stranger")
    assert client.get(f"/api/projects/{pid}/lessons").status_code == 404


def test_probe_result_journal_line(client, owner):
    _, _, key = owner
    cm, _, run_id = _connect(client, key)  # lr is 0.1
    cm.__exit__(None, None, None)

    class FakeRun:
        def __init__(self):
            self.run_id, self.said = run_id, []

        async def say(self, agent, text, kind="thought", data=None):
            self.said.append((kind, text))

    run = FakeRun()
    branches = [{"params": {"lr": v}, "final_loss": loss, "diverged": False} for v, loss in
                [(0.1, 2.0), (1e-3, 1.0), (3e-4, 0.5)]]
    asyncio.run(Scribe().probe({"step": 4200, "branches": branches, "winner": 2}, run))
    assert run.said == [("journal", "step 4,200: tried lr 0.001 / 0.0003 against the current 0.1; "
                                    "0.0003 won, loss 75% lower than the current settings")]

    run.said.clear()
    branches[0].update(final_loss=18290.0, diverged=True)  # no "100% lower" against a blown-up baseline
    asyncio.run(Scribe().probe({"step": 191, "branches": branches, "winner": 2}, run))
    assert run.said == [("journal", "step 191: tried lr 0.001 / 0.0003 against the current 0.1; "
                                    "0.0003 won with final loss 0.5, while the current settings diverged (1 diverged)")]


def _finished_run(client, key):
    cm, run_ws, run_id = _connect(client, key)
    run_ws.send_json({"type": "metrics", "step": 50, "points": _pts(1, 51, 1.0)[:-1] + [
        {"step": 50, "name": "loss", "value": 0.4}]})
    run_ws.send_json({"type": "bye", "step": 50, "status": "finished"})
    wait_for(lambda: client.get(f"/api/runs/{run_id}").json()["status"] == "finished")
    cm.__exit__(None, None, None)
    return run_id


def test_postmortem_uses_the_llm(client, owner, monkeypatch):
    _, _, key = owner
    prompts = []

    async def fake_chat(messages, tools=None, tool_choice=None):
        prompts.append(messages[-1]["content"])
        return Reply("The run went fine. Next time, keep lr at 0.1.")

    monkeypatch.setattr(llm, "chat", fake_chat)
    monkeypatch.setattr(llm, "configured", lambda: True)
    monkeypatch.setattr(runtime, "agent_types", [Scribe])
    run_id = _finished_run(client, key)
    (pm,) = wait_for(lambda: _scribe(client, run_id, "postmortem"))
    assert pm["message"] == "The run went fine. Next time, keep lr at 0.1."
    assert "finished at step 50" in prompts[0] and "ended at 0.4" in prompts[0]


def test_postmortem_template_without_llm(client, owner, monkeypatch):
    _, _, key = owner
    monkeypatch.setattr(runtime, "agent_types", [Scribe])
    run_id = _finished_run(client, key)
    (pm,) = wait_for(lambda: _scribe(client, run_id, "postmortem"))
    text = pm["message"]
    assert text.startswith("Run 'r' finished at step 50.") and "ended at 0.4" in text
    assert "No parameters were changed." in text and "Next run:" in text and len(text.split()) <= 150


def test_numbers_ok_checks_every_number_against_the_facts():
    from steer_server.agents.scribe import _numbers_ok
    facts = ["Change at step 1,200: lr 3 → 0.03 by doctor", "loss: started at 2.5, best 0.0312 at step 1,500",
             "Probe: tried lr 0.0003"]
    assert not _numbers_ok("lr was lowered to 0.3.", facts)
    assert _numbers_ok("At step 1,200 lr went from 3 to 0.03 (after trying 3e-4); loss reached 0.031 at "
                       "step 1500, down from -2.50.", facts)
    assert _numbers_ok("Two changes and 3 fixes, then 10 more.", facts)
    assert not _numbers_ok("loss fell 40% by step 2,000.", facts)


def _run_with_change(client, key, monkeypatch, answer):
    async def fake_chat(messages, tools=None, tool_choice=None):
        return Reply(answer)

    monkeypatch.setattr(llm, "chat", fake_chat)
    monkeypatch.setattr(llm, "configured", lambda: True)
    monkeypatch.setattr(runtime, "agent_types", [Scribe])
    cm, run_ws, run_id = _connect(client, key)
    run_ws.send_json({"type": "metrics", "step": 50, "points": _pts(1, 51, 1.0)})
    run_ws.send_json({"type": "change_applied", "step": 50, "name": "lr", "old": 3.0, "new": 0.03})
    wait_for(lambda: _scribe(client, run_id, "journal"))
    run_ws.send_json({"type": "bye", "step": 50, "status": "finished"})
    wait_for(lambda: client.get(f"/api/runs/{run_id}").json()["status"] == "finished")
    cm.__exit__(None, None, None)
    (pm,) = wait_for(lambda: _scribe(client, run_id, "postmortem"))
    return pm["message"]


def test_postmortem_with_a_wrong_number_falls_back_to_the_template(client, owner, monkeypatch):
    text = _run_with_change(client, owner[2], monkeypatch, "lr was changed to 0.3 at step 50.")
    assert text.startswith("Run 'r' finished at step 50.") and "Next run:" in text


def test_postmortem_with_faithful_numbers_keeps_the_llm_text(client, owner, monkeypatch):
    answer = "At step 50 lr was cut from 3 to 0.03; loss ended at 1.0."
    assert _run_with_change(client, owner[2], monkeypatch, answer) == answer
