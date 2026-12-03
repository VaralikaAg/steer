"""Gap fixes built with F6: steer.init(probe_metric=...) and closing the run on SIGTERM (e.g. a Slurm time limit)."""
import signal
import subprocess
import sys
import textwrap
import threading

import httpx
import pytest

import steer
from steer import Param
from test_probe import probe, sent
from test_sdk import OFFLINE, live_server, make_run, wait_for  # noqa: F401  (live_server is a fixture)


# ---------- probe_metric ----------

def probe_with(metrics, **kw):
    """Probe lr 0.5 vs 0.01; metrics(lr) gives one step's metrics. Returns (winner, the curves' values)."""
    run, _ = make_run(**kw)
    lr = run.params["lr"] = Param("lr", 0.1, max=1.0)
    run.step(0, metrics(lr.value))  # probes start once the run has reported its metrics
    run._handle(probe(variants=[{"lr": 0.5}, {"lr": 0.01}], steps=2))
    for i in range(1, 5):
        run.step(i, metrics(lr.value))
    result = sent(run, "probe_result")[0]
    run.finish("finished")
    return result["winner"], [[v for _, v in b["curve"]] for b in result["branches"]]


def test_probe_metric_picks_the_metric_probes_compare():
    both = lambda lr: {"loss": lr, "val_ce": 1 - lr}  # loss favours lr 0.01, val_ce favours lr 0.5
    assert probe_with(both)[0] == 1
    winner, curves = probe_with(both, probe_metric="val_ce")
    assert winner == 0 and curves == [[0.5, 0.5], [0.99, 0.99]]


@pytest.mark.parametrize("metrics, curve", [
    (lambda lr: {"acc": 1 - lr, "loss": lr, "train_loss": 7.0}, [0.5, 0.5]),  # "loss" first
    (lambda lr: {"acc": 1 - lr, "train_loss": lr}, [0.5, 0.5]),  # then a name ending in "loss"
])
def test_probe_metric_fallback_order(metrics, curve):
    assert probe_with(metrics)[1][0] == curve


def test_probe_without_a_loss_like_metric_is_refused_not_guessed():
    """'acc' is higher-is-better: scoring a probe on it would pick the worst variant, so ask for probe_metric."""
    run, _ = make_run()
    run.params["lr"] = Param("lr", 0.1, max=1.0)
    run.step(0, {"acc": 0.3, "ppl": 9.0})
    run._handle(probe(variants=[{"lr": 0.5}], steps=2))
    assert run._probe is None
    [result] = sent(run, "probe_result")
    assert "probe_metric" in result["error"] and "acc" in result["error"]
    run.finish("finished")


def test_probe_metric_must_be_a_name():
    with pytest.raises(TypeError, match="probe_metric"):
        make_run(probe_metric=3)


# ---------- SIGTERM ----------

@pytest.fixture
def sigterm():
    before = signal.getsignal(signal.SIGTERM)
    yield
    steer.finish()
    signal.signal(signal.SIGTERM, before)


def test_sigterm_ignored_stays_ignored(sigterm):
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    steer.init(api_key="sk_x", server=OFFLINE)
    assert signal.getsignal(signal.SIGTERM) is signal.SIG_IGN


def test_sigterm_handler_is_installed_once_and_only_from_the_main_thread(sigterm):
    signal.signal(signal.SIGTERM, signal.SIG_DFL)
    errors = []
    t = threading.Thread(target=lambda: _record(errors, steer.init, api_key="sk_x", server=OFFLINE))
    t.start()
    t.join()
    assert errors == [] and steer._run is not None  # signal.signal() would raise outside the main thread
    assert signal.getsignal(signal.SIGTERM) is signal.SIG_DFL
    steer.init(api_key="sk_x", server=OFFLINE)
    handler = signal.getsignal(signal.SIGTERM)
    assert handler._steer
    steer.init(api_key="sk_x", server=OFFLINE)  # a notebook re-running its init cell: no stacked handlers
    assert signal.getsignal(signal.SIGTERM) is handler


def _record(errors, fn, **kw):
    try:
        fn(**kw)
    except Exception as e:
        errors.append(e)


SCRIPT = textwrap.dedent("""
    import signal, sys, time
    import steer

    server, key, mode, marker = sys.argv[1:]
    if mode == "custom":
        def handler(signum, frame):
            open(marker, "w").write("custom handler ran")
            sys.exit(3)
        signal.signal(signal.SIGTERM, handler)
    stop = []
    if mode == "graceful":  # e.g. Lightning: the handler only asks the loop to stop and save
        signal.signal(signal.SIGTERM, lambda signum, frame: stop.append(open(marker, "w").write("graceful")))
    steer.init(api_key=key, server=server, run_name=mode)
    i = 0
    while i < 5 or not stop:
        steer.step(i, loss=1.0)
        i += 1
        time.sleep(0.01)
    for j in range(3):  # still training after the signal: the run must still be open
        steer.step(i + j, loss=1.0)
    # then it exits 0 (Lightning's SIGTERM exit): still cut short by the signal, so "crashed", not "finished"
""")


@pytest.mark.parametrize("mode, status, run_status", [("default", -signal.SIGTERM, "crashed"), ("custom", 3, "crashed"),
                                                      ("graceful", 0, "crashed")])
def test_sigterm_closes_a_real_run_as_crashed(live_server, tmp_path, mode, status, run_status):
    web = httpx.Client(base_url=live_server)
    web.post("/api/auth/signup", json={"email": f"sigterm-{mode}@example.com", "password": "password123"})
    pid = web.post("/api/projects", json={"name": "slurm"}).json()["id"]
    key = web.post(f"/api/projects/{pid}/keys").json()["key"]
    script, marker = tmp_path / "train.py", tmp_path / "marker"
    script.write_text(SCRIPT)
    proc = subprocess.Popen([sys.executable, str(script), live_server, key, mode, str(marker)])
    try:
        run = wait_for(lambda: (r := web.get(f"/api/projects/{pid}/runs").json()) and r[0]["live"] and r[0], 30)
        wait_for(lambda: web.get(f"/api/runs/{run['id']}/metrics").json().get("loss"))
        proc.send_signal(signal.SIGTERM)
        assert proc.wait(15) == status  # the usual signal status, or whatever the script's own handler chose
    finally:
        proc.kill()
    assert wait_for(lambda: web.get(f"/api/runs/{run['id']}").json()["status"] == run_status)
    journal = web.get(f"/api/runs/{run['id']}/journal").json()
    assert any(e["message"] == "stopped by SIGTERM (e.g. a Slurm time limit)" for e in journal)
    assert marker.exists() == (mode != "default")


# ---------- finish() while reconnecting ----------

def test_finish_during_reconnect_backoff_still_delivers_the_run(tmp_path):
    """The server is down when training ends and back a moment later: finish() makes one last try instead of
    dropping the buffered metrics and the bye."""
    import socket
    import time
    import uvicorn
    from steer_server.main import app

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    steer.init(api_key="sk_later", server=url, run_name="late")  # nothing listens yet: the SDK backs off
    for i in range(20):
        steer.step(i, loss=1.0)
    time.sleep(0.5)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    while not server.started:
        time.sleep(0.05)
    try:
        web = httpx.Client(base_url=url)
        web.post("/api/auth/signup", json={"email": "late@example.com", "password": "password123"})
        pid = web.post("/api/projects", json={"name": "late"}).json()["id"]
        key = web.post(f"/api/projects/{pid}/keys").json()["key"]
        steer._run.conn.api_key = key  # the key only exists now that the server is up
        steer.finish()
        run = wait_for(lambda: web.get(f"/api/projects/{pid}/runs").json())[0]
        assert wait_for(lambda: web.get(f"/api/runs/{run['id']}").json()["status"] == "finished")
        assert len(web.get(f"/api/runs/{run['id']}/metrics").json()["loss"]) == 20
    finally:
        server.should_exit = True
        thread.join(5)
