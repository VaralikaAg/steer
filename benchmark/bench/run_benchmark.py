"""Runs every setup x seed x condition and saves one JSON per run under results/raw/.

    python benchmark/bench/run_benchmark.py --steer-repo .     # from the repo root; everything that needs no AI key
    python benchmark/bench/run_benchmark.py --steer-repo . --conditions steer_llm  # the real Doctor: set STEER_LLM and
                                                                            # a provider key (e.g. GROQ_API_KEY) first

Conditions
  healthy         no Steer, the fault removed (reference)
  baseline        the broken run, no Steer
  steer_nokey     the broken run under Steer's built-in agents, no AI key (Watchdog, guardrail, Scribe)
  steer_gradclip  as steer_nokey, plus the 20-line GradClip example agent the repo ships
  steer_menu      as steer_nokey, plus a Doctor fed by a fixed menu of four fixes (no AI; see fixed_menu_llm.py)
  steer_llm       as steer_nokey, plus the real LLM Doctor (needs your key in the environment)
Each condition gets its own fresh Steer server and SQLite database. Policy for every Steer run: autonomy auto,
lr_may_increase true, other limits at their defaults (an unattended run, as in an overnight job).
"""
import argparse
import concurrent.futures as cf
import http.cookiejar
import json
import os
import signal
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
from setups import SETUPS  # noqa: E402

ALL = ["healthy", "baseline", "steer_nokey", "steer_gradclip", "steer_menu"]
KEY_VARS = ("GROQ_API_KEY", "ANTHROPIC_API_KEY", "OPENAI_API_KEY", "OPENROUTER_API_KEY", "STEER_LLM")


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def wait_http(url: str, timeout: float = 30) -> None:
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        try:
            urllib.request.urlopen(url, timeout=2)
            return
        except urllib.error.HTTPError:
            return  # it answered
        except Exception:
            time.sleep(0.3)
    raise RuntimeError(f"{url} did not come up")


class Server:
    """A throwaway Steer server for one condition, with an account, a project and an SDK key."""

    def __init__(self, repo: Path, condition: str, workdir: Path):
        self.port = free_port()
        self.url = f"http://127.0.0.1:{self.port}"
        workdir.mkdir(parents=True, exist_ok=True)
        env = {k: v for k, v in os.environ.items() if k not in KEY_VARS}  # no key reaches a no-key condition
        env.update(DATABASE_URL=f"sqlite:///{workdir / 'steer.db'}", COOKIE_SECURE="0", STEER_RECONNECT_GRACE="2",
                   STEER_GPU_USD_PER_HOUR="0.35", PYTHONUNBUFFERED="1")
        if condition == "steer_llm":
            env.update({k: os.environ[k] for k in KEY_VARS if k in os.environ})
        elif condition == "steer_menu":
            env["STEER_LLM"] = "ollama:fixed-menu"
        else:
            env["STEER_LLM"] = "off"
        if condition == "steer_gradclip":
            env["STEER_AGENTS"] = str(repo / "examples" / "agents" / "grad_clip.py")
        self.log = open(workdir / "server.log", "w")
        self.proc = subprocess.Popen([sys.executable, "-m", "uvicorn", "steer_server.main:app", "--app-dir",
                                      str(repo / "server"), "--port", str(self.port), "--log-level", "warning"],
                                     cwd=workdir, env=env, stdout=self.log, stderr=subprocess.STDOUT)
        wait_http(self.url + "/api/auth/me")
        jar = http.cookiejar.CookieJar()
        opener = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(jar))

        def post(path, body=None):
            req = urllib.request.Request(self.url + path, data=json.dumps(body or {}).encode(), method="POST",
                                         headers={"Content-Type": "application/json"})
            return json.loads(opener.open(req, timeout=10).read())

        post("/api/auth/signup", {"email": "bench@example.com", "password": "benchmark-pass", "name": "bench"})
        pid = post("/api/projects", {"name": f"benchmark-{condition}"})["id"]
        self.key = post(f"/api/projects/{pid}/keys")["key"]
        self.cookie = "; ".join(f"{c.name}={c.value}" for c in jar)

    def close(self) -> None:
        self.proc.send_signal(signal.SIGINT)
        try:
            self.proc.wait(10)
        except subprocess.TimeoutExpired:
            self.proc.kill()
        self.log.close()


def run_one(job: dict) -> str:
    out = Path(job["out"])
    out.parent.mkdir(parents=True, exist_ok=True)
    env = {k: v for k, v in os.environ.items() if k not in KEY_VARS}
    env.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", PYTHONUNBUFFERED="1")
    mode = job["condition"] if job["condition"] in ("healthy", "baseline") else "steer"
    if mode == "steer":
        env.update(STEER_API_KEY=job["key"], STEER_SERVER=job["url"], BENCH_COOKIE=job["cookie"])
    cmd = [sys.executable, str(HERE / "train_one.py"), "--setup", job["setup"], "--seed", str(job["seed"]),
           "--mode", mode, "--condition", job["condition"], "--iters", str(job["iters"]),
           "--sleep", str(job["sleep"]), "--pause-grace", str(job["grace"]), "--out", str(out)]
    with open(out.with_suffix(".log"), "w") as log:
        r = subprocess.run(cmd, env=env, stdout=log, stderr=subprocess.STDOUT, timeout=job["iters"] * 0.2 + 300)
    return f"{job['condition']}/{job['setup']}-s{job['seed']}: exit {r.returncode}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steer-repo", required=True, type=Path)
    ap.add_argument("--conditions", nargs="+", default=ALL)
    ap.add_argument("--setups", nargs="+", default=list(SETUPS))
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--iters", type=int, default=3000)
    ap.add_argument("--sleep", type=float, default=0.01)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "raw")
    a = ap.parse_args()

    menu = None
    if "steer_menu" in a.conditions:
        menu = subprocess.Popen([sys.executable, str(HERE / "fixed_menu_llm.py"), "11434"])
        time.sleep(1)
    servers = {}
    try:
        jobs = []
        for cond in a.conditions:
            info = {}
            if cond not in ("healthy", "baseline"):
                srv = servers[cond] = Server(a.steer_repo, cond, a.out.parent / "servers" / cond)
                info = {"url": srv.url, "key": srv.key, "cookie": srv.cookie}
            grace = 90 if cond == "steer_llm" else 25
            for setup in a.setups:
                for seed in a.seeds:
                    jobs.append({"condition": cond, "setup": setup, "seed": seed, "iters": a.iters, "sleep": a.sleep,
                                 "grace": grace, "out": str(a.out / cond / f"{setup}-s{seed}.json"), **info})
        print(f"{len(jobs)} runs, {a.jobs} at a time", flush=True)
        with cf.ThreadPoolExecutor(a.jobs) as ex:
            for msg in ex.map(run_one, jobs):
                print(msg, flush=True)
    finally:
        for srv in servers.values():
            srv.close()
        if menu:
            menu.terminate()


if __name__ == "__main__":
    main()
