"""Turns results/raw/ into results/results.md (tables), results/loss_curves.png and results/summary.json.

    python report.py [--raw ../results/raw]
"""
import argparse
import json
import math
import statistics as st
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from setups import SETUPS  # noqa: E402

LABEL = {"healthy": "Healthy reference (fault removed)", "baseline": "Without Steer",
         "steer_nokey": "Steer, no AI key", "steer_gradclip": "Steer + GradClip example agent",
         "steer_menu": "Steer + fixed-menu Doctor (no AI)", "steer_llm": "Steer + LLM Doctor"}
SHORT = {"healthy": "Healthy", "baseline": "Without Steer", "steer_nokey": "Steer, no key",
         "steer_gradclip": "+ GradClip agent", "steer_menu": "+ fixed-menu Doctor", "steer_llm": "+ LLM Doctor"}
# reference palette (dataviz skill), categorical slots in fixed order; the healthy reference is neutral gray
COLOR = {"baseline": "#257de0", "steer_nokey": "#f47230", "steer_gradclip": "#00b894", "steer_menu": "#f2a600",
         "steer_llm": "#ee7fac", "healthy": "#9c9c9c"}
ORDER = ["healthy", "baseline", "steer_nokey", "steer_gradclip", "steer_menu", "steer_llm"]
TARGET_STEP = 600   # the target loss is a healthy run's level at this step (where the mid-run faults strike)
FIXED_MARGIN = 0.10  # "fixed": final val accuracy within 10 points of the healthy run with the same seed


def ma(xs: list, i: int, w: int = 50):
    v = [x for x in xs[max(0, i - w + 1):i + 1] if x is not None]
    return sum(v) / len(v) if v else None


def metrics(r: dict, healthy: dict | None) -> dict:
    s = SETUPS[r["setup"]]
    L = [p["loss"] for p in r["mainline"]]
    tail = [x for x in L[-100:] if x is not None]
    out = {"final_loss": sum(tail) / len(tail) if tail else math.nan, "val_acc": r["val_acc"],
           "status": r["status"], "steps_run": r["iters_done"] if r["status"] == "finished" else
           len(L) + r["probe_iters"], "probe_iters": r["probe_iters"]}
    # detection: the first pause, guardrail trip or alert from Steer at or after the fault
    det = [j["step"] for j in r.get("journal", []) if (j["agent"] == "sdk" and j["kind"] == "guardrail")
           or (j["agent"] == "watchdog" and j["kind"] in ("action", "alert"))]
    out["detected_at"] = min(det) if det else None
    out["fixes"] = [(c.get("param"), c.get("old_value"), c.get("new_value"), c.get("step")) for c in r.get("changes", [])]
    out["actions"] = [j["message"] for j in r.get("journal", []) if j["kind"] in ("action", "suggestion")
                      and j["agent"] in ("experimenter", "doctor", "grad_clip")]
    if healthy:
        H = [p["loss"] for p in healthy["mainline"]]
        target = ma(H, TARGET_STEP, 100)
        out["target"] = target
        rec = None
        for i in range(s.fault_step + 50, len(L)):
            m = ma(L, i)
            if m is not None and m <= target:
                rec = i - s.fault_step
                break
        out["recover_steps"] = rec
        out["fixed"] = r["status"] == "finished" and r["val_acc"] >= healthy["val_acc"] - FIXED_MARGIN
    return out


def fmt_pct(xs):
    return f"{100 * st.mean(xs):.0f}%" + (f" ± {100 * st.stdev(xs):.0f}" if len(xs) > 1 else "")


def outcome(rows: list[dict], cond: str) -> str:
    n = len(rows)
    if cond == "healthy":
        return f"{n}/{n} healthy"
    fixed = sum(m["fixed"] for m in rows)
    paused = sum(m["status"] == "paused" for m in rows)
    improved = sum(m["status"] == "finished" and not m["fixed"] and m["val_acc"] >= 0.3 for m in rows)
    broken = n - fixed - paused - improved
    parts = []
    if fixed:
        parts.append(f"{fixed}/{n} recovered")
    if paused:
        parts.append(f"{paused}/{n} paused for a person")
    if improved:
        parts.append(f"{improved}/{n} improved, not recovered")
    if broken:
        parts.append(f"{broken}/{n} ended broken")
    return ", ".join(parts)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", type=Path, default=HERE.parent / "results" / "raw")
    a = ap.parse_args()
    out_dir = a.raw.parent
    runs = {}
    for f in a.raw.glob("*/*.json"):
        r = json.loads(f.read_text())
        runs[(r["condition"], r["setup"], r["seed"])] = r
    conds = [c for c in ORDER if any(k[0] == c for k in runs)]
    setups = [s for s in SETUPS if any(k[1] == s for k in runs)]
    seeds = sorted({k[2] for k in runs})
    M = {}
    for (c, s, seed), r in runs.items():
        M[(c, s, seed)] = metrics(r, runs.get(("healthy", s, seed)))

    def rows(c, s):
        return [M[(c, s, seed)] for seed in seeds if (c, s, seed) in M]

    lines = [f"# Steer benchmark results", "",
             f"{len(seeds)} seeds per cell, {len(runs)} runs. Held-out accuracy, mean ± sd (chance is 10%). "
             f"\"Recovered\" means the run finished within {int(FIXED_MARGIN * 100)} points of the healthy run's "
             "accuracy with the same seed.", "",
             "| Setup | " + " | ".join(SHORT[c] for c in conds) + " |",
             "|---|" + "---|" * len(conds)]
    for s in setups:
        cells = []
        for c in conds:
            rs = rows(c, s)
            cells.append(f"**{fmt_pct([m['val_acc'] for m in rs])}**<br>{outcome(rs, c)}" if rs else "")
        lines.append(f"| {SETUPS[s].title}<br><sub>{SETUPS[s].fault}</sub> | " + " | ".join(cells) + " |")

    lines += ["", "## Detail", "",
              "Steps count every training iteration, probe branches included, so both arms get the same compute. "
              "A run Steer paused with nothing to resume it was stopped 25 s later; its accuracy is the model as "
              "Steer left it.", "",
              "| Setup | Condition | Final train loss | Caught at step (median) | Steps to target loss (median) | "
              "Steps run (median) | Probe steps (mean) |", "|---|---|---|---|---|---|---|"]
    for s in setups:
        for c in conds:
            rs = rows(c, s)
            if not rs:
                continue
            fl = [m["final_loss"] for m in rs]
            fl_txt = "NaN" if all(math.isnan(x) for x in fl) else f"{st.median([x for x in fl if not math.isnan(x)]):.3f}"
            det = [m["detected_at"] for m in rs if m["detected_at"] is not None]
            rec = [m.get("recover_steps") for m in rs]
            got = [x for x in rec if x is not None]
            rec_txt = (f"{st.median(got):.0f}" + (f" ({len(got)}/{len(rs)} got there)" if len(got) < len(rs) else "")
                       ) if got else "never"
            lines.append(f"| {SETUPS[s].title} | {SHORT[c]} | {fl_txt} | "
                         f"{(f'{st.median(det):.0f} ({len(det)}/{len(rs)})') if det else '-'} | {rec_txt} | "
                         f"{st.median([m['steps_run'] for m in rs]):.0f} | {st.mean([m['probe_iters'] for m in rs]):.0f} |")
    lines += ["", "Target loss: the healthy run's mean training loss over steps 501-600 (same seed). For mid-run faults, "
              "steps are counted from the fault (step 600); for the others, from step 0.", ""]

    lines += ["## What Steer did, seed 0", ""]
    for s in setups:
        for c in conds:
            if c in ("healthy", "baseline") or (c, s, 0) not in runs:
                continue
            r = runs[(c, s, 0)]
            ev = [f"step {j['step']}: {j['agent']} - {j['message'][:160]}" for j in r.get("journal", [])
                  if j["agent"] != "scribe" and j["kind"] in ("guardrail", "action", "alert", "suggestion", "info",
                                                              "diagnosis")]
            lines.append(f"**{SETUPS[s].title}, {SHORT[c]}** ({r['status']})")
            lines += [f"- {e}" for e in ev[:8]] + ([f"- ... {len(ev) - 8} more"] if len(ev) > 8 else []) + [""]
    (out_dir / "results.md").write_text("\n".join(lines))

    summary = {f"{c}/{s}": {"val_acc_mean": st.mean([m["val_acc"] for m in rows(c, s)]),
                            "outcome": outcome(rows(c, s), c)} for c in conds for s in setups if rows(c, s)}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=1))

    # chart: one panel per setup, seed 0, 50-step moving average of the main-line training loss
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#cccccc", "axes.labelcolor": "#666666",
                         "xtick.color": "#666666", "ytick.color": "#666666", "font.family": "DejaVu Sans"})
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.5))
    for ax, s in zip(axes.flat, setups):
        for c in conds:
            r = runs.get((c, s, 0))
            if not r:
                continue
            L = [p["loss"] for p in r["mainline"]]
            xs = list(range(len(L)))
            ys = [ma(L, i, 50) for i in xs]
            dashed = c == "healthy"
            ax.plot(xs, [y if y is not None else math.nan for y in ys], color=COLOR[c], lw=2,
                    ls="--" if dashed else "-", label=LABEL[c], zorder=1 if dashed else 2)
            if r["status"] == "paused":
                last = max(i for i, y in enumerate(ys) if y is not None)
                ax.plot([last], [ys[last]], marker="o", ms=8, color=COLOR[c], mec="white", mew=2, zorder=3)
        if SETUPS[s].fault_step:
            ax.axvline(SETUPS[s].fault_step, color="#bbbbbb", lw=1, ls=":")
            ax.text(SETUPS[s].fault_step + 30, 0.25, "fault", color="#666666", fontsize=9)
        ax.set_yscale("log")
        top = max([1.0] + [p["loss"] for c in conds if (c, s, 0) in runs for p in runs[(c, s, 0)]["mainline"]
                           if p["loss"] is not None])
        ax.set_ylim(0.2, 12 if top < 12 else 10 ** math.ceil(math.log10(top)))
        ax.set_title(f"{SETUPS[s].title}\n{SETUPS[s].fault}", fontsize=10, color="#191919", loc="left")
        ax.grid(axis="y", color="#eeeeee", lw=0.8)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    for ax in axes[1]:
        ax.set_xlabel("training step (main line; probe branches not drawn)")
    for ax in axes[:, 0]:
        ax.set_ylabel("training loss, 50-step mean (log)")
    h, lab = axes.flat[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=3, frameon=False, fontsize=10)
    fig.suptitle("Steer benchmark: the same broken runs with and without Steer (seed 0; a dot = paused, waiting "
                 "for a person)", x=0.01, ha="left", fontsize=12, color="#191919")
    fig.tight_layout(rect=(0, 0.07, 1, 0.97))
    fig.savefig(out_dir / "loss_curves.png", dpi=150, facecolor="white")
    plt.close(fig)

    # hero chart for the README: the mid-run learning-rate spike alone
    s = "lr_spike"
    if (("baseline", s, 0) in runs) and (("steer_menu", s, 0) in runs):
        fig, ax = plt.subplots(figsize=(8, 4.2))
        for c, lab in (("healthy", "No bug (reference)"), ("baseline", "Without Steer"),
                       ("steer_nokey", "Steer, no AI key: caught and paused"),
                       ("steer_menu", "Steer + fixed-menu Doctor (no AI): caught, tried 4 fixes, recovered")):
            r = runs.get((c, s, 0))
            if not r:
                continue
            L = [p["loss"] for p in r["mainline"]]
            ys = [ma(L, i, 50) for i in range(len(L))]
            ax.plot(range(len(L)), [y if y is not None else math.nan for y in ys], lw=2, color=COLOR[c],
                    ls="--" if c == "healthy" else "-", label=lab)
            if r["status"] == "paused":
                last = max(i for i, y in enumerate(ys) if y is not None)
                ax.plot([last], [ys[last]], marker="o", ms=8, color=COLOR[c], mec="white", mew=2)
        ax.axvline(600, color="#bbbbbb", lw=1, ls=":")
        ax.text(615, 2.9, "schedule bug: lr x30", color="#666666", fontsize=9)
        ax.set_yscale("log")
        ax.set_ylim(0.2, 4)
        ax.set_xlabel("training step")
        ax.set_ylabel("training loss (50-step mean, log)")
        ax.grid(axis="y", color="#eeeeee", lw=0.8)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.legend(frameon=False, fontsize=9, loc="lower left")
        ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
        ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.set_yticks([0.3, 0.5, 1, 2, 3])
        ax.text(2510, 0.43, "ends early: 500 steps\nwent to testing fixes", color="#666666", fontsize=8)
        ax.set_title("A learning-rate spike at step 600, with and without Steer (seed 0)", loc="left",
                     fontsize=11, color="#191919")
        fig.tight_layout()
        fig.savefig(out_dir / "lr_spike_rescue.png", dpi=150, facecolor="white")
    print(f"wrote {out_dir / 'results.md'}, {out_dir / 'loss_curves.png'}, {out_dir / 'lr_spike_rescue.png'}")


if __name__ == "__main__":
    main()
