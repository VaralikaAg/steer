# Steer benchmark: the same broken runs, with and without Steer

Run on 2026-12-14 against Steer at commit a7e4069 (SDK 0.1.2), CPU only, 4 setups x 5 seeds x 5 conditions = 100 runs.

- [`results/results.md`](results/results.md): the full tables, plus what each agent did in every seed-0 run
- [`results/loss_curves.png`](results/loss_curves.png): all four setups; the one-panel chart is [`docs/lr_spike_rescue.png`](../docs/lr_spike_rescue.png)
- [`results/summary.json`](results/summary.json): the headline numbers
- [`bench/`](bench/): the code (below). Per-run raw JSON (main-line loss per step, journal, changes, probes, suggestions) is written to `results/raw/` when you run it; it's 16 MB, so it isn't committed.

## Method

**Task.** A fixed random teacher labels 32-dim Gaussian inputs into 10 classes; a 32-128-128-10 ReLU MLP learns it from 16,384 examples, batch 128, 3,000 iterations. Held-out accuracy on 4,096 examples. The data is the same for every run; the seed changes the init and batch order. A healthy run reaches 71% (SGD) to 74% (Adam).

**Setups** (`bench/setups.py`)

| Setup | Fault | Healthy version |
|---|---|---|
| lr_too_high | SGD (momentum 0.9) lr 1.0 from step 0 | lr 0.05 |
| lr_spike | a LambdaLR bug multiplies lr by 30 from step 600 | no multiplier |
| exploding_grads | from step 600, every 25th batch has its inputs scaled x100 | clean batches |
| lr_too_low | Adam lr 1e-6 | lr 1e-3 |

**Conditions** (`bench/run_benchmark.py`)

| Condition | What runs |
|---|---|
| healthy | the fault removed, no Steer: the reference |
| baseline | the broken run, no Steer |
| steer_nokey | Steer's built-in agents with `STEER_LLM=off`: SDK guardrail, Watchdog, Doctor (off), Experimenter, Scribe |
| steer_gradclip | as above, plus `examples/agents/grad_clip.py` from the repo (grad norm > 50 sets grad_clip to 1) |
| steer_menu | as above, but the Doctor's LLM is `bench/fixed_menu_llm.py`: a local server with no AI that always proposes the same 4 fixes (lr x0.1, lr x0.01, lr x10, grad_clip 1). The Experimenter probes them and applies the winner. |
| steer_llm | the real LLM Doctor. Not run here: it needs your API key (see below). |

Every Steer run gets the policy `{"autonomy": "auto", "lr_may_increase": true}`, other limits at their defaults (4 automatic actions per hour, 600 probe steps). That's the setting for an unattended run; under the default `approve`, every fix would wait as a card for a person. The script registers two live params, `lr` (1e-6 to 10) and `grad_clip` (0 to 100, 0 = off), and calls `steer.step()` after `optimizer.step()` as steer's README shows.

**Fair compute.** Every condition gets 3,000 iterations. Under Steer, probe branches count against that budget, so a run that spent 500 steps testing fixes trains 500 fewer steps on its main line. Each step under Steer sleeps 10 ms to stand in for GPU time, so agent latency is measured against a realistic step rate (metrics reach the server once a second).

**A paused run.** When Steer pauses a run and nothing resumes it within 25 seconds, the run is stopped and reported as "paused for a person", with the model as Steer left it. In real use it would wait for someone to press Resume or apply a card.

**Measures.** Held-out accuracy at the end; "recovered" = within 10 points of the healthy run with the same seed. Final training loss (mean of the last 100 main-line steps). The step at which Steer first paused or alerted. Steps until the 50-step mean loss gets back to the healthy run's level at step 600. Steps run.

## Results (5 seeds; held-out accuracy, mean ± sd)

| Setup | Healthy | Without Steer | Steer, no key | + GradClip agent | + fixed-menu Doctor |
|---|---|---|---|---|---|
| Learning rate far too high | 71% ± 1 | 14% ± 1, broken 5/5 | 14% ± 1, paused 5/5 at step ~420 | 15% ± 3, paused 5/5 | 25% ± 23, recovered 1/5, paused 4/5 |
| Learning-rate spike mid-run | 71% ± 1 | 14% ± 1, broken 5/5 | 33% ± 8, paused 5/5 at step 601 | 33% ± 8, paused 5/5 | **71% ± 2, recovered 5/5** |
| Corrupt batches | 71% ± 1 | 15% ± 0, broken 5/5 | 29% ± 9, paused 5/5 at step 600 | 13% ± 4, paused 5/5 | 14% ± 1, paused 5/5 |
| Learning rate far too low | 74% ± 0 | 17% ± 2, stuck 5/5 | 12% ± 2, paused 5/5 at step ~460 | 12% ± 2, paused 5/5 | 39% ± 2, improved 5/5, not recovered |

What the numbers say:

1. **Detection works.** Steer caught the fault in all 60 runs it watched: the guardrail within one step of a loss spike (lr_spike, corrupt batches), the Watchdog's "accuracy hasn't improved" rule at about step 420 for a dead or stalled network.
2. **Without an AI key, Steer stops the damage but doesn't fix it.** Every no-key run ended paused, waiting for a person. On the two dead-from-the-start runs that saves 84-86% of the compute a broken run would burn (it stops at step ~430-480 of 3,000), but final accuracy is no better.
3. **With a Doctor, the mid-run spike is fully rescued.** Even a Doctor with no AI, which proposes the same four fixes every time, recovered 5/5 runs to the healthy run's accuracy (71% vs 71%), because the Experimenter tested the four fixes from the same snapshot and kept lr x0.1. Without Steer those runs ended at chance.
4. **Steer doesn't beat the baseline on corrupt batches.** The guardrail trips on every bad batch, and by then that batch's update is already in the weights and the momentum buffer. The GradClip agent made it worse: clipping turned on after the first bad step couldn't counter the momentum it left, and the loss climbed to the hundreds before the next trip paused the run.
5. **Too-high learning rate from step 0 isn't saved in place.** By the time the Watchdog fires (step ~420), the ReLUs are dead and the loss sits at ln 10 = 2.30. Lower learning rates can't revive it; it needs a restart from fresh weights, which steer only does with a person's approval and only in scripts that use `steer.attempts()` (this one doesn't).

## Things in steer the benchmark turned up

- **The Experimenter's message quotes the wrong number.** It picks the winner by the mean loss over the second half of each branch, but its message compares the single last-batch loss, so it can say a fix "won the probe: loss 0.382 vs 0.372 for the current settings (-3% lower)", and in a trial run "-516% lower" (`_compare` in `server/steer_server/agents/experimenter.py`). Quoting the score it ranked by fixes it.
- **It applies a "winner" that isn't better.** On dead runs it applied lr 0.1 because its score was 2.270 vs 2.292 for the current settings: noise. A minimum margin (say 5%) before changing anything would avoid churn and save the hourly action budget.
- **Slow detection of a run that is dead from the start.** The "rising" rule needs a 1.5x rise and the spike guardrail a 3x spike; a network that dies in 50 steps does neither, it just sits at chance. A rule for "loss at ln(number of classes) and acc at 1/classes for 100 steps" would catch it around step 100.
- **The guardrail checkpoint already holds the bad update.** `steer.step()` runs after `optimizer.step()`, so the checkpoint taken when the guardrail trips includes the step that caused the spike (lr_spike, no key: 33% accuracy at the pause, against 72-74% one step before the spike). Keeping the last good snapshot, or a `steer.check(loss)` before `optimizer.step()` that can skip a bad batch, would let the pause keep a healthy model, and would handle corrupt batches.
- **Every bad batch is an emergency.** The spike guardrail fires again on each corrupt batch, so the run pauses every 25 steps and the 4-actions-per-hour limit is used up within a minute. Skipping the batch, as above, is the natural fix.
- **GradClip should also reset momentum, or act before the step.** Turning on clipping after a 100x gradient has entered SGD's momentum buffer didn't help here.

## Run it yourself

```bash
# from the repo root
python -m venv .venv && .venv/bin/pip install torch matplotlib -r server/requirements.txt -e sdk
.venv/bin/python benchmark/bench/run_benchmark.py --steer-repo .     # 100 runs, about 7 minutes on 4 CPU cores
.venv/bin/python benchmark/bench/report.py                           # tables and charts into benchmark/results/
```

**The LLM Doctor column.** Set your provider in the shell, then run only that condition and rebuild the report:

```bash
export STEER_LLM=groq:openai/gpt-oss-120b GROQ_API_KEY=...            # or ANTHROPIC_API_KEY / OPENAI_API_KEY
.venv/bin/python benchmark/bench/run_benchmark.py --steer-repo . --conditions steer_llm
.venv/bin/python benchmark/bench/report.py
```

This makes 20 runs and roughly 20-60 Doctor calls. The key reaches only the `steer_llm` server; the runner strips provider keys from every other condition's environment. A real Doctor can also propose a restart from fresh weights, but that always waits for a person, so the dead-from-the-start setups will show as paused unless you add `steer.attempts()` and approve the card.

Options: `--setups`, `--seeds`, `--iters`, `--sleep`, `--jobs`.
