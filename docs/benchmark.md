# Benchmark

We broke the same small training run four ways and ran each one 5 times without Steer and with it, on CPU, with nobody watching. Numbers are held-out accuracy (mean of 5 seeds; a healthy run reaches 71-74%, chance is 10%).

| Broken run | Without Steer | Steer, no AI key | Steer + Doctor (fixed fix menu, no AI) |
|---|---|---|---|
| **Learning-rate spike mid-run** (a schedule bug multiplies lr by 30 at step 600) | 14%, broken 5/5 | caught at step 601 in 5/5, paused | **71%, recovered 5/5** (healthy: 71%) |
| **Learning rate far too high** (SGD lr 1.0 from the start) | 14%, broken 5/5 | caught at step ~420 in 5/5, paused; 86% less compute burned | 25%, recovered 1/5 |
| **Stalled run** (Adam lr 1e-6) | 17%, stuck 5/5 | caught at step ~460 in 5/5, paused; 84% less compute burned | 39%, improved 5/5, not recovered |
| **Corrupt batches** (every 25th batch scaled x100 from step 600) | 15%, broken 5/5 | caught at step 600 in 5/5, paused | 14%, paused 5/5 |

![A learning-rate spike at step 600, with and without Steer](lr_spike_rescue.png)

**What this shows.** Steer caught the fault in all 60 runs it watched, and stopped the run before it wasted the rest of its budget. When the problem can be fixed in place, as with a learning rate that jumps mid-run, the Doctor and Experimenter fixed it with nobody watching: the run finished at the same accuracy as one that never broke, while without Steer it collapsed to chance. The fixed-menu Doctor here has no AI. It offers the same four fixes every time (lr x0.1, x0.01, x10, clip gradients at 1), and the Experimenter's probes pick the winner, so this column is a floor for what the LLM Doctor can do.

**Where it doesn't help yet.** A learning rate that kills the network in its first 50 steps is caught around step 420, after the network is already dead, so a fix in place can't save it; it needs a restart, which always waits for a person. Corrupt batches trip the guardrail again on every bad batch, so the run keeps pausing. Both are fixable, and the benchmark will show it when they are.

Reproduce it with `python benchmark/bench/run_benchmark.py --steer-repo .` (about 7 minutes on a 4-core CPU, no GPU). The method, full tables, what each agent did, and how to add the LLM Doctor column are in [`benchmark/` on GitHub](https://github.com/VaralikaAg/steer/tree/main/benchmark).
