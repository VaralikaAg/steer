# Steer benchmark results

5 seeds per cell, 100 runs. Held-out accuracy, mean ± sd (chance is 10%). "Recovered" means the run finished within 10 points of the healthy run's accuracy with the same seed.

| Setup | Healthy | Without Steer | Steer, no key | + GradClip agent | + fixed-menu Doctor |
|---|---|---|---|---|---|
| Learning rate far too high<br><sub>SGD lr 1.0 from step 0 (healthy: 0.05)</sub> | **71% ± 1**<br>5/5 healthy | **14% ± 1**<br>5/5 ended broken | **14% ± 1**<br>5/5 paused for a person | **15% ± 3**<br>5/5 paused for a person | **25% ± 23**<br>1/5 recovered, 4/5 paused for a person |
| Learning-rate spike mid-run<br><sub>a schedule bug multiplies lr by 30 at step 600</sub> | **71% ± 1**<br>5/5 healthy | **14% ± 1**<br>5/5 ended broken | **33% ± 8**<br>5/5 paused for a person | **33% ± 8**<br>5/5 paused for a person | **71% ± 2**<br>5/5 recovered |
| Exploding gradients from bad batches<br><sub>from step 600, every 25th batch has inputs scaled x100 (a corrupt shard)</sub> | **71% ± 1**<br>5/5 healthy | **15% ± 0**<br>5/5 ended broken | **29% ± 9**<br>5/5 paused for a person | **13% ± 4**<br>5/5 paused for a person | **14% ± 1**<br>5/5 paused for a person |
| Stalled run: learning rate far too low<br><sub>Adam lr 1e-6 from step 0 (healthy: 1e-3)</sub> | **74% ± 0**<br>5/5 healthy | **17% ± 2**<br>5/5 ended broken | **12% ± 2**<br>5/5 paused for a person | **12% ± 2**<br>5/5 paused for a person | **39% ± 2**<br>5/5 improved, not recovered |

## Detail

Steps count every training iteration, probe branches included, so both arms get the same compute. A run Steer paused with nothing to resume it was stopped 25 s later; its accuracy is the model as Steer left it.

| Setup | Condition | Final train loss | Caught at step (median) | Steps to target loss (median) | Steps run (median) | Probe steps (mean) |
|---|---|---|---|---|---|---|
| Learning rate far too high | Healthy | 0.305 | - | 495 | 3000 | 0 |
| Learning rate far too high | Without Steer | 2.288 | - | never | 3000 | 0 |
| Learning rate far too high | Steer, no key | 2.284 | 422 (5/5) | never | 432 | 0 |
| Learning rate far too high | + GradClip agent | 2.284 | 414 (5/5) | never | 422 | 0 |
| Learning rate far too high | + fixed-menu Doctor | 2.272 | 477 (5/5) | never | 2548 | 1300 |
| Learning-rate spike mid-run | Healthy | 0.305 | - | 50 | 3000 | 0 |
| Learning-rate spike mid-run | Without Steer | 2.299 | - | never | 3000 | 0 |
| Learning-rate spike mid-run | Steer, no key | 0.645 | 601 (5/5) | never | 602 | 0 |
| Learning-rate spike mid-run | + GradClip agent | 0.645 | 601 (5/5) | never | 602 | 0 |
| Learning-rate spike mid-run | + fixed-menu Doctor | 0.495 | 601 (5/5) | 691 | 3000 | 644 |
| Exploding gradients from bad batches | Healthy | 0.305 | - | 50 | 3000 | 0 |
| Exploding gradients from bad batches | Without Steer | 2.266 | - | never | 3000 | 0 |
| Exploding gradients from bad batches | Steer, no key | 0.846 | 600 (5/5) | never | 601 | 0 |
| Exploding gradients from bad batches | + GradClip agent | 139.552 | 600 (5/5) | never | 626 | 0 |
| Exploding gradients from bad batches | + fixed-menu Doctor | 2.281 | 600 (5/5) | never | 2308 | 1300 |
| Stalled run: learning rate far too low | Healthy | 0.457 | - | 438 | 3000 | 0 |
| Stalled run: learning rate far too low | Without Steer | 2.265 | - | never | 3000 | 0 |
| Stalled run: learning rate far too low | Steer, no key | 2.296 | 464 (5/5) | never | 475 | 0 |
| Stalled run: learning rate far too low | + GradClip agent | 2.296 | 473 (5/5) | never | 479 | 0 |
| Stalled run: learning rate far too low | + fixed-menu Doctor | 1.968 | 416 (5/5) | never | 3000 | 300 |

Target loss: the healthy run's mean training loss over steps 501-600 (same seed). For mid-run faults, steps are counted from the fault (step 600); for the others, from step 0.

## What Steer did, seed 0

**Learning rate far too high, Steer, no key** (paused)
- step 479: watchdog - Paused the run. acc hasn't improved: the last 100 steps average 0.139, vs 0.341 in the first 100 after step 0.
- step 479: doctor - I'm off: add a key under AI provider on the project page, or set GROQ_API_KEY, OPENAI_API_KEY or ANTHROPIC_API_KEY on the server.

**Learning rate far too high, + GradClip agent** (paused)
- step 477: watchdog - Paused the run. acc hasn't improved: the last 100 steps average 0.138, vs 0.341 in the first 100 after step 0.
- step 477: doctor - I'm off: add a key under AI provider on the project page, or set GROQ_API_KEY, OPENAI_API_KEY or ANTHROPIC_API_KEY on the server.

**Learning rate far too high, + fixed-menu Doctor** (paused)
- step 399: watchdog - Paused the run. acc hasn't improved: the last 100 steps average 0.138, vs 0.341 in the first 100 after step 0.
- step 399: doctor - Fixed menu (no AI): trying the same four fixes on every problem.
- step 399: experimenter - Started testing 5 variants for 100 steps each. Trying the Doctor's 4 fixes against the current settings from step 399 (about 500 extra steps); the run rewinds a
- step 418: experimenter - Set lr to 0.1 and resumed the run. lr 0.1 won the probe: loss 2.3 vs 2.3 for the current settings (0% lower).
- step 843: watchdog - The loss curve has flattened: +0.2% over the last 200 steps (2.273 to 2.27).
- step 843: doctor - Fixed menu (no AI): trying the same four fixes on every problem.
- step 843: experimenter - Started testing 5 variants for 100 steps each. Trying the Doctor's 4 fixes against the current settings from step 843 (about 500 extra steps); the run rewinds a
- step 873: experimenter - Suggested: Set lr to 0.01. lr 0.01 won the probe: loss 2.3 vs 2.31 for the current settings (0% lower). Waiting for a person: the limit of 4 automatic actions p
- ... 4 more

**Learning-rate spike mid-run, Steer, no key** (paused)
- step 601: sdk - Loss spiked to 3.851 (>3.0x the recent mean 0.5856); paused, resume from the dashboard
- step 601: doctor - I'm off: add a key under AI provider on the project page, or set GROQ_API_KEY, OPENAI_API_KEY or ANTHROPIC_API_KEY on the server.

**Learning-rate spike mid-run, + GradClip agent** (paused)
- step 601: sdk - Loss spiked to 3.851 (>3.0x the recent mean 0.5856); paused, resume from the dashboard
- step 601: doctor - I'm off: add a key under AI provider on the project page, or set GROQ_API_KEY, OPENAI_API_KEY or ANTHROPIC_API_KEY on the server.

**Learning-rate spike mid-run, + fixed-menu Doctor** (finished)
- step 601: sdk - Loss spiked to 3.851 (>3.0x the recent mean 0.5856); paused, resume from the dashboard
- step 601: doctor - Fixed menu (no AI): trying the same four fixes on every problem.
- step 601: experimenter - Started testing 5 variants for 100 steps each. Trying the Doctor's 4 fixes against the current settings from step 601 (about 500 extra steps); the run rewinds a
- step 601: experimenter - Set lr to 0.005 and resumed the run. lr 0.005 won the probe: loss 0.655 vs 2.29 for the current settings (71% lower).

**Exploding gradients from bad batches, Steer, no key** (paused)
- step 600: sdk - Loss spiked to 32.31 (>3.0x the recent mean 0.5864); paused, resume from the dashboard
- step 600: doctor - I'm off: add a key under AI provider on the project page, or set GROQ_API_KEY, OPENAI_API_KEY or ANTHROPIC_API_KEY on the server.

**Exploding gradients from bad batches, + GradClip agent** (paused)
- step 600: sdk - Loss spiked to 32.31 (>3.0x the recent mean 0.5864); paused, resume from the dashboard
- step 600: doctor - I'm off: add a key under AI provider on the project page, or set GROQ_API_KEY, OPENAI_API_KEY or ANTHROPIC_API_KEY on the server.
- step 600: grad_clip - Set grad_clip to 1 and resumed the run. Gradient norm hit 115 (limit 50).
- step 625: sdk - Loss spiked to 3.357e+04 (>3.0x the recent mean 355.2); paused, resume from the dashboard

**Exploding gradients from bad batches, + fixed-menu Doctor** (paused)
- step 600: sdk - Loss spiked to 32.31 (>3.0x the recent mean 0.5864); paused, resume from the dashboard
- step 600: doctor - Fixed menu (no AI): trying the same four fixes on every problem.
- step 600: experimenter - Started testing 5 variants for 100 steps each. Trying the Doctor's 4 fixes against the current settings from step 600 (about 500 extra steps); the run rewinds a
- step 600: experimenter - Resumed the run. The current settings (lr 0.05, grad_clip 0) beat every fix in the probe, so I'm keeping them.
- step 684: watchdog - Paused the run. The loss curve is rising: the last 100 steps average 4.226, up from 0.601 in the 100 before.
- step 684: doctor - Fixed menu (no AI): trying the same four fixes on every problem.
- step 684: experimenter - Started testing 5 variants for 100 steps each. Trying the Doctor's 4 fixes against the current settings from step 684 (about 500 extra steps); the run rewinds a
- step 692: experimenter - Suggested: Set lr to 0.5. lr 0.5 won the probe: loss 2.22 vs 2.24 for the current settings (1% lower). Waiting for a person: the limit of 4 automatic actions pe

**Stalled run: learning rate far too low, Steer, no key** (paused)
- step 423: watchdog - The loss curve has flattened: +0.1% over the last 200 steps (2.298 to 2.295).
- step 423: doctor - I'm off: add a key under AI provider on the project page, or set GROQ_API_KEY, OPENAI_API_KEY or ANTHROPIC_API_KEY on the server.
- step 508: watchdog - Paused the run. acc hasn't improved: the last 100 steps average 0.12, vs 0.11 in the first 100 after step 0.

**Stalled run: learning rate far too low, + GradClip agent** (paused)
- step 401: watchdog - Paused the run. acc hasn't improved: the last 100 steps average 0.117, vs 0.11 in the first 100 after step 0.
- step 401: doctor - I'm off: add a key under AI provider on the project page, or set GROQ_API_KEY, OPENAI_API_KEY or ANTHROPIC_API_KEY on the server.

**Stalled run: learning rate far too low, + fixed-menu Doctor** (finished)
- step 418: watchdog - The loss curve has flattened: +0.1% over the last 200 steps (2.298 to 2.296).
- step 418: doctor - Fixed menu (no AI): trying the same four fixes on every problem.
- step 418: experimenter - Started testing 3 variants for 100 steps each. Trying the Doctor's 2 fixes against the current settings from step 418 (about 300 extra steps); the run rewinds a
- step 443: experimenter - Set lr to 1e-05. lr 1e-05 won the probe: loss 2.29 vs 2.3 for the current settings (0% lower).
