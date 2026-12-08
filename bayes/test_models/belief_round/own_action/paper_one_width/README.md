# Changing only the belief improves the authors’ one-width model

Treating the paddle already on screen as the center of the prior reduced held-out loss from **3.48538 to 3.44252 nats per response**. The gain was **0.04286 [0.02772, 0.05801]**, p = 0.00000285, with 25 of 30 participants improving. This comparison added **zero fitted parameters**. Each person’s original training-fold sensory SD, 15° drift, move/stay threshold, stay lapse and movement variance were identical in the two models. The result supplies a concrete example of how a successful action model can suggest a better belief model. It leaves open how participants generate that behavior.

## Which change was sufficient?

In the original model, the participant keeps a distribution inferred from past beams. In the alternative, before observing beam X_t, the participant rotates that distribution until its circular mean equals their current paddle P_t. This preserves its shape and uncertainty. The new beam updates this prior by the original likelihood. If the participant moves, both models aim fully at their resulting expected-reward-maximizing target and use the same original single scatter width. The recorded outcome is P_{t+1}. Each block’s first beam has a uniform prior and its first target is identical in both models.

We compared two explanations for the improvement. In a transient model the participant computes the same recentered target for this report, while retaining an ordinary beam-only memory for later reports. In a partial-movement model the participant keeps the ordinary beam history but travels a fitted fraction g toward its target. Our matched version uses unit gain on the first movement opportunity and fits g on the remaining opportunities, reflecting the uniform initial prior. A second version applies a single g on every trial.

Every arm used five within-participant folds holding out three whole blocks at a time. Each predicted 44,550 next paddle locations in total. The secondary analysis lets every arm select its own SD from the same candidates using its twelve training blocks. The grid includes the original SD, 2° through 90°, and the geometric midpoints between adjacent entries. The movement variance and stay rule remain fixed at their archived training values throughout.

| Model | Archived SD | Training-selected SD |
|---|---:|---:|
| Original Bayesian belief, full movement | 3.485384 | 3.485379 |
| Paddle-centered prior, full movement | 3.442520 | 3.441356 |
| Paddle-centered current report, ordinary saved memory | 3.442870 | 3.441930 |
| Ordinary belief, partial movement, unit first gain | 3.465630 | 3.438967 |
| Ordinary belief, one partial gain everywhere | 3.462036 | 3.444084 |

All figures in the next table are paired gains in held-out log density for the paddle-centered prior, with 95% participant t intervals. A positive value favors the recentered belief. Counts give participants with higher versus lower scores.

| Compared with | Archived SD | Higher / lower | Training-selected SD | Higher / lower |
|---|---:|---:|---:|---:|
| Original faithful belief | +0.04286 [0.02772, 0.05801] | 25 / 5 | +0.04402 [0.02939, 0.05865] | 27 / 3 |
| Transient recentering | +0.00035 [−0.00011, 0.00081] | 18 / 12 | +0.00057 [−0.00027, 0.00142] | 18 / 12 |
| Partial movement with unit first gain | +0.02311 [0.01418, 0.03204] | 23 / 7 | −0.00239 [−0.00435, −0.00043] | 9 / 21 |
| Single partial gain everywhere | +0.01952 [0.01134, 0.02769] | 23 / 7 | +0.00273 [−0.00384, 0.00930] | 17 / 13 |

At the original observation SD, the recentered and transient targets differed by just **0.049° on average** and by more than 1° on **31 of 44,550 responses**. A fully recentered prior returns to the next actual paddle even if an earlier paddle shifted the previous private estimate. On locally Gaussian updates, the mean retains no independent signal from an older paddle after the next one is supplied. Shape differences can survive in the full circular filter.

The fitted reliability matters more for the motor contrast. The median original SD was 16.51°. When each model could select its own, the faithful paddle-centered model chose a median of 17°. The matched partial-movement model chose a median of 5° and moved a median 65% of the way toward its more beam-dominated private target after block start. Their predicted landing centers differed by 1.23° on average, and this partial-movement model scored 0.00239 nats better. Using a single partial gain everywhere instead gave a median SD of 8° and gain of .777. The data provide direct support for improving the original specification via a belief change. They do not establish a lasting change to private memory or uniquely locate the partial adjustment in belief.

## Reproduction

Run from this folder.

```sh
python3 -B run.py
python3 -B verify.py
```

The original archive’s per-trial and training-block log likelihoods replayed to within 3.2 × 10⁻¹² nats. Independent evaluation using SciPy’s von Mises density agreed within 1.9 × 10⁻¹³ nats per trial across all ten arms. [Design recorded before scoring](DESIGN.md) · [All contrasts, parameters and fold assignments](results.json) · [Per-trial log densities](heldout.npz) · [Selected landing centers](landing_centers.npz) · [Checks](checks.json)
