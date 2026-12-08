# Do weak penalties reveal a predictive individual A/B difference?

The individually fitted two-weight model scored **0.000239 nats per choice lower** than the similarly regularized common-weight model (95% participant-paired CI [−0.001113, +0.000635], p = 0.580). Its signed gain over ordinary unit weighting was −0.000466 [−0.001923, +0.000991]. Regularization improved the independent model's predictive score by +0.001041 [+0.000351, +0.001732] relative to its own unpenalized fit.

The participant-level median fitted A after overshooting was **1.260** (IQR 0.927–1.601). The median B after undershooting was **1.162** (0.967–1.365). The median within-fold ratio A/B was 1.042 (0.699–1.482). Comparing marginal participant medians, 15 of 30 showed A > B, 9 showed A > 1 > B, 7 showed B > 1 > A, 12 had both weights above one and 2 had both below one. 9 participants had the hypothesized strict ordering simultaneously in at least three folds.

## Held-out prediction

| Fixed SD in octaves | Comparison | Gain (nats/choice) | Paired 95% CI | Better / tied / worse |
| ---: | --- | ---: | --- | ---: |
| 1 | Independent A/B over common C | −0.000239 | [−0.001113, +0.000635] | 7 / 0 / 23 |
| 1 | Independent A/B over unity | −0.000466 | [−0.001923, +0.000991] | 12 / 0 / 18 |
| 1 | Common C over unity | −0.000227 | [−0.000993, +0.000539] | 14 / 0 / 16 |
| 1 | Regularized A/B over unpenalized A/B | +0.001041 | [+0.000351, +0.001732] | 27 / 0 / 3 |
| ½ | Independent A/B over common C | +0.000076 | [−0.000447, +0.000598] | 11 / 0 / 19 |
| ½ | Independent A/B over unity | +0.000004 | [−0.001106, +0.001114] | 15 / 0 / 15 |
| ½ | Common C over unity | −0.000071 | [−0.000810, +0.000667] | 14 / 0 / 16 |
| ½ | Regularized A/B over unpenalized A/B | +0.001512 | [+0.000483, +0.002540] | 27 / 0 / 3 |
| 2 | Independent A/B over common C | −0.000669 | [−0.001819, +0.000480] | 6 / 0 / 24 |
| 2 | Independent A/B over unity | −0.000974 | [−0.002688, +0.000739] | 8 / 0 / 22 |
| 2 | Common C over unity | −0.000305 | [−0.001090, +0.000480] | 14 / 0 / 16 |
| 2 | Regularized A/B over unpenalized A/B | +0.000533 | [+0.000174, +0.000892] | 23 / 0 / 7 |

| Fixed SD in octaves | Independent A/B held-out NLL | Common C held-out NLL | Unity held-out NLL |
| ---: | ---: | ---: | ---: |
| 1 | 3.485850 | 3.485610 | 3.485384 |
| ½ | 3.485379 | 3.485455 | 3.485384 |
| 2 | 3.486358 | 3.485689 | 3.485384 |

## What the penalty does

Fit x = log₂ A and y = log₂ B as two continuous, independently variable parameters. The level is g = (x + y)/2 and signed contrast is z = (x − y)/2. Subtract (g² + z²)/(2τ²) from training log likelihood. At x = y = log₂ C, the contrast is zero and both model families pay exactly g²/(2τ²). The fixed one-octave SD applies to g and z. The implied marginal SD for either x or y is √2 octaves. The same analysis is reported at fixed τ = ½ and 2. Every participant and fold optimizes its own coefficients against its own twelve training blocks. The penalty is absent from all held-out scores. One fold contained no training overshoot and its regularized A therefore equaled one. That fold was excluded from estimates of overshoot-weight variation.

The analysis uses the original observer and motor parameters trained within each fold. The error tag is computed from the previous movement and the beam that exposed its miss, and changes the weight of the following beam. Other beams receive unit likelihood power. The posterior is normalized and carried forward. A multistart exact-likelihood simplex search is followed by continuous one-dimensional profile fits and a fine local search. Additional starting values use the unpenalized fit on the same training data. Each τ is reported separately.

All 44,550 held-out scores in each model replayed exactly. The public core filter independently matched 89,100 target locations. The largest reconstructed training-objective discrepancy was 0 nats. Numbers of fitted A, B and C within 0.1 octaves of the wide numerical limits were 0, 0 and 0, respectively, at the primary regularization strength.

Run `python3 -B evaluate.py`, `python3 -B report.py` and `python3 -B write_report.py`. `participant_estimates.csv` gives each person’s medians and IQRs for each of the three priors. `results.json` includes individual fold coefficients, penalties, unpenalized training and test scores, and all participant-paired comparisons. `heldout.npz` contains the block-aligned trial log densities and `subjects` IDs. Primary keys are `free_one`, `blind_one` and `neutral`.
