# Does the distance of a miss change how far people revise?

On a model that already predicts partial corrections toward the beam, using the chosen paddle edge to set the size of the next movement reduced held-out loss by **0.00067 nats per response** compared with using the participant’s average paddle edge (95% CI −0.00032 to 0.00167). The chosen edge virtually tied a model with separate linear gains for narrow and wide paddles. A stronger effect had appeared with simpler movement models on these same participants. [Earlier repair study](../../proposal_round/regret_policy/README.md)

For example, suppose the beam lands 50° from the current paddle center. A narrow paddle extends 30° from the center, so a shift of 20° would have turned the miss into a catch. A wide paddle extends 60° and already catches that beam. The model predicts one of its possible destinations by adding a fraction of the 20° repair to a fraction of the 50° beam displacement. The wide paddle contributes zero repair. Both coefficients are estimated from training blocks. This post-hoc analysis uses the previously fitted scaled-beam response model, which already incorporates action width in the ordinary movement process. Every comparator shares that model’s sensory uncertainty, probability of moving, movement execution parameters, mixture proportions and scatter parameters. [Analysis design](DESIGN.md) · [Parent design](../DESIGN.md)

## Held-out location predictions

Each of 30 participants provided 15 blocks of 99 next locations. Five training/test splits per participant held out three whole blocks each. The table compares the actual-edge beam aim (loss **3.19156**) against each reference. Positive gains indicate a lower negative log density for the actual edge. Intervals use the 30 paired participant differences.

| Reference | Loss | Gain for actual edge (95% CI) | Participants improved |
|---|---:|---:|---:|
| Authors’ constant-noise model | 3.48538 | 0.29382 (0.25875, 0.32890) | 30/30 |
| A2 ordinary movement model | 3.20588 | 0.01432 (0.00873, 0.01992) | 27/30 |
| Archived scaled-beam model | 3.19194 | 0.00038 (−0.00033, 0.00109) | 18/30 |
| Re-estimated proportional beam gain | 3.19194 | 0.00038 (−0.00032, 0.00108) | 18/30 |
| Repair past a fixed training-average half-width | 3.19223 | 0.00067 (−0.00032, 0.00167) | 17/30 |
| Smooth angular curvature independent of width | 3.19238 | 0.00082 (−0.00001, 0.00166) | 20/30 |
| Separate proportional gains by paddle width | 3.19158 | 0.00002 (−0.00101, 0.00105) | 15/30 |

With these richer controls, the earlier gain attributable to the chosen edge shrinks markedly. The archived scaled-beam model already gains 0.29344 nats on the authors’ model. The fitted repair coefficient has median 0.044 (IQR −0.097 to 0.177) across the 149 folds where the secondary landing receives more than 1% of the moving probability. Its sign is positive in 93 of those folds. These folds overlap and provide a descriptive parameter summary.

With a Bayesian destination for the secondary landing, the actual edge scores 3.19159, gaining 0.00038 over a fixed edge (95% CI −0.00064 to 0.00140, 16/30 improved). Applying the repair instead to the ordinary movement before execution scores 3.19175. The gain over the corresponding fixed edge is 0.00001 (−0.00058 to 0.00060, 14/30). Each change was fitted with the other parts of the archived scaled-beam model fixed.

## Does a difference appear near the chosen edge?

| Location of the preceding beam | Responses | Actual-edge gain over fixed edge (95% CI) |
|---|---:|---:|
| All catches | 34,328 | 0.00022 (−0.00018, 0.00061) |
| All misses | 10,222 | 0.00190 (−0.00243, 0.00623) |
| Up to 5° inside | 2,422 | 0.00057 (−0.00232, 0.00346) |
| Up to 5° outside | 2,129 | 0.00113 (−0.00334, 0.00559) |

All 30 participants contribute to each subgroup. The original proposal asked how participants respond to similar evidence on opposite sides of the rewarded edge. The near-edge cases give little precision on an incremental effect in this rich model. These scores measure prediction of the next reported paddle position. Choosing the paddle width changes the catch region, the potential payoff and the visual geometry at the same time.

## Reproduction

From this directory, run the following with the repository data, archived parent fits and the macOS build environment used by the shared core available.

```sh
python3 -B evaluate.py
python3 -B verify.py
```

Each fit uses deterministic multistart bounded optimization and retains the nested training solution. A global optimum is not guaranteed. The evaluator saves per-person losses under `subjects[].loss` and all fold-specific fit coefficients under `subjects[].folds[].models` in `results.json`. The primary arm is `beam_actual`, its matched fixed-edge control is `beam_fixed`, and its archived parent is `scaled_beam`. The trial-level scores in `heldout.npz` use participant, block and response axes in that order. [All comparisons](results.json) · [Held-out scores](heldout.npz)

An independent SciPy implementation reproduced all 11 fitted arms’ held-out log densities within 1.8 × 10⁻¹³ nats and every training fold’s mean loss within 2.3 × 10⁻¹⁵. Replaying the archived parent differed by at most 5.4 × 10⁻¹⁴ nats per trial. Numerical integration on a 0.1° grid differed from unit mass by at most 5.8 × 10⁻¹⁴. Tests also checked the likelihood gradients, the signed geometry across 0°, block membership, feature alignment and invariance of earlier ideal predictions to perturbing later observations. [Verification results](checks.json)
