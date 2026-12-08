# How far would the paddle have had to move?

A missed beam 12° beyond the paddle could have been caught by shifting the old paddle 12° toward it. This model adds a fraction of that movement to a fraction of the Bayesian ideal's displacement. A catch contributes zero repair. The Bayesian learner still incorporates each beam with its usual likelihood and computes its prospective aim. The added instruction instead looks back at the preceding action and outcome. It changes the center of the move component. The original stay probability and the stay and move density families continue to determine the location likelihood.

### Predictions

Thirty participants contributed 44,550 next locations. Each row reports mean held-out negative log density per degree, in nats per next location. The last column is the gain for the chosen-edge repair model against each comparator, with participant-paired standard error. Every row uses the same five folds of whole blocks.

| Aim | Loss | Gain for chosen edge ± SE |
|---|---:|---:|
| Archived constant-noise model | 3.48538 | 0.07237 ± 0.01035 |
| Underreach toward the ideal | 3.44345 | 0.03044 ± 0.00666 |
| Underreach plus excess beyond fixed, training-average half-width | 3.42762 | 0.01460 ± 0.00357 |
| Underreach plus a signed jump on a miss | 3.44000 | 0.02699 ± 0.00672 |
| Underreach plus excess beyond chosen half-width | 3.41302 | — |
| Underreach plus rounded excess beyond chosen half-width (secondary) | 3.41434 | 0.00132 ± 0.00070 |

The primary beats the archived model for 27 of 30 participants. Its paired 95% t interval for the gain is [0.05121, 0.09353]. Using the actual width rather than the participant's training mean gains 0.01460 [0.00729, 0.02191], below the round's 0.02 benchmark. The median training fit uses 0.634 of the ideal displacement and 0.363 of the minimum repair across the 150 folds. Thus the characteristic additional outside slope is 0.363° of aim per degree of error, conditional on the Bayesian target. The sharp hinge is continuous at the catch edge. A categorical jump fits poorly. The rounded hinge has continuous first derivative and falls only 0.00132 nats behind the sharp hinge (95% interval for the difference −0.00011 to 0.00275).

The participant-average gain over the fixed hinge is 0.00506 ± 0.00145 after catches (34,328 observations) and 0.05600 ± 0.01573 after misses (10,222). Within 5° inside and outside the edge it is 0.03652 ± 0.01021 (2,422) and 0.06275 ± 0.01491 (2,129). These are full predictive-density contrasts in separately refitted models, including effects of nuisance parameters. They are descriptive subsets of the primary sample. They do not on their own estimate a jump in observed human behavior.

### Sensitivity to signal-dependent motor scatter

The explicitly post-hoc check refits all three width-dependent alternatives with move-component circular SD equal to sqrt(s0² + k² d²), where d is the intended displacement in degrees of circular arc. The sharp chosen edge scores 3.34378, the fixed edge 3.35469, and the rounded chosen edge 3.34388. The chosen-edge gain over a fixed edge survives (0.01090 ± 0.00265, paired 95% interval 0.00548 to 0.01633, 26/30 improved). The sharp and rounded forms are essentially tied (0.00009 ± 0.00078, interval −0.00151 to 0.00170, 15/30). The precision model uses one move component with a variable width and the original stay component. The maximum trial interpolation error against exact scoring was below 0.00000001 nats.

Together the scores support graded aiming sensitive to the width of the paddle used. Both catch payments and the possible location corrections depend on the self-selected width. The same signed excess receives the same correction regardless of whether a catch would have earned 5 or 10 points. The experiment cannot uniquely attribute that association to reward magnitude, experienced regret, visual geometry, or unobserved confidence. Retrospective correction is compatible with these results. A change in later beliefs is unnecessary to produce them. The prior graded landing and motor-scatter models already established substantial response flexibility in this sample, so this comparison does not establish a new best overall location predictor.

### Does the chosen width merely mark a different response gain?

A second post-hoc rival gives narrow and wide trials separate weights on both the Bayesian displacement and signed beam error. It has four independent coefficients between zero and one, compared with two in the repair model, and uses neither the catch nor distance to the edge. Both models use the original constant move scatter. All nuisance parameters were refitted on training blocks, over the same sensory grid. For each sensory setting the optimizer started from a pooled-width two-gain fit and from a general underreach fit. Two training folds omitted one width, whose coefficients were set to the pooled fit. Across held-out data, 20,679 actions used the wide paddle and 23,871 the narrow paddle.

This width-aware rival scores 3.43166. The repair model gains **0.01864 ± 0.00505** over it, with a paired 95% interval of [0.00831, 0.02897] and 23 of 30 participants improved. In the 21,885 responses following absolute errors of 20°–80° inclusive, the paired gain is 0.01857 ± 0.00730, interval [0.00365, 0.03350], with 23 of 30 improved. A smooth function of error relative to the chosen edge still fits nearly as well as a sharp repair rule. These results distinguish the graded response shape from uniformly different gains on narrow and wide trials. They leave other nonlinear width-dependent rules open.

### Reproduction

From this directory with the surrounding repository and its random-walk data available, run the following on the macOS Clang/Accelerate environment required by the shared core.

```sh
python3 -B evaluate.py
python3 -B verify.py
python3 -B scatter.py
python3 -B width_control.py
```

Each fit uses a single worker, the archived fold-specific sensory SD and response as the exact null, and the same six-candidate sensory-SD profile for all alternatives. Underreach and repair weights lie between zero and one; they need not sum to one. The continuous response parameters use bounded multivariate optimization, so a global optimum is not guaranteed. Every candidate is ranked using its training likelihood. The fitter retains training-fitted parameters and held-out trial log densities. The rounded-hinge comparison was added during peer review before reading scores. The scatter check followed the primary comparison.

The main participant scores are in `results.json` under `subjects[].loss`. The corresponding fold parameters and losses are under `subjects[].folds[].models`. Trial log densities are in `heldout.npz` (participant, block, next response). The robustness analysis uses `scatter_results.json` and `scatter_heldout.npz`. The verifier reconstructs every main prediction from saved parameters with the original compiled likelihood. Its maximum discrepancy was 1.8 × 10⁻¹² nats. Other checks cover the signed repair across 0°, future observations leaving earlier estimates unchanged, exact agreement with observed catches, the analytic score gradients, fold membership, and the archived null.

The width-aware linear rival is saved in `width_control_results.json` and `width_control_heldout.npz`. An independent reconstruction with the original response core agrees to 1.9 × 10⁻¹² nats per trial.
