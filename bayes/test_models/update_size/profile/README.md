# Does the direction effect survive refitting the observer and response model?

The model that could put more weight on the next beam after overshooting gained **0.000093 nats per response** over the sign-blind model after refitting sensory SD, movement threshold, stay lapse and landing scatter. The paired 95% interval was **[−0.000355, +0.000541]**, p = .675. Six participants improved, 13 tied and 11 worsened. The fitted ordinary Bayesian model had the lowest mean loss.

| Model | Held-out loss | Gain over sign-blind [95% interval] |
|---|---:|---:|
| Original archive | 3.485384 | — |
| Ordinary belief with all nuisance parameters refitted | 3.485384 | — |
| Sign-blind | 3.485916 | — |
| More weight after over than under | 3.485823 | +0.000093 [−0.000355, +0.000541] |
| More weight after under than over | 3.486121 | −0.000206 [−0.000827, +0.000415] |
| Either direction | 3.486037 | −0.000121 [−0.000933, +0.000691] |

The comparison retained the [fixed study’s category definitions](../fixed/evaluate.py). All models used the exact circular observer, ordinary 15° drift and the authors’ original normalized one-width response family. On each participant’s twelve training blocks, the search jointly selected the sensory SD and category powers. At every evaluated setting the core likelihood optimizer refitted all three movement parameters. The SD candidates were the original training SD, 0.8 and 1.25 times that value, and 8°, 17° and 30°. Exponents used the original quarter-octave lattice, boundaries and shrinkage. The deterministic search alternated coefficient refinement with a search over every candidate SD. It started from the original training-only fits and nested alternatives and evaluated 13,324 distinct training configurations. It is a multistart local search on this lattice. Every participant contributed the original fifteen blocks, each held out once, for 44,550 forecasts.

The positive-direction model selected different powers on 54 of 150 training folds. On 22 folds the exponents lay strictly on opposite sides of one in the predicted direction. With direction unrestricted there were 54 positive, 59 negative and 37 tied folds. The positive-direction model chose an SD different from the original on 15 folds. The median remained 16.51°. Relative to the refitted ordinary model its gain was −0.000439 [−0.001667, +0.000789].

The separate signed-tag checks compare the positive-direction and sign-blind forecasts immediately following the retrospectively classifiable misses. Across 750 overshoots the participant-weighted gain was −0.02127 [−0.05019, +0.00764], and across 2,857 undershoots it was +0.00034 [−0.00090, +0.00157]. Pooling the two eligible categories within participant gave −0.00028 [−0.00359, +0.00304]. The sparse overshoot subset has a wider interval. All 44,550 forecasts contribute to the headline comparison.

Run `python3 -B run.py --workers 3` and `python3 -B verify.py` from this folder. Verification reproduced six models’ held-out densities independently with maximum discrepancy 1.3 × 10⁻¹² nats. The core’s independent fixed-condition learner reproduced all 2,106 checked sign-triggered prefix targets exactly. [All fold fits and participant differences](results.json) · [Per-trial log densities and signed tags](heldout.npz) · [Numerical checks](checks.json).
