# Does a beam-directed aiming mode persist?

Past responses improve prediction of the next paddle location. A two-state model that allows both the aim and the odds of moving to vary across states reached **3.18768 nats per response** on held-out blocks. An equally persistent model that holds the aim fixed and lets precision vary reached **3.19351**. However, introducing persistence improved the precision model just as much within uncertainty. The evidence supports a distinct beam-directed aim and temporal dependence. It leaves the source of that dependence unresolved.

## Held-out location predictions

Each of the 30 participants contributed 1,485 responses across 15 blocks. All 44,550 responses were scored before updating the state estimate. Each of the five folds held out three whole blocks. Positive gains mean a lower mean negative log density per degree of paddle location. Intervals are paired 95% t intervals across people. All comparisons are exploratory on a familiar dataset.

| State assumptions | Scaled-beam second aim | Same-aim second width |
|---|---:|---:|
| Parent static mixture | 3.19194 | 3.19851 |
| Independent trials, shared movement gate, refitted state share | 3.19194 | 3.19851 |
| Independent trials, state-specific movement odds | 3.19078 | 3.19762 |
| Persistent state, shared movement gate | 3.19044 | 3.19559 |
| Persistent state, state-specific movement odds | **3.18768** | **3.19351** |

| Held-out comparison | Gain in nats | Paired 95% interval | People better / tied / worse |
|---|---:|---:|---:|
| Full scaled-beam model over static scaled beam | .00426 | [.00209, .00642] | 23 / 0 / 7 |
| Persistence added to the split-gate scaled-beam model | .00310 | [.00128, .00492] | 21 / 1 / 8 |
| Split movement gate added to the persistent scaled-beam model | .00275 | [.00111, .00440] | 22 / 0 / 8 |
| Persistence added to the split-gate same-aim model | .00411 | [.00210, .00612] | 22 / 0 / 8 |
| Full scaled-beam model over full same-aim model | .00583 | [.00188, .00978] | 21 / 0 / 9 |
| Persistence benefit in scaled-beam model minus benefit in same-aim model | −.00101 | [−.00263, .00061] | 14 / 0 / 16 |
| Full scaled-beam model over archived A2 (3.20588) | .01820 | [.01201, .02439] | 27 / 0 / 3 |
| Full scaled-beam model over authors’ response model (3.48538) | .29770 | [.26198, .33342] | 30 / 0 / 0 |

The ordinary A2-style response emission, secondary emission and geometric gate in each family came from that family's existing training-fold fit. Each block begins at its estimated stationary state share. At the next response the model retains a fraction ρ of the previous posterior and takes the remaining fraction from the stationary share. The two families differ in their inherited movement and scatter parameters in addition to their secondary target. Absolute scores compare the two fitted predictors. Within-family changes isolate the contribution of persistence.

The median stationary share of the scaled-beam mode was .228, and median ρ was .371 across the 149 folds where the parent trained that emission. Its movement log-odds offset relative to the ordinary state had median +1.186, corresponding to about 3.27 times the odds before clipping. The offset was positive in 125/149 folds. Nineteen folds fit ρ at zero. The same-aim rival had median ρ .582 with 11/147 active fits at zero. No fit reached the .99 cap. Folds overlap in training and these counts describe fits.

## Can one landing predict whether the participant moves next?

The secondary readout predicts whether the next response exceeds 3° using current geometry, movement history, preceding target separation and evidence for precision. Adding which of two equal-width aims better predicted the preceding landing changed binary loss from .37702 to .37681 on 44,100 within-block transitions. The gain was .00021 nats [−.00071, .00112], with 14/30 people improving. This test gives little evidence that preceding aim preference carries movement information beyond the controls.

## Predictive checks and reproduction

The persistent scaled-beam model assigned a 6.62% probability to landing within 3° of its special target on the 12,576 eligible responses where the target was more than 10° from the paddle and the ordinary movement center. The observed rate was 6.39% (804 landings). Across all responses, 64.67% of displacements exceeded 3° and the model predicted 63.42%, an underestimate of 1.24 percentage points (participant 95% interval 0.90 to 1.59).

The implementation replayed held-out parent log densities within 8×10⁻¹⁴ nats. Enumerating every state sequence on six trials matched forward filtering within 4×10⁻¹⁵ nats. Perturbing later outcomes left earlier forecasts and other blocks unchanged. Numerical gradient error was below 4×10⁻⁷. Run `python3 -B evaluate.py` followed by `python3 -B verify.py` from this directory with NumPy, SciPy, Numba and the parent analysis available. The design, aggregate comparisons, per-fold fits, per-response held-out scores and predictive checks are preserved beside the scripts.
