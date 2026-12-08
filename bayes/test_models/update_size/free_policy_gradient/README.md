# Would changing the previous evidence weight have prevented the miss?

Each participant got their own mapping from estimated mistake to next-beam weight. Allowing the **direction** of the previous mistake to affect the next update **worsened** held-out prediction by 0.000673 nats per location against a model that knew the miss and magnitude of the required correction. The 95% participant-paired interval for signed-model gain was −0.001336 to −0.000009. Eight participants improved and 22 worsened (unadjusted p = .0472). This result offers no predictive support for using the signed hindsight calculation to weight the next beam.

| Model | Held-out loss in nats/location |
|---|---:|
| Original, fixed ordinary update | 3.485384 |
| Personally fitted prior miss and unsigned size of the correction | 3.485384 |
| Personally fitted prior miss, unsigned size, and signed correction | 3.486056 |
| Same signed coefficients used only for the next report, retaining unsigned effects | 3.485737 |

| Held-out comparison | Gain | Participant-paired 95% CI | Better / worse / tied |
|---|---:|---:|---:|
| Signed versus unsigned (primary) | −0.000673 | [−0.001336, −0.000009] | 8 / 22 / 0 |
| Signed versus original | −0.000673 | [−0.001967, +0.000622] | 10 / 20 / 0 |
| Unsigned versus original | +0.00000001 | [−0.001191, +0.001191] | 11 / 19 / 0 |
| Stored signed update versus using it only for the report, frozen coefficients | −0.000319 | [−0.000608, −0.000031] | 8 / 22 / 0 |

## What would more evidence have changed?

Before the miss on trial *t*, the previous beam *X*ₜ₋₁ helped place the paddle. From the same ordinary pre-beam belief we recomputed the optimal aim with that beam's evidence exponent set to 2⁻⁰·²⁵ or 2⁺⁰·²⁵. The counterfactuals affect that beam only. Their shortest signed aim difference, divided by 0.5, is the sensitivity *S* in degrees per doubling of precision. On trials with little leverage, a real miss can say little about how much the participant ought to have trusted the earlier beam.

After *X*ₜ appeared, *E* was the signed distance by which the **actual** paddle center fell short of the nearest successful edge. The local translation assumes the participant would retain the same motor error relative to the counterfactual aim. An exactly antipodal error gives no direction. Catches give zero. The estimated correction to the *previous* log₂ precision was

```
q = clip(S × E / (S² + 10²), −1, 1).
```

This minimizes the local squared edge error plus a fixed penalty (10° per octave) before clipping to one octave. For example, if doubling the earlier precision would have shifted aim 10° clockwise and the actual paddle needed 10° clockwise to reach the edge, the estimated correction is +0.5 octaves. Reversing the edge error gives −0.5. The complete beam used to evaluate the miss has now arrived. This cue first changes how the **next** beam *X*ₜ₊₁ is weighted and hence predicts *P*ₜ₊₂.

For the signed model, the next log₂ evidence exponent equals *a* times the preceding miss indicator, plus *b* |*q*| plus *kq*, capped at ±2. The unsigned rival estimates its own *a* and *b* with *k*=0. Positive *k* favors greater next-beam weight when stronger prior weighting would have helped. Negative *k* favors the opposite response. For the usual over- and undershoots the proposed compensatory pattern would generally imply negative *k*. The alternative finite-precision simulation confirmed the sign of the gradient on all 9,486 nonzero trials.

This correction depends on an unobserved counterfactual **aim**, so it can be estimated after a stay or an opposite-way move. Of 10,124 preceding misses in the scored histories, 4,599 appraisals favored stronger previous weighting and 4,887 favored weaker. The one-octave cap bound 1,899 appraisals. Of the 750 geometrically classified overshoots, 678 would have benefited from weaker prior weighting. Of the 2,857 undershoots, 2,422 would have benefited from stronger weighting. A further 6,018 nonzero appraisals fell outside both geometric categories.

## Fitted exponents for individuals

The median participant’s mean signed coefficient across the five training folds was +0.027; the 30-person mean was −0.005. Sixteen participants had positive fold-average coefficients. The interquartile interval was −0.093 to +0.097 and the full range was −0.663 to +0.693. Every signed and unsigned coefficient was estimated separately in each person’s training blocks. These summaries average the independently fitted models.

| Correction to previous evidence weight, following a miss | Median participant's next exponent | Across-person interquartile range |
|---|---:|---:|
| −1 octave (weaker previous evidence would have helped) | 1.096 | 0.843–1.347 |
| −0.5 octave | 1.079 | 0.880–1.202 |
| 0 | 1.045 | 0.924–1.265 |
| +0.5 octave | 1.084 | 0.896–1.217 |
| +1 octave (stronger previous evidence would have helped) | 1.089 | 0.874–1.406 |

An exponent of one gives the ordinary observer’s beam weight. The table takes the median across participants after averaging each participant’s five fold-specific exponent predictions at that fixed input. Because the medians at different inputs may come from different participants, their differences do not estimate the signed slope.

[Estimates and held-out scores for all 30 participants](participant_estimates.csv) · [All 150 training-fold estimates, including the signed and unsigned fits](fold_estimates.csv)

## Where the signed cue was active

| Signed versus unsigned | Locations | Gain | Participant-paired 95% CI |
|---|---:|---:|---:|
| Stronger preceding weight would have helped | 4,599 | −0.001449 | [−0.004213, +0.001315] |
| Weaker preceding weight would have helped | 4,887 | −0.003668 | [−0.007707, +0.000372] |
| Geometric overshoots | 750 | −0.005527 | [−0.013427, +0.002374] |
| Geometric undershoots | 2,857 | −0.001328 | [−0.004923, +0.002266] |
| Nonzero gradients outside geometric tags | 6,018 | −0.002917 | [−0.007365, +0.001532] |
| Zero current gradient, including subsequent carryover | 35,064 | −0.000225 | [−0.000481, +0.000031] |

## Fitting and checks

For each of the 30 people and each of the five block folds, the observer SD and original one-width response parameters came from that participant’s existing training fit. All additional coefficients were fitted to that same person’s 12 training blocks. Three disjoint blocks per fold supplied all 44,550 test predictions. The predeclared penalty was 2(ln 2)² times the sum of squared coefficients, with coefficient bounds ±2. A continuous circular-innovation Gaussian approximation proposed starting points. Exact Bayesian training scores then chose and refined the signed and unsigned fits on successively smaller coordinate steps. The final held-out trajectories use the exact circular Bayesian observer. The signed search always included the optimal unsigned candidate that the search had found.

The unmodified observer reproduced each archived test loss to 1.6 × 10⁻¹⁴. Each of the four held-out prediction matrices replayed exactly from its saved training parameters. Independent prefix replay verified that the two counterfactual beams start from identical priors. Rotation, synthetic future-beam perturbations, and all-catch checks passed. Halving the finite-difference step agreed on the correction sign for all 268 jointly nonzero probes in a one-participant check. The historical ordinary observer and the assumption that motor error would have stayed fixed define the appraisals; the task did not elicit them from participants.

Run `python3 -B evaluate.py` and `python3 -B report.py` in this folder. Both use the shared local observer and single-threaded numerical libraries.

[Design](DESIGN.md) · [All models, paired intervals, participant values and optimization diagnostics](results.json) · [Held-out scores, appraisals, counterfactual estimates and exponents](heldout.npz) · [Replay and timing checks](checks.json)
