# How far do people move toward the authors’ Bayesian target?

Allowing each participant to move partway toward the authors’ target improved held-out prediction for **27 of 30 participants**, even when both models could choose between two landing widths. With the authors’ observer held fixed, the typical participant moved about **89% of the predicted displacement**. If the Bayesian target called for a 40° correction, the fitted center of the movement distribution was about 36° away. The gain over full adjustment was **0.0324 nats per response** (paired 95% CI 0.0175 to 0.0473). Allowing a second adjustment gain gave an additional 0.0037 nats (−0.0047 to 0.0121).

A post hoc challenge let the full-adjustment and partial-adjustment models each refit their assumed beam noise on training blocks. Partial adjustment still improved prediction for 27 of 30 participants, by **0.0660 nats per response** (0.0431 to 0.0890). The fitted observer now typically gave more weight to the latest beam, and the action moved about 68% of the way to the resulting target. [Fixed-observer design](DESIGN.md) · [Observer sensitivity design](OBSERVER_DESIGN.md)

## A direct change to the original response model

The authors’ Bayesian observer supplies a target after each beam. Their gate uses that beam and the participant's existing paddle to set the probability of moving. On a move, the original model centers the next paddle on the target. Here the gate and stay response remain the same. The model multiplies the signed circular distance from the current paddle to the target by a participant-specific gain. A gain of zero leaves the aim at the current paddle, one reaches the target, and values above one overshoot. The range was zero to two. The target could lie on either side.

Motor scatter can make landings look as though people used different gains. To separate those possibilities, the primary comparison gives both models two freely fitted circular landing widths and a mixing probability conditional on moving. One model applies the same gain to both components. The other can assign different gains. The original constant-noise SD, move gate and stay density were fixed at each participant's archived training fit. Every model refits its free widths, mixing probability and gains on 12 whole blocks and predicts the three excluded blocks. All five folds contribute 44,550 scored paddle placements. This analysis followed earlier model exploration on these participants. [Fit and scoring code](evaluate.py)

| Fixed-observer model | Mean held-out loss | Gain over original authors, paired 95% CI | Participants improved |
|---|---:|---:|---:|
| Original authors’ model | 3.48538 | Reference | — |
| One gain, one width | 3.46160 | 0.02379 (0.01305 to 0.03453) | 26/30 |
| Full adjustment, two widths | 3.44178 | 0.04360 (0.03204 to 0.05517) | 29/30 |
| One gain, two widths | 3.40937 | 0.07602 (0.05676 to 0.09527) | 30/30 |
| Two gains, one shared width | 3.43647 | 0.04891 (0.03465 to 0.06318) | 28/30 |
| Two gains, two widths | 3.40565 | 0.07974 (0.05943 to 0.10004) | 30/30 |

In the one-gain, two-width model, **all 30 participants had a median fitted gain below one** across their five folds. The median across participants was 0.889 (IQR 0.811–0.923, range 0.590–0.998). Nineteen participants fell below 0.90 and five below 0.75. With only one width, 29 participants had a gain below one, and the median was 0.906 (IQR 0.862–0.938). The held-out gains and these descriptive parameter summaries answer different questions. For three participants, estimating a common gain with two widths increased held-out loss despite a fitted gain below one.

In the two-gain, two-width model, the median lower gain was 0.687 and the median higher gain was 1.093 across participant median fold estimates. Median move shares were 58% and 42%. Twenty-two participants met the prespecified descriptive threshold of a median gain gap of at least 0.20 and at least 10% weight on each component in three or more folds. Only **13 of 30** predicted better with two gains than with one common gain and the same two widths. The apparent separation of the fitted components provides little held-out support for two distinct adjustment policies. [All fold fits, participant medians, paired intervals and counts](results.json) · [Held-out log densities](heldout.npz)

## Could a different assumed observation noise explain partial adjustment?

Both comparison arms could choose among the authors’ archived training-fold SD and the same nine grid values from 2° to 60°. Each SD generates a different Bayesian target sequence. At every candidate SD, each model refit its two motor widths and mixing probability. The partial-adjustment model also refit its gain. Each arm then selected its highest training likelihood before scoring that fold’s test blocks. The stay gate remained fixed at the original training fit. [Sensitivity implementation](observer.py)

| Held-out comparison | Gain, nats per response | Paired 95% CI | Better / tied / worse |
|---|---:|---:|---:|
| Partial vs full adjustment, both choosing observer SD | 0.06602 | 0.04307 to 0.08896 | 27 / 0 / 3 |
| Partial adjustment, selected vs fixed SD | 0.03477 | 0.02371 to 0.04584 | 27 / 0 / 3 |
| Full adjustment, selected vs fixed SD | 0.00117 | 0.00005 to 0.00229 | 11 / 13 / 6 |
| Partial adjustment with selected SD vs original authors | 0.11079 | 0.08462 to 0.13696 | 30 / 0 / 0 |
| Partial adjustment with selected SD vs best fixed-observer model (two gains, two widths) | 0.03105 | 0.01657 to 0.04553 | 23 / 0 / 7 |

Held-out loss was 3.37459 with partial adjustment and SD selection, compared with 3.44061 with full adjustment and SD selection. The median selected observation-noise SD was 5° in the partial-adjustment model (IQR 3–8° across 150 folds) and 17° in the full-adjustment model (IQR 12–19.9°). The partial model chose a lower SD than the archived observer in 141 of 150 folds. Its median participant gain was 0.682 (IQR 0.557–0.796, range 0.399–0.992). All 30 fell below one, 26 below 0.90, and 20 below 0.75. [Training profiles, selected fits and contrasts](observer_results.json) · [Held-out log densities](observer_heldout.npz)

This tradeoff matters for interpretation. A smaller assumed observation-noise SD makes the Bayesian estimate more responsive to each beam. A smaller action gain then reduces how much the paddle moves toward that estimate. The improvement establishes a predictive advantage for this pairing within the tested observer family. Paddle movements alone leave open whether people held that particular belief, used a different model of source drift, or executed an equivalent movement policy.

## Reproduction

Run `python3 -B evaluate.py`, `python3 -B verify.py`, `python3 -B observer.py` and `python3 -B verify_observer.py` from this directory. Verification reconstructs the normalized densities independently, checks nested training fit quality and timing, and recovers gains 0.280 and 1.177 from a synthetic mixture with true gains 0.28 and 1.18 and equal motor widths. The authors’ null matches the shared core to within 1.2 × 10⁻¹² nats per response. [Primary checks](checks.json) · [Observer selection checks](observer_checks.json)
