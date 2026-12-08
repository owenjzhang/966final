# Which additive effects account for the prediction gain?

The new action-derived variable was the inferred precision of the paddle already on screen before the beam. **Knowing whether the beam missed and how surprising its location was contributed clearer gains than knowing the inferred precision of the preceding movement.** Removing that precision variable cost 0.000695 nats per choice, with a 95% interval from −0.000365 to +0.001756. Carrying the precision effect forward gave effectively the same predictions as applying it to the current choice alone. Applying all three effects only to the current choice predicted better than storing them all.

This decomposition followed the primary miss-by-precision test. The hypotheses, additions and ordering are recorded in `../../../../comms/error_attribution.md`. The models share the archive's training-selected observer, movement gate, partial correction, two widths and mixture. Each training fold refits the remaining main effects after a term is removed. A transient term contributes to the current target and drops out of the retained belief. Matched-parameter replays apply the stored model at the immediate comparison model's fold parameters. The three-term observer received additional starts from the two-term fits, improving its held-out score by 0.000005 compared with the original primary study's additive fit. The primary study's stored outputs are unchanged.

| Estimated log density gain, first over second | Nats/location | Participant-paired 95% CI | Better / tied / worse |
| --- | ---: | --- | ---: |
| All stored over neutral | +0.004302 | [+0.002224, +0.006381] | 25 / 0 / 5 |
| All stored over dropping action precision | +0.000695 | [−0.000365, +0.001756] | 14 / 0 / 16 |
| All stored over dropping beam surprise | +0.001537 | [+0.000367, +0.002707] | 19 / 1 / 10 |
| All stored over dropping miss status | +0.003235 | [+0.001380, +0.005091] | 24 / 0 / 6 |
| Precision-only stored over neutral | +0.000803 | [−0.000211, +0.001816] | 19 / 1 / 10 |
| Precision-only immediate over neutral | +0.000756 | [−0.000216, +0.001727] | 19 / 1 / 10 |
| Precision-only stored over precision-only immediate | +0.000047 | [−0.000096, +0.000190] | 16 / 1 / 13 |
| Same precision-only comparison, matched parameters | +0.000025 | [−0.000072, +0.000121] | 17 / 1 / 12 |
| All stored over only precision immediate | −0.000087 | [−0.000306, +0.000132] | 15 / 0 / 15 |
| Same conditional precision comparison, matched parameters | +0.000020 | [−0.000061, +0.000101] | 16 / 0 / 14 |
| All stored over only surprise immediate | −0.000764 | [−0.001361, −0.000167] | 10 / 1 / 19 |
| All stored over all immediate | −0.000641 | [−0.001231, −0.000051] | 12 / 0 / 18 |
| All immediate over neutral | +0.004943 | [+0.002691, +0.007196] | 27 / 0 / 3 |
| All stored over all immediate, matched parameters | −0.000542 | [−0.000999, −0.000085] | 9 / 0 / 21 |
| Only precision immediate over dropping precision | +0.000783 | [−0.000302, +0.001867] | 18 / 0 / 12 |

All intervals are unadjusted. Correlations between predictors mean that separately estimated drop-one costs need not sum to their joint gain. The high-versus-low precision coefficient was typically −0.25 log₂ units, which gives a likelihood power ratio of 0.841. Among the full-model fits, the median was negative for 19 participants, zero for seven and positive for four. Negative coefficients occurred in 96 of 150 folds; for 14 participants all five were negative. Twenty-three folds had positive coefficients and 31 had zero. The precision-only model likewise yielded 19 negative participant medians, six zero and five positive. Its coefficient was negative in 92 of 150 folds and in all five folds for 13 people. Thus people tended to respond less to a beam following a more precisely placed paddle, but this predictor's incremental held-out benefit and the case for storing it were uncertain.

| Model | Held-out negative log density per location |
| --- | ---: |
| Neutral | 3.374593532 |
| All three stored | 3.370291109 |
| Drop action precision | 3.370986423 |
| Drop beam surprise | 3.371827823 |
| Drop miss status | 3.373526408 |
| Precision only, stored | 3.373790958 |
| Precision only, immediate | 3.373837780 |
| Only precision immediate, other terms stored | 3.370203921 |
| Only surprise immediate, other terms stored | 3.369527493 |
| All three immediate | 3.369650246 |

Run `python3 -B decompose.py` after the primary study. `decomposition_results.json` contains participant IDs, every fold's full parameter vector, held-out loss and coefficient summaries. `decomposition_heldout.npz` stores all three-dimensional score arrays in the original `subjects` order. Every array covers all 44,550 responses. A total of 1,950 independent prefix replays checked the location targets in the 13 combinations of fitted and matched arms.
