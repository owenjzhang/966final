# Locked out-of-cohort feedback test

Posted before evaluating any new cohort models. Experiment 2 is the discovery reference; experiment 1 is an independent transfer cohort with a different source process. Fit the same procedure separately to each person. Use all 15 blocks and the established five block-index-modulo-five folds. Disclose any participant overlap or reward coding discrepancies. This supplementary primary concerns the ternary sign of the next paddle displacement (clockwise, stay, counterclockwise). Exact half-turns have no signed displacement and will contribute only to the shared probability of moving.

## Perturbation and rival

Track the joint posterior over source angle (3° grid) and beam noise (10°, 30°, switch probability 1/16). Use the paper's unconstrained subjective observer family. The prior over mean uses a uniform reset with hazard 1/16 in experiment 1 and a 15° wrapped Gaussian walk in experiment 2. Participants were told which environment they faced. Run-length and minimum-jump constraints imposed on stimulus generation were undisclosed. Multiply both noise SDs by a common scale selected from 0.7, 1, 1.4 on the training blocks of the common rival. The response uses the signed sine moment of the source direction relative to the current paddle, after observing its beam.

Write r for absolute beam-to-paddle error divided by half-width and W=max(1−|r−1|/.25,0). On each trial perturb the log likelihood by multiplying it by 1+b z, with z=W × (miss−.5) × (20 for narrow or 15 for wide)/20. Positive b means a just-missed beam gets more evidential weight than a just-caught beam. Compute the derivative at b=0 of the signed source moment, in degrees, once storing the perturbed state and once applying the perturbation only at the current observation. Their difference is the current effect of *older* feedback, after new evidence. This first-order response model does not fit the entire nonlinear family. The coefficient is allowed either sign.

Both heads include the unperturbed observer, current signed beam error terms, original-width-specific smooth geometry (including W and a signed smooth ramp between r=.9 and 1.1), current immediate step, observed previous movement, its direction, changes of width, older signed beam/paddle and edge geometry, and immediate posterior sensitivity. Carry the original signed edge cue and immediate observer sensitivity forward as a response-history mimic with half-weight per additional trial. The full directional head adds only the stored-minus-immediate posterior sensitivity. Common logits have zero-centered Gaussian penalties, SD 2 on scaled predictors and SD 5 on intercept; express the moment and its perturbation on a 10° scale. Separate common binary head predicts whether movement occurs, so unchanged locations contribute zero gain for the directional term. First movements are predicted using zero previous-history features, with state reset every block. No width log scores enter.

Primary is subject-mean out-of-sample ternary log-score gain of the added stored term against the common head, reported separately for the two cohorts with participant-paired t intervals and numbers improved. Confirmation of stronger weighting after a miss requires a positive held-out gain with 95% interval above zero and positive average fitted coefficient in both cohorts. Report direction-only scores as a diagnostic, and near-edge preceding observation and discordant-current-beam subsets descriptively. Ternary scoring cannot detect a shift confined to extent of same-direction movement. A stored signal may be computed by a response policy, so even a positive result would not identify private belief or a causal reward effect.

## Peer exchange and recovery

Feedback_geometry noted that the sign tied to the original paddle differs from the sign measured after the first movement. Use the original sign for geometric nuisance controls; reproject the Bayesian state on the actual current paddle for predicting subsequent behavior. I suggested retaining actual intervening actions and warned a categorical direction readout may overlook amplitude differences. Positive and null synthetic interventions will use the same observed feature histories with simulated responses to check conditional readout recovery. These simulations condition on real design matrices and do not constitute closed-loop recovery. Verify state sensitivities against independently finite-differenced filters. No transfer scores may be used to retune this primary.

A second candidate, if available and feasible, can be selected only by the lead from discovery-cohort primary evidence with multiplicity accounted for. Its identity, transfer observer and contrast must be locked before examining that candidate's change-point scores.

The lead froze the secondary selection rule before inspecting transfer scores. Among nine RW primaries choose the most significant positive Holm-adjusted p<.05 result that beats an explicit action-only rival. If none qualifies there is no adaptive candidate. This rule is separate from the prechosen threshold test above.

## Results of the prespecified cross-cohort test

The two subject rosters have zero shared pseudonymous IDs. Every participant completed 15 blocks of 100 trials. In all 900 blocks, 110 starting points plus points inferred from the circular catch geometry exactly recovered the recorded block score. The transfer data are experiment 1, where the source mean occasionally jumps. Training favored the 0.7/1/1.4 observation-noise scales in 93/21/36 of 150 random-walk fits and 85/40/25 change-point fits.

| Environment | Test responses | Rival loss | Stored-term loss | Paired gain per response (95% CI) | Better | Two-sided p |
|---|---:|---:|---:|---:|---:|---:|
| Random walk | 44,550 | .4920652 | .4921286 | −.0000635 (−.0001444, .0000175) | 9/30 | .120 |
| Change point | 44,550 | .4534285 | .4534708 | −.0000423 (−.0001098, .0000251) | 15/30 | .209 |

The extra stored feedback term failed both prediction tests. Its signed coefficient averaged −.077 (95% CI −.257, .104) across the 30 random-walk participant means and +.268 (.075, .461) across the 30 change-point means. The positive coefficient in the transfer cohort did not improve held-out predictions. Each individual’s five training fits overlap. The inference above weights participants equally.

| Diagnostic subgroup | RW responses | RW gain (95% CI) | CP responses | CP gain (95% CI) |
|---|---:|---:|---:|---:|
| Moves with known direction | 31,075 | −.000081 (−.000197, .000035) | 19,621 | −.000060 (−.000189, .000069) |
| Previous beam within 10% of half-width from edge | 3,330 | −.000480 (−.001132, .000171) | 2,349 | −.000141 (−.000728, .000446) |
| Same near-edge subset, current error opposes previous | 1,335 | −.000665 (−.001451, .000121) | 1,070 | −.000728 (−.001338, −.000118) |

The last transfer subset favors the rival; these subgroup intervals are descriptive. Location signs discard movement amplitude and the shared move probability cancels from every score difference. Qualitatively similar conditional direction results therefore do not test persistence in the size of the movement or in subsequent width choices.

With conditional responses simulated on real participant designs, a planted +4 slope returned +.695 (.470, .920) in RW and +.946 (.581, 1.312) in CP. Held-out gain was .000067 (−.000006, .000141) for RW and .000381 (.000067, .000695) for CP. With a zero planted slope the fitted group means were .019 and −.005. The single seeded recovery experiment establishes sign sensitivity and substantial shrinkage, and gives limited grounds to exclude modest effects. It held actual action and feature histories fixed and used the unit observation-noise scale. The +4 setting is a readout slope on the first-order posterior predictor.

An independent dense-state filter with finite differences reproduced the posterior and both derivative readouts on two complete blocks per environment with maximum discrepancy under 2×10⁻⁹ degrees. A different optimizer reproduced held-out predictions for one complete subject-fold per cohort within 5×10⁻⁷ nats. Earlier model predictions were invariant to changing future input. The implementation checks all fold-trained penalized gradients, all person means, held-out array dimensions, and block reset. The code, per-person results, fold coefficients, held-out log scores, and diagnostic outputs are in [the replication directory](../bayes/test_models/belief_round/replication).

## Discovery-selected follow-up

The minimum Holm-adjusted p among the nine discovery primaries was .113365. No candidate met the frozen .05 rule, so no adaptively selected test was run in the change-point cohort. The prechosen threshold test above was evaluated independently of this selection.
