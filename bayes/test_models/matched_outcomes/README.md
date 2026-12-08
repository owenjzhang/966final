# Does a near miss give the same beam more influence?

Two people saw the same sequence of beams and selected the same paddle width. Their paddles were slightly apart, so the next beam fell just inside one edge and just outside the other. We asked whether the participant who missed moved farther toward that beam, both immediately and after one more identical beam. **Across two cohorts, the adjusted estimates gave no consistent evidence of extra movement following a near miss. Giving the missed beam extra influence in the subsequent Bayesian update also yielded no held-out predictive gain.** The movement intervals are wide enough to include meaningful effects. [Original proposal](../../../proposal/proposal.tex) · [Study design](DESIGN.md)

## What the paddles actually did

We matched distinct participants on the complete 100-beam trajectory, trial number, paddle width and side of the paddle. We retained pairs that fell on opposite sides of the chosen edge, both within 5°, with two subsequent paddle locations recorded. The random-walk cohort contributed 664 pairs across 432 distinct sequence–trial combinations and 86 trajectories. The change-point cohort contributed 623 pairs across 322 combinations and 79 trajectories. All 30 participants in each cohort appeared in both roles. These are reused observations. Each matched combination received equal weight and uncertainty reflects repeated participants and trajectories.

| Extra movement toward the original beam after a miss, in degrees | Random walk | Change point |
|---|---:|---:|
| Next paddle, raw difference | +2.35 [−2.37, +7.03] | +5.19 [+2.11, +8.35] |
| Next paddle, estimated difference at the edge | −2.17 [−12.45, +9.13] | +1.30 [−7.16, +8.95] |
| One additional beam later, raw difference | +4.43 [−0.11, +8.49] | +3.74 [−4.64, +8.94] |
| One additional beam later, estimated difference at the edge | −5.26 [−14.63, +4.17] | +5.00 [−5.43, +17.99] |

Positive values mean the participant who missed moved farther in the original beam’s direction. Both rows at the later time measure displacement from the original paddle. The average initial paddle separation was 4.82° in random walk and 4.84° in change point. Since the participants who missed started farther from the beam, they could move farther even if both participants used the same fractional correction. The local linear estimate compares outcomes where the two starting distances converge, allowing the relationship with distance to differ on either side. Extrapolating to this limit costs precision. Brackets are pointwise 95% intervals from 6,000 crossed bootstrap resamples. [Movement analysis and robustness checks](degrees/README.md)

![Raw and edge-adjusted differences in movement, with crossed 95% bootstrap intervals](matched_movement.png)

## Does an effect persist in belief after the first movement?

Both location models saw the current paddle, including the first corrective movement, and allowed the immediate movement to respond to catch or miss. The motor-history model also allowed earlier movements and earlier outcome-related corrections to influence the next action. The augmented model could additionally carry the focal beam’s altered evidence weight through the Bayesian update on the next beam, shifting the predicted landing location. Both models shared the same probability of staying put. This particular test therefore has sensitivity to later movement extent and direction; an effect confined to staying would require a different contrast. All occurrences of a given stimulus sequence stayed together in one of five folds, including both people in each test pair.

| Loss predicting the paddle after one more beam | Motor history | Motor history plus stored evidence | Gain from stored evidence [95% interval] |
|---|---:|---:|---:|
| Random walk | 3.06161 | 3.06168 | −0.00007 [−0.00255, +0.00234] |
| Change point | 2.28856 | 2.29026 | −0.00170 [−0.01496, +0.00472] |

The two fitted models’ predicted movement centers differed by an average absolute 0.08° in random walk and 0.17° in change point. The motor-history predictors could reproduce 89% and 71%, respectively, of the held-out variance of the stored-evidence predictor. Increasing both assumed beam-noise SDs by 40% still gave no gain for stored evidence in either cohort. In 120 simulations per cohort that planted the proposed extra weight at unit strength, the augmented model improved held-out prediction in 106 random-walk and 99 change-point simulations. Weaker effects remain harder to detect. The scores use probability mass for a stationary paddle and circular density per degree for a move. They apply to the matched second responses and have a different reference measure from the project's all-trial A2 scores. The intervals in the table resample both matched people and whole trajectories, conditional on the fitted forecasts. The model report also gives intervals conditional on partner selection. [Model, simulations and verification](models/README.md)

## What the experiment identifies

The participant who missed lost 10 points. A matched catch earned either 10 points with the narrow paddle or 5 with the wide paddle. The analysis holds the external observations and width identical within each pair. People chose their own starting positions and may have held different beliefs about the very same beams. Points and visible catch feedback also changed together. The comparison therefore concerns a discontinuity in observed behavior at the catch boundary. It cannot separately identify the causal effect of payment or rule out gradual effects of miss distance or individual differences in learning.

Two additional checks used the same matching and continuous margin adjustment. At an edge where payoff was unchanged (the *unchosen* width’s edge), neither cohort showed a clear discontinuity. The point estimates for the next paddle were −4.52° [−23.51°, +8.86°] and +5.26° [−9.62°, +20.71°] in random walk and change point respectively. Movement into the original paddle position, which occurred before catch feedback, likewise showed no clear discontinuity. These checks have limited precision. Independent reconstruction reproduced the primary degree estimates to within 10⁻¹¹ degrees and recovered all 900 recorded block scores directly from the beam and paddle geometry. [Independent checks](checks.json)

The proposal and hypotheses were developed on previously explored data. Matching rules and outcome definitions for this comparison were documented before calculating these estimates. The two cohorts contain different participants and different source dynamics, so we report them separately.

## Reproduction

From this directory, run `python3 -B degrees/analyze.py` and `python3 -B checks.py` for the behavioral estimates. Run `python3 -B plot.py` to render the figure from the saved estimates. See the model report for its fitting, recovery and verification commands. The compressed matched-pair tables and per-response held-out forecasts are in the respective study folders.
