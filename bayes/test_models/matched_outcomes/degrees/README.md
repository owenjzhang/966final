# How much farther does the paddle move after a near miss?

The random-walk cohort moved an estimated 2.2° less toward the original beam on the first response after a near miss than after a near catch. The change-point cohort moved an estimated 1.3° more. Both intervals include shifts in either direction. At the second response, the estimated differences were −5.3° and +5.0°, again with intervals spanning zero. These data give little precision about whether feedback shifts subsequent paddle locations by a few degrees. [Frozen analysis design](DESIGN.md)

| Outcome, in degrees | Random walk, raw | Random walk, adjusted | Change point, raw | Change point, adjusted |
|---|---:|---:|---:|---:|
| First paddle relative to original paddle | +2.35 [−2.37, +7.03] | −2.17 [−12.45, +9.13] | +5.19 [+2.11, +8.35] | +1.30 [−7.16, +8.95] |
| Second paddle relative to original paddle | +4.43 [−0.11, +8.49] | −5.26 [−14.63, +4.17] | +3.74 [−4.64, +8.94] | +5.00 [−5.43, +17.99] |
| Second step alone, from first paddle to second | +2.91 [−1.07, +7.85] | −4.78 [−18.29, +5.94] | −1.45 [−12.54, +5.31] | +1.00 [−10.33, +13.55] |

Each cell gives the miss-minus-catch difference and its pointwise 95% interval. Positive values indicate farther movement along the original direction from paddle to beam. The first response follows the original beam. By the second response participants have seen one additional beam. That additional beam is identical within each pair, although participants can place different first paddles and receive different intervening feedback. People who stay contribute zero movement.

## Which observations are comparable?

Each pair saw the same 100 beams in the same order and placed the same width of paddle on the same side of the trial's beam. The original beam fell strictly inside one participant's edge and strictly outside the other's, each by at most 5°. Both next paddles had to occur in that block. The 60° and 120° paddles have edges 30° and 60° from their centers. Block number can differ within pairs.

| Within 5° of the edge | Random walk | Change point |
|---|---:|---:|
| Miss–catch pairs | 664 | 623 |
| Distinct sequence/trial/width/side combinations | 432 | 322 |
| Distinct sequence/trial combinations | 432 | 322 |
| Distinct participant/block/trial records | 1,070 | 899 |
| Matched trajectories out of 100 in the cohort | 86 | 79 |
| Participants represented in both roles | 30 | 30 |
| Pairs using narrow / wide paddle | 562 / 102 | 556 / 67 |
| Most pairs from a single exact combination | 8 | 10 |
| Average original separation of the two paddle centers | 4.82° | 4.84° |

A raw difference can arise even when both people aim for exactly the same point. The person who missed started farther from the beam and has farther to move. Write *a* for the original miss's distance outside its edge and *b* for the original catch's distance inside. We verified pair by pair that the signed separation of their starting centers equals *a + b*. The adjusted analysis regresses their movement difference on an intercept, *a*, and *b*. The intercept compares starting centers in the limit as both distances approach zero. Separate coefficients let movement vary continuously with distance at different rates on either side. Each exact combination receives total weight one, split equally among its eligible pairs. This targets an average over sampled combinations where both outcomes were observed.

Estimation assumes that a linear slope on each side describes the local relation well enough to extrapolate to the edge. It also assumes that unmeasured differences between the two groups of paddles vary smoothly through the edge if the jump is to be interpreted as feedback-related. Matching the beam histories does not establish that assumption. People chose their original paddles and widths, may have different beliefs or earlier feedback, and saw the catch and score consequences together. A movement difference alone cannot separate learning from an immediate response choice.

## How sensitive is the estimate?

| Specification | RW first | RW second | CP first | CP second |
|---|---:|---:|---:|---:|
| 5°, primary | −2.17 | −5.26 | +1.30 | +5.00 |
| 5°, equal weight per pair | −3.79 | −6.39 | +1.39 | +5.58 |
| 5°, common slope through the edge | −2.19 | −5.29 | +1.21 | +4.69 |
| 5°, participant fixed effects | −1.99 | −4.96 | +1.36 | +7.11 |
| 3°, separate slopes | −2.71 | −3.71 | +2.87 | +2.62 |
| 8°, separate slopes | −1.61 | −1.63 | +0.55 | +0.89 |

All entries are adjusted degrees. Every pointwise 95% interval in this table includes zero. At 3° there are 274 RW pairs across 206 sequence-trials and 237 CP pairs across 156. At 8° there are 1,571 RW pairs across 885 sequence-trials and 1,368 CP pairs across 591. At 5°, giving every sequence/trial equal weight yields exactly the primary result because each eligible sequence/trial contains only one matched width/side combination. The participant sensitivity adds a person-specific tendency to move toward the beam, differenced between the two people in each pair. [All intervals and fit coefficients](results.json)

**Overshoot and circular geometry.** The original beam defines the positive direction for both responses. An overshoot counts as movement in that direction. At the first and second paddles, respectively, 76 and 218 of 1,070 unique random-walk records passed the original beam in the positive direction. The corresponding change-point counts were 13 and 57 of 899. An additional post-fit check used the actual reduction in shortest distance to the beam, which gives smaller credit once the paddle passes it. At the first and second responses the adjusted effects were −1.31° [−8.90, +6.72] and −3.15° [−11.24, +5.57] for RW, and +2.38° [−4.98, +9.24] and +4.73° [−4.98, +15.96] for CP.

Across all three displacements there were no ambiguous 180° turns. For the first, cumulative second, and second-step displacements, the counts over 150° were 0, 0 and 1 in RW, and 0, 6 and 5 in CP. One RW record and two CP records crossed the angular branch cut between displacements, affecting one RW pair and three CP pairs. This makes the actual second step differ by a full turn from the arithmetic change in signed cumulative displacement for those records. The adjusted arithmetic changes were −3.09° [−14.33, +8.10] and +3.71° [−7.61, +21.35] respectively. The reported second-step estimates above use the actual shortest step.

## Uncertainty and checks

The 6,000 bootstrap draws per cohort resample all 30 participants and all 100 observed trajectories with replacement, independently. The same person's resampling count applies in either role. Each pair's original analysis weight is multiplied by the resampling counts of both participants and the full trajectory. All times from each trajectory share the same count. The analysis refits the slopes and intercept in each draw and takes percentile intervals. These intervals allow reuse of people and outcomes, and can be conservative where few matched pairs survive the draw. They apply individually to the reported contrasts.

On the observed matching geometry, synthetic data with arbitrary matched-stratum intercepts recovered planted zero and 4.5° jumps and unequal slopes to numerical precision. In 1,000 simulations with independent noise drawn at the participant, trajectory-by-outcome and participant-action level, the mean recovered 4.5° jump was 4.45° in RW and 4.55° in CP. A planted zero gave −0.05° and +0.05°. These simulations check estimation under the imposed local model. We also independently refitted ten bootstrap draws for every specification via direct weighted least squares, verified counts and physical starting gaps, and reproduced every block's recorded points from hit geometry.

Run `python3 -B analyze.py` in this directory. It reads the original JSON from both cohorts, calls the existing core circular difference, and regenerates every result. The exported tables include every ≤8° pair, the complete-beam SHA-256 identifier, both anonymized participant IDs, zero-based block/trial indices, widths, oriented movements, and original and later paddle angles. Filter to miss margin ≤5° and catch margin ≥−5° to reproduce the primary sample. [Analysis code](analyze.py) · [Random-walk pairs](random-walk-env-pairs.csv.gz) · [Change-point pairs](change-point-env-pairs.csv.gz)
