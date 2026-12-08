# Same beam history, different outcomes at the paddle edge

Two participants could see exactly the same sequence of beams and put the same-width paddle in nearly the same place, yet one would catch a beam the other just missed. After they saw one more identical beam, did the person who missed aim farther in the direction of the original beam? The estimated difference was **−2.12 projected degrees in the random-walk cohort** (95% interval −7.51 to +3.05) and **+1.70 in the change-point cohort** (−3.18 to +7.14). The signs differed. These matched trials give no reproducible directional effect and leave room for shifts of several degrees.

The comparison assumes no rule for computing surprise or integrating past beams. Exact beam histories can remove differences in the stream of public evidence. The people who place their paddles on opposite sides of the threshold can still have different private information, beliefs and action histories.

| Miss minus catch | Random walk [95% interval] | Change point [95% interval] |
|---|---:|---:|
| **Second report, primary** | **−2.12 [−7.51, +3.05]** | **+1.70 [−3.18, +7.14]** |
| First report after original beam | −1.63 [−6.83, +3.72] | +1.84 [−3.40, +6.23] |
| Second report after adjusting for first report and width | −1.53 [−6.64, +2.98] | +1.05 [−3.24, +6.52] |
| Preceding paddle, before original outcome | −0.93 [−5.84, +4.01] | −0.14 [−4.26, +4.08] |
| Preceding signed paddle movement | +1.23 [−4.56, +6.86] | +0.72 [−4.13, +5.87] |
| Second report with maximum center separation tightened to 5° | −1.40 [−15.04, +9.08] | +3.73 [−6.09, +12.62] |
| Second report at a false edge 15° inside the real edge, both actual catches | +1.10 [−3.22, +5.01] | −0.66 [−2.89, +1.77] |
| Second report at a false edge 15° outside the real edge, both actual misses | −0.79 [−11.58, +9.44] | −0.36 [−11.02, +11.46] |

The signed response is the sine of the angular difference between the report and the original beam, oriented in the direction from the original paddle to that beam and multiplied by 180/π. A one-degree displacement near the beam is approximately one unit. The bounded projection avoids discontinuities around the back of the circle. The preceding movement diagnostic projects the previous displacement onto the same signed direction. The primary allows an effect of the original feedback to pass through the first action. Adjusting for that intervening report and width addresses residual persistence and may remove a real pathway. The first two rows estimate each horizon separately. Differences across horizons do not establish decay.

## How many comparisons were possible?

A pair must come from different people at the same time point of the identical 100-beam sequence. Both must use the same width and lie on the same side of the original beam. One must just catch and the other just miss. Their center locations must be within 10° of one another in the primary analysis. That last rule sets a *combined* distance budget for the two positions to the edge. No match depends on which action either person takes next. Identical sequences also guarantee that the next beam is the same. All 30 people in each cohort contributed eligible pairs.

| Support | Random walk | Change point |
|---|---:|---:|
| Eligible person-trials, with one earlier and two later reports available | 43,650 | 43,650 |
| Person-trials within 10° of their paddle edge | 9,028 | 7,138 |
| Cross-person pairs sharing the history and trial | 94,381 | 95,933 |
| Pairs also sharing paddle width and side | 41,227 | 53,351 |
| **Opposite outcomes and centers within 10°** | **1,266** | **1,153** |
| Distinct matched person-trials | 1,959 | 1,584 |
| Supported sequence × trial × width × side combinations | 746 | 532 |
| Distinct sequences among the 100 in the bank | 93 | 84 |
| Narrow / wide pairs | 1,071 / 195 | 1,012 / 141 |
| Mean center separation across equally weighted combinations | 6.62° | 6.62° |
| Smallest observed center separation | 0.30° | 0.66° |
| Pairs remaining with centers within 5° | 373 | 346 |

Several pairs can reuse one participant's particular report. The 1,266 and 1,153 dyads are not independent experiments. The three matching conditions and narrow separation leave 4.5% of eligible person-trials represented in the random-walk cohort and 3.6% in the change-point cohort. Most supported pairs involve the narrow paddle. A stricter band gives far less precision.

## Estimating the jump

Within each supported sequence × trial × width × side combination, form the miss-minus-catch difference in reported position. Each combination receives the same overall weight and splits that weight equally among its eligible pairs. The regression intercept extrapolates to two reports at the same edge position. The covariates are each person’s distance on their own side of the edge and a difference of participant fixed effects. Thus each side may have its own smooth linear trend in position and each participant their own mean signed reporting tendency. The unadjusted paired mean differences were −0.96 and +0.04 projected degrees for the second report. The jump uses more extrapolation: its signed linear weights correspond to approximately 111 and 89 equally weighted independent pairs by the inverse sum of squared weights, before any clustering adjustments. Leaving one participant out at a time gave second-report point estimates from −2.81 to −1.62 in random walk and +0.49 to +2.44 in change point. Omitting one bank sequence at a time gave −2.61 to −1.47 and +1.13 to +2.18.

Intervals are 2.5th–97.5th percentiles over 2,500 crossed bootstrap draws. Each draw resamples the 30 participants and 100 bank sequences independently within cohort. A pair's multiplicity includes both participants' sampled counts; within each retained cell the pair weights are renormalized, and the cell's total weight reflects its sequence count. All 2,500 draws yielded an estimable intercept in every fit. These are sampling intervals assuming exchangeable clusters and the stated local smooth trends. Assignment to a catch was not randomized. A label permutation across people would bypass the deterministic relation between the paddle position and the observed outcome.

Matching the complete beam history rules out a between-person difference in the *presented beams*. It does not equate attention, earlier paddles and outcomes, private expectations, or how carefully each person encodes the current beam. The pre-action checks have wide intervals. They cannot guarantee continuity of unobserved participant states at the threshold. On a catch, the paddle glows. On a miss, the ring highlights. The numerical point change is presented at the same time. A sharply different report could therefore arise from visual reliability, a reward response, or motor policy. The comparison estimates an observable jump under these constraints. It cannot certify a particular internal learning process. [Experiment display code](../../../../../../codex/infer-pred-download/source/tasks/userInterface.js)

## Reproduction and checks

Use `python3 -B evaluate.py` and `python3 -B verify.py` in this directory. The latter script checks every matched pair's complete observation vector, chosen side, width, angular separation, actual recorded outcome classification and readout against the project data. It independently reproduces every unconditional reported intercept and recovers a 4-unit injected discontinuity in the presence of fixed participant differences and distinct nuisance slopes.

`results.json` holds each cohort's four bandwidth / cutoff fits, paired estimates, bootstrap intervals, unadjusted contrasts, leave-one-cluster ranges and overlap counts. The eight NPZ files carry the contributing participant IDs (indexed into the subject array), sequence signatures and trial numbers, both block numbers, distances, signs, outcomes and intercept weights. `checks.json` records independent replay. The design and the sensory-feedback challenge were recorded in [the project thread](../../../../comms/same_beams.md).
