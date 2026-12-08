# How did each participant weight the next beam?

Each participant has their own overshoot curve and undershoot curve. At 15° beyond the catch boundary the median fitted power on the next beam was **1.42 after overshooting and 1.15 after undershooting**. Eighteen of 30 people had the higher fitted weight after overshooting at that distance. Only nine had an overshoot weight above 1 and an undershoot weight below 1. Results depend on the distance and on how many qualifying misses the person made. [Individual estimates and power at four distances](participant_estimates.csv) · [Per-person uncertainty](participant_uncertainty.csv) · [All 150 held-out fold fits](fold_parameters.csv)

**Four separate parameters did not improve prediction on held-out blocks.** Against each person’s own constant overshoot and undershoot weights, the individual size curves gained +0.00017 nats per next location (95% participant-paired interval −0.00094 to +0.00129). Against each person's own size curve shared across outcomes they lost 0.00112 nats [−0.00195, −0.00029]. The independently fitted shapes describe substantial between-person variation, much of it uncertain.

![Overshoot and undershoot curves for 30 participants](participant_curves.png)

Teal is the overshoot curve. Orange is the undershoot curve. The two counts above each panel are the numbers of overshoot and undershoot cues with a scored successor. The dotted line is ordinary weighting at 1. Shading gives approximate pointwise 2.5th–97.5th block-resampling percentiles on a bounded search. The y-axis is logarithmic; the same range applies to all panels. The full IDs appear in the CSV.

## The two curves

The cue is a miss on trial t. A person moved from their earlier paddle position in the direction of the newly revealed beam, either past it (overshoot) or short of it (undershoot). Let m be the number of degrees by which that beam cleared the edge of the paddle chosen on trial t, and f=m/(m+30). At the *next* beam, the observer multiplies the ordinary log likelihood by the power below and stores the resulting posterior for later trials.

- Overshoot weight is **A₀ × exp(a f)**.
- Undershoot weight is **B₀ × exp(b f)**.
- Other earlier outcomes use a weight of **1**.

All four numbers are fitted independently for each person. A₀ and B₀ give the weights at a just-missed edge. Positive a or b means that weight grows as the gap increases. A power of one leaves evidence unchanged; two doubles the log-likelihood contribution. No sign, class ordering or reciprocal relation is imposed. A₀ and B₀ are positive because they are likelihood powers; their natural logarithms and both slopes are estimated continuously. The evidence-bearing beam is independent of the earlier beam that identifies the miss, conditional on the evolving source. The original 15° drift, participant-specific training-fold sensory SD and original motor parameters remain fixed.

| Across 30 separately fitted participants | Median | Middle half |
|---|---:|---:|
| A₀, overshoot at the edge | 0.97 | 0.52–1.83 |
| a, overshoot log slope | +1.10 | −2.22 to +2.42 |
| B₀, undershoot at the edge | 1.24 | 0.85–1.84 |
| b, undershoot log slope | −0.47 | −1.32 to +1.03 |

These are separate column summaries. They should not be combined to recreate a single participant's fitted equations. At 0°, 15°, 30° and 60°, the median individual overshoot powers were 0.97, 1.42, 1.73 and 1.91. Median individual undershoot powers were 1.24, 1.15, 1.04 and 0.98. Nineteen overshoot curves and thirteen undershoot curves increased with distance.

## Comparison on new blocks

| Individually estimated model | Held-out loss | Gain of four-parameter model [participant 95% CI] |
|---|---:|---:|
| Four separate intercepts/slopes | 3.486609 | Reference |
| Two separate constant powers | 3.486781 | +0.000173 [−0.000943, +0.001288] |
| One common size curve for both outcomes | 3.485491 | −0.001117 [−0.001947, −0.000288] |
| Ordinary power of one | 3.485384 | −0.001225 [−0.002961, +0.000511] |

Each test block is predicted by four numbers fitted using only that person’s own 12 training blocks in the corresponding fold. All 44,550 responses remain in the score, including cases where only a previously stored effect could change a prediction. The two separate constant powers ignore distance; the common size curve ignores the sign of the previous miss. Both simpler models were refitted for every person and every split. The published individual descriptive numbers below use all 15 blocks, with that block’s out-of-fold sensory and motor estimates. They were never used to select the held-out prediction.

## Individual estimates

The ID suffixes below uniquely identify the rows in the complete participant table. The two counts are over/undershoots with a scored next-beam response. A dagger indicates that at least one fitted endpoint power reached the numerical envelope.

| Participant | Over / under | A₀ | a | B₀ | b |
|---|---:|---:|---:|---:|---:|
| 01 · …8d4b6a | 8 / 102 | 1.264 | +1.431 | 1.898 | -2.077 |
| 02 · …5be460 | 35 / 124 | 0.379 | +1.751 | 2.144 | +1.106 |
| 03 · …6e3d52 | 56 / 122 | 0.814 | +2.973 | 0.568 | -0.501 |
| 04 · …d7a47c | 26 / 42 | 0.963 | -0.507 | 1.171 | +1.265 |
| 05 · …624ad9 | 15 / 157 | 1.628 | -2.467 | 0.352 | +3.180 |
| 06 · …367dd4 | 4 / 127 | 14.024 | -5.360 | 2.037 | -0.932 |
| 07 · …d9c24a | 3 / 64 | 0.067 | +0.030 | 1.805 | -1.575 |
| 08 · …a00fb4 † | 12 / 63 | 0.065 | -0.032 | 1.628 | -3.189 |
| 09 · …6ae106 † | 49 / 75 | 13.866 | -5.402 | 1.853 | -1.083 |
| 10 · …b4e79d | 7 / 68 | 1.890 | +2.134 | 2.217 | -1.916 |
| 11 · …be3ae1 | 6 / 60 | 15.948 | -5.500 | 1.448 | -1.467 |
| 12 · …869426 | 16 / 117 | 0.971 | +0.603 | 1.137 | +0.347 |
| 13 · …4f5e24 | 3 / 77 | 0.881 | +1.414 | 1.102 | +0.796 |
| 14 · …a4e76d | 28 / 115 | 1.090 | +0.778 | 3.978 | -1.295 |
| 15 · …4f9662 † | 9 / 113 | 16.000 | -3.569 | 1.627 | -1.528 |
| 16 · …236164 | 20 / 130 | 0.363 | +3.745 | 1.240 | -1.323 |
| 17 · …42ca6b † | 7 / 127 | 1.663 | +2.264 | 1.117 | -0.433 |
| 18 · …5ae671 | 6 / 91 | 0.937 | +1.271 | 1.243 | -0.504 |
| 19 · …b1f81c † | 10 / 95 | 0.132 | +4.799 | 1.019 | +0.540 |
| 20 · …8ef46e | 34 / 82 | 1.398 | -1.479 | 0.663 | +1.719 |
| 21 · …402ef8 † | 41 / 48 | 0.762 | +3.045 | 16.000 | +0.000 |
| 22 · …4799cc | 19 / 58 | 0.563 | +1.739 | 0.656 | -0.704 |
| 23 · …990859 | 7 / 47 | 0.552 | +3.365 | 0.345 | +3.833 |
| 24 · …5e029e | 37 / 46 | 0.490 | +2.473 | 1.280 | +2.371 |
| 25 · …f2ab2d | 17 / 115 | 15.723 | -3.106 | 0.842 | +0.350 |
| 26 · …d2193f | 78 / 181 | 13.034 | -3.987 | 0.498 | +0.497 |
| 27 · …de3af3 † | 96 / 116 | 0.508 | +2.607 | 4.829 | -4.347 |
| 28 · …5c45d0 | 90 / 158 | 1.208 | +0.937 | 0.872 | +1.813 |
| 29 · …c6dbf9 | 9 / 74 | 0.318 | +3.804 | 1.355 | -0.639 |
| 30 · …570bc1 | 2 / 63 | 11.302 | -4.997 | 0.379 | +3.739 |

## How well were individuals identified?

Overshoot counts ranged from two to 96 per participant (median 15.5). Undershoot counts ranged from 42 to 181 (median 93). Sixty-seven of 150 training folds had fewer than ten overshoots. One had none, so its prediction used ordinary weighting for an unobserved overshoot. Three more contained only one distinct overshoot severity. In those folds the one identifiable overshoot power was retained at all distances. These conventions change no training likelihood and avoid arbitrary extrapolation to a person's held-out blocks.

In the descriptive fits seven people hit the broad numerical endpoint envelope. We fit the log power at zero distance and at the asymptote directly between −log(16) and +log(16) independently for each class. In particular an estimate of 16 records a limit of the search. Several extreme intercepts have slopes of the opposite sign; much less extreme powers can fit the observed distance range. At the natural median 15° gap the magnitudes of the two powers are more directly informed than their asymptotes.

The uncertainty table resamples all 15 **blocks within each person** 1,000 times and holds that person's block-specific observer and motor nuisance fits fixed. For each person, continuous full-data and cross-validation fits, an endpoint grid refined around their optimum, and joint candidates selected from preliminary class-specific bootstrap profiles produce 470–1,168 candidate curves. Every joint candidate's normalized circular likelihood is evaluated exactly for each block before its bootstrap likelihood is computed. Choosing from that finite library approximates continuous reoptimization. Local continuous rechecks on three resamples per person improved the median summed log likelihood by 0.094 nats, 90th percentile 0.323, maximum 2.82. These approximate, bounded percentile ranges are most informative as a measure of instability; their nominal coverage is not calibrated. Complete coefficient uncertainty is conditional on the chosen sensory/motor model and its fitted nuisance values.

Twenty-eight of 30 per-person block-resampling intervals spanned zero for the overshoot slope, and 28 spanned zero for the undershoot slope. At 15° the intervals included a power of 1 for 28 overshoot curves and 24 undershoot curves. For the median person, 56% of resampled curves touched at least one bound. All estimates and per-class counts stay available even for weakly identified participants.

## Reproduction

From this directory run `python3 -B fit.py`, `python3 -B polish.py`, `python3 -B uncertainty.py` and `python3 -B plot.py`. A fresh run uses smooth multistart initialization, exact local search and a separate dispersed-start audit. The audit scores 32 quasi-random points across the envelope and 32 near the initial estimate, then optimizes from two separated starts. Across 150 training folds its median improvement was 0.0015 summed nats, maximum 0.0434. The best size model always scored at least as well on training data as the nested fits. Local optima and the model’s 0.1° utility grid limit optimization precision.

Run `python3 -B ../verify.py` after fitting. It reconstructs sign, miss distance and the weights from raw beam/paddle histories and the reported equations, then independently scores all 44,550 test locations under each arm with the original core. The maximum discrepancy was 1.3 × 10⁻¹² nats. [Verification](checks.json) · [Block-resampling diagnostics](uncertainty.json) · [Trial scores](heldout.npz) · [Complete fit records](results.json)
