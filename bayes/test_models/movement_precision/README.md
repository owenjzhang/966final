# Larger intended adjustments predict less precise paddle reports

With the authors’ Bayesian aim and original move gate, allowing movement scatter to grow with intended adjustment improved held-out prediction for **all 30 participants** even after fitting a separate broad-error component. That comparison gained **0.0604 nats per next paddle location** (paired SE 0.0052, 95% CI 0.0499–0.0710). The greatest gain came on trials calling for an adjustment of at least 30°.

This is a response-level finding. The study records paddle endpoints. Variation in the participant’s intended aim, partial adjustments toward the model’s aim, or motor variability can all produce distance-dependent endpoint scatter. The results do not identify which source produced it or establish a change in belief updating. The existing [response-landing analysis](../../models/response_landing/OBSERVATIONS.md) reported a related effect with a different move gate and a power law. This analysis asks whether the effect survives the authors’ original gate, a variance law with a finite floor, and a direct control for occasional broad errors in the same dataset.

## The comparison

After observing beam t, the authors’ constant-noise learner provides the reward-maximizing paddle location for t+1. Let A be the shortest angular distance from the current paddle to that ideal. A is available before observing the next paddle. The chance of moving uses the authors’ original beam-to-current-paddle distance, response threshold and stay lapse. When the observer stays, the density is the original von Mises centered on the old paddle with concentration 3,283. Every scored trial contributes to the full mixture likelihood, including stays.

Conditional on moving, the main von Mises distribution centers on the Bayesian ideal and has circular SD √(s₀² + k²A²), in degrees. Setting k to zero gives constant scatter. The two-width arms give a fitted fraction of moves a broader SD equal to R times the main SD, with the same ideal and the same distance law. Both distributions are normalized around the entire circle with density per degree. The baseline learner assumes drift SD 15° and learns neither noise nor volatility switches.

Thirty participants each supplied 15 blocks of 100 trials. Fold f held out blocks f, f+5 and f+10. All models scored the same 44,550 within-block next locations. Each participant has the same weight. Positive gains below mean lower mean held-out negative log density. The comparison, amplitude bands and trial reassignment were specified in [DESIGN.md](DESIGN.md) before fitting these variants.

| Model | Parameters per training fold | Held-out loss |
|---|---:|---:|
| Authors’ constant scatter | 4 | 3.485384 |
| Amplitude-dependent scatter | 5 | 3.416312 |
| Constant two-width mixture | 6 | 3.440522 |
| Amplitude-dependent two-width mixture | 7 | **3.380084** |

The four authors’ parameters are the learner’s observation SD, the move gate’s response threshold and stay lapse, and the ordinary movement SD. The amplitude slope adds one. The mixture share and width ratio add two.

| Paired improvement | Gain (nats/response) | Paired SE | 95% t interval | Participants better |
|---|---:|---:|---:|---:|
| Add amplitude dependence to two widths (primary) | 0.06044 | 0.00517 | 0.04985–0.07102 | 30/30 |
| Add amplitude dependence to one width | 0.06907 | 0.00832 | 0.05206–0.08609 | 29/30 |
| Add broad errors to constant scatter | 0.04486 | 0.00571 | 0.03318–0.05654 | 29/30 |
| Add broad errors to amplitude-dependent scatter | 0.03623 | 0.00852 | 0.01880–0.05365 | 26/30 |
| Add both to the authors’ model | 0.10530 | 0.00847 | 0.08799–0.12261 | 30/30 |

## Does the predicted width belong to this particular trial?

In the fitted two-width signal model, reassigning intended amplitudes within each held-out block preserves their exact distribution while changing which trial receives which widths. We rotated the amplitude sequence by 33 and 66 trials and averaged the two log scores. The target, observed endpoint, stay density, move gate, and fitted parameters for each trial stayed fixed. Correct assignment improved the log score over reassignment by **0.16211 ± 0.01310 nats/response**, 95% CI 0.13531–0.18890, for 30/30 participants. This is a diagnostic on the fitted model. It breaks associations with any other variable correlated with intended displacement.

| Intended displacement | Held-out responses | Median fitted main SD | Gain over constant mixture, participant mean ± SE |
|---|---:|---:|---:|
| Under 10° | 16,061 | 6.60° | 0.03250 ± 0.00683 |
| 10° to under 30° | 19,325 | 9.44° | 0.03410 ± 0.00375 |
| 30° through 180° | 9,164 | 17.42° | 0.18459 ± 0.02185 |

The archived baseline’s training-fitted ideal determines bin membership for all arms. The width column describes fitted main-component circular SDs pooled over held-out trials, not an empirical residual SD. Conditional score gains compare predictions on the same held-out responses and average within participants first. In the two-width amplitude model the median slope across 150 training fits was 0.344 and the median floor SD was 6.42°. Ten of those folds reached the upper slope bound of 0.5, as did 25 single-width folds. The bounds can limit estimates for the steepest participants. Five two-width signal fits estimated zero broad share.

## Fitting and checks

The authors’ archived participant/fold parameters supplied the exact constant-scatter fits. Each alternative retained the nested training solutions as candidates, searched the learner’s ordinary 2°–60° grid, then locally refined on the same roughly 1%-spaced log-SD lattice. Each learner setting uses the compiled repository Bayesian learner at the original 0.1° aim resolution. Training-only bounded likelihood optimization refits the gate and scatter. The broad mixture had multiple starts and a fitted width ratio from 1 to 8, wide fraction from 0 to 0.95 and a shared nonnegative slope. The original parameter bounds apply to the ordinary movement SD (0.5°–40°), gate threshold (1°–60°), and stay lapse (0.0001–0.59).

The scoring extension uses the repository’s circular SD to von Mises concentration mapping. An interpolation table accelerates training, and saved train/test log densities use the direct mapping. For extremely broad components (SD at least 285°), the small-resultant-length inverse 2r+r³ is accurate to floating-point precision. An independent SciPy implementation inverted the Bessel ratio and recomputed all 178,200 held-out log densities for the four fitted arms. The largest discrepancy was 4.9 × 10⁻¹² nats. All 150 baseline fold means reproduced the archive within 1.2 × 10⁻¹⁴. The largest interpolation difference on fitted test predictions was 2.7 × 10⁻⁹. Normalization on a 0.05° grid was within 9 × 10⁻¹². All nested training likelihood checks passed.

With simulated broad errors and a true slope of 0.30, fitting 8,000 synthetic training responses recovered 0.298 and gained 0.1101 nats/response on 8,000 fresh responses. For a true slope of zero the fit recovered zero and the held-out gain was below 10⁻⁸. These checks exercise the response stage under known parameters.

## Reproduce

From this folder, run the following on the project’s macOS/Accelerate toolchain with NumPy and SciPy.

```sh
python3 -B evaluate.py --workers 3
python3 -B verify.py
```

[results.json](results.json) contains the complete fold fits, training likelihoods, held-out fold losses, participant IDs and paired summaries. [heldout.npz](heldout.npz) stores the score for every held-out response as [participant, block, transition] (30 × 15 × 99) for each arm, the two rotations’ average log score, original and fitted-learner amplitudes, and fitted ordinary movement widths. [checks.json](checks.json) records the independent numerical and recovery tests. Local compilation, transferred core caches, and optional restart checkpoints live under the ignored .work directory. Passing --resume uses complete participant checkpoints from a previous run of the same inputs and code.
