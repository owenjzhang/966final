# Do people put too much confidence in the first beam?

After a block reset, a single beam gives a noisy estimate of the hidden source. A participant who treats that estimate as unusually precise should give the second beam less weight. If the altered precision changes the stored belief, it should also affect forecasts after the third and subsequent beams.

**Halving the first estimate’s conditional SD gave no predictive benefit.** The primary held-out loss increased by 0.000030 nats per later response, with 12 participants improving, 12 worsening and 6 tying. Under the noise levels that best predicted each participant’s choices, the proposed learners usually forecast the same location. In an exploratory sensitivity using the task’s documented noise levels, the forecasts separated, and excess first-beam confidence worsened later prediction.

## Frozen comparison

Each block begins with a uniform source prior. All arms make the same first forecast and use the same evidence likelihood, circular reward optimizer, stochastic noise-regime transition and 15° source drift. The sharpening arm raises the first source-location posterior to the fourth power within each noise regime, preserving each regime’s probability. This halves the conditional SD of a Gaussian on the line. The effect on a discretized circle is approximate. A broadening control uses power 1/4, and a calibrated control uses power 1. For each later beam, the filter performs an ordinary Bayesian update from the stored state.

The **action-only** rival matches the persistent sharpening model’s target after beam 2, when the intervention first affects location. It uses the calibrated state for later forecasts. In the primary window after beams 3–6, action-only and calibrated therefore have **identical predictions**. Comparisons condition on the participant’s recorded paddle and preceding actions at each trial. A2 accounts for width, the edge, catch, recent gain, previous movement, stay history, minimum execution size and landing scatter in every arm.

For 30 people and 15 blocks each, the same five folds hold out block indices modulo five. The archived A2 training fits selected among nine constant beam SDs and four pairs of switching SDs. Regimes in the switching candidates change with probability 1/16 per beam. All arms inherit the same training fit per fold. Mechanism strength is fixed. The selected target and response parameters were never chosen using the test blocks. Block reset supplies the marker of limited information independently of the participant’s paddle. [Frozen protocol and peer discussion](../../../../comms/calibration.md)

## Held-out results

Differences are modified minus reference negative log density. Positive values mean worse prediction. Each person contributes equally. Intervals below are two-sided paired t intervals across people. SEM is the standard error of their paired differences.

| Test | Modified minus reference loss | 95% interval | Better / worse / tied |
|---|---:|---:|---:|
| **Primary**, sharpened vs action-only after beams 3–6 | **+0.000030** | **[−0.000088, +0.000149]** | **12 / 12 / 6** |
| Sharpened vs calibrated after beam 2 | +0.00274 | [−0.00286, +0.00834] | 11 / 18 / 1 |
| Broadened vs calibrated after beam 2 | +0.00264 | [−0.01133, +0.01661] | 12 / 18 / 0 |
| Broadened vs calibrated after beams 3–6 | −0.00243 | [−0.00726, +0.00239] | 13 / 11 / 6 |
| Sharpened vs action-only across all responses | +0.0000023 | [−0.0000045, +0.0000091] | 11 / 13 / 6 |
| Early motor adjustment, sharpened vs action-only after beams 3–6 | +0.000040 | [−0.000075, +0.000155] | 10 / 14 / 6 |
| Constant-noise-only control, sharpened vs action-only after beams 3–6 | −0.000057 | [−0.000234, +0.000120] | 11 / 12 / 7 |

The primary comparison uses 1,800 responses, has paired SEM 0.000058 and gives p = .607. The second-beam comparison uses 450 responses. The full-block score uses 44,550 responses. The calibrated A2 score across complete blocks was 3.205129 nats per location. The corresponding scores were 3.205159 for persistent sharpening, 3.205156 for action-only and 3.205055 for broadening.

Separation was small in the primary window. Training chose switching noise of 3°/6° in 51 folds. The other 99 folds chose constant SDs from 2° to 12°. Against 15° of drift these all yield fairly rapid replacement of the first estimate. On the second beam, sharpened and calibrated targets differed by 0.26° on average, with a median of 0.1°. On beams 3–6, their mean difference was 0.020°, the median was zero, and 1,579 of 1,800 targets matched exactly. Three later targets differed by at least one degree.

The early motor challenge fit a common scale for the A2 intended move after beams 2–6, selected using the calibrated observer on training blocks. It retained a scale of one in 112 of 150 folds. The adjusted calibrated control independently worsened held-out later loss by 0.00871 ± 0.00295 SEM. Comparing its matched sharpening arms still gave the small result in the table. The primary differences after a preceding move or stay were +0.000087 ± 0.000090 (1,302 responses, 30 people) and −0.000017 ± 0.000135 (498 responses, 27 people). For current wide and narrow paddles they were +0.000033 ± 0.000126 (792 responses, 26 people) and −0.000127 ± 0.000264 (1,008 responses, 30 people).

## Exploratory separation check

After seeing the fitted observer’s near-identical targets, we fixed the low and high observation SDs at the experiment’s 10° and 30°. We held drift at 15° and assumed the same 1/16 switching probability. The filter inferred its regime from prior beams. We refit the calibrated observer’s 13 A2 response parameters on each training fold, then froze them across arms.

| Test at fixed 10°/30° beam noise | Loss increase or decrease | 95% interval | Better / worse |
|---|---:|---:|---:|
| Sharpened vs transient after beams 3–6 | **+0.04125** | **[+0.02351, +0.05899]** | **6 / 24** |
| Sharpened vs calibrated after beam 2 | +0.17256 | [+0.10606, +0.23907] | 5 / 25 |
| Broadened vs calibrated after beams 3–6 | −0.00375 | [−0.01558, +0.00807] | 18 / 12 |
| Broadened vs calibrated after beam 2 | +0.00046 | [−0.06711, +0.06803] | 15 / 15 |

The +0.04125 is an **increase in held-out loss** relative to transient sharpening (paired SEM 0.00868, p = .000050). Transient and calibrated coincide in this later window. The median later target difference grew to 0.5°, its mean to 1.85°, and 38.6% differed by at least a degree. On beam 2 the corresponding mean difference was 4.75°. Halving the first estimate’s SD made this observer predict too little movement toward the new beam. This sensitivity identifies a failure of sharpening conditional on the alternate observer. The calibrated 10°/30° observer itself scored 3.35913 nats overall, 0.15400 ± 0.01441 worse than the observer with fitted noise; all 30 participants had worse scores.

The task did not directly elicit source-location confidence. For a uniform prior and fixed observation noise, expecting the first beam’s observation SD to be half as large gives the same stored location density as the proposed sharpening rule. A cue that independently varies visible beam precision after the first estimate, paired with an elicited confidence report before that cue, would help separate a mistake about observation reliability from a mistake about one’s own location uncertainty.

## Reproduction

From this folder, run the following on the original macOS/Accelerate environment. The evaluator sets numerical-library threads to one and uses a private build directory.

```bash
python3 -B evaluate.py
python3 -B environment.py
python3 -B verify.py
```

The direct positive-matrix oracle and exhaustive reward search reproduced all 48 synthetic ideal locations. Both archived calibrated A2 baselines reproduced every individual held-out log density exactly. On real and synthetic trials the first reported targets were invariant, and the transient targets matched the persistent second-beam target and calibrated later targets. The separate verifier replayed 178,200 targets exactly. On 14,400 sampled held-out responses, the largest difference from the core’s scalar reference log density was 1.5 × 10⁻¹³.

The NPZ files contain observed-response log densities and ideal locations, with axes participant, block, and preceding beam (zero-based 0–98). Thus index 1 is the response after beam 2, and slice `2:6` is the primary window. Scores in the JSON use negative log density and include individual differences, fold parameters and subset counts. [Primary scores](results.json) · [Primary arrays](heldout.npz) · [Sensitivity scores](environment_results.json) · [Sensitivity arrays](environment_heldout.npz) · [Replay checks](verification.json)
