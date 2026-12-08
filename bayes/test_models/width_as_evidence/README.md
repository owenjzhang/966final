# Can a chosen paddle width serve as evidence about beam noise?

A wide paddle could remind a participant that they expect scattered beams. When that happens, a subsequent beam receives less weight in their estimate of the hidden source. If the belief about noise persists, choosing a wide paddle today can also change how later beams shift the inferred source, even after the participant returns to a narrow paddle. Paddle width is a choice influenced by the participant’s beliefs and earlier beams. A predictive advantage would establish an association with future locations. It would take an intervention on width or an independent measure of belief to identify the direction of influence.

## Results

Allowing the width cue lowered held-out loss by 0.00372 nats per location with the original response model and 0.00059 with A2, relative to their matched no-cue learners. Both differences were smaller than twice their participant-paired standard errors. The data leave open whether conditioning reliability on a participant’s width choice improves prediction.

| Response layer | Ordinary | No cue | Width cue | Width cue − no cue, mean ± paired SEM | People better / worse / tied |
|---|---:|---:|---:|---:|---:|
| Original | 3.490685 | 3.489310 | 3.485592 | −0.003718 ± 0.002340 | 7 / 5 / 18 |
| A2 | 3.205885 | 3.205129 | 3.204543 | −0.000586 ± 0.000515 | 8 / 6 / 16 |

Scores are per-degree negative log densities averaged within each of 30 people, then across people. Lower is better. Each response layer selected positive width evidence in 45 of 150 training folds. The original fits selected odds multipliers of 2 and 4 in 8 and 37 folds, respectively. The A2 counts were 15 and 30. Allowing noise to switch without the width cue already changed loss by −0.001375 ± 0.000864 with the original response and −0.000756 ± 0.000529 with A2. As an external benchmark, the archived continuously tuned ordinary-noise learner scores 3.485384 with the original response. The width-cue model differs from that benchmark by +0.000208 ± 0.002561. The nine-value matched ordinary control uses a coarser noise grid.

| Full width-cue fit minus frozen transient-cue ablation | All 44,550 responses, mean ± paired SEM | Better / worse / tied | 4,020 responses following width switches, mean ± paired SEM | Better / worse / tied |
|---|---:|---:|---:|---:|
| Original | −0.002085 ± 0.001303 | 8 / 4 / 18 | −0.003490 ± 0.005563 | 4 / 8 / 18 |
| A2 | −0.000854 ± 0.000487 | 7 / 7 / 16 | −0.004411 ± 0.003216 | 6 / 5 / 19 |

All 30 participants contributed switch trials. The mean favors retaining earlier width information in both layers, but the paired uncertainty is substantial. The original model illustrates the heterogeneity. On switch trials four people improved and eight worsened, despite the negative mean. Participants whose training folds choose the off setting or the no-cue learner contribute exact ties wherever those settings are selected. Width-switch comparisons are conditional predictions of observed actions. The subset can differ from other trials in the beam sequence, location errors or the participant’s reason for switching.

## Numerical checks

The width-blind two-state filter reproduced all 12,000 checked core ideal locations. A positive-matrix Bayesian calculation with exhaustive expected-reward search matched all 48 synthetic next centers and recovered the high-noise posterior probability to within 2 × 10⁻¹⁵. Changing one synthetic paddle from narrow to wide left all previous estimates untouched. With the beam sequence and all later widths identical, it moved estimates up to 0.7° on later trials. The transient ablation changed only the estimate immediately following the altered width.

The original response wrapper reproduced the core’s training and held-out likelihoods and response parameters at all 1,350 ordinary participant–fold–noise combinations. All 30 ordinary A2 losses matched their archive exactly. Replaying all 1,200 fold scores from their saved parameters reproduced all 356,400 trial log densities exactly, including the switch subsets.

## Learner and comparisons

At block start, the source is uniform over the 360 whole-degree positions, and high and low observation noise are equally likely. Before beam *t*, the current paddle width multiplies the high-to-low regime odds by *k* for a wide paddle or by 1/*k* for a narrow paddle. The beam then updates the joint distribution over source and regime. Drift has SD 15° and regimes switch with probability 1/16 between trials. The core maximizes expected catch/miss reward over both widths and the full 0.1° position grid. The model uses this ideal center to predict the observed location on trial *t* + 1. It never sees that upcoming paddle’s width.

The **ordinary** arm searches the archived A2 nine-value single-regime noise grid. **No cue** also allows low noise SDs of 3°, 8°, 17° and 30°, with high noise SD twice as large and *k* = 1. **Width cue** admits every preceding setting plus *k* = 2 or 4. A variable-noise learner can already infer reliability from beams alone, so the primary comparison is width cue against no cue. A direct per-width learning rate would assign the same state-independent multiplier every time a width recurs. Here the effect depends on prior regime odds and the beam’s likelihood under both regimes.

Each response layer selects its own setting using only the 12 training blocks in each participant’s fold. The original response fits beam-error-dependent movement probability, stay lapse and move scatter. A2 fits the five ordinary move-gate coefficients, three aim coefficients, minimum executed move and four landing-scatter parameters. Its aim splits the ideal center’s displacement from the current paddle at the current paddle edge. The original score uses the compiled core’s response fit. A2 uses its existing 13-parameter density, penalty, bounds and four optimization starts for all new candidates. The ordinary A2 candidate uses the cached winner of the full nine-value search for each participant and fold. Its parameters reconstruct both its training likelihood and its archived held-out loss.

The **transient** comparison freezes the full width-cue winner’s learner setting and response parameters. On each trial it applies the current cue to the prior that would have formed from all previous beams alone. It scores the response then discards this trial’s width information before advancing the beam-only history. The A2 response columns retain exactly the same observed width, paddle and action history in both predictions. For the switch analysis, width on trial *t* differs from width on trial *t* − 1 and the response is the location on *t* + 1. First trials of blocks do not enter the switch subset.

## Reproduction

Run `python3 -B evaluate.py --workers 4` from this folder using the same macOS/Clang/Accelerate environment as the existing core. Then run `python3 -B verify.py` to replay every held-out density and switch-subset loss from the saved parameters. The filter, data and compiler caches live under the ignored `.work/` directory. The full evaluator uses the ordinary fold winners in `../causal_drift/results.json` and cross-checks against `../../models/tolerance_zone/variants.json`.

[Analysis specification frozen before fitting](protocol.md) · [Participant and fold fits](results.json) · [Held-out trial log densities](heldout.npz)
