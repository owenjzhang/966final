# Selective consolidation of Bayesian belief revisions

An observation can be informative about the beam source while having little value for deciding where to put the paddle. This model discounts such observations in the belief carried into later trials. It predicts weaker carryover after observations that leave little expected benefit from repositioning.

## Held-out results

The expected-payoff gate made little difference to predicting paddle locations. The original response model selected ordinary Bayesian updating in 140 of 150 folds. Only two participants changed, and both had lower held-out loss with gating. Once the rich A2 response model accounted for paddle edges, stay history, execution, and landing scatter, 147 folds selected ordinary updating. All three remaining folds came from one participant, whose overall held-out loss increased.

| Response layer | Ordinary control | Durable gating | Current-only, frozen | Durable minus control ± paired SE | Participants better / tied / worse |
|---|---:|---:|---:|---:|---:|
| Authors’ original | 3.490685 | 3.490332 | 3.496521 | −0.000353 ± 0.000246 | 2 / 28 / 0 |
| A2 edge rule | 3.205885 | 3.205919 | 3.205845 | +0.000034 ± 0.000034 | 0 / 29 / 1 |

Changing what entered memory improved the paper-layer score for the same two participants, with substantial uncertainty. The rich-layer result went in the opposite direction, both overall and after a preceding catch and stay. In these data the proposed memory mechanism has little support beyond the existing response model. The frequent zero-cost fits also limit what these contrasts can establish about the timing of memory storage.

| Durable minus frozen current-only | All 44,550 responses | After a previous caught stay (12,889 responses) | Participants better / tied / worse on either contrast |
|---|---:|---:|---:|
| Authors’ original | −0.006189 ± 0.005968 | −0.005251 ± 0.005089 | 2 / 28 / 0 |
| A2 edge rule | +0.000074 ± 0.000074 | +0.000252 ± 0.000252 | 0 / 29 / 1 |

Within the subgroup, durable minus ordinary loss was −0.001271 ± 0.001186 on the paper layer (2 / 28 / 0) and −0.000221 ± 0.000221 on A2 (1 / 29 / 0). Participant subgroup sample sizes ranged from 5 to 982. Four individual folds had zero subgroup responses and carry a null subgroup mean in the results. All 30 participants enter both paired subgroup summaries, weighted equally. The A2 control reproduced each archived participant's mean loss exactly.

## What the learner knows

On trial t, the learner observes the beam and knows the center and width of the paddle already in place. A constant-noise Gaussian likelihood updates its prior over 360 source directions to a normalized posterior. Given the full update, it predicts the next source with a 15° random walk and integrates over possible next beams. It compares staying and moving at the current width. A 60° catch earns 10 points, a 120° catch earns 5, and a miss costs 10.

Let B be the difference between the best predicted payoff on the 0.1° location grid and the payoff of staying at the actual center, bounded below by zero. This uses the predictive catch probability at each center. The participant's realized points and next action never enter B. At cost c > 0 the weight g = B/(B+c) gives the share of the full posterior retained. The remaining share comes from the normalized pre-observation prior. A benefit equal to c retains half the update. At c = 0 the filter always retains the full update, including when B = 0.

The filter drifts the resulting mixture forward once. It selects the location of the best location-and-width pair for this distribution using the ordinary core reward optimizer. Width is held constant only when computing B. A selective estimate whose predictive distribution is uniform to within 1e−14 mass per bin keeps the paddle at its current center. The expected-reward integrals follow the core's circular boundary convention at ±180°. All updates use circular differences and a block starts with a uniform prior. The C++ wrapper reuses the core's one-channel update, FFT-based prediction, reward tables, and optimizer. It repairs small prior tails by positive direct convolution before nonzero-cost updates.

## Comparisons

The full grid crosses costs 0, 0.25, 1, and 4 expected points with noise SDs 2°, 3°, 5°, 8°, 12°, 17°, 25°, 40°, and 60°. Each zero-cost candidate enters the full model exactly as fitted. Selection and nuisance fitting occur independently for each participant, response layer, and held-out fold. The paper layer refits its original three parameters with the C++ core's training-only optimizer. The rich layer refits A2's 13 gate, aim, execution, and landing parameters using the same starts, bounds, and penalty as archived A2. Its aim features split the shift toward the ideal location at the current paddle edge. The gate can use the current observed beam; its history and the recent gain use only earlier responses.

The study includes 30 participants, 15 blocks apiece, 100 trials per block, and 99 scored responses per block. Each of five folds trains on 12 blocks, holds out three, and scores the next observed location in nats per response (density per degree). Lower is better. Folds are assigned by zero-based block index modulo five. Standard errors for contrasts use paired participant differences. The predefined subgroup scores the response *one trial after* a caught beam followed by a stay. The subgroup's stay is known before the target move.

The current-only diagnostic takes the durable model's selected cost, noise SD, and every fitted response parameter. It uses the gated distribution for the immediate action but saves the full Bayesian posterior for the following trial. Thus the benefit and gate are recomputed from each branch's own prior. This frozen comparison isolates changing what is stored, conditional on parameters selected for durable storage. An independently refitted current-only model could score differently.

## Files and reproduction

- `DESIGN.md` records the model and comparisons specified before fitting.
- `evaluate.py` and `learner.cpp` fit and score all candidates using `python3 -B evaluate.py --workers 4`. The ignored local `.work/` contains build, participant, and temporary files.
- `results.json` reports participant and fold scores, SDs, costs, nuisance parameters, and the training selection criteria. A2's selection score includes its original quadratic penalty. The current-only procedure estimates no parameters of its own.
- `heldout.npz` contains six trialwise log-density arrays with shape (30, 15, 99), participant IDs, and the predefined subgroup mask.
- `verify.py` independently computes the Bayesian updates with a dense positive transition matrix, exhaustively searches both widths and every center, then checks logged scores. Run `python3 -B verify.py --scores` to reproduce `checks.json`.

## Numerical checks

The zero-cost path exactly matched the core on 27,000 observed trial predictions covering all nine SDs. Across 352 synthetic trial predictions, including abrupt near-antipodal surprises and off-grid centers, the dense reference agreed on every selected location. The maximum discrepancy in either payoff or their difference was 8.92 × 10⁻¹¹ points. On a centered first observation with zero benefit the selective learner retained its uniform prior and kept the paddle in place. Perturbing future observations, widths, and centers left all earlier outputs unchanged.

Independent likelihood formulas reproduced all 267,300 saved log densities (six model/response combinations). The largest absolute discrepancy was 1.77 × 10⁻¹² nats for the authors’ layer and 1.79 × 10⁻¹³ nats for A2. Re-averaging the saved arrays reproduced every fold score exactly.
