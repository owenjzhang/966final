# Does inferred motor precision change what a miss means?

A person who placed the paddle as intended could take a miss as evidence that the world changed. Someone who believes their own paddle landed imprecisely might instead discount the same missed beam. This account predicts that **a miss following an apparently precise placement receives extra weight in the belief carried forward**. The held-out results did not establish that effect. The stored interaction gained 0.000081 nats per choice over the same immediate interaction, 95% participant-paired interval [−0.000155, +0.000317], p = .490. The median fitted interaction was zero across people. Adding it to the additive belief model cost 0.000135 nats per choice.

## How the pre-beam action is used

To infer placement precision for trial t, start from the training-fitted movement model that predicted the observed paddle P_t from earlier events. That model allows an intentional stay, a narrow movement, or a broad movement. Both movement components aim the same fitted fraction of the way from the previous paddle toward the Bayesian target. Combine each component's predicted probability and density at P_t, then calculate the posterior probability that the observed action was a stay or a narrow landing. This number is available before beam X_t appears. High precision means above the participant's training-fold median, with the split calculated on posterior log odds to retain numerical resolution. The experiment did not directly measure precision or intended aim.

For updating on X_t, let M = 1 after a miss and 0 after a catch. Let P = +½ for high inferred action precision and −½ otherwise. Let S = ±½ indicate an above- or below-training-median absolute innovation of X_t from the ordinary pre-beam Bayesian target. All arms carry the three main effects into the next prior, using a Gaussian likelihood raised to 2^(aM + bP + cS). The first beam in every block has exponent one. The full exponent also includes dMP. Positive d means the high-vs-low precision multiplier on a miss is larger than on a catch by a factor of 2^d. A stored observer retains this interaction. An immediate observer generates its current response from exactly that interaction, then retains only the main-effects update. The lagged control substitutes the preceding action's precision in the stored interaction, while keeping all three main effects current. A matched-parameter replay uses the immediate fit for both branches.

The common decoder uses the neutral model's training-selected observer SD, action gain, two widths, mixture weight and movement gate for each fold. Coefficients span −2 to +2 in quarter-octaves. A deterministic coordinate search includes a no-interaction start in each signed branch and subtracts 2Σ(coefficient × ln 2)² from training log likelihood. Held-out scoring excludes that penalty. Each of 30 participants contributed 15 blocks, with three held out in each of five folds and 99 next-paddle responses per block. The intervals below use 30 paired participant means and are unadjusted.

| Comparison, positive favors first model | Gain in nats/location | 95% interval | Better / tied / worse |
| --- | ---: | --- | ---: |
| Stored interaction over immediate, primary | +0.000081 | [−0.000155, +0.000317] | 17 / 1 / 12 |
| Stored interaction over main effects | −0.000135 | [−0.000364, +0.000095] | 14 / 1 / 15 |
| Immediate interaction over main effects | −0.000216 | [−0.000433, +0.000001] | 13 / 2 / 15 |
| Main effects over neutral observer | +0.004298 | [+0.002222, +0.006373] | 25 / 0 / 5 |
| Stored interaction over neutral observer | +0.004163 | [+0.002168, +0.006157] | 26 / 0 / 4 |
| Positive-only over negative-only stored interaction | +0.000015 | [−0.000200, +0.000229] | 11 / 1 / 18 |
| Stored current interaction over lagged control | +0.000229 | [−0.000062, +0.000520] | 20 / 0 / 10 |
| Lagged interaction over main effects | −0.000364 | [−0.000701, −0.000027] | 7 / 0 / 23 |
| Stored over immediate at identical parameters | +0.000010 | [−0.000035, +0.000055] | 17 / 2 / 11 |

The participant-median interaction was positive for nine people, zero for 11 and negative for ten. Neither direction reached the ±2 bound in any fold. The models' held-out targets at identical parameters were identical on 89.9% of trials and differed by only 0.022° on average. The task offers little separation for the interaction.

## Secondary timing checks

| Subset, matched stored minus immediate | Responses | Gain | 95% interval |
| --- | ---: | ---: | --- |
| Current catch | 34,200 | −0.000004 | [−0.000039, +0.000030] |
| Current innovation ≤5° | 6,244 | −0.000020 | [−0.000094, +0.000053] |
| First catch after a high-precision miss | 2,862 | +0.000429 | [+0.000072, +0.000787] |
| Current high-precision miss | 4,342 | +0.000040 | [−0.000121, +0.000201] |
| Current low-precision miss | 5,558 | +0.000009 | [−0.000300, +0.000318] |

The first catch after a high-precision miss showed a nominal carryover benefit (p = .020). The contributing interactions could be positive or negative. This subset therefore cannot establish the hypothesized positive attribution rule. Misses depend on paddle placement and width, and both the proxy for precision and the size of a subsequent discrepancy can reflect ordinary task geometry. To isolate attribution, randomize a visible paddle displacement, replay matched beams, then elicit a private belief or a report with independently varied motor demands.

## Files and checks

Run `python3 -B evaluate.py`, then `python3 -B report.py`. `heldout.npz` includes participant IDs in `subjects` and block-aligned log densities in `stored`, `immediate`, `main`, `positive`, `negative`, `lagged`, `neutral` and `stored_at_immediate`. `results.json` contains full training-fold parameters, held-out mean losses, signed participant differences and subgroup tests. The main-effect decomposition is reported separately in `DECOMPOSITION.md`.

The ordinary observer reproduced the original archived density to 1.2 × 10⁻¹⁴ nats per response. All eight response-density arrays replayed exactly. Independent core calls on 1,350 truncated histories verified the stored and both comparison updates. Changing each tested fold's beam at t and its paddles after t left the pre-beam precision through t exactly unchanged. The design and peer discussion are in `../../../../comms/error_attribution.md`.
