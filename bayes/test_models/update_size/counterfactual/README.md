# How much would the previous update gain have had to change?

Normalizing a missed paddle movement by the opportunity provided by the preceding beam gave no predictive support for upweighting the next beam after an overshoot relative to an undershoot. The constrained directional model lost **0.000117 nats per next location** to its sign-blind control (95% participant-paired CI −0.000259 to +0.000025, two-sided p=.104). Across 30 people, seven improved, 14 worsened, and nine tied. Both models saw exactly the same unsigned information and were tested on all 44,550 random-walk responses.

## What a successful gain would have been

Imagine the old paddle at 0° and the beam just revealed at +40°. The participant moved toward it by +70°, for a realized gain of 70/40 = 1.75. The following beam then appeared at +20°. With a 60°-wide paddle, displacements from 0° through just under +50° along the chosen direction would have caught it. The maximum successful gain approaches 50/40 = 1.25. The realized gain overshot this interval by 0.50. Alternatively, if the participant moved only +20° and the following beam appeared at +70°, they would have needed just over +40° movement, a gain above 1.00. Their realized gain of 0.50 undershot by 0.50. The question is whether these two equally large retrospective discrepancies alter the weight given to the **next** beam in opposite directions.

The old movement, the old beam it responded to, and the eventual missed beam must all point the same way from the old paddle on unambiguous shortest arcs. The response credit excludes stays, opposite-way movements, first trials, antipodal ambiguities, catches and old beam displacements under 1°. These reports all remain in scoring. The continuous gain discrepancy uses the nearest successful displacement, constrained to the same directed arc up to 180°. For the evidence-weight predictor, floor the old beam displacement at 10° and cap the discrepancy at 1. Of the 750 over- and 2,857 undershoots in the common geometry, 729 and 2,736 had interpretable preceding beam-directed gains. The floor affected 238 cues and the cap affected 609.

On present evidence, a discrepancy would tell the participant how much to modify a *previous* movement to hit one realized beam. It is neither an observable internal update gain nor a normative judgment about what was reasonable before that beam was revealed.

## Comparisons

The signed model adds a nonnegative fitted slope on positive-overshoot/negative-undershoot magnitude to a freely fitted sign-blind magnitude slope. Both enter the base-two log of the *next* likelihood exponent. Reverse and free allow the opposite direction or either direction respectively. All preserve the archived participant/fold observer noise and original gate, stay, and movement-density parameters. Magnitude-only fixes the signed slope at zero. The angular model has the same freedom and eligibility but uses necessary angular correction (capped at 30°) instead of gain discrepancy. Current-only retains the unsigned evidence weight in the observer's memory and applies the additional signed term just to the present action. Delayed repair applies an optional later movement toward the old missed beam without storing a signed update. Lower loss is better.

| Model | Mean held-out NLL | Signed durable minus model, nats | Paired 95% CI |
|---|---:|---:|---:|
| Ordinary | 3.485384 | +0.000014 | −0.000750 to +0.000778 |
| Unsigned gain discrepancy | 3.485253 | −0.000117 | −0.000259 to +0.000025 |
| Signed durable, user direction | 3.485370 | — | — |
| Signed durable, reverse direction | 3.485592 | +0.000222 | +0.000037 to +0.000406 |
| Signed durable, free direction | 3.485707 | +0.000337 | +0.000127 to +0.000547 |
| Signed angular correction | 3.485428 | +0.000058 | −0.000420 to +0.000536 |
| Signed current-only, independently fit | 3.484959 | −0.000411 | −0.001086 to +0.000264 |
| Signed current-only, fixed durable coefficients | 3.485232 | −0.000138 | −0.000356 to +0.000080 |
| Delayed correction toward old missed beam | 3.484555 | −0.000815 | −0.001812 to +0.000182 |

The reverse and free models lost to the user-direction model, but the simpler unsigned model outpredicted all three. The signed slope for the user-direction model was zero in 69 of 150 folds, 0.5 in 34, and 1 in 47. A strictly above-one over exponent and below-one under exponent at positive mismatch occurred on 32 folds. Held-out mean powers were 1.243 for over and 1.056 for under; their medians were 1.114 and 1.000. The undershoot power was below one on only 34.3% of its exposed trials.

Only 134 over/under pairs across 28 people could be matched on paddle half-width, prior movement size, required corrective displacement and previous beam opportunity. Signed versus unsigned changed score by −0.00325 (−0.00870 to +0.00220) per matched report. On 1,857 probes where correction toward the earlier miss opposed the incoming innovation, the signed model lost 0.01877 to delayed repair (−0.04650 to +0.00896 in gain) and 0.00281 to sign-blind weighting (−0.00596 to +0.00035). On the 2,772 neutral-cue probes following an active cue, retaining the signed update instead of storing unsigned evidence changed score by −0.00264 (−0.00647 to +0.00118). Those matched-parameter targets differed by 0.381° on average and by at least 1° on 11.9% of those probes.

## Reproduction

Run `python3 -B evaluate.py` and `python3 -B verify.py` in this directory. Each participant uses five whole-block folds. The implementation uses the shared compiled circular filter and original normalized one-width response mixture. It fit all slope grids on training blocks alone. The verification checks wraparound, strict boundaries, ambiguous and incompatible movements, gain floors and caps, causal indexing, and successful intervals against a dense grid search. A conditional simulation of 2,000 independent final responses on controlled over/under prefixes recovered a known slope of 1. Integrating a one-trial response density yielded 1.000000. Independently recomputing all 400,950 saved model-by-trial scores using the original compiled response scorer agreed within 1.3 × 10⁻¹² nats.

[Design and peer review](../../../../comms/update_size_counterfactual.md) · [Results, participant contrasts and frozen fold parameters](results.json) · [Trial-level log densities, exponents and geometry](heldout.npz) · [Verification](verification.json)
