# Does the error change the next beam’s weight, or the response to the beam that revealed it?

After allowing participants to respond differently to the **beam that revealed the error** and to correct the preceding movement directly, giving extra weight to the **next beam** after overshooting gained **0.000052 nats per location** (95% CI −0.000367 to +0.000471, p = .802). Four participants improved, three worsened and 23 tied. A frozen test of carrying this perturbation beyond the next report gained 0.000003 (−0.000111 to +0.000117). Neither comparison supplied evidence that participants subsequently trusted an independently arriving beam more after overshooting.

## Which report can change?

Suppose a participant moves from position A to B, then sees beam X land outside the paddle. On the same unambiguous arc, a move past X is coded +1; a move toward X that ends short is coded −1. This cue exists only after X is revealed. Our **concurrent** model can immediately reinterpret X and change the next paddle C. The **lagged** model uses that cue to change how strongly the subsequent beam Y updates the source estimate, first changing paddle D. Both models have already seen X by the time they predict C. No model uses Y to classify the earlier movement.

At beam j the log-base-two evidence exponent is the sum of four terms: an unsigned shift for a current classified miss, an unsigned shift for a preceding classified miss, and the signed contrast for each. Each coefficient takes −1, 0 or 1, and the sum is capped at ±2. The current-classification term is an observation-dependent change to the evidence already received; the posterior over the source is normalized after the change. It is not interpretable as an advance statement of the reliability of the beam about to arrive. The lagged term can be computed before the new beam arrives.

The direct correction term adds an angle toward or away from the failed beam on a classified miss, capped at half of 30° in either direction. An independent coefficient allows the previous correction to persist on the following report. Coefficients −0.5, 0 and +0.5 were crossed at both times. This permits both reversal after overshooting and continued movement after undershooting. A separate motor-only model has ordinary evidence updates. All other fitted timing comparisons include these same response options unless stated.

All 729 combinations of four evidence coefficients and two motor coefficients were assessed with the exact shared Bayesian observer. No approximate screening was needed. Every arm used the original single-width response density, including its original stay/move mixture, original response parameters and observer SD from that participant’s same training fold. The coefficient objective used log likelihood minus half the sum of squared coefficients. Five folds reserved three whole blocks per participant, with 12 blocks for fitting. The 30 participants contributed 44,550 scored locations. The intervals below are unadjusted paired participant t intervals. This ancillary check is outside the five primary mechanism comparisons.

## Whole-cohort scores

| Model | Held-out loss in nats/location |
|---|---:|
| Original | 3.485384 |
| Direct correction alone | 3.485736 |
| Unsigned timing | 3.486074 |
| Unsigned timing + motor | 3.486992 |
| Concurrent free | 3.485515 |
| Concurrent positive | 3.487089 |
| Concurrent reverse | 3.485418 |
| Lag positive | 3.486972 |
| Lag reverse | 3.486577 |
| Both, lag positive | 3.485463 |
| Both, lag reverse | 3.485229 |
| Both, lag free | 3.485177 |
| Both, lag positive, no motor | 3.485091 |
| Drop lag sign in report and memory, frozen | 3.486536 |
| Drop lag sign in memory only, frozen | 3.485466 |

The timing label in the table refers to the **signed evidence** terms. All timing models except “Unsigned timing” and the explicitly motor-free row allow both direct motor terms. “Concurrent” leaves the signed lag coefficient at zero while fitting both unsigned terms, the concurrent sign and both motor corrections. The separately fitted model with both signs is the critical comparison. Lower loss is better.

| Model against rival | Gain in nats/location | Paired 95% CI | People better / worse / tied |
|---|---:|---:|---:|
| Both, lag positive versus Concurrent free | +0.000052 | [−0.000367, +0.000471] | 4 / 3 / 23 |
| Both, lag reverse versus Concurrent free | +0.000286 | [−0.000939, +0.001511] | 3 / 7 / 20 |
| Both, lag free versus Concurrent free | +0.000338 | [−0.000966, +0.001643] | 7 / 8 / 15 |
| Concurrent free versus Unsigned timing + motor | +0.001477 | [−0.000725, +0.003679] | 10 / 11 / 9 |
| Concurrent positive versus Unsigned timing + motor | −0.000097 | [−0.000546, +0.000352] | 1 / 3 / 26 |
| Concurrent reverse versus Unsigned timing + motor | +0.001574 | [−0.000488, +0.003635] | 9 / 9 / 12 |
| Lag positive versus Unsigned timing + motor | +0.000020 | [−0.000699, +0.000740] | 3 / 6 / 21 |
| Lag reverse versus Unsigned timing + motor | +0.000415 | [−0.000957, +0.001787] | 4 / 6 / 20 |
| Both, lag positive versus Lag positive | +0.001508 | [−0.000560, +0.003577] | 10 / 10 / 10 |
| Lag positive versus Concurrent free | −0.001456 | [−0.003588, +0.000675] | 11 / 11 / 8 |
| Unsigned timing + motor versus Unsigned timing | −0.000918 | [−0.002483, +0.000648] | 1 / 8 / 21 |
| Unsigned timing versus Original | −0.000691 | [−0.002177, +0.000796] | 6 / 16 / 8 |
| Direct correction alone versus Original | −0.000352 | [−0.001027, +0.000323] | 1 / 2 / 27 |
| Both, lag positive versus Both, lag positive, no motor | −0.000373 | [−0.002097, +0.001352] | 4 / 8 / 18 |
| Both, lag positive versus Drop lag sign in report and memory, frozen | +0.001073 | [−0.000269, +0.002414] | 6 / 1 / 23 |
| Both, lag positive versus Drop lag sign in memory only, frozen | +0.000003 | [−0.000111, +0.000117] | 5 / 2 / 23 |

Across 150 participant-fold fits, the free two-time model selected positive lagged contrast 23 times, negative 23 times, and zero 104 times. The user-direction model selected a positive lag contrast 23 times. Nine fits assigned an isolated overshoot exponent strictly above one and an isolated undershoot exponent strictly below one. In the user-direction model, concurrent positive/reverse/zero contrasts appeared in 13/58/79 folds. Its current motor coefficient was negative in 33 folds and zero in 117; the lag motor coefficient was zero in 148. The discrete fit often selected zero, so this timing grid is insensitive to very small exponent changes. Fold-specific exponents and motor coefficients appear in the results file.

## What happens where the accounts disagree?

All subgroup comparisons below use the same fitted models as the main timing test. Positive values favor permission for a positive lagged sign. Class contributions use within-person means for that subgroup; the pooled average weights every participant equally over all their trials. As a result the subgroup values are not additive.

| Previous error and current evidence | Reports | Gain | Paired 95% CI | People better / worse / tied |
|---|---:|---:|---:|---:|
| Over | 750 | −0.035818 | [−0.078427, +0.006790] | 2 / 5 / 23 |
| Under | 2,857 | +0.000758 | [−0.002310, +0.003826] | 4 / 3 / 23 |
| Unclassified | 40,943 | +0.000091 | [−0.000198, +0.000381] | 4 / 3 / 23 |
| Previous cue only | 2,912 | −0.002121 | [−0.005891, +0.001649] | 3 / 4 / 23 |
| Both cues present | 695 | −0.002102 | [−0.020311, +0.016106] | 4 / 2 / 24 |
| New innovation aligns with previous correction | 1,835 | +0.001517 | [−0.005789, +0.008823] | 3 / 4 / 23 |
| New innovation conflicts with previous correction | 1,588 | −0.006796 | [−0.014551, +0.000958] | 1 / 6 / 23 |

The innovation is the shortest signed displacement from the preceding ordinary Bayesian aim to the new independent beam. With a positive lag contrast, the predicted extra update follows that innovation after an overshoot and opposes it after an undershoot. The conflict subset compares this direction with the direct correction toward the *previous* missed beam, excluding innovations ≤2° and ambiguous antipodes. The fitted lag effect did not rescue prediction where those directions disagreed.

A further test fixes the user-direction winner's complete parameters. It permits the lagged sign to influence the current report in both arms, then either carries that signed influence into future source beliefs or stores only its unsigned/concurrent update. We examined the first report after an active lagged cue for which both current and lagged cues are now absent.

| Frozen storage comparison | Reports | Gain | Paired 95% CI | People better / worse / tied |
|---|---:|---:|---:|---:|
| Both cues absent | 2,592 | −0.002123 | [−0.006030, +0.001783] | 3 / 4 / 23 |
| Intervening movement >2° | 1,646 | −0.001780 | [−0.005605, +0.002045] | 3 / 4 / 23 |
| Intervening movement ≤2° | 946 | −0.002759 | [−0.008743, +0.003225] | 3 / 4 / 23 |

## Checks and reproduction

All trialwise held-out scores reconstructed exactly from the saved settings. The original observer reproduced archived loss within 1.6 × 10⁻¹⁴ nats/location. Nested training optima obeyed their inequalities. A wraparound overshoot changed its concurrent target immediately and its lagged target only one beam later. Altering future beams left all earlier targets unchanged, and the single-report ablation left subsequent ordinary targets unchanged on this synthetic pulse. Numerical integration of representative original and shifted von Mises components gave unit probability to 5 × 10⁻¹⁶.

Run `python3 -B evaluate.py` and then `python3 -B verify.py` in this folder. The shared observer uses the local data and compiled core. The archive contains participant IDs, the 30 × 15 × 99 matrices of held-out log probability densities, both timing labels and the innovation-alignment masks.

[Design frozen before scoring](DESIGN.md) · [Fold fits, participant effects and comparisons](results.json) · [Held-out predictions](heldout.npz) · [Verification and frozen carryover counts](checks.json)
