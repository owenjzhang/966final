# Should the next beam count more after an overshoot and less after an undershoot?

**Doubling the next beam's weight after an overshoot and halving it after an undershoot worsened prediction by 0.00720 nats per choice**, 95% participant-paired CI [0.00425, 0.01014]. Twenty-seven of 30 participants had higher held-out loss. Almost all of that loss appeared when the model only halved the weight after undershoots. Doubling after overshoots alone had an uncertain effect.

Letting the data choose the size of the adjustment gave a primary gain of **+0.000089 nats per choice** over a matched sign-blind model [−0.000353, +0.000531], p = .683. The positive-direction fit beat the blind fit for six people, tied it for twelve and lost for twelve. Both fitted models retained the same unsigned feedback predictors. The unconstrained fit selected the hypothesized ordering in 55 of 150 folds and the opposite ordering in 59, with equal weights in the remaining 36. Only three participants consistently had overshoot weight above one and undershoot weight below one in at least three of five folds.

## What counts as an overshoot or undershoot?

On trial t the participant has just moved the paddle from P(t−1) to P(t) when X(t) is revealed. If the beam misses and the previous movement headed in its direction along the shortest arc, a movement farther than the eventual beam is an overshoot. A shorter movement is an undershoot. Antipodes, ties, opposite directions, stays, catches and the first placement are unclassified. The cue modifies the likelihood of **X(t+1)**, which predicts P(t+2). It never changes how X(t) itself was encoded. The feedback describes where the previous action landed relative to the newly observed beam. The experiment did not ask participants to label their action or measure the ideal size of their intended update.

There were 750 overshoot and 2,857 undershoot cues among 44,550 scored locations. The other 40,943 locations contribute to the primary score, including 6,517 following unclassified misses. Twenty-six participant-folds held fewer than five overshoots in their twelve training blocks. One had none, and its selected signed contrast was zero. Among the 26 sparse folds, only four selected a positive contrast. Every fold had at least 30 training undershoots. The sensitivity treating an actual stay as the maximal undercorrection appears below.

## Observer and paired comparisons

The original one-width movement decoder, all three decoder parameters, and the observer's observation SD were fixed at their original training-fold estimates. Drift SD is 15°. A beam's exponent multiplies its log likelihood on the original 360-point circular filter. The posterior is renormalized before prediction. The archived neutral loss reproduces to 3.485383737 nats per degree. Each participant held out three whole blocks in each of five folds. All intervals are unadjusted, paired over the 30 participants. A positive gain means the first named model predicted better.

The fitted blind arm uses log₂β = h after unclassified misses, g after classifiable misses and zero otherwise. The candidate uses g+z after overshooting and g−z after undershooting, with z≥0. The reverse restricts z≤0. The free arm selects either sign. The straddle fit further requires g+z≥0 and g−z≤0. All search the same category exponent range of ¼ through 4 on a quarter-octave coefficient grid. The training criterion subtracts 2(ln 2)²(h²+g²+z²) from the log likelihood. The immediate-only model uses the signed contrast for the current report and retains the blind update for future trials.

| Model | Held-out NLL | Comparison | Gain | Paired 95% CI | Better / tied / worse |
| --- | ---: | --- | ---: | --- | ---: |
| Neutral | 3.485384 | Reference | — | — | — |
| Literal over 2, under ½ | 3.492580 | Neutral | −0.007196 | [−0.010140, −0.004252] | 3 / 0 / 27 |
| Literal reverse | 3.490439 | Neutral | −0.005055 | [−0.007300, −0.002810] | 7 / 0 / 23 |
| Sign blind | 3.486050 | Neutral | −0.000666 | [−0.001620, +0.000288] | 10 / 0 / 20 |
| Fitted user direction | 3.485961 | Sign blind, primary | +0.000089 | [−0.000353, +0.000531] | 6 / 12 / 12 |
| Fitted reverse | 3.486197 | Sign blind | −0.000147 | [−0.000760, +0.000466] | 7 / 9 / 14 |
| Freely signed | 3.486118 | Sign blind | −0.000068 | [−0.000872, +0.000735] | 9 / 1 / 20 |
| Straddle one | 3.485894 | Sign blind | +0.000156 | [−0.000523, +0.000834] | 14 / 0 / 16 |
| Fitted immediate-only | 3.485695 | Sign blind | +0.000355 | [−0.000120, +0.000829] | 10 / 11 / 9 |
| Immediate-only at stored parameters | 3.485866 | Compared below | — | — | — |

The literal user direction minus its literal reverse gained −0.002141 [−0.005863, +0.001581]. The stored positive direction gained −0.000265 [−0.000691, +0.000160] over the separately fitted immediate-only rule and −0.000095 [−0.000194, +0.000004] at matched parameters. Neither comparison favored a change that persists into future beliefs.

Across freely signed participant-folds, median exponents were 1.00 after an unclassified miss, 1.19 after overshooting and 1.19 after undershooting. Of the 150 freely signed folds, **23** met the strict inequalities over>1>under, **45** placed both weights above one, and **13** placed both below one. The others included a weight of one or the reverse straddle. Median within-participant z was positive for 12 people, negative for ten and zero for eight. The marginal medians across folds need not preserve the median of within-fold differences. Every participant's fitted coefficients and exponents are in `results.json`.

## Is one side responsible for the literal rule's loss?

Each row varies only one weight and leaves the other at one. The score includes all future responses influenced by that change. The subset check with both weights changed is also informative. Immediately following an overshoot the full literal rule gained +0.0303 nats on the response to the next beam [−0.0867, +0.1474]. Following an undershoot it lost 0.0939 [0.0578, 0.1300].

| Single perturbation | Gain over neutral on all 44,550 responses | 95% CI | Better / tied / worse |
| --- | ---: | --- | ---: |
| Over 2, under 1 | −0.000144 | [−0.000865, +0.000578] | 12 / 0 / 18 |
| Over 1, under ½ | −0.006849 | [−0.009704, −0.003994] | 4 / 0 / 26 |
| Over ½, under 1 | −0.001417 | [−0.002310, −0.000524] | 4 / 0 / 26 |
| Over 1, under 2 | −0.003497 | [−0.005407, −0.001586] | 8 / 0 / 22 |

## What changes if a miss following a stay counts as undershooting?

The secondary definition added **2,705** stay/miss cases in 29 participants. It kept 750 overshoots and raised undershoots to 5,562. A stay must follow a previous paddle and a beam with a uniquely defined direction. All 44,550 choices were scored again, with the participant's fold parameters for the new exponents refitted.

The fitted user direction gained +0.000078 [−0.000274, +0.000431] over the corresponding new blind fit, with five people better, twelve tied and thirteen worse. The literal user rule lost 0.011812 [0.007041, 0.016582] versus neutral, and the literal reverse lost 0.009231 [0.005196, 0.013265]. Halving only after undershooting now cost 0.011377 [0.006868, 0.015886]. Counting missed stays as undershooting increases the cost of the literal rule and yields the same inconclusive fitted direction.

## Severity and checks

Previous miss distance outside the paddle was split into thirds using each fold's training blocks. Gains of the fitted candidate over blind for increasing severity were −0.00463 [−0.01221, +0.00295], +0.00157 [−0.00244, +0.00559], and +0.00256 [−0.00525, +0.01038] nats per tagged response. To balance differing severity distributions, equalize overshoots and undershoots within each participant/tercile, then weight terciles by the smaller observed group. The balanced gain was −0.01171 [−0.02642, +0.00300]. These poststratified scores estimate effects among eligible responses rather than across all 44,550 choices. The independently fitted magnitude study includes unsigned severity in both its comparison models.

The implementation replayed every primary trial score exactly, matched original per-trial neutral densities to 1.2 × 10⁻¹² nats and matched 1,800 independent core-prefix replays. Numerical integration of every fold's one-width move/stay mixture on the circle differed from one by at most 2.7 × 10⁻¹⁴. Synthetic wraparound tests distinguished both signs and excluded antipodal or opposite directions. For a synthetic overshoot, both filters had identical targets for the two earlier responses. Weighting the next beam by two changed the next target from 46.5° to 57.0°.

Run `python3 -B evaluate.py`, `python3 -B report.py`, then `python3 -B sensitivity.py`. `heldout.npz` contains aligned log densities, `subjects` IDs, cue categories and severity bins. `results.json` contains the primary and secondary participant/fold fits, parameter distributions and pairwise statistics. `sensitivity_heldout.npz` and `sensitivity_results.json` store the stay-inclusive and isolated literal fits. See `checks.json` for numerical checks. The model specification and peer exchange are in `../../../../comms/update_size_fixed.md`.
