# Does an engaged movement predict stronger encoding of the next beam?

A previous paddle movement can reveal that the participant is in a state with higher odds of moving again. We tested whether that same state changes how much the participant learns from the *next* beam. Saving the more heavily weighted observation produced a held-out loss of **3.187868 nats per next location**. A participant who applies the same weighting to the current action and then returns to the ordinary belief scored **3.187806**. The paired gain from saving the update was **−0.000063** (95% CI −0.000194 to +0.000069, 7 of 30 participants improved, 4 tied).

## From a movement feature to a learning prediction

The archived two-state model uses the last response to update the odds of two movement policies. One policy makes an ordinary adjustment split at the paddle edge. The other moves a fitted fraction of the way from the paddle to the Bayesian target. The states have different odds of moving and movement scatter. After scoring response t−1, the model carries some of this information forward through its fitted state persistence. The resulting probability is available before beam t. We use the deviation from the block-reset probability of whichever state had higher movement odds on that person's training blocks. A positive deviation marks an inferred period of higher movement propensity. It does not use the direction of the paddle as a new source location. [Archived movement model](../../visible_target/persistent_gain/anchor/README.md)

The proposed learner increases the assumed precision of the next observation in these periods and decreases it in low-propensity periods. It stores the resulting estimate and variance. The matched rival uses the same state-dependent target for a single action when given the same history of ordinary beliefs. It stores the ordinary update. Consequently, after the movement state returns to baseline the stored update can still affect the weight or direction of a subsequent correction. Both models retain the exact same movement-state probabilities inferred prospectively by the original action model. They inherit its trained action geometry, recent-action history, two movement gates, analog gain, distance-dependent scatter and second landing distribution. [Design and peer challenge](../../../../comms/mode_encoding.md)

## Held-out predictions

Thirty participants contributed 44,550 locations. Each of five folds holds out three complete blocks from one participant and selects settings on the other twelve. All reported differences use the participant as the independent unit. Positive gains favor the first model named.

| Precision rule and response | Location loss |
| --- | ---: |
| Archived persistent beam-target action model | 3.187684 |
| Archived persistent Bayesian-target action model | 3.187947 |
| Ordinary observer with freshly profiled sensory noise | 3.187947 |
| Higher movement propensity increases precision, current response only | 3.187806 |
| Higher movement propensity increases precision, stored update | 3.187868 |
| Higher movement propensity reduces precision, current response only | 3.188124 |
| Higher movement propensity reduces precision, stored update | 3.188013 |
| Either sign, current response only | 3.187955 |
| Either sign, stored update | 3.187902 |

The positive stored update gained 0.000078 over the original Bayesian-target action model (−0.000138 to +0.000295) and −0.000185 over the archived beam-target action model (−0.001216 to +0.000847). If the weight and sensory SD are held at the stored-update model's own fit, retaining the history gained −0.000038 (−0.000101 to +0.000025). The unrestricted stored model selected higher precision in 77 training folds, lower in 36 and no change in 37. Its held-out gain over its unrestricted transient rival was +0.000053 (−0.000136 to +0.000241). A fitted tendency to raise the weight of the current observation thus offers little evidence that its altered weight is carried forward.

## Where should memory matter?

The prespecified diagnostic required a movement-state probability deviation of at least 0.10 on the preceding beam and at most 0.05 in absolute value on the current beam. This leaves 1,848 later reports from 26 participants. The stored-update model's gain on these reports was +0.000347 (−0.000174 to +0.000868). Holding all fitted settings equal gave +0.000299 (−0.000205 to +0.000803). On this subset, the two targets at matched settings differed by 0.0635° on average and by more than 1° on 11 reports. Across all reports they differed by 0.0225° on average and by more than 1° on 45. The prespecified primary and this narrower contrast provide little empirical separation.

In a diagnostic requested by another investigator, we split trials where the previous paddle had moved by the sign of that landing's angular difference from its predicted moving center. The primary gain was −0.000006 (−0.000185 to +0.000173) following positive differences and −0.000181 (−0.000377 to +0.000015) following negative differences. This split uses earlier actions only. Motor surprise and engagement could both affect a participant's subsequent behavior.

The median fitted beam-noise SD was 5°, which gives the latest beam considerable weight under ordinary updating. Fixing SD at 17° increased the mean held-out target difference to 0.181° overall and 0.471° in the diagnostic subset. The fixed-SD loss was 3.420828 for the stored update, 3.419989 for the immediate-only weighting and 3.421887 for ordinary updating. The gain for storing the update was −0.000839 (−0.002130 to +0.000452). The fixed-SD observer was much less predictive with the archived movement parameters. Neither the small separation in the best-fitting models nor the fixed-SD comparison supports a durable engagement effect.

## Implementation and checks

With z the signed movement-state probability deviation, we multiply observation precision by 2 raised to a×z. Positive a takes 0, 0.5, 1, 2 or 4. The reversed model uses their negatives, and the unrestricted model uses both signs. Each model can choose the archive's original training-fold noise SD, 8°, 17° or 30°. For each SD the unmodulated center uses the exact circular Bayesian observer. We calculate the *change* in that center under variable precision using a scalar Kalman mean and variance, shortest signed angular innovations and drift SD 15°. This is a local approximation to a fully circular adaptive posterior. The common movement terms are fixed at the original decoder's training-fold fits, so even the fixed 17° comparison is conditional on these terms.

Perturbing one synthetic beam's precision moved both targets 3.057° toward the observation for the first action. After a further beam and zero new modulation, only the stored update shifted the target, by 0.217°. A reversal reversed the effect. Reset, prefix and future-action checks passed. A numerical density grid verified the Kalman correction on a short sequence and state-path enumeration verified the movement-state recursion. All 44,550 original Bayesian-target log densities replayed to within 3.2×10⁻¹⁴ nats and the independently calculated emission densities in the primary arm agreed to within 5.7×10⁻¹⁴. The analysis tests a retrospective measure of engagement. A randomized attention cue before a beam, followed by a fresh location report on a later trial with window and movement policy held fixed, would provide stronger leverage on storage. [Verification](checks.json)

Run `python3 -B evaluate.py` then `python3 -B verify.py` from this directory. [Per-fold fits, scores and participant-paired contrasts](results.json) · [Per-trial location log densities, mode probabilities and target differences](heldout.npz)
