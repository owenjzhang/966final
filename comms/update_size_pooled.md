# Cross-person pooled timing model

## Frozen before scoring

A direction that people share may be recoverable when a single person has few overshoot misses. Each target person contributes zero observations to the choice of exponent parameters. For target s, fold f, sum training log densities of the other 29 participants, each only on their 12 blocks outside fold f, with their own archived training observation SD and three paper motor parameters. Use this objective to select shared exponents. Each person contributes the same number of training choices. Score the prespecified shared coefficients on the three held-out blocks of s with s's own training-fold nuisance parameters. Model each fold independently. This is a robustness study on the existing cohort, outside the five primary comparisons.

Use the shared sign at beam j from the preceding revealed beam, prior update and paddle edge. Exponent applies to X(j), predicts P(j+1), and is retained in the circular posterior. At each following beam catch or absent cue implies β=1, unclassifiable miss implies β=h, overshot miss implies β=o, undershot miss implies β=u. Match h and the eligible common shift in the signed and unsigned candidates. Grid h in {2^-0.5,1,2^0.5}; log2(o),log2(u) in {−1,−0.5,0,0.5,1}. Choose highest donor training sum (ties favor closest to ordinary, then minimal directional separation). Primary pooled sensitivity tests o≥u versus o=u, predicting higher held-out log density. Also score reverse o≤u, free, and neutral h=o=u=1. A strict inequality about relative weights need not imply o>1>u. Report exact selections and sparsity. The matched one-report diagnostic uses the group-selected user exponents only on the current beam while storing the sign-blind model's exponents, evaluated as a locked intervention. A same-coefficient unsigned storage diagnostic uses sqrt(o*u) for eligible beams and h otherwise.

A second fully matched selection repeats this procedure in the archived author_gain two_gains_two_widths readout, with each participant/fold's own training-fitted gains, mixture weight, two von Mises widths, and the same archived move gate and observation SD held fixed across all exponent settings. Verify neutral scores against the archive. Robustness under this decoder indicates that a common exponent difference is not entirely an artifact of the unit motor gain and single-width scatter assumption. The experiment does not jointly identify globally rescaled subjective noise, process drift and event-specific gains. No extra model is selected by held-out score. Report participant-paired differences, 95% t interval, p and signs as descriptive given shared donor training sets.

Asked fixed to quantify folds with few or zero training overshoots and recognize that directional effects in sparse/empty cells can reflect other groups. Excluding the target from estimated group weights prevents its rare episodes from determining its own sign contrast.

Fixed will report training folds with fewer than five or zero over/under trials. They challenged whether this is truly new-person generalization when sensory and motor nuisance parameters come from target training blocks. We restrict the claim to generalization of the signed evidence weights, conditional on target-specific observational noise and motor calibration.

## Secondary grid-resolution check, registered after the half-octave results

The rich motor model chose equal over/under weights in 149/150 constrained fits on the registered grid. A half-octave increment is a 41% change in weight. To check whether the motor finding is an artifact of this step size, repeat the same complete donor-only selection over all quarter-octaves inside the original bounds (five h values and nine each for over/under). Keep both decoders frozen, preserve all participants, folds and the primary half-octave result. Report both layers' gains and direction frequencies even if the finer search reverses the pattern.

## Registered results

Across 44,550 held-out locations, the target's donors selected an overshoot exponent of √2 and an undershoot exponent of 1 for 126/150 target folds under the paper decoder. For the other 24, all weights were 1. The blind and reversed models selected all ones in every fold. Thus donor training favored overshoot upweighting alone, and even this change did not reliably help recipients. Their training sets contained 0–80 overshoots and 30–149 undershoots; 26/150 had fewer than five overshoots, one had none. No target's own training rows selected its group weights.

| Change in held-out log density, nats/location | Paper motor | Archived two-gain, two-width motor |
|---|---:|---:|
| User direction over sign-blind | +0.0000777 [−0.0002806, +0.0004360] | +0.0000157 [−0.0000165, +0.0000479] |
| User direction over reversed | +0.0000777 [−0.0002806, +0.0004360] | +0.0000161 [−0.0000161, +0.0000483] |
| Freely signed over blind | +0.0000777 [−0.0002806, +0.0004360] | +0.0000154 [−0.0000169, +0.0000476] |
| Reverse over blind | 0 | −0.0000004 [−0.0000011, +0.0000004] |
| Blind over ordinary | 0 | +0.0013500 [−0.0003207, +0.0030206] |
| Persistent user over current-only with blind storage | −0.0000598 [−0.0001414, +0.0000219] | +0.0000092 [−0.0000096, +0.0000281] |
| Persistent user over current-only with symmetric storage | −0.0001542 [−0.0003017, −0.0000067] | +0.0000077 [−0.0000081, +0.0000236] |

The paper primary paired p=.661 with 18 better, one tied and 11 worse. The rich primary p=.326 with only one participant better and 29 tied. Under the richer motor decoder, donor training chose (over,under)=(√2,√2) in 149 target folds and (2,√2) once. No positive-direction fit in either layer gave undershoots less than unit weight. The five folded fits reuse donor data; the participant intervals are descriptive. The outputs contain every arm's trial densities, per-donor training profile and selected exponents. Independent checks reproduced both ordinary archives within 1e−12, reconstructed all donor decisions by explicitly removing each target, attained exact trial score replay, verified cue timing/wrap-around, and integrated the response densities to within 3e−10.

## Quarter-octave follow-up results

With 405 shared candidate settings (up from 75), the directional model's gain over sign-blind under the original motor became −0.0001100 [−0.0002729,+0.0000529], p=.178, 11 better and 19 worse. Over exceeded under in 97/150 training selections. Under the archived two-gain, two-width motor the gain was −0.00000041 [−0.0000591,+0.0000583], p=.989, with four better, four worse, and 22 tied. Over exceeded under in 11/150 selections. Undershoot strength was never estimated below 1 in either constrained family. All other contrasts and coefficient settings are in fine/results.json. Independently verified that all 75 common parameter settings produced matching coarse and fine donor training profiles, all held-out scores replayed exactly, and explicit target exclusion recovered all grid optima.

Run python3 -B evaluate.py and python3 -B verify.py from this study's implementation directory for the registered analysis. Append --fine to each command for the follow-up. In each output directory, heldout.npz stores participant IDs plus one [30,15,99] trial log-density matrix per model; the rich_ prefix denotes the archived rich motor. profiles.npz stores training-fold over/under counts, each person's training likelihood surface [participant,fold,parameter-index,motor], the log2 grid in h/over/under order, and all selected indices [participant,fold,motor,arm]. results.json and checks.json give aggregate scores and reconstruction tests.
