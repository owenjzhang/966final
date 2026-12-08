# Do people sometimes aim directly at the last beam?

A participant sees the beam and chooses where to place the paddle next. One possibility is to adjust toward an estimate of the source that integrates several observations. Another is to use the most recent beam itself as a target. These choices can lead to different movements even after the same feedback. A partial adjustment can stop well short of the last beam, while copying it predicts a second concentration of landings around that beam.

Adding a latest-beam target to the existing A2 model reduced held-out loss from **3.20588 to 3.19749**, an improvement of 0.00840 nats per response (paired 95% CI 0.00395 to 0.01285). It improved predictions for 21 of 30 participants and in 99 of 150 participant-folds. However, aiming the additional movements at the fitted Bayesian location worked equally well. Allowing participants to move just a fraction of the way toward the beam improved prediction further, to **3.19194**. A post-hoc test that allowed the same partial correction toward the Bayesian target scored **3.19176**. The data support variation in the size of the correction more clearly than they support copying the observed beam exactly. [Design fixed before scoring](DESIGN.md)

## Which target best predicts the next action?

A2 estimates the likely source location from the beams observed so far. A separate policy decides whether to move, using whether the beam was caught, where it landed on the paddle and recent movement history. For a move, the policy applies different gains to the parts of the estimated displacement inside and beyond the paddle’s edge. It also allows for a drifting gain, a minimum executed movement, and narrow or wide scatter that grows with movement amplitude. The new component uses a separately fitted landing width and has a constant probability among intended moves for each participant and training fold.

Every row below uses all 44,550 next-location responses. A positive gain means the literal latest-beam model predicted better than that row. Intervals are paired across participants. The alternate target branches have identical weight and width flexibility. The freely scaled branch adds one further coefficient.

| Destination or response policy | Held-out loss | Gain from literal latest-beam target [95% CI] |
| --- | ---: | ---: |
| A2, archived | 3.20588 | 0.00840 [0.00395, 0.01285] |
| A2, reoptimized from archived fit | 3.20590 | 0.00841 [0.00397, 0.01286] |
| Latest beam | **3.19749** | Reference |
| Same ordinary A2 movement, extra scatter width | 3.19851 | 0.00103 [−0.00248, 0.00454] |
| Previous beam, one more trial back | 3.20348 | 0.00600 [0.00139, 0.01060] |
| Current Bayesian target | 3.19708 | −0.00041 [−0.00202, 0.00121] |
| Smallest correction that would have caught the last beam | 3.20315 | 0.00567 [0.00118, 0.01016] |
| Fitted fraction of the way to the latest beam | **3.19194** | −0.00555 [−0.00915, −0.00194] |
| One analog movement with surprise-dependent gain | 3.20433 | 0.00684 [0.00236, 0.01133] |

The surprise-dependent policy lets a larger discrepancy between the new beam and the *previous* Bayesian estimate change how far the planned movement shifts toward the new beam. It has one moving destination with two landing widths. The better score for the latest-beam mixture separates it from this particular smoothly varying gain. The ordinary-aim third-width control absorbs most of the improvement, so the literal beam adds little to a policy that already allows richer scatter.

Across the 150 training fits, the median latest-beam weight among intended moves was 11.7% (interquartile range 2.2–23.7%). Twelve fits used exactly zero. For the 128 fits assigning the branch more than 1%, the median effective width was 11.5° (8.0–16.5°). This width is the local Gaussian approximation implied by the von Mises concentration. A literal target still permits substantial landing error. The freely scaled branch had a median share of 25.6%. Among fits assigning it over 1%, the median target was 80% of the way from the current paddle to the beam (65–100%). This variant gained 0.01395 over A2 [0.00843, 0.01946], 0.00658 over the third ordinary-aim width [0.00281, 0.01034], and 0.00514 over the fixed Bayesian target [0.00224, 0.00805]. Its free gain leaves open which underlying target participants may have scaled.

## Does the partial correction point toward the beam or the belief?

After seeing the freely scaled beam result, we fitted its equal-parameter counterpart. This model changes only the target of the adjustable correction, from the latest beam to the Bayesian estimate. It used the same training starts, gain bounds, sensory-noise settings and nuisance refits. The scaled Bayesian version scored **3.19176**, a gain of 0.00018 over the scaled beam [−0.00070, 0.00106]. Fourteen participants improved and 16 worsened. It gained **0.01412 over A2** [0.00826, 0.01998], with 26 participants improving, and 0.00532 over its fixed-gain Bayesian counterpart [0.00229, 0.00834], with 22 improving. The median gain parameter among folds with branch weight above 1% was 0.84. On the 1,302 trials where the two targets differed by more than 10°, the participant-weighted advantage over the scaled beam was 0.00657 [−0.03153, 0.04466]. This follow-up independently reproduces the benefit of an adjustable movement fraction, while the two underlying targets remain difficult to separate. [Follow-up design](FOLLOWUP_DESIGN.md) · [Fitted comparisons](followup_results.json) · [Gains for each participant](followup_participants.csv)

## Where the targets separate

The median distance between the latest beam and the A2 Bayesian target was only **1.28°**. They differed by more than 10° on 1,302 of 44,550 responses, from 24 participants. On those trials, the participant-weighted gain for the latest-beam target over the Bayesian target was 0.00722 [−0.03146, 0.04591]. The ordinary executed adjustment diverged from the latest beam more often, by more than 10° on 18,871 responses. On this subset the latest-beam branch gained 0.00980 over A2 [0.00152, 0.01809] and 0.00274 over the third ordinary-aim width [−0.00463, 0.01012]. The fitted A2 learner usually assumed low observation noise, placing its target near the observed beam.

The following calibration test uses every eligible response, including stays, whenever the last beam lay more than 10° from the current paddle. The outcome is whether the next paddle landed within 3° of the last beam. Predictions integrate the entire fitted distribution over that arc.

| Eligible responses | Count | Observed | A2 | Latest-beam branch | Bayesian-target branch | Scaled latest-beam branch |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| All eligible | 33,372 | 8.39% | 7.89% | 8.11% | 8.07% | 7.94% |
| Beam >10° from Bayesian target | 1,284 | 2.34% | 2.32% | 3.93% | 2.64% | 3.43% |
| Beam >10° from ordinary A2 movement | 18,702 | 4.14% | 3.89% | 4.35% | 4.32% | 4.12% |
| Beam >10° from both | 1,234 | 2.11% | 2.11% | 3.76% | 2.46% | 3.26% |

Across all eligible trials, adding the literal target narrowed A2’s underprediction of near-beam landings. In the observations that separate the beam most clearly from the integrated estimate, it overpredicted these landings. There was no experimental manipulation of feedback visibility or memory delay. The time since each beam was shown and its relevance to the changing source vary together.

## Direct change to the authors’ model

The authors’ unchanged constant-noise model scored 3.48538. We held its training-fold learner, stay rule and ordinary landing width fixed, then fitted a second moving target and width. Targeting the last beam scored **3.47017**, gaining 0.01521 [0.00943, 0.02099] over the original. Adding the same independent width around the *authors’ existing Bayesian target* scored **3.46613**, 0.00405 better than the beam version [−0.00087, 0.00896]. These direct tests isolate the extra branch under the paper’s gate. The ordinary movement model benefits from a second dispersion even when both branches aim at the same place.

The literal latest-beam fit gained 0.01264 [0.00783, 0.01746] over the project’s tolerance-zone rule (3.21013) and 0.14630 [0.11963, 0.17296] over the last round’s corrective-distance model with amplitude-dependent scatter (3.34378). The reported published descriptive benchmark of 3.147 would still be lower than the freely scaled model by about 0.045. The workspace contains no participant-level predictions for that reference, so this comparison uses the reported group numbers only.

Two further analyses examine the timing of the response. On 949 eligible subsequent responses, restarting the belief at the previous beam produced nearly the same predictions as carrying forward the earlier estimate. The fitted movement centers averaged only 0.19° apart. A separate gate analysis found that an unexpectedly successful catch increased the subsequent weight on the beam branch, but the additional interaction with the inferred previous strategy gained only 0.00032 nats [−0.00019, 0.00083]. [Subsequent movements and source noise](diagnostics/README.md) · [Feedback and strategy selection](strategy_credit/README.md)

## Fitting and reproduction

Each participant contributed 15 blocks of 99 next-location choices. Fold f held out blocks f, f+5 and f+10. Each fitted alternative used the same 12 training blocks and the archived training fold’s A2 noise setting. All 13 continuous A2 parameters were refitted for every rich alternative using the original ridge penalty on the five gate and three aim weights. Each augmented model was compared to its exact no-branch limit on the training objective. The delay rival uses the latest beam on the block’s first response, when no earlier beam is available. First-response surprise is zero. The strongest comparisons here condition on the A2 sensory-noise fit; the original nine-value noise grid was not searched anew for each branch.

All densities are normalized von Mises densities per degree. The stationary component uses concentration 3283. Each new width w uses concentration 3283/(1+w²), which enforces the same approximate 1° minimum. Candidate design and controls preceded these scores, while the overall research program had previously examined this dataset. The participant-level intervals are descriptive and unadjusted for multiple comparisons.

Run `python3 -B evaluate.py --jobs 5` and `python3 -B verify.py` from this directory. Run `python3 -B followup.py` for the equal-gain Bayesian variant. The evaluator imports the project core and compiles its own scorer and core library into the local `.work/` directory. It replays the exact archived null participant by participant. Independent SciPy calculations recovered every rich held-out prediction within 2 × 10⁻¹³ nats and the paper variants within 1.2 × 10⁻¹². Numerical integration and gradient checks are in the verification output.

- [Full fold parameters and paired comparisons](results.json)
- [Per-participant, per-fold scores and gains](folds.csv)
- [Per-response log densities, targets and signed movements](heldout.npz)
- [Verification, calibration and separation diagnostics](checks.json)
