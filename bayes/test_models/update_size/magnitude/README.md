# Does a larger overshoot change how much the next beam teaches?

If a failed move went too far, the proposed learner gives the next independent beam more weight. If the move fell short, it gives that next beam less weight. Here the size of the change grows with the distance by which the paddle missed catching the original beam. The directional model **lost 0.00027 nats per held-out next location** against a learner that already knew whether the participant missed and by how much (95% paired participant interval −0.00062 to +0.00007, two-sided p = .117). It improved predictions for six people, tied for ten and worsened them for fourteen.

Only 3,607 of 44,550 scored responses had a preceding miss and movement that could be classified as an overshoot or undershoot. On those responses the directional model lost 0.00104 nats [−0.00475, +0.00267]. The largest numerical loss was after overshoots. There were only 750 such observations.

| Preceding miss or movement | Responses | Directional gain over sign-blind [95% interval] |
|---|---:|---:|
| All | 44,550 | −0.00027 [−0.00062, +0.00007] |
| Overshot | 750 | −0.01395 [−0.03148, +0.00359] |
| Undershot | 2,857 | +0.00014 [−0.00283, +0.00310] |
| Unclassified, including catches and stays | 40,943 | −0.00028 [−0.00054, −0.00002] |
| Classified, <10° past the edge | 1,469 | −0.00017 [−0.00261, +0.00227] |
| Classified, 10° to <30° past | 1,439 | −0.00061 [−0.00675, +0.00553] |
| Classified, ≥30° past | 699 | −0.00165 [−0.02600, +0.02271] |
| Classified with narrow paddle | 2,852 | −0.00184 [−0.00902, +0.00533] |
| Classified with wide paddle | 755 | −0.00424 [−0.01339, +0.00491] |

The interval first averages the available trial-level log-density differences for each participant, then uses a paired t interval across participants. The primary comparison is the first row. Subset estimates and control comparisons are descriptive. Some earlier signed updates can carry into the unclassified group.

## Which learner made better predictions?

| Learner | Mean held-out loss |
|---|---:|
| Ordinary Bayesian learner, frozen one-width response | 3.485384 |
| Miss and unsigned severity, sign blind | 3.485570 |
| **Proposed direction proportional to severity, retained** | **3.485845** |
| Opposite direction proportional to severity, retained | 3.486068 |
| Either sign proportional to severity, retained | 3.486350 |
| Proposed direction with constant signed magnitude, unsigned severity still present | 3.485920 |
| Proposed severity effect on the current report, unsigned posterior stored, refitted | 3.485192 |
| Same report-only control at the retained fit’s coefficients | 3.485584 |

The proposed direction gained +0.00022 [−0.00020, +0.00065] over the opposite direction. Letting the directional effect grow with severity gained +0.00007 [−0.00031, +0.00046] over a fixed-sized directional shift. Both models retained the unsigned severity and miss terms. The freely signed branch selects the more successful direction on training blocks for each person and fold. Its held-out score also worsened.

To test persistence, the report-only control uses the same signed weighting for the current report but stores the unsigned posterior for the future. The fully recursive model lost 0.00065 [−0.00134, +0.00004] against the independently fitted control and 0.00026 [−0.00049, −0.00003] against the control with its own frozen coefficients. On 2,887 responses following a triggered report without a new signed cue, recursive versus frozen report-only gained −0.00357 [−0.00777, +0.00062]. The average absolute difference between the models' ideal targets on that subset was 0.29°. This comparison gives little support to storing the signed adjustment as an enduring change in the inferred source.

## The trial clock and size rule

On trial t, define d as the signed shortest displacement from the previous paddle to the current one and u as the displacement from that same previous paddle to beam t. An eligible miss requires nonzero d and u pointing along the same shortest arc. For |d|>|u| it is an overshoot (s=+1); for |d|<|u| it is an undershoot (s=−1). Catches, stays, opposite-way moves, ties, nearly antipodal displacements, or absence of an earlier paddle receive s=0. For eligible misses define m as the excess beyond the successful interval, |d−u| minus the chosen half-width, divided by 30° and capped at one. Other outcomes have m=0. Clipped excess agrees with shortest circular residual beyond the actual edge to numerical precision for all classified observations.

Let I be the indicator of any miss, even an unclassified one. Beam t+1 receives likelihood exponent

$$
   \beta_{t+1}=2^{aI_t+b m_t+k s_t m_t}.
$$

The estimate after observing that independent beam predicts the position of paddle t+2. Its actual next beam angle or subsequent paddle is never used to classify the earlier movement. Every block starts with the ordinary prior. The first two scored transitions cannot have a signed cue. The paper’s original circular one-width move/stay law, motor parameters, and constant-noise SD are held fixed at their archived training-fold estimates. The same drift applies in all arms. A higher exponent is equivalent to a narrower effective observation likelihood for that beam. The sign rule tests a difference in evidence weighting conditional on timing and geometry. It cannot identify a participant's retrospective judgment of a past action.

Each of 150 participant-folds uses all 12 training blocks to select a and b from {−0.5, 0, +0.5} and the directionally constrained k from {0, .25, .5, 1}, scoring every combination with the exact circular Bayesian observer. The reverse and free controls admit the corresponding negative grid. The sign-only arm replaces s m with s. The transient control reselects all three coefficients. A participant's other three blocks supply the held-out scores. The sign-blind model is nested at k=0. No Gaussian screening approximation was required.

Across folds the proposed fit selected k>0 in 64/150 cases. The estimated mean exponent at 10° beyond either edge was 1.24 after overshooting and 1.09 after undershooting. At 30° or more it was 1.68 versus 1.13. Only 46/150 fits put the two exponents strictly on opposite sides of 1 at that severity, and 86 folds put them at the same value. Across the naturally observed overshoots and undershoots, average fitted exponents were 1.33 and 1.10, respectively. These averages describe training choices; when undershoots average above 1 the fitted rule has not established absolute downweighting.

## A wrapped example and recovery checks

Suppose the old paddle is at 350°, the new beam lands at 60°, and the new paddle has a 30° half-width. Moving to 120° overshoots, while moving to 0° undershoots. Both miss the edge by 30°. With a=b=0 and k=1 the next beam gets exponents 2 and ½. For identical beams 0°, 60°, 120° and an observer SD of 18°, the ordinary target after the third beam is 84.6°. The two weighted targets are 97.4° and 70.5°. After another beam at 80° with exponent 1, the retained targets are still 88.5° and 76.2°. Discarding the signed update gives 82.0° in both cases.

In a sequential simulation on fixed experimental beam/width schedules, new paddles were sampled from the normalized response law and each subsequent cue was recomputed from those simulated choices. With 5,940 training and 2,970 held-out transitions, a true k=1 was recovered as 1, with +0.00113 nats per location over the sign-blind fit. A true k=0 yielded 0 and tied the blind model. These two runs verify behavior in known cases, not the power of the participant-level design. Every held-out model score replays exactly. Independent core likelihoods agreed within 1.2 × 10⁻¹² nats, numerical integration of the response density gave 1, and future-beam and future-paddle replacements left the earlier label unchanged.

Run `python3 -B evaluate.py` followed by `python3 -B verify.py`. `heldout.npz` contains 30×15×99 log densities for each model, aligned trial covariates, exponents and target predictions. `results.json` contains participant IDs and losses, all fold fits, and paired contrasts. The keys `candidate`, `rival`, `reverse`, `free` and `neutral` are aligned with the shared analysis. `checks.json` stores replay, normalization, timing and recovery checks. [Frozen design and peer exchange](../../../../comms/update_size_magnitude.md)
