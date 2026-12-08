# Eight exploratory ideas: results

Eight ideas about reward, surprise, confidence and movement were tested against the paddle data. This file collects their scores and a verdict on each. The four detailed write-ups it draws on are listed at the end.

**In short.** Six of the eight ideas do not improve the prediction of paddle location as stated. The ideas about reward (points, reward prediction error, loss asymmetry, reward history) find nothing that is not paddle width or hit-versus-miss under another name. Two ideas led somewhere:

- **Where the paddle lands (idea 8)** uncovered the largest effect found so far, though not the one the idea proposed. Modelling the aim and the scatter of a move takes the score from 3.430 to **3.254**, better for all 30 participants.
- **Paddle width as a readout of confidence (idea 7)** is clearly supported in the width people choose next, for all 21 participants who use both paddles.

## How the ideas were scored

- **Protocol.** The same as [`bayes/results.md`](../../../bayes/results.md): 30 participants, 15 blocks, 5 folds over blocks, 1,485 scored responses per participant. The score is the held-out log loss of the next paddle location, in nats; lower is better.
- **Harness, not engine.** Everything here was fitted in Python with the test harness in this folder (`README.md`), not with the engine in `bayes/core/`. The learner is held at each participant's `constant_noise` fit unless a row says its noise SD was refitted. **These are test scores.** Anything worth keeping has to be rebuilt as a model in `bayes/models/` and rerun there.
- **How well the harness tracks the engine.** With the learner fixed it reproduces `constant_noise` (3.4854), `response_by_outcome` (3.4678) and `response_by_position` (3.4295), to within 0.001 for every participant.
- **The reference.** Unless stated, an idea is compared with the current best formula for the chance of moving the paddle, `response_by_position`, called the **position formula** below (3.4295): after a caught beam, log odds of moving = floor + slope × *r* + a weight if the paddle moved on the previous response, where *r* is the error as a fraction of half the paddle's width; after a missed beam, one constant. Ideas that change the learner refit its noise SD, and are compared with the position formula refitted the same way (3.4294).
- **Reading the tables.** "Change" is the mean of each participant's own difference ± its standard error; negative is better. "Better / worse" counts participants. **Differences under about 0.003 are not findings**: that is the harness's resolution.
- **Fitted numbers.** Counted as in `bayes/results.md`: everything fitted per participant, including the learner's noise SD, so the position formula has 6. (The detailed write-ups for ideas 3, 5 and 8 leave the noise SD out when it is held fixed, so their counts are one lower.)
- **How much was run.** About 120 variants for location and 44 models for the width choice. With that many, a few small p-values are expected by chance, so the verdicts rest on patterns across variants. Every variant that was run is in the detailed write-ups, including the ones that failed.
- **Planned or added later.** Each idea had a primary version chosen before any fitting. Variants added after seeing results are marked "added later" wherever they appear.

## Summary

Scores are location log losses, except idea 7.

| Idea | Version tested | Held-out log loss | Compared with | Change | Better / worse | Verdict |
| :-- | :-- | :-: | :-: | :-: | :-: | :-- |
| 1. Points, not hit or miss | Chance of moving: position formula plus a term in points | 3.4274 | 3.4295 | −0.0021 ± 0.0017 | 14 / 16 | Not supported |
| | Evidence: one number scaling the weight of a beam with points lost | 3.4262 | 3.4294 | −0.0032 ± 0.0013 | 17 / 13 | Not supported: it follows paddle width, not points |
| 2. Reward prediction error | Chance of moving: position formula plus the prediction error | 3.4275 | 3.4295 | −0.0020 ± 0.0012 | 16 / 14 | Not supported |
| | Evidence: weight of a beam follows the prediction error | 3.4264 | 3.4294 | −0.0030 ± 0.0013 | 16 / 14 | Not supported |
| 3. The learner's surprise | Chance of moving: surprise in place of position on the paddle | 3.4835 | 3.4295 | +0.0540 ± 0.0077 | 3 / 27 | Not supported: position wins outright |
| | Evidence: weight of a beam follows its surprise | 3.4206 | 3.4294 | −0.0089 ± 0.0030 | 21 / 9 | Supported in a different form, modestly |
| 4. Losses loom larger | Chance of moving: separate weights for gains and losses | 3.4275 | 3.4295 | −0.0020 ± 0.0012 | 15 / 15 | Cannot tell: a loss and a miss are the same event |
| | Evidence: separate weights for gains and losses | 3.4229 | 3.4294 | −0.0066 ± 0.0016 | 22 / 8 | Not supported: it is paddle width, in the opposite direction |
| 5. Reward history | Chance of moving: running average of recent points | 3.4279 | 3.4295 | −0.0016 ± 0.0010 | 15 / 15 | Not supported as stated |
| | The same plus a running average of recent movement | 3.4198 | 3.4295 | −0.0097 ± 0.0024 | 23 / 7 | Supported in a different form: movement memory, not reward |
| | Evidence: weight of a beam follows recent points | 3.4286 | 3.4294 | −0.0008 ± 0.0006 | 18 / 12 | Not supported |
| 6. Surprise flattens the belief | Confidence after each beam follows its surprise | 3.4282 | 3.4294 | −0.0012 ± 0.0010 | 13 / 17 | Not supported |
| 7. Paddle width as a readout of confidence | **Width choice, not location (see note).** Previous width plus the last outcome | 0.298 | 0.347 | −0.049 ± 0.007 | 20 / 1 | Supported, and graded by how far off the beam was |
| 8. Where the paddle lands | Aim is a mix of the ideal location and the beam, weighted by surprise | 3.4213 | 3.4295 | −0.0082 ± 0.0026 | 22 / 8 | Supported weakly as stated |
| | Aim pulled toward the old location, with scatter that grows with the length of the move | **3.2540** | 3.4295 | −0.1755 ± 0.0120 | 30 / 0 | Supported in a different form: the largest effect found |

**Note on idea 7.** Its numbers are log losses for predicting the next paddle *width*, a two-way choice, for the 21 participants who use both paddles. On that scale 0.693 is a coin flip. They are not comparable with any other number in this file.

## What actually improved the location score

Ranked by size. This includes results that were not the idea as stated but came out of testing it. "Adds" is the number of fitted numbers beyond the reference.

| Rank | What | Came from | Log loss | Gain over the position formula | Better / worse | Adds | Planned or added later |
| :-: | :-- | :-: | :-: | :-: | :-: | :-: | :-- |
| 1 | Aim pulled toward the old location and the beam, with weights that depend on the relative error, **and** scatter with two widths that grow with the length of the move | 8 | 3.2540 | 0.176 ± 0.012 | 30 / 0 | 7 | Both parts planned before fitting, after a descriptive look at the data. All three combinations that were run are reported |
| 1a | The scatter part alone | 8 | 3.3373 | 0.092 ± 0.007 | 30 / 0 | 3 | Planned |
| 1b | The aim part alone | 8 | 3.3609 | 0.069 ± 0.009 | 29 / 1 | 4 | Planned |
| 1c | The simplest version of the aim: a pull toward the old location, with the learner's noise SD refitted | 8 | 3.3874 | 0.042 ± 0.008 | 26 / 4 | 1 | Added later |
| 2 | The paddle-width evidence weighting of `evidence_mult_width` combined with the position formula | 1 | 3.4182 | 0.011 ± 0.002 | 25 / 5 | 3 | Planned, as the "free" side of idea 1's test |
| 3 | A running memory of recent movement plus one of recent points, acting on every response | 5 | 3.4183 | 0.011 ± 0.003 | 25 / 5 | 2 | Planned |
| 3a | The movement memory alone (half-life 4 responses, caught beams) | 5 | 3.4237 | 0.006 ± 0.002 | 23 / 7 | 1 | Planned |
| 4 | Evidence weighted by the learner's surprise | 3, 6 | 3.4206 | 0.009 ± 0.003 | 21 / 9 | 1 | Planned |
| 5 | Aim mixed toward the beam, weighted by surprise | 8 | 3.4213 | 0.008 ± 0.003 | 22 / 8 | 2 | Planned (idea 8's primary test) |
| 6 | Separate evidence weights for gains and losses | 4 | 3.4229 | 0.007 ± 0.002 | 22 / 8 | 2 | Planned |

How to read this list:

- **Rank 1 is in a different class.** It is about fifteen times the next gain, and its two parts are separate improvements: each adds at least as much with the other in place as it does alone (the aim adds 0.083 beside the scatter and 0.069 alone; the scatter adds 0.107 beside the aim and 0.092 alone).
- **Ranks 4, 5 and 6 are not independent gains.**
  - Rank 4 shrinks to 0.002 ± 0.002 once the landing rule is in place, and it tracks the near-miss evidence weighting already in `bayes/results.md` (per-participant gains correlate 0.81).
  - Rank 5 shrinks to 0.003 ± 0.002 beside the richer landing rule.
  - Rank 6 is the paddle-width pattern of rank 2 under another name, and adds nothing to it (0.002 ± 0.002).
- **Ranks 1, 2 and 3 have not been combined with each other.** Whether the width weighting and the movement memory survive beside the landing rule is untested.
- **Everything else changed the score by less than 0.003:** points, the reward prediction error, expected points, gains against losses in the chance of moving, recent reward in the learner, and confidence driven by surprise.

## Idea 1: points lost, not hit or miss

**What was done.** A narrow-paddle catch pays 10 points, a wide-paddle catch 5, and a miss costs 10. If reward drives behaviour, a wide catch should act like a quarter of a miss. Points were added to the position formula, used in place of its caught/missed split, and used to scale the weight of each beam's evidence. The sharp test was one number tied to the points scale against a free weight per kind of trial.

| Variant | Fitted numbers | Log loss | Change | Better / worse |
| :-- | :-: | :-: | :-: | :-: |
| Position formula plus a term in points | 7 | 3.4274 | −0.0021 ± 0.0017 | 14 / 16 |
| Points in place of the caught/missed split | 6 | 3.4474 | +0.0179 ± 0.0037 | 8 / 22 |
| Evidence scales with points lost (one number) | 7 | 3.4262 | −0.0032 ± 0.0013 | 17 / 13 |
| Evidence: missed beams get their own multiplier (the plain hit-or-miss version) | 7 | 3.4261 | −0.0033 ± 0.0013 | 16 / 14 |
| Evidence: free multipliers for narrow misses, wide misses and wide catches | 9 | 3.4182 | −0.0113 ± 0.0025 | 25 / 5 |

**Verdict: not supported.**

- In the chance of moving, a wide catch behaves like a narrow catch at the same position on the paddle. Forcing the points scale is 0.020 ± 0.005 worse than leaving it free.
- In the evidence, the points rule is indistinguishable from the plain hit-or-miss rule (0.0001 apart), and free weights beat it by 0.008 ± 0.002 (23 of 30).
- The free weights do not follow the points ordering. Medians relative to a narrow catch: narrow miss 0.85, wide catch 0.57, wide miss 0.48. A wide catch, which pays +5, is down-weighted more than a narrow miss, which costs 10. A wide catch falls between a narrow catch and a miss for only 7 of the 24 participants who used both paddles.

**Main caveat.** Points and paddle width are the same variable for caught beams, so fit alone cannot separate them; the verdict rests on the direction and ordering of the effect. Six participants used one paddle on more than 95% of trials and say nothing about this.

## Idea 2: reward prediction error

**What was done.** The reward prediction error is the points received minus the points the learner expected from the participant's paddle before the beam landed. It was added to the position formula, used in place of parts of it, and used as an evidence weight. Expected points were also tested alone, since they are the only new ingredient.

| Variant | Fitted numbers | Log loss | Change | Better / worse |
| :-- | :-: | :-: | :-: | :-: |
| Position formula plus the prediction error | 7 | 3.4275 | −0.0020 ± 0.0012 | 16 / 14 |
| Position formula plus expected points only | 7 | 3.4292 | −0.0003 ± 0.0004 | 15 / 15 |
| Prediction error in place of the caught/missed split | 6 | 3.4634 | +0.0339 ± 0.0055 | 2 / 28 |
| Prediction error in place of position and the split | 5 | 3.5207 | +0.0912 ± 0.0106 | 1 / 29 |
| Evidence weight follows the prediction error | 7 | 3.4264 | −0.0030 ± 0.0013 | 16 / 14 |
| Evidence weight follows expected points only | 7 | 3.4293 | −0.0001 ± 0.0006 | 9 / 21 |

**Verdict: not supported.** The prediction error carries almost nothing beyond the outcome itself. Its sign is the outcome on every trial, and 90% of its variance is between the three kinds of trial (narrow catch, wide catch, miss). The one new ingredient, how many points the learner expected, has no detectable effect in either place. A control added later confirms it: the prediction error adds nothing to free weights per kind of trial (+0.0007 ± 0.0012).

**Main caveat.** Expected points come from the model's learner, not from anything the participant reported. If participants' own expectations differ, the prediction error is mismeasured.

## Idea 3: surprise from the learner's point of view

**What was done.** The learner's surprise is how improbable the beam was under its prediction, ignoring the paddle. It was swapped in for position on the paddle in the position formula, along with three in-between measures, to see which ingredient matters. It was also used as an evidence weight in the learner.

| What stands in for position on the paddle (caught beams) | Fitted numbers | Log loss | Change | Better / worse |
| :-- | :-: | :-: | :-: | :-: |
| Position: error ÷ half the paddle's width (the reference) | 6 | 3.4295 | | |
| Error from the paddle's centre in degrees | 6 | 3.4465 | +0.0170 ± 0.0034 | 7 / 23 |
| Distance from where the learner expected the beam ÷ half the paddle's width | 6 | 3.4712 | +0.0417 ± 0.0063 | 2 / 28 |
| The learner's surprise (primary test) | 6 | 3.4835 | +0.0540 ± 0.0077 | 3 / 27 |
| Position and surprise together | 7 | 3.4286 | −0.0009 ± 0.0006 | 16 / 14 |
| **In the learner:** evidence weighted by surprise (primary test) | 7 | 3.4206 | −0.0089 ± 0.0030 | 21 / 9 |

**Verdict.**

- **For whether people move: not supported.** Surprise gives back almost all of what the position formula gained (3.4835, against 3.4854 for the paper's formula), and adds nothing to position. What matters most is the reference point: measuring from the participant's own paddle instead of from the learner's expectation is worth 0.042, and using the paddle's width as the unit is worth another 0.017. Surprise also loses among the 9 participants who mostly used one paddle (by 0.024 ± 0.010), so this is not only a paddle-width effect.
- **For how far the belief shifts: supported, modestly.** Weighting evidence by surprise gains 0.009, and surprising beams count for more for 20 participants (less for 6). The gain is the same under the paper's move formula (3.4765 against 3.4853), so it does not overlap with the move-probability improvements.

**Main caveat.** The evidence gain is concentrated (the top three participants supply 56%; the median participant gains 0.003). It is the near-miss finding of `bayes/results.md` again, and it shrinks to 0.002 once the landing point is modelled (idea 6). Surprise is computed from one fixed learner.

## Idea 4: losses loom larger

**What was done.** A catch is always better than the learner expected and a miss always worse, so "separate weights for positive and negative prediction errors" means one weight on the size of the gain after a catch and one on the size of the loss after a miss.

| Variant | Fitted numbers | Log loss | Change | Better / worse |
| :-- | :-: | :-: | :-: | :-: |
| Position formula plus gain and loss weights | 8 | 3.4275 | −0.0020 ± 0.0012 | 15 / 15 |
| Gain and loss weights in place of the caught/missed split | 7 | 3.4450 | +0.0155 ± 0.0046 | 6 / 24 |
| Evidence: gain and loss weights | 8 | 3.4229 | −0.0066 ± 0.0016 | 22 / 8 |
| Evidence: free weights per kind of trial plus gain and loss weights (added later) | 11 | 3.4165 | −0.0129 ± 0.0027 | 24 / 6 |

**Verdict.**

- **Chance of moving: cannot tell.** People react far more to a miss than to a catch, but a loss and a miss are the same event in this task, and the reaction to a miss is at a ceiling (about 95%) whatever its size. With the caught/missed constants present, splitting the weight adds 0.0000 ± 0.0004.
- **Evidence: not supported.** The 0.007 gain is the paddle-width pattern again: narrow catches are large gains (5.4 points above expectation on average) and wide catches small ones (1.0), so the rule reproduces "wide-paddle evidence counts less". Free weights per kind of trial alone do better (3.4182), adding gain and loss weights to them changes the score by −0.0016 ± 0.0015, and the loss weight exceeds the gain weight for only 4 of 30 participants, the opposite of the idea.

**Main caveat.** This task cannot separate loss aversion from "the beam visibly missed". A design in which a miss could still be a gain would be needed.

## Idea 5: reward history

**What was done.** Two running averages were built from what came before each trial: recent points, and recent movement (whether the paddle moved on each response). The comparison that matters is reward memory against movement memory of the same length, because misses cause moves. Both were also tried in place of the position formula's "moved on the previous response" term, and recent points were tried as an evidence weight in the learner. Half-lives of 2, 4, 8 and 16 trials were run; 4 was the primary choice.

| Variant (half-life 4, caught beams unless stated) | Fitted numbers | Log loss | Change | Better / worse |
| :-- | :-: | :-: | :-: | :-: |
| Recent points (primary test) | 7 | 3.4279 | −0.0016 ± 0.0010 | 15 / 15 |
| Recent movement | 7 | 3.4237 | −0.0058 ± 0.0019 | 23 / 7 |
| Both (primary test) | 8 | 3.4198 | −0.0097 ± 0.0024 | 23 / 7 |
| Both, acting on every response | 8 | 3.4183 | −0.0112 ± 0.0029 | 25 / 5 |
| Recent points in place of "moved on the previous response" | 6 | 3.4444 | +0.0149 ± 0.0037 | 7 / 23 |
| Recent movement in place of "moved on the previous response" | 6 | 3.4267 | −0.0028 ± 0.0020 | 21 / 9 |
| No history term at all | 5 | 3.4459 | +0.0164 ± 0.0033 | 4 / 26 |
| **In the learner:** evidence weighted by recent points (primary test) | 7 | 3.4286 | −0.0008 ± 0.0006 | 18 / 12 |

**Verdict.**

- **Not supported as stated.** On its own, recent reward is not a finding. On top of recent movement it adds 0.004 ± 0.001 (19 of 30), just over the line, and in the opposite direction to the idea: the weight is positive for 23 of 30 participants, so people move *more* after doing well.
- **Persistence is movement history, not reward history.** Recent points in place of the previous-response term is as bad as no history at all. A four-response movement memory replaces that term with no loss, and adds 0.006 beside it.
- **Reward history does not change learning.** The learner-side version changes nothing, with no consistent direction (15 participants each way).
- The spans differ: the reward effect is short (best at half-lives 2 to 4), movement memory longer (equally good from 4 to 16).

**Main caveat.** The positive sign may be engagement, not reward: stretches in which a participant is tracking closely would produce both more catches and more small adjustments. Controls added later show a plain catch rate does as well as points (so the 10-against-5 payoff is not what carries it) and that the effect shrinks to 0.003 with paddle width and the true noise level controlled. The reward effect is at the limit of what the harness can resolve.

## Idea 6: surprise changes the next trial, not this one

**What was done.** After each beam the learner's belief was raised to a confidence power that depends on how surprising the beam was (the hypothesis: a surprising beam flattens the belief, so the learner reacts more to what comes next). The noise SD was refitted with it. The same hypothesis in its other form was tested alongside: the surprising beam itself gets more weight. The confidence rule used a fast approximate learner, so it was repeated with the engine's exact learner as a check.

| Variant | Fitted numbers | Log loss | Change | Better / worse |
| :-- | :-: | :-: | :-: | :-: |
| Confidence follows surprise, level and slope fitted (primary test) | 8 | 3.4282 | −0.0012 ± 0.0010 | 13 / 17 |
| Confidence follows surprise, slope only | 7 | 3.4281 | −0.0013 ± 0.0009 | 15 / 15 |
| The same rule with the engine's exact learner, slope only | | 3.4279 | −0.0016 ± 0.0008 | 17 / 10 |
| Evidence weight follows surprise | 7 | 3.4206 | −0.0088 ± 0.0031 | 20 / 10 |
| Evidence weight follows surprise, with idea 8's landing rule already in place | 11 | 3.3556 | −0.0021 ± 0.0018 | 16 / 14 |

The last row is compared with the landing rule alone, noise SD refitted (3.3577). The exact-learner row is compared with a noise-SD-only search on the same small grid (3.4295).

**Verdict: not supported.** Surprise does not flatten the belief for the next trial. The change is about 0.001 however the rule is written, with either move formula, and the exact check agrees. The fitted slope's median is slightly positive, the opposite of the hypothesis, and is not pinned down (negative for 12 participants, positive for 18). Of the two ways of stating the idea, the data prefer "a bigger correction now" (0.009) over "a flatter belief afterwards", but most of that is the landing-point misfit of idea 8 seen through the learner: it shrinks to 0.002 once the landing point is modelled.

**Main caveat.** The primary variant spends 39% of trials outside the range where the approximate learner is reliable, because a free level lets the fit trade a very large noise SD against a low power. The conclusion rests on the slope-only fit and the exact check, which do not have that problem. It is a null for confidence and evidence weights that vary smoothly with surprise; a learner that mixes a drifting and a jumping account of the beam was not tested.

## Idea 7: paddle width as a readout of confidence

**All numbers in this section are log losses for predicting the next paddle width, and are not comparable with the location log losses elsewhere.**

**What was done.** The next width (narrow or wide) was predicted from the previous width and one or more things about the last trial, with the same participants, blocks and folds. Width is very sticky (it changes on 9.1% of responses, against 69.8% for location), so "same as last time" is the baseline to beat. Results are for the 21 participants who used each paddle on 20 to 80% of trials; the other 9 almost never switch.

| Model | Fitted numbers | Width log loss | Change from stickiness | Better / worse |
| :-- | :-: | :-: | :-: | :-: |
| The participant's base rate | 1 | 0.679 | | |
| Stickiness: a switch rate per width | 2 | 0.347 | | |
| The authors' rule (the learner's best width when the paddle moves) | 3 | 0.314 | −0.033 ± 0.004 | 20 / 1 |
| Stickiness plus the last outcome | 3 | 0.298 | −0.049 ± 0.007 | 20 / 1 |
| Stickiness plus points received | 3 | 0.298 | −0.049 ± 0.007 | 20 / 1 |
| Stickiness plus the reward prediction error | 3 | 0.302 | −0.045 ± 0.007 | 21 / 0 |
| Stickiness plus the learner's surprise | 3 | 0.287 | −0.059 ± 0.008 | 20 / 1 |
| Stickiness plus the size of the error | 3 | 0.283 | −0.064 ± 0.009 | 20 / 1 |
| Stickiness plus the error relative to the paddle | 3 | 0.276 | −0.071 ± 0.009 | 20 / 1 |
| Best model tried (width × outcome, error size, the main learner's expected gain from the wide paddle, recent misses and widths) | 8 | 0.265 | −0.082 ± 0.010 | 20 / 1 |

**Verdict: supported.** "A catch builds confidence, a miss weakens it" shows up clearly in width choices.

- After a miss with the narrow paddle people switch to the wide one 36.4% of the time, against 4.9% after a catch. After a catch with the wide paddle they switch to the narrow one 14.6% of the time, against 2.1% after a miss. Both go the same way for all 21 participants.
- **It is graded, not hit-or-miss.** Widening rises smoothly with how far off the beam was (2.5% after errors under 10°, 62.7% after 60 to 90°), with no step at the paddle's edge. Once distance is in the model, the outcome adds nothing (−0.0015 ± 0.0009).
- **Points and reward prediction error add nothing** beyond the outcome (−0.0005 ± 0.0005 for the prediction error).
- **Width reads out expected noise, not uncertainty about the mean.** People use the wide paddle 62.8% of the time when the hidden noise is high against 41.9% when it is low (20 of 21), and with the wide paddle they correct their location *less* after a large miss (0.59 of the error against 0.73; 18 of 21). The confidence-power models in `bayes/results.md` modelled the other kind of confidence, where a miss should lead to bigger corrections, which is why they found nothing.

**Main caveat.** The distance measures (error size, error relative to the paddle, the learner's surprise) are highly correlated and cannot be told apart here. The surprise and prediction error come from the constant-noise learner, which does not track noise; a noise-tracking learner might behave differently and was not tried. For all 30 participants the gains are smaller and the 9 who rarely switch get slightly worse.

## Idea 8: where the paddle lands when it moves

**What was done.** First a descriptive look at the 30,669 moved responses on held-out blocks. Then, with the position formula kept for whether the paddle moves, the rule for where a move is aimed and how it scatters was changed. The primary test was the idea as stated: a mix of the learner's ideal location and the beam, weighted by surprise.

What the data look like:

- On average people land on the learner's ideal location, with no overshoot toward the beam, and the same after a catch as after a miss.
- The paddle's old location pulls the landing point: in a direct regression its weight is 0.41, positive for all 30 participants.
- The scatter is not one bell curve. Its SD is 12° for moves with under 20° to go, 18° for 20 to 40°, and 31° beyond; 1.3% of landings are more than 3 SD from the ideal, where a bell curve gives 0.3%.

| Variant | Fitted numbers | Log loss | Change | Better / worse | Loss on moved responses |
| :-- | :-: | :-: | :-: | :-: | :-: |
| The position formula (reference): aim at the ideal location, one scatter width | 6 | 3.4295 | | | 4.286 |
| **Aim** | | | | | |
| A fixed mix of the ideal location and the beam | 7 | 3.4290 | −0.0005 ± 0.0002 | 20 / 10 | 4.286 |
| Mix of ideal and beam, weighted by surprise (primary test) | 8 | 3.4213 | −0.0082 ± 0.0026 | 22 / 8 | 4.275 |
| Mix of the ideal and the old location (added later) | 7 | 3.4058 | −0.0237 ± 0.0052 | 26 / 4 | 4.252 |
| The same with the learner's noise SD refitted (added later) | 7 | 3.3874 | −0.0421 ± 0.0080 | 26 / 4 | |
| Mix of three points: ideal, beam, old location | 8 | 3.3884 | −0.0411 ± 0.0076 | 26 / 4 | 4.227 |
| Three points, weights depending on the relative error | 10 | 3.3609 | −0.0686 ± 0.0093 | 29 / 1 | 4.187 |
| The same plus a surprise term (added later) | 11 | 3.3578 | −0.0717 ± 0.0093 | 29 / 1 | 4.182 |
| No learner: a fixed fraction of the way from the old location to the beam (added later) | 6 | 3.4039 | −0.0256 ± 0.0086 | 21 / 9 | 4.249 |
| No learner: that fraction depends on the relative error (added later) | 7 | 3.3778 | −0.0518 ± 0.0090 | 29 / 1 | 4.211 |
| **Scatter** | | | | | |
| Two widths: a narrow scatter plus a share of much wider landings | 8 | 3.3860 | −0.0435 ± 0.0057 | 29 / 1 | 4.223 |
| One width that grows with the distance the move has to go | 7 | 3.3729 | −0.0566 ± 0.0073 | 28 / 2 | 4.204 |
| Both: two widths, growing with distance | 9 | 3.3373 | −0.0922 ± 0.0073 | 30 / 0 | 4.153 |
| **Aim and scatter together** | | | | | |
| Surprise-weighted mix with the two-width, growing scatter | 11 | 3.3294 | −0.1001 ± 0.0071 | 30 / 0 | 4.141 |
| Three-point mix with that scatter | 11 | 3.2681 | −0.1614 ± 0.0119 | 30 / 0 | 4.052 |
| Three-point mix by relative error with that scatter | 13 | **3.2540** | −0.1755 ± 0.0120 | 30 / 0 | 4.032 |

The row with the noise SD refitted is compared with the position formula refitted the same way (3.4294); the others with the position formula at 3.4295.

**Verdict: supported in a different form.**

- **The question as asked.** After a surprising miss people neither overshoot nor undershoot much. They land slightly short of the ideal after unsurprising beams and reach it after very surprising ones. That is worth 0.008 as the only change and 0.003 ± 0.002 once the aim accounts for the old location and the size of the error.
- **What it uncovered instead.** Two things about a move are badly described by the current model.
  - **The aim is pulled toward where the paddle already is.** The weight on the old location is positive for 29 of 30 participants, stable across a participant's folds, and strongest after small errors.
  - **The scatter grows with the length of the move and has a wide component.** The growth with distance is there for all 30 participants.
- **The weight on the beam is a faster learner in disguise.** Refitting the learner's noise SD with only the old-location pull does as well as the three-point mix (3.3874 against 3.3863; difference 0.0011 ± 0.0007), and the fitted noise SD falls from a median of 16.5 to 8.8. So the picture is a learner that updates faster than `constant_noise` says, with responses held back toward the paddle's current position.
- **How much of the misfit it recovers.** The loss on moved responses was 4.29 under the position formula and is 4.03 under the combined rule. About 90% of the combined gain is on moves of 2 to 20°. The loss on responses that stayed barely changes (1.45 to 1.46).

**Main caveat.** The planned variants were chosen before fitting but after the descriptive look at all the data, and five variants were added after seeing results. The scores are on held-out blocks, so the size of the effect is not in doubt, but the particular forms (weights linear in the relative error, scatter as a power of distance, two widths) are one reasonable choice among several. The combined rule fits 13 numbers per participant on about 1,190 training responses. "Pulled toward the old location" has more than one reading (partial adjustment, a belief anchored on the paddle, or many small corrective tweaks), and the fits cannot tell these apart.

## Conclusions across the ideas

- **Behaviour follows the visible outcome, not reward in points.** Points, the reward prediction error, expected points and gain-against-loss weights each change the location score by 0.002 or less when added to the position formula, and points, the prediction error and the gain-against-loss weights are clearly worse when they replace hit-or-miss (+0.016 to +0.034). In width choices, points score the same as the outcome (0.298 each).
- **Behaviour follows where the beam landed on the participant's own paddle, not the learner's statistical surprise.** Surprise in place of position costs 0.054 (worse for 27 of 30), and adds 0.0009 to it.
- **Every apparent reward effect on the evidence turned out to be paddle width.** Free weights per kind of trial beat the points rule by 0.008, with an ordering points cannot produce (a wide catch is down-weighted more than a narrow miss).
- **Paddle width is where confidence shows up, graded by how far off the beam was.** A miss leads to widening for all 21 two-paddle participants, the effect rises smoothly with distance, and the outcome adds nothing once distance is in the model.
- **The confidence that width reads out is expected noise.** With the wide paddle people correct less after a large miss (0.59 of the error against 0.73), which is the opposite of what a flattened belief about the mean would do; surprise-driven confidence about the mean changes the location score by 0.001.
- **Persistence is about movement, not reward.** A four-response movement memory can replace "moved on the previous response" with no loss, and recent points cannot (+0.015).
- **The largest remaining misfit was where the paddle lands, and it is not an effect of surprise.** It is a pull toward the old location plus scatter that grows with the length of the move: 0.176 together, against 0.008 for the surprise-weighted mix.
- **A landing rule with no learner in it does as well as aiming at the Bayesian ideal location, and the learner only helps once it is allowed to be faster.** Aiming a fixed 0.62 of the way from the old location to the beam scores 3.4039: 0.026 ± 0.009 better than aiming at the `constant_noise` learner's ideal (better for 21 of 30), and the same as adding an old-location pull to that ideal (3.4058; difference 0.002 ± 0.005). The learner does add something with its noise SD refitted beside the pull (3.3874; 0.017 ± 0.004 better than the no-learner rule, 24 of 30), and when the weights depend on the relative error (3.3609 against 3.3778; 0.017 ± 0.004, 24 of 30). Both no-learner rules were added after seeing results.

## What would be worth building in the engine

In order. Each expected gain is the harness's, and each should be treated as provisional until rerun in the engine.

1. **The landing rule and scatter shape (idea 8).**
   - **Expected gain:** about 0.16 to 0.18 over `response_by_position`, for essentially every participant.
   - **A sensible first build:** a pull toward the old location with the learner's noise SD fitted freely (one added number, 0.042), then the scatter (three more, 0.092 on its own), then weights that depend on the relative error.
   - **What it needs:** a response model whose aim is a weighted mix of supplied locations and whose scatter can differ by response. The engine's response model has one aim and one width.
   - **Main risk:** the forms were chosen with the data in view. The learner's noise SD changes a great deal when it is refitted beside the pull (16.5 to 8.8), so the learner-side findings in `bayes/results.md` may not carry over unchanged.
2. **The paddle-width evidence weighting with the position formula (from idea 1).**
   - **Expected gain:** 0.011, for 25 of 30 participants.
   - **What it needs:** nothing new. Both pieces exist in the engine; it is a model script.
   - **Main risk:** `evidence_mult_width` has several optima and thin data for some participants, as `bayes/results.md` notes.
3. **A movement memory in the chance of moving (from idea 5).**
   - **Expected gain:** 0.006 for the movement memory alone, 0.011 with a recent-points or recent-catch term and acting on every response.
   - **What it needs:** one or two more columns in the engine's existing column model. No C++ change.
   - **Main risk:** the reward part is small, at the harness's resolution, and may be engagement.
4. **Evidence weighted by surprise (ideas 3 and 6).**
   - **Expected gain:** 0.009 on the position formula, but only 0.002 once the landing rule is in. Build it only if it survives a re-test beside item 1.

**Not worth building:** points or the reward prediction error in either place, separate gain and loss weights, recent reward in the learner, and confidence driven by surprise.

**Re-test before trusting:**

- **Do items 2 and 3 survive beside item 1?** None of the three has been combined with another. The surprise-weighted evidence did not survive (0.009 fell to 0.002), so this is a real question.
- **The variants added after seeing results:** the old-location pull on its own and with the noise SD refitted, the two no-learner rules, the surprise terms on the richer landing rule, and the control rows in ideas 2, 4 and 5.
- **The approximate learner.** It is exact for evidence weights, which was checked. It is unreliable for confidence powers with a free level; that conclusion rests on the slope-only fit and the exact check.
- **Everything, in the engine.** No number in this file is an engine run. The engine refits the noise SD jointly, which the harness does only where a row says so.
- **Idea 7 with a noise-tracking learner.** The width results suggest people do track noise, which no model in the top of `bayes/results.md` does. Whether a learner that tracks noise predicts width, or location on wide-paddle trials, better than the constant-noise one was not tested.

## Files

All under `966/final/scratch/claude/lab/`.

| File | Contents |
| :-- | :-- |
| `README.md` | The harness: how it works, how to test an idea, and how it was verified against the engine |
| `results/ideas_1_2_4.md` | Points, reward prediction error, loss asymmetry: every variant (34 fits) |
| `results/ideas_3_5.md` | The learner's surprise, reward history: every variant (51 fits) |
| `results/ideas_6_8.md` | Surprise-driven confidence, where the paddle lands: every variant, with the descriptive tables |
| `results/idea_7.md` | Paddle width as a readout of confidence: every model |
| `results/*.json` | One file per variant, with per-participant held-out losses and paired comparisons |
| `results/*_output.txt`, `results/*.log` | The printed output of each run |
| `ideas/reward_*.py` | Scripts for ideas 1, 2 and 4 |
| `ideas/surprise_*.py`, `ideas/history_*.py` | Scripts for ideas 3 and 5 |
| `ideas/confidence_*.py`, `ideas/landing_*.py` | Scripts for ideas 6 and 8 |
| `ideas/width_*.py` | Scripts for idea 7 |
| `protocol.py`, `fit.py`, `exact.py`, `gauss.py` | The harness itself |
| `cache/` | Cached learner quantities and fitted values |

Every score quoted in this file was checked against the saved result files; the write-ups and their saved results agree.
