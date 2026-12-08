# Ideas 3 and 5: the learner's surprise, and reward history

These are exploratory tests run in the lab harness (`scratch/claude/lab/`), not engine results. They use the same participants, folds and score as `bayes/results.md`: 30 participants, 5 folds over blocks, held-out log loss of the next paddle location, lower is better. The learner is held at each participant's `constant_noise` fit unless a row says the noise SD was refitted.

The baseline throughout is the current best formula for the chance of moving the paddle, called **position** here (`response_by_position` in the engine, 3.4295):

- after a caught beam, log odds of moving = floor + slope × *r* + a weight if the paddle moved on the previous response, where *r* is the error as a fraction of half the paddle's width;
- after a missed beam, one constant.

"Fitted numbers" counts everything fitted per participant except the learner's noise SD when it is held fixed (so the baseline has 5: four weights and the scatter of a move). Differences smaller than about 0.003 are not findings. Every variant that was run is listed.

## Idea 3: does behaviour follow the learner's surprise, or the visible outcome?

**Verdict.** For whether people move, position on the paddle wins outright and surprise adds nothing to it. For how far the belief shifts, surprise does have a modest effect: surprising beams are weighted more.

### The head-to-head: one measure at a time in place of position

Each row keeps the baseline formula and swaps only the term in *r*. The four alternatives differ from position in two ways: where "off" is measured from (the paddle's centre, or where the learner expected the beam), and in what units (half the paddle's width, degrees, or the learner's own spread).

| What stands in for position, on caught beams | Held-out log loss | Change from position | Better / worse | p (t-test / Wilcoxon) | Among the 21 who used both paddles | Among the 9 who mostly used one |
| :-- | :-: | :-: | :-: | :-: | :-: | :-: |
| **Position** (the baseline): error ÷ half the paddle's width | 3.4295 | | | | | |
| Error from the paddle's centre in degrees, ignoring the paddle's width | 3.4465 | +0.0170 ± 0.0034 | 7 / 23 | <0.001 / <0.001 | +0.0225 ± 0.0039 (19 of 21 worse) | +0.0043 ± 0.0043 (4 of 9 worse) |
| Distance of the beam from where the learner expected it ÷ half the paddle's width | 3.4712 | +0.0417 ± 0.0063 | 2 / 28 | <0.001 / <0.001 | +0.0507 ± 0.0076 (21 of 21 worse) | +0.0209 ± 0.0081 (7 of 9 worse) |
| Distance of the beam from where the learner expected it ÷ the learner's own spread | 3.4783 | +0.0488 ± 0.0071 | 3 / 27 | <0.001 / <0.001 | +0.0604 ± 0.0082 (20 of 21 worse) | +0.0217 ± 0.0091 (7 of 9 worse) |
| **The learner's surprise** (minus log probability of the beam). *Primary test* | 3.4835 | +0.0540 ± 0.0077 | 3 / 27 | <0.001 / <0.001 | +0.0670 ± 0.0087 (20 of 21 worse) | +0.0235 ± 0.0100 (7 of 9 worse) |

- **Surprise loses by 0.054**, and is worse for 27 of 30 participants. That gives back nearly all of what the position formula gained: the surprise version scores 3.4835, and the paper's own formula scores 3.4854.
- **The reference point matters most.** Measuring from where the learner expected the beam, even in units of the paddle's width, costs 0.042. People react to where the beam landed on their own paddle, not to how far it was from a statistical expectation.
- **The paddle's width matters too.** Measuring from the paddle's centre but in plain degrees costs 0.017. This is the closest thing to a surprise the participant could feel (the paddle is where they expected the beam), and it still loses.
- **It does not hinge on paddle width alone.** The gaps are larger among the 21 participants who used both paddles, where position and surprise come apart most, but surprise also loses among the 9 who mostly used one paddle (0.024, worse for 7 of 9). For those 9, degrees and position are nearly the same thing, and they score the same.
- On caught beams position and surprise are only loosely related (within-participant correlation 0.46 at the median), because the paddle is often not where the learner would have put it.

### Together, after misses, and with no caught/missed split

| Variant | Fitted numbers | Held-out log loss | Change from position | Better / worse | p (t-test / Wilcoxon) |
| :-- | :-: | :-: | :-: | :-: | :-: |
| Position and surprise together, on caught beams | 6 | 3.4286 | −0.0009 ± 0.0006 | 16 / 14 | 0.120 / 0.598 |
| Position and distance from the learner's expectation (in spread units) together | 6 | 3.4286 | −0.0009 ± 0.0005 | 16 / 14 | 0.073 / 0.371 |
| Baseline plus a slope on surprise after missed beams | 6 | 3.4297 | +0.0002 ± 0.0003 | 11 / 19 | 0.569 / 0.129 |
| Baseline plus a slope on distance from the learner's expectation after missed beams | 6 | 3.4294 | −0.0001 ± 0.0003 | 12 / 18 | 0.640 / 0.271 |
| Baseline plus a slope on position (how far outside the paddle) after missed beams | 6 | 3.4304 | +0.0009 ± 0.0006 | 9 / 21 | 0.120 / 0.023 |
| No caught/missed split: floor + slope × position (capped at the edge) + previous response | 4 | 3.4381 | +0.0086 ± 0.0042 | 8 / 22 | 0.050 / 0.002 |
| No caught/missed split: floor + slope × distance from the learner's expectation + previous response | 4 | 3.5174 | +0.0879 ± 0.0121 | 2 / 28 | <0.001 / <0.001 |
| No caught/missed split: floor + slope × surprise + previous response | 4 | 3.5261 | +0.0966 ± 0.0129 | 2 / 28 | <0.001 / <0.001 |

- **Surprise adds nothing to position** (−0.0009 ± 0.0006), and its fitted weight has no consistent sign (positive for 14 participants, negative for 16). Position added to surprise recovers the whole gap: −0.0549 ± 0.0076 (28 better, 2 worse; p < 0.001).
- **After a miss nothing helps.** Neither surprise nor how far outside the paddle the beam landed improves on a single constant. People move about 95% of the time after any miss.
- **A formula that ignores the paddle entirely does badly.** With no caught/missed split, surprise scores 3.526, worse than the paper's formula. Position without the split loses only 0.009, because position already says most of what "caught or missed" says.

### Surprise inside the learner

Here the chance of moving is left alone and surprise changes the belief update instead: each beam's evidence is multiplied by exp(*k* × surprise), with the noise SD refitted. *k* above 0 means surprising beams move the belief more. These rows use a fast bell-curve version of the learner, which matched the engine exactly for evidence multipliers in the harness's own checks, and are compared with baselines whose noise SD was refitted the same way.

| Variant | Fitted numbers | Held-out log loss | Change from position with noise SD refitted (3.4294) | Better / worse | p (t-test / Wilcoxon) |
| :-- | :-: | :-: | :-: | :-: | :-: |
| Evidence scaled by surprise; position formula for moving. *Primary test* | 7 | 3.4206 | −0.0089 ± 0.0030 | 21 / 9 | 0.006 / 0.003 |
| Evidence scaled by distance from the learner's expectation (spread units); position formula | 7 | 3.4207 | −0.0088 ± 0.0031 | 20 / 10 | 0.008 / 0.006 |

| Variant | Fitted numbers | Held-out log loss | Change from the paper's formula with noise SD refitted (3.4853) | Better / worse | p (t-test / Wilcoxon) |
| :-- | :-: | :-: | :-: | :-: | :-: |
| Evidence scaled by surprise; the paper's formula for moving | 5 | 3.4765 | −0.0088 ± 0.0030 | 21 / 9 | 0.007 / 0.004 |
| Evidence scaled by distance from the learner's expectation; the paper's formula | 5 | 3.4765 | −0.0088 ± 0.0031 | 20 / 10 | 0.008 / 0.006 |

- **A real but modest gain: 0.009**, the same under either formula for moving, so it adds to the move-probability improvements instead of overlapping with them.
- **Direction:** *k* is positive for 20 participants and negative for 6 (median +0.06). Most people shift their belief more after an improbable beam than the plain learner does, which is what a belief in occasional jumps looks like.
- **It is concentrated.** The median participant gains 0.003 and the top three supply 56% of the total; 11 gain more than 0.005 and 2 lose more than 0.005.
- **It is the near-miss finding again.** `evidence_mult_near_miss` in the engine weights far misses more than near ones; its per-participant gains correlate 0.81 with these. With the paper's formula, the near-miss model is 0.003 ± 0.002 ahead of the surprise rule, using two more fitted numbers; the two cannot be told apart.

### Where this could mislead

- **Surprise comes from one fixed learner.** It is computed from the `constant_noise` learner with each participant's fitted noise SD. A participant whose own expectations differ from that learner's would look unsurprised by it. The "degrees from the paddle's centre" row is the check on this, since it uses the participant's own paddle as the expectation, and position still wins.
- **The learner-side gain is uneven.** On a six-participant trial run it came out slightly negative; it depends on a minority with large gains.
- **Not the engine.** The learner-side rows use the bell-curve learner and three starting points per fit.

## Idea 5: reward history

**Verdict.** Recent reward has a small effect on moving that only shows once recent movement is accounted for, and it goes the opposite way to the idea: people move more after doing well, not after doing badly. Recent movement matters more and over a longer span. Recent reward does not change how fast people learn.

Two running averages are used, both built only from what came before the current trial and restarted each block: **recent points** (in tens: +1 narrow catch, +0.5 wide catch, −1 miss) and **recent movement** (1 if the paddle moved on that response). "Half-life *h*" means a trial *h* steps back counts half as much as the latest one. All history terms act on caught beams only, like the baseline's own previous-response term, unless a row says otherwise.

### Added to the baseline

| Variant | Fitted numbers | Held-out log loss | Change from position | Better / worse | p (t-test / Wilcoxon) |
| :-- | :-: | :-: | :-: | :-: | :-: |
| Recent points, half-life 2 | 6 | 3.4271 | −0.0024 ± 0.0012 | 17 / 13 | 0.047 / 0.077 |
| Recent points, half-life 4. *Primary test* | 6 | 3.4279 | −0.0016 ± 0.0010 | 15 / 15 | 0.117 / 0.349 |
| Recent points, half-life 8 | 6 | 3.4288 | −0.0007 ± 0.0008 | 10 / 20 | 0.349 / 0.761 |
| Recent points, half-life 16 | 6 | 3.4295 | −0.0000 ± 0.0007 | 10 / 20 | 0.949 / 0.440 |
| Recent points, half-life fitted per participant | 7 | 3.4260 | −0.0035 ± 0.0015 | 17 / 13 | 0.023 / 0.047 |
| Recent movement, half-life 2 | 6 | 3.4246 | −0.0049 ± 0.0014 | 23 / 7 | 0.002 / <0.001 |
| Recent movement, half-life 4 | 6 | 3.4237 | −0.0058 ± 0.0019 | 23 / 7 | 0.004 / <0.001 |
| Recent movement, half-life 8 | 6 | 3.4232 | −0.0063 ± 0.0021 | 24 / 6 | 0.005 / <0.001 |
| Recent movement, half-life 16 | 6 | 3.4232 | −0.0063 ± 0.0021 | 24 / 6 | 0.006 / <0.001 |
| Recent movement, half-life fitted per participant | 7 | 3.4237 | −0.0058 ± 0.0020 | 23 / 7 | 0.008 / <0.001 |
| Recent movement and recent points, both half-life 2 | 7 | 3.4201 | −0.0094 ± 0.0022 | 22 / 8 | <0.001 / <0.001 |
| Recent movement and recent points, both half-life 4. *Primary test* | 7 | 3.4198 | −0.0097 ± 0.0024 | 23 / 7 | <0.001 / <0.001 |
| Recent movement and recent points, both half-life 8 | 7 | 3.4203 | −0.0092 ± 0.0025 | 24 / 6 | <0.001 / <0.001 |
| Recent movement and recent points, both half-life 16 | 7 | 3.4213 | −0.0082 ± 0.0025 | 21 / 9 | 0.002 / <0.001 |
| Recent movement and recent points, each with its own fitted half-life | 9 | 3.4203 | −0.0092 ± 0.0028 | 21 / 9 | 0.003 / 0.004 |

What recent points add once recent movement of the same span is already in the formula:

| Half-life | Recent points on top of recent movement | Recent movement on top of recent points |
| :-: | :-: | :-: |
| 2 | −0.0045 ± 0.0014 (19 better, 11 worse; p = 0.008) | −0.0070 ± 0.0018 (23 better, 7 worse; p < 0.001) |
| 4 | −0.0039 ± 0.0012 (19 better, 11 worse; p = 0.009) | −0.0081 ± 0.0023 (22 better, 8 worse; p < 0.001) |
| 8 | −0.0029 ± 0.0010 (17 better, 13 worse; p = 0.031) | −0.0085 ± 0.0025 (24 better, 6 worse; p < 0.001) |
| 16 | −0.0019 ± 0.0010 (17 better, 13 worse; p = 0.067) | −0.0082 ± 0.0025 (22 better, 8 worse; p < 0.001) |
| fitted | −0.0034 ± 0.0017 (17 better, 13 worse; p = 0.140) | |

- **On its own, recent reward is not a finding:** −0.0016 ± 0.0010 at half-life 4, better for 15 and worse for 15.
- **On top of recent movement it adds about 0.004** (half-lives 2 and 4), which is just over the line for a finding. The two histories pull against each other, because misses cause moves: within a participant, recent points and recent movement correlate −0.21. Leaving movement out hides part of the reward effect.
- **The direction is the opposite of the idea.** The weight on recent points is positive for 23 of 30 participants (median +0.74 in log odds per ten points). After a good stretch people are more likely to adjust the paddle following a catch; after a bad stretch, less.
- **Recent movement matters more:** 0.005 to 0.006 on its own beyond the single previous response, for 23 or 24 of 30 participants, and about 0.008 on top of recent points.
- **Spans differ.** The reward effect is short: strongest at half-lives 2 to 4 and fading by 16; the fitted half-life has a median of 2.4 trials but is poorly pinned down (middle half 0.9 to 11.6). Movement memory is longer: equally good from 4 to 16, fitted median 7.1 responses. Fitting the half-lives per participant does not beat fixing them.
- **Best of these:** recent movement plus recent points at half-life 4 scores 3.4198, which is −0.0097 ± 0.0024 (23 better, 7 worse; p < 0.001) against the baseline. The gain is fairly broad: 15 participants gain more than 0.005, none loses that much, and the top three supply 41%.

### In place of the previous-response term

Is what looked like persistence really reward history? Here the baseline's "moved on the previous response" term is removed and something else put in its place.

| Variant | Fitted numbers | Held-out log loss | Change from position | Better / worse | p (t-test / Wilcoxon) |
| :-- | :-: | :-: | :-: | :-: | :-: |
| No history at all (the baseline without its previous-response term) | 4 | 3.4459 | +0.0164 ± 0.0033 | 4 / 26 | <0.001 / <0.001 |
| Recent points (half-life 4) in place of the previous-response term | 5 | 3.4444 | +0.0149 ± 0.0037 | 7 / 23 | <0.001 / <0.001 |
| Recent movement (half-life 4) in place of the previous-response term | 5 | 3.4267 | −0.0028 ± 0.0020 | 21 / 9 | 0.165 / 0.146 |

- **Persistence is not reward history.** Recent points in place of the previous response loses 0.015, almost as much as having no history at all (0.016).
- **Persistence is movement history.** A four-response movement memory replaces the previous-response term with no loss. Keeping both is slightly better still: −0.0030 ± 0.0007 (20 better, 10 worse; p < 0.001).

### Acting on every response, missed beams included

| Variant | Fitted numbers | Held-out log loss | Change from position | Better / worse | p (t-test / Wilcoxon) |
| :-- | :-: | :-: | :-: | :-: | :-: |
| Recent points (half-life 4) on every response | 6 | 3.4281 | −0.0014 ± 0.0010 | 16 / 14 | 0.167 / 0.440 |
| Recent movement (half-life 4) on every response | 6 | 3.4220 | −0.0075 ± 0.0023 | 24 / 6 | 0.002 / <0.001 |
| Recent movement and recent points (half-life 4) on every response | 7 | 3.4183 | −0.0112 ± 0.0029 | 25 / 5 | <0.001 / <0.001 |

Letting the history terms act after missed beams as well helps a little more (3.4183 against 3.4198 for the pair), consistent with the earlier observation that people who had just stayed are less likely to move even after a miss. Recent points still add the same amount on top of recent movement: −0.0037 ± 0.0013 (19 better, 11 worse; p = 0.016).

### Is it really reward? Controls

Recent points could stand in for the paddle in use (a narrow-paddle catch pays twice a wide one) or for the current noise level (low noise means more catches). Each control is added to the baseline plus recent movement (half-life 4).

| Variant | Fitted numbers | Held-out log loss | Change from position | Better / worse | p (t-test / Wilcoxon) |
| :-- | :-: | :-: | :-: | :-: | :-: |
| Recent movement only (the base for this table) | 6 | 3.4237 | −0.0058 ± 0.0019 | 23 / 7 | 0.004 / <0.001 |
| + recent points | 7 | 3.4198 | −0.0097 ± 0.0024 | 23 / 7 | <0.001 / <0.001 |
| + recent catch rate (+1 catch, −1 miss, ignoring points) | 7 | 3.4188 | −0.0107 ± 0.0025 | 23 / 7 | <0.001 / <0.001 |
| + whether the current paddle is the wide one | 7 | 3.4219 | −0.0076 ± 0.0025 | 23 / 7 | 0.005 / 0.002 |
| + whether the true noise level is currently low | 7 | 3.4228 | −0.0067 ± 0.0020 | 23 / 7 | 0.002 / <0.001 |
| + wide-paddle indicator + recent points | 8 | 3.4182 | −0.0113 ± 0.0028 | 25 / 5 | <0.001 / <0.001 |
| + low-noise indicator + recent points | 8 | 3.4199 | −0.0096 ± 0.0024 | 22 / 8 | <0.001 / <0.001 |
| + both indicators | 8 | 3.4213 | −0.0082 ± 0.0026 | 22 / 8 | 0.004 / 0.001 |
| + both indicators + recent points | 9 | 3.4184 | −0.0111 ± 0.0029 | 24 / 6 | <0.001 / <0.001 |

| What recent points add | Change |
| :-- | :-: |
| On top of recent movement | −0.0039 ± 0.0012 (19 better, 11 worse; p = 0.009) |
| Recent catch rate instead of points, on top of recent movement | −0.0049 ± 0.0012 (20 better, 10 worse; p = 0.002) |
| On top of recent movement and the wide-paddle indicator | −0.0037 ± 0.0011 (17 better, 13 worse; p = 0.008) |
| On top of recent movement and the low-noise indicator | −0.0029 ± 0.0011 (16 better, 14 worse; p = 0.088) |
| On top of recent movement and both indicators | −0.0029 ± 0.0011 (16 better, 14 worse; p = 0.061) |

- **It is about catching, not points.** A plain catch rate does at least as well as points (weight positive for 23 participants), so the 10-versus-5 payoff is not what carries the effect.
- **It mostly survives the controls,** shrinking from 0.004 to 0.003 with both indicators in, which is at the edge of what counts. The indicators themselves add little (0.002 together).

### Reward history inside the learner

Do people learn faster after doing badly? Each beam's evidence is multiplied by exp(−*k* × recent points), so *k* above 0 means recent losses raise the weight on new evidence. The noise SD is refitted.

| Variant | Fitted numbers | Held-out log loss | Change from position with noise SD refitted (3.4294) | Better / worse | p (t-test / Wilcoxon) |
| :-- | :-: | :-: | :-: | :-: | :-: |
| Evidence scaled by recent points, half-life 2; position formula | 7 | 3.4283 | −0.0011 ± 0.0006 | 18 / 12 | 0.068 / 0.109 |
| Evidence scaled by recent points, half-life 4; position formula. *Primary test* | 7 | 3.4286 | −0.0008 ± 0.0006 | 18 / 12 | 0.179 / 0.309 |
| Evidence scaled by recent points, half-life 8; position formula | 7 | 3.4292 | −0.0002 ± 0.0006 | 13 / 17 | 0.749 / 0.777 |
| Evidence scaled by recent points, half-life 16; position formula | 7 | 3.4295 | +0.0001 ± 0.0006 | 14 / 16 | 0.863 / 0.761 |

| Variant | Fitted numbers | Held-out log loss | Change from the paper's formula with noise SD refitted (3.4853) | Better / worse | p (t-test / Wilcoxon) |
| :-- | :-: | :-: | :-: | :-: | :-: |
| Evidence scaled by recent points, half-life 4; the paper's formula | 5 | 3.4845 | −0.0008 ± 0.0006 | 18 / 12 | 0.168 / 0.262 |

**No.** Nothing here reaches 0.003, and the fitted *k* has no direction: positive for 15 participants and negative for 15 at half-life 4.

### Where this could mislead

- **Reward and movement histories are tangled.** A miss almost always produces a move, so a stretch of misses is also a stretch of moves. The reward effect only appears with movement in the formula, and its size depends on the movement term being right.
- **The positive sign may be engagement, not reward.** Stretches in which a participant is tracking closely would produce both more catches and more small adjustments. The data cannot separate "doing well makes people adjust" from "people who are paying attention do both". The controls rule out paddle choice and noise level as the whole story, not this.
- **Effect sizes are small.** The reward effect (0.003 to 0.005) is at the limit of what the harness can resolve; the movement-memory effect (0.006) and the pair together (0.010) are clearer.
- **Not the engine.** The learner is held at the `constant_noise` fit in all the move-probability rows.

## Files

Scripts are in `lab/ideas/`: `surprise_tests.py`, `surprise_learner.py`, `history_tests.py`, `history_controls.py`, and `surprise_history_report.py`, which wrote this file. Per-variant results, with per-participant losses, are the `idea3_*.json` and `idea5_*.json` files in `lab/results/`.
