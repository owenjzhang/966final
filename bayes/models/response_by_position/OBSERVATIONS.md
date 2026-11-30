# When do people move the paddle? What the data show

This note records what we observed about how often, and when, participants move the paddle after a beam lands. The observations are ordered from most to least important for predicting behaviour. They are the reason the two models in this folder and in `response_by_position_width` have the form they have; the last sections say which observation each part of that form is there to capture.

## How to read this note

- **The data.** Random-walk environment, 30 participants, 15 blocks each. A *response* is the paddle setting chosen after a beam has landed. There are 99 scored responses per block and 44,550 in total. 77% of beams are caught and 23% missed.
- **"Moved"** means the paddle's location changed at all between two trials. 30.2% of responses are exact stays. Of the changes that are not zero, 2.5% are 1° or less and 7.3% are 3° or less. Every observation below was rechecked with "moved" meaning a change of more than 1° and of more than 3°; where the definition matters, the text says so.
- **Position on the paddle** is the size of the error (the distance from the paddle's centre to the beam) divided by half the paddle's width. It is 0 when the beam lands at the centre and 1 when it lands on the edge. The paddle is either narrow (the edge is 30° from the centre) or wide (60°).
- **Held-out differences.** Several observations are backed by a difference in held-out log loss between two formulas for the chance of moving. These come from trial fits made while exploring the data: the learner is held at each participant's `constant_noise` fit, only the formula for the chance of moving is swapped, and the folds and scored responses are the ones `results.md` uses. Fitted this way the paper's formula scores 3.4854 and `response_by_outcome` 3.4678, the same as those two models' rows in `results.md`. A difference is written as the mean across participants ± its standard error, with the number of participants it is better for. Negative is better. None of these are scores of the models in this folder; those are in the Results section at the end.
- **Within-participant regressions** are logistic regressions of moved-or-not with a separate intercept for every participant, so they compare each person with themselves. "Deviance" is their measure of misfit per response; lower is better.

## The observations, most important first

### 1. Whether people move depends on where the beam landed relative to the paddle's edge, not on the size of the error

**Why it is first.** Replacing error size with position on the paddle, with the same number of fitted numbers as the paper's formula, improves held-out log loss by 0.030 ± 0.005 (better for 27 of 30). No other single change is worth as much. That figure also includes the next two observations on shape and floor, which come with the swap.

![Move rate against error size and against position on the paddle](fig1_which_variable.png)

- **Same error, different paddle, different behaviour.** After an error of 30° to 40°, people holding the narrow paddle move 95.0% of the time (2,858 responses; the beam has just missed) and people holding the wide paddle 75.2% (2,657 responses; the beam is still well inside).
- **Against position the two paddles line up.** For the 21 participants who used both paddles on at least 20% of their responses each, the two paddles' curves are 15 points apart on average (25 at most) when plotted against error size, and 3 points apart (6 at most) when plotted against position.
- **It holds within people.** For caught beams with an error of 15° to 30°, a participant moves 18.5 ± 3.2 points more often with the narrow paddle than with the wide one (narrow higher for 24 of 29 participants who have enough of both). At the same position, the difference is 2.9 ± 2.0 points in the outer half of the paddle (16 of 29) and 0.2 ± 2.8 in the second quarter (14 of 29).
- **Regressions agree.** For caught beams (34,200 responses), within participants:

| Used to predict moving | Deviance per response |
| :-- | :-: |
| Nothing (participant intercepts only) | 0.997 |
| Size of the error in degrees | 0.868 |
| Distance from the beam to the edge in degrees | 0.868 |
| Position on the paddle | 0.840 |
| Error size and distance to the edge together | 0.839 |
| Position on the paddle, plus which paddle | 0.840 |

Position alone does as well as the two degree measures combined.

**Where this is weaker than it sounds.**

- The two curves are close, not identical. Between 40% and 90% of the way to the edge the narrow paddle's move rate is 4 to 6 points above the wide paddle's, and after a miss the wide paddle's is 2 to 3 points higher. In the regression, knowing which paddle it was adds −0.06 ± 0.03 in log odds once position is in, which is at the edge of detectable. Fitting the two paddles separately is the direct test of whether this remainder matters.
- The comparison rests on the 21 participants who used both paddles. Five used the wide paddle on fewer than 5% of responses and one on more than 95%.

### 2. People persist: a move tends to follow a move, and a stay a stay

**Why it is second.** One extra fitted number for "the previous response was a move" improves held-out log loss by 0.018 ± 0.004 (better for 26 of 30) on top of position. It is worth about the same whatever it is added to: 0.020 ± 0.003 added to the paper's formula (28 of 30) and 0.021 ± 0.004 added to `response_by_outcome` (29 of 30). In terms of predicted against observed move rates it is also the largest error the existing formulas make.

![Move rate by recent behaviour](fig3_persistence.png)

- **The raw gap.** After a caught beam, people move 75.0% of the time if their previous response was a move (23,594 responses) and 33.3% if it was a stay (10,606).
- **It holds at every position on the paddle.** In the fifth of the paddle nearest the centre the two rates are 57% and 13%; in the fifth nearest the edge, 93% and 68%.
- **It builds up with the length of the run.** Caught beams only:

| Stays in a row before this response | Responses | Moved | Paper's formula predicts | `response_by_outcome` predicts |
| :-- | :-: | :-: | :-: | :-: |
| 0 (the previous response was a move) | 23,594 | 75.0% | 69.3% | 67.2% |
| 1 | 4,783 | 44.0% | 52.9% | 49.6% |
| 2 | 2,181 | 33.2% | 48.1% | 43.6% |
| 3 to 5 | 2,391 | 22.3% | 42.7% | 37.5% |
| 6 or more | 1,251 | 13.3% | 38.5% | 31.9% |

- **A longer memory helps a little more.** A running average of the last several responses does better than the previous response alone by 0.006 ± 0.001 (25 of 30), with the same number of fitted numbers. A separate term for the response before last adds 0.002 ± 0.0005.

**Where this is weaker than it sounds.**

- **The raw gap overstates the effect within a person.** People who move a lot supply most of the "after a move" responses. Within participants the gap is 21.4 ± 2.1 points, not 42, and it is in the expected direction for 26 of the 27 participants who have at least 20 caught responses of each kind. The other three move on more than 98% of their responses and have too few stays to compare. In a within-participant regression that already accounts for position, a previous move raises the log odds of moving by 1.24 ± 0.03, and deviance falls from 0.840 to 0.797.
- **The long runs come from few people.** The 1,251 responses that follow six or more stays come from 21 participants, and three of them supply 43%. Nine participants have none. The share of responses that are stays ranges from 0.3% to 70% across participants (median 29%).
- **It describes persistence without explaining it.** It could be a deliberate "leave it where it is" strategy, or stretches in which a participant is not engaging with the task. The data here do not separate the two.
- **It is smaller with a stricter definition of "moved"**, but does not go away: the within-participant gap is 18.7 ± 1.9 points when a move must exceed 1° and 16.1 ± 1.6 when it must exceed 3°.

### 3. The move rate rises steadily from the paddle's centre to its edge, not only near the edge

**Why it is third.** It decides the shape of the formula. A formula that is flat over most of the paddle and ramps up over the last degrees before the edge scores 0.020 ± 0.005 worse on held-out blocks than a steady rise (worse for 25 of 30), and no better than `response_by_outcome` (−0.002 ± 0.007).

Move rate for caught beams, all participants pooled:

| Position on the paddle | 0–10% | 10–20% | 20–30% | 30–40% | 40–50% | 50–60% | 60–70% | 70–80% | 80–90% | 90–100% |
| :-- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| Responses | 4,863 | 4,715 | 4,348 | 4,104 | 3,734 | 3,319 | 2,857 | 2,493 | 2,127 | 1,768 |
| Moved | 39.8% | 47.2% | 55.4% | 60.2% | 67.2% | 71.0% | 74.7% | 78.2% | 82.2% | 88.6% |

- **Most of the rise is far from the edge.** 56% of it happens in the inner half of the paddle and 21% in the outer fifth.
- **A straight line in log odds is nearly as good as a free curve** (deviance 0.841 against 0.840), with a slope of 4.15 ± 0.07 from centre to edge. Allowing the line to bend is worth 0.002 ± 0.0005 held-out.
- **A ramp, given the choice, stretches over the whole paddle.** When the ramp formula was allowed to fit where the rise begins, the median fitted ramp was 56° wide (quartiles 23° to 66°), and it was at least as wide as the narrow paddle's whole half-width in 82 of 150 fits.

**What this corrects.** Plotted against error size in degrees, the move rate does look as if it climbs sharply and then flattens around 30°. Part of that is the mixing of two paddles: at 30° the narrow paddle's curve has reached its ceiling while the wide paddle's is in mid-rise (the left panel of the first figure). There is a mild steepening at the very end (the last tenth adds 6.4 points where the two before it add 3.5 and 4.0) and a small step at the edge itself, which is observation 6.

### 4. There is a floor, and it is where participants differ most

**Why it is fourth.** A formula that still uses error size but is allowed a floor, with one constant after a miss, beats `response_by_outcome` by 0.011 ± 0.002 (better for 26 of 30) with the same number of fitted numbers. The floor is the main thing the first has and the second lacks. It ranks below the first three because it is worth less, but it is the largest difference between individuals anywhere on the curve.

- **People sometimes move after an almost perfect catch.** For errors under 5° (5,688 responses, 12.8% of the total) the paddle moves 39.1% of the time.
- **How often varies enormously between people.** The median participant moves after 24.5% of such errors, the quartiles are 12% and 59%, and the range is 0.6% to 99.5%. Seven participants move after fewer than 10% of them and seven after more than 60% (four after more than 90%). Every participant has at least 160 such responses.
- **The spread is larger here than elsewhere.** Measured in log odds, the standard deviation across participants is 2.3 for the floor, 1.6 for caught beams within 5° of the edge, and 0.95 after a miss.
- **The paper's formula has no floor.** It forces the chance of moving to zero at zero error for everyone. Both existing formulas predict 26% for the narrow paddle and 34% to 35% for the wide one at errors under 5°, where 35.4% and 44.0% are observed.

**Where this is weaker than it sounds.**

- **The narrow-against-wide difference in those two numbers is not an effect of the paddle.** Within the participants who used both, the wide paddle's rate at errors under 5° is 1.2 ± 2.8 points *lower* than the narrow one's (higher for 11 of 21). The pooled difference arises because the people who favour the wide paddle are people who move more.
- **The level of the floor depends on what counts as a move.** The median participant's floor is 24.5% counting any change, 17% counting changes over 1°, and 14% counting changes over 3°, because some of the moves after tiny errors are tiny adjustments. The spread between participants remains (0.6% to 92% at the 3° threshold).

### 5. After a miss people almost always move, and how badly the beam missed makes no difference

**Why it is fifth.** It means one fitted constant is enough for the 23% of responses that follow a miss. A separate constant for misses, on top of position, is worth 0.009 ± 0.004 held-out (better for 21 of 30). It is also most of what `response_by_outcome` achieved: 62% of that model's gain over the paper's formula comes from responses after a miss.

- **The rate.** 95.6% of responses after a miss are moves (10,222 responses).
- **It is flat in the size of the miss:**

| Beam missed the edge by | 0–2.5° | 2.5–5° | 5–10° | 10–15° | 15–30° | 30–60° | over 60° |
| :-- | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| Responses | 1,144 | 985 | 1,594 | 1,323 | 2,542 | 1,888 | 746 |
| Moved | 95.4% | 95.8% | 95.4% | 95.5% | 95.6% | 95.6% | 95.8% |

- **Regressions agree.** Within participants (9,900 responses after a miss), deviance is 0.3171 with nothing, 0.3169 with the distance beyond the edge, and 0.3156 with the size of the error.
- **Participants differ less here than elsewhere.** The median participant moves after 97.4% of misses; the quartiles are 95.3% and 99.1% and the range 81% to 100%. Eleven are above 98% and three below 90%.

**Two things do shift the rate a little after a miss**, so "nothing matters" is too strong:

- **The previous response.** After a miss the paddle moves 97.5% of the time if the previous response was a move (7,170 responses) and 90.1% if it was a stay (2,730). Within participants that is 5.1 ± 1.3 points (higher after a move for 20 of 25) and 1.09 ± 0.11 in log odds. After three or more stays in a row, a miss still gets a move 83.6% of the time (904 responses). In trial fits, letting the previous response count after missed beams as well as caught ones improved held-out log loss by 0.001 ± 0.001, which is not distinguishable from nothing.
- **The paddle.** The rate is 97.5% with the wide paddle and 95.0% with the narrow one. Within participants the wide paddle adds 0.62 ± 0.15 in log odds; among the 24 participants with at least 20 misses on each paddle the difference is 2.0 ± 1.3 points (wide higher for 17).

### 6. The step at the edge is small once position is accounted for, and its direction varies between people

**Why it is sixth.** It is the same 0.009 as observation 5 seen from the other side, and matters mainly as a correction: "hit or miss" is not the main driver of moving, position is.

- **The raw step.** With the narrow paddle the move rate is 86.2% in the last 2.5° inside the edge (848 responses) and 94.6% in the first 2.5° outside (875). With the wide paddle it is 93.9% (296) and 97.8% (269).
- **Per participant** the rate in the first 5° outside is 8.0 ± 3.0 points above the rate in the last 5° inside. It is higher outside for 18 participants, lower for 8 and equal for 4.
- **Most of that is the rise continuing.** In trial fits that include position, the extra log odds for a miss beyond what "at the edge" already gives has a median of 0.2 (quartiles −1.3 to 2.5) and is positive for only 15 of the 30 participants. Some people do step up sharply at the edge, and others move slightly less after a narrow miss than after a catch at the very edge.
- **`response_by_outcome` overdoes it.** It predicts a step of 19.4 ± 4.0 points where 8.0 is observed. The paper's formula predicts 2.8 ± 0.5.

### 7. Several things that could plausibly matter do not

**Why it is last.** Each adds 0.003 or less on held-out blocks, and most are indistinguishable from nothing. They are worth recording so they are not tried again without a reason.

For caught beams, within participants, added to position on the paddle (deviance 0.8398 without anything added):

| Added | Deviance per response | Held-out change when added as one more fitted number |
| :-- | :-: | :-: |
| Distance from the paddle to the learner's ideal location | 0.8390 | −0.001 ± 0.001 (better for 13, worse for 17) |
| Which paddle (narrow or wide) | 0.8397 | −0.002 ± 0.002 (14 / 16) |
| Size of the error in degrees | 0.8394 | −0.003 ± 0.002 (12 / 18) |
| Trial number within the block | 0.8386 | +0.0005 ± 0.0002 (7 / 23) |
| Block number | 0.8385 | not tested |
| Whether the previous beam was caught | 0.8398 | −0.0045 ± 0.0013 (20 / 10) |
| For scale: whether the previous response was a move | 0.7967 | −0.018 ± 0.004 (26 / 4) |

The held-out column adds each item to a formula that already has position, a constant for misses and the previous response.

- **The learner's ideal location is the surprising one.** A person has more reason to move when the paddle is far from where it should be. But among caught beams that distance is 0.85 correlated with the size of the error, and it adds nothing once position is known. A practical consequence is that the chance of moving can be computed from the beams, paddle locations and paddle widths alone, without the learner.
- **Whether the previous beam was caught is the one borderline case.** It does nothing in the regression for caught beams (+0.05 ± 0.04 in log odds) but is worth about 0.004 held-out, and after a miss a caught previous beam lowers the log odds of moving by 0.41 ± 0.11. It is small enough to leave out and real enough to remember.

## What the two existing formulas get wrong, in these terms

![Observed move rates against the two existing formulas](fig2_current_models.png)

Predicted against observed move rates on held-out blocks:

| Where the beam landed | Responses | Observed | Paper's formula | `response_by_outcome` |
| :-- | :-: | :-: | :-: | :-: |
| Narrow paddle, error under 5° | 3,277 | 35.4% | 25.9% | 26.2% |
| Wide paddle, error under 5° | 2,411 | 44.0% | 34.3% | 35.0% |
| Narrow, 40–60% of the way to the edge | 3,349 | 64.8% | 61.6% | 58.3% |
| Wide, 40–60% of the way to the edge | 3,704 | 72.8% | 82.4% | 78.2% |
| Narrow, last 5° inside the edge | 1,821 | 83.3% | 76.5% | 69.2% |
| Wide, last 5° inside the edge | 601 | 93.8% | 90.6% | 84.1% |
| Narrow, first 5° outside the edge | 1,631 | 95.1% | 80.5% | 93.0% |
| Wide, first 5° outside the edge | 498 | 97.2% | 90.9% | 96.5% |
| Narrow, more than 5° outside | 6,134 | 94.9% | 88.4% | 95.0% |
| Wide, more than 5° outside | 1,959 | 97.6% | 93.0% | 96.9% |
| All caught beams | 34,328 | 62.1% | 62.7% | 59.9% |
| All missed beams | 10,222 | 95.6% | 88.2% | 95.1% |

**The paper's formula** (used by `constant_noise` and every `evidence_mult` model) makes the chance of moving a function of error size alone.

- It uses the wrong variable (observation 1), so in the middle of the paddle it is too low for the narrow paddle and 10 points too high for the wide one.
- It has no floor (observation 4), so it is 10 points too low after tiny errors.
- It has one curve for catches and misses, so it is 7 points too low after a miss (observation 5). Per participant, its predicted rate after a miss is off by 7.4 points on average.
- It ignores recent behaviour (observation 2).

**`response_by_outcome`** fits the paper's formula separately after a miss and after a catch.

- It fixes the rate after a miss: 95.1% predicted against 95.6% observed, and off by 0.9 points per participant.
- After a miss its formula reduces to a constant. The fitted `sigma_resp` after a miss sits on its lower limit in 78 of 150 fits, because that parameter is not identified once every error exceeds half the paddle's width. The median participant's fitted chance of moving after a miss is 98%, whatever the size of the miss.
- For caught beams it still uses error size and still has no floor, so those errors remain.
- It makes caught beams near the edge worse. With misses no longer pulling its curve up, it predicts 69.2% in the narrow paddle's last 5° inside the edge where 83.3% is observed (the paper's formula predicts 76.5%). Its held-out log loss on those responses is 3.947 against 3.915 for the paper's formula.
- It overdoes the step at the edge (observation 6) and ignores recent behaviour.

## What none of this explains

- **Where the paddle lands when it does move.** 69.8% of responses are moves, and they carry 86% of the total held-out log loss. Their loss is 4.32 under both existing formulas and 4.28 under the best formula for the chance of moving found in the trial fits. Getting "when" right barely touches it. The landing points are not bell-shaped around the learner's ideal location: relative to each participant's fitted scatter, 23.8% of moves land more than one standard deviation away (a bell curve gives 31.7%), 1.6% land more than three away (0.27%), and 0.64% more than four (0.006%). The median landing error is 7.8°, the 99th percentile is 65°, and the median fitted scatter is 14.2°. This is probably the largest remaining problem.
- **Why people persist.** Observation 2 is a description. Nothing here says whether a run of stays reflects satisfaction with the current location, a deliberate rule, or inattention.
- **Tiny adjustments.** About 7% of moves are 3° or less. The response model treats a move as aimed at the ideal location and a stay as within about 1° of the old one, with nothing in between.

## How these observations relate to the formula chosen for these two models

The formula:

> After a **caught** beam: log odds of moving = floor + slope × (error ÷ half the paddle's width) + *m* × (1 if the previous response was a move, otherwise 0).
>
> After a **missed** beam: one fitted constant.

`response_by_position` fits these numbers once per participant, for both paddles together. `response_by_position_width` fits them separately for the narrow and the wide paddle.

| Part of the formula | Observation it is there to capture |
| :-- | :-- |
| Error ÷ half the paddle's width | 1: position on the paddle, not error size |
| A straight line in log odds from centre to edge (slope) | 3: a steady rise across the whole paddle |
| Floor, fitted per participant | 4: people move after dead-centre catches at very different rates |
| *m* × previous response was a move | 2: persistence |
| One constant after a miss | 5: the size of the miss does not matter; 6: the step at the edge may go either way, since the constant is free to sit above or below where the line ends |
| No term for the learner's ideal location, trial number or error size | 7: they add nothing |
| Separate numbers per paddle (the second model only) | The remainder noted under observation 1 (the narrow paddle 4 to 6 points higher mid-paddle) and the paddle difference after a miss noted under observation 5 |

What the formula leaves out:

- **Memory beyond the previous response.** The table under observation 2 shows the move rate still falling after two, three and six stays in a row. A running average of recent responses was worth 0.006 ± 0.001 more than the previous response alone in the trial fits.
- **Persistence after a miss.** Misses get a single constant, although the rate after a miss is 97.5% following a move and 90.1% following a stay. In the trial fits this was worth 0.001 ± 0.001.
- **Whether the previous beam was caught** (about 0.004 in the trial fits).
- **Curvature** in the rise from centre to edge (0.002 ± 0.0005).
- **Everything under "What none of this explains".** In particular the formula changes when the paddle moves, not where it lands.

One thing to watch in the per-paddle model: its numbers are fitted from each paddle's responses alone, and five participants used the wide paddle on fewer than 5% of responses and one used the narrow paddle on fewer than 5%. For those participants one paddle's floor, slope, persistence term and miss constant rest on very little data.

## Results

Both models have been run on the engine, with the noise SD refitted together with the new numbers. Scores are held-out log loss over the 30 participants; lower is better. The full write-up is in `results.md`, two folders up.

| Model | Fitted numbers | Held-out log loss | Change from `constant_noise` | Participants better / worse |
| :-- | :-: | :-: | :-: | :-: |
| `response_by_position_width` | 10 | 3.428 ± 0.108 | −0.058 ± 0.007 | 30 / 0 |
| `response_by_position` | 6 | 3.429 ± 0.108 | −0.056 ± 0.007 | 29 / 1 |
| `response_by_outcome` | 6 | 3.468 ± 0.108 | −0.018 ± 0.006 | 27 / 3 |
| `constant_noise` (the paper's formula) | 4 | 3.485 ± 0.105 | | |

- **The formula works.** `response_by_position` is 0.038 ± 0.005 better than `response_by_outcome`, for 28 participants against 2. The gain is broad: the median participant improves by 0.042 over `constant_noise`, 28 improve by more than 0.01, and the three largest gains are 26% of the total.
- **Fitting each paddle separately adds nothing detectable:** 0.002 ± 0.003, better for 20 participants and worse for 10.

The fitted numbers of `response_by_position`, taking each participant's median over their five folds:

| Number | Median across participants | Middle half of participants |
| :-- | :-: | :-: |
| floor | −2.67 | −3.24 to −1.22 |
| slope | +5.15 | +3.97 to +6.21 |
| *m* (previous response was a move) | +1.29 | +0.90 to +1.83 |
| constant after a miss | +3.81 | +2.75 to +4.87 |

For the median participant these are a 7% chance of moving after a dead-centre catch that follows a stay and 20% when it follows a move, 93% and 98.5% for a beam caught right at the edge, and 98% after a miss.

Which observations the fits bear out:

- **Observation 1, position on the paddle.** The slope is positive for all 30 participants. In the last 5° inside the narrow paddle's edge the model predicts 79.9% and 84.7% where 80.7% and 86.2% are observed; the paper's formula is 6 to 8 points low there and `response_by_outcome` 13 to 15.
- **Observation 2, persistence.** *m* is positive for 28 participants. After a stay people move on 33.3% of caught beams and the model predicts 32.7%, where the two earlier formulas predict 48% and 44%.
- **Observation 4, the floor.** It is the number that differs most between people: the fitted chance of moving after a dead-centre catch following a stay runs from 0.3% to nearly 100%. For errors under 5° with the narrow paddle the model predicts 33.8% against 35.4% observed, where both earlier formulas predict 26%.
- **Observation 5, after a miss.** One constant does as well as `response_by_outcome`'s two numbers: 95.3% predicted against 95.6% observed, and the same loss per response after a miss (4.52).
- **Observation 6, the step at the edge.** Within 5° either side of the edge the move rate rises by 8.0 ± 3.0 points and the model predicts 8.7; `response_by_outcome` predicted 19.4.
- **The numbers are stable within a person:** across a participant's five folds each varies by 0.1 to 0.25 (standard deviation), against 1.2 to 2.5 between participants.

What the formula still misses, on held-out blocks:

- **Memory beyond the previous response.** After exactly one stay the model predicts too little moving (38.7% against 44.0%), and after six or more stays in a row too much (21.0% against 13.3%).
- **Persistence after a miss.** After a missed beam people move 97.5% of the time following a move and 90.1% following a stay; the constant gives 95.9% and 93.6%.
- **The paddles do not line up exactly.** With the wide paddle the shared numbers predict too little moving near the centre (45.3% against 50.1% in the central quarter). Fitted per paddle, the floor is higher with the wide paddle (by 0.81 ± 0.22, for 15 of the 19 participants who used both paddles and have both floors off their limits) and the slope shallower (by 2.17 ± 0.63, for 15 of 18). This is the remainder noted under observation 1.
- **The first response of a block,** which the formula treats as following a stay: 54% predicted against 73% observed, on 128 responses.
- **Where the paddle lands when it moves.** The loss on responses that moved goes only from 4.32 to 4.29.

Why the per-paddle model does not help overall: it is 0.006 ± 0.002 better for the 21 participants who used each paddle on 20% to 80% of their responses (better for 17), and 0.010 ± 0.006 worse for the other 9 (worse for 6), whose numbers for the rarely used paddle rest on a handful of responses. In two participant-folds the wide paddle was not used at all in the training blocks, and there its four numbers are kept at `response_by_position`'s values.

---

The numbers in this note can be regenerated with `verify.py` and `extra.py` in `codex/966-final-bayes/move_probability/observations/` (their printed output is saved beside them), and the three figures with `figures.py` one folder up, and `fig2_current.py` and `extra.py` in that folder. The numbers in the Results section come from `analyze.py` in `codex/966-final-bayes/model_position/`, which reads the two models' `results.json` files.
