# How do people learn from a beam? What the data show

This note records what we observed about how participants update the paddle after each beam, and how the model in this folder, `tolerance_zone`, turns those observations into a claim about learning. The observations are ordered from most to least important for that claim. After them come the parts of the model that are not about learning, an account of what goes against the claim, and the model's scores.

Two companion notes cover the two halves of a response taken one at a time: [`../response_by_position/OBSERVATIONS.md`](../response_by_position/OBSERVATIONS.md) (whether the paddle moves) and [`../response_landing/OBSERVATIONS.md`](../response_landing/OBSERVATIONS.md) (where it lands). This note is about what drives both.

## The model in a few sentences

- **People keep no belief apart from the paddle.** There is no hidden estimate that keeps updating in the background. Where the paddle is, is what the person believes.
- **After each beam they shift the paddle by a share of the error,** the error being the distance from the paddle's centre to the beam.
- **The paddle is a tolerance zone.** The part of the error that falls inside the paddle is corrected by a modest share, about half. The part that sticks out beyond the paddle's own edge is corrected almost in full. So the same error teaches less when the paddle is wide.
- **The inside share is not fixed.** It rises and falls with how much the person has been correcting on their last few moves.
- **Whether to move at all follows the same edge,** plus habit: a move tends to follow a move and a stay a stay.
- **Carrying out the move is a separate matter.** Very small moves are rare, mostly because half the participants used the arrow keys. The model has one number for this, and it is not a statement about learning.

There is no Bayesian learner anywhere in the model.

A worked example with the median participant's numbers. The beam lands 50° from the paddle's centre.

- **Narrow paddle (edge at 30°):** 30° of the error is inside the paddle and 20° beyond it. Intended shift = 0.48 × 30 + 0.87 × 20 = 32°.
- **Wide paddle (edge at 60°):** all 50° is inside. Intended shift = 0.48 × 50 = 24°.

## How to read this note

- **The data.** Random-walk environment, 30 participants, 15 blocks each, 99 scored responses per block and 44,550 in total. 69.8% of responses are moves.
- **Held-out differences.** Every claim below is backed by a *variant*: the same model with one piece changed, fitted and scored with the same folds as `results.md`. A difference is the variant's held-out log loss minus `tolerance_zone`'s, as the mean across participants ± its standard error. Positive means the variant is worse. "25 / 5" means the variant is worse for 25 participants and better for 5. The variants were declared before the final model was scored, except three that are marked "added later". They are run by `variants.py` in this folder.
- **Diagnosis numbers.** A few numbers are marked "from the diagnosis". They were measured before this model existed, in a separate test bench with a more flexible response model, and were not rerun here. They are descriptive and are not scores of this model.
- **Keyboard users.** 15 of the 30 participants moved the paddle only in exact multiples of 1.5°. The authors' task code moves the paddle 1.5° per frame, 90° per second, while an arrow key is held, so these are taken to be the people who used the keyboard. The other 15 are taken to have used the mouse or trackpad. The experiment did not record the device; the split is inferred from the data.

## The 13 fitted numbers

One set per participant. "Typical value" is the median across participants of each participant's average over the five folds, with the middle half of participants in brackets.

| Number | What it means | Typical value |
| :-- | :-- | :-: |
| **Learning** | | |
| `share_inside` | Share corrected of the part of the error inside the paddle | 0.48 (0.41 to 0.55) |
| `share_outside` | Share corrected of the part of the error beyond the paddle's edge | 0.87 (0.77 to 1.06) |
| `recent_gain` | How strongly `share_inside` follows the person's own recent update fraction | 0.40 (0.30 to 0.48) |
| **Whether to move** (log odds) | | |
| `floor` | After a caught beam at the paddle's centre, previous response a stay | −1.14 (−1.93 to 0.08) |
| `slope` | Rise per half paddle width of error, after a caught beam | 5.10 (3.88 to 5.68) |
| `moved_last_time` | Added if the previous response was a move, after a caught beam | 0.86 (0.42 to 1.38) |
| `after_miss` | After a missed beam, whatever its size | 4.43 (3.84 to 5.48) |
| `stay_rate` | Weight on the share of about the last 10 responses that were stays | −2.76 (−3.47 to −1.13) |
| **Carrying out the move** | | |
| `min_move_deg` | Moves much smaller than this are rare: executed distance = √(intended² + `min_move_deg`²) | 5.4° (2.5° to 7.2°) |
| **Scatter around the aim** | | |
| `move_sd_deg` | Narrow width, for a move with nowhere to go | 3.1° (2.3° to 5.9°) |
| `wide_sd_deg` | Wide width, likewise | 10.1° (6.0° to 19.8°) |
| `wide_share` | Share of landings that are wide | 0.19 (0.07 to 0.25) |
| `distance_power` | Both widths grow with the length of the move as (1 + distance ÷ 15°) to this power | 0.92 (0.76 to 1.20) |

- **The recent update fraction** is a running average of move ÷ error over about the person's last 5 moves in the block. It starts each block at 0.6. The share actually used is `share_inside` + `recent_gain` × (recent update fraction − 0.6). For the median participant that is 0.60 after a run of moves that corrected 0.9 of each error, and 0.36 after a run that corrected 0.3.
- **The two shares are stable within a person.** Across a participant's five folds `share_inside` varies by 0.01 and `share_outside` by 0.03 (standard deviation), against 0.13 and 0.18 between participants.

## The observations, most important first

### 1. The aim is built from the paddle and the last beam; there is no separate belief

**Why it is first.** It is the largest effect, and it is what makes the rest a claim about learning and not about noise in the response. Replacing the rule with a Bayesian learner's belief costs between 0.021 and 0.081, depending on how much that learner remembers.

| Variant | Fitted numbers | Held-out | Minus `tolerance_zone` | Worse / better |
| :-- | :-: | :-: | :-: | :-: |
| A: aim at a share of (learner's ideal − paddle), noise SD chosen per fold | 13 | 3.231 | +0.021 ± 0.004 | 25 / 5 |
| A with the noise SD fixed at 17 (added later) | 12 | 3.291 | +0.081 ± 0.009 | 30 / 0 |
| H: `tolerance_zone` plus a share of the previous beam (added later) | 14 | 3.208 | −0.002 ± 0.001 | 12 / 18 |

- **A learner with a realistic memory is rejected by every participant.** Noise SD 17 is about what `constant_noise` fits. A learner at that setting carries a weighted average of many past beams. As the aim, it is worse for all 30.
- **Left free, the learner chooses to forget.** When the noise SD is chosen on each fold's training blocks, the 150 folds pick 2, 3, 5 or 8 in 144 cases and never more than 12. At those settings the learner's ideal location is almost the last beam, with roughly a tenth of older beams mixed in. Even so it is 0.021 worse than the rule here.
- **Adding the beam before last does not clearly help:** −0.002 ± 0.001, better for 18 and worse for 12.
- **Nothing accumulates while the paddle stays put (from the diagnosis).** A hidden belief would keep absorbing beams during a run of stays, so the move that ends the run should lean on the older beams. It does not. For moves, the weight on the beam before last is 0.05 when the previous response was a move, then 0.07, 0.04 and 0.00 after one, two, and three or more stays. A hidden belief that learns at people's rate would give about 0.25 after a stay. The weight on the last beam is 0.52 to 0.62 throughout.

**Where this is weaker than it sounds.**

- It does not show that people ignore earlier beams. The paddle's location carries that history, because it is where the person last chose to put it.
- A faint trace of older beams is not ruled out. See "What goes against the claim" below.

### 2. The paddle's own edge sets how much is learned

**Why it is second.** Giving up the edge costs 0.025, for 28 of 30 participants, and the result holds for every participant and both input devices.

| Variant | Fitted numbers | Held-out | Minus `tolerance_zone` | Worse / better |
| :-- | :-: | :-: | :-: | :-: |
| B: one share for the whole error | 12 | 3.235 | +0.025 ± 0.004 | 28 / 2 |
| C: the edge fixed at 30° for both paddles | 13 | 3.222 | +0.011 ± 0.003 | 22 / 8 |
| C: the edge fixed at 60° for both paddles | 13 | 3.224 | +0.014 ± 0.003 | 24 / 6 |

![Mean move toward the beam against the size of the error, for each paddle](fig1_move_by_error.png)

- **The share beyond the edge is the larger for all 30 participants,** and in 144 of the 150 single folds. The median shares are 0.48 inside and 0.87 beyond. The mean difference is +0.41 ± 0.04.
- **It holds for both input devices.** `share_outside` is the larger for 15 of 15 keyboard users (difference +0.45 ± 0.05) and 15 of 15 others (+0.38 ± 0.05). One share for the whole error costs keyboard users 0.034 (14 / 1) and the others 0.016 (14 / 1).

![Each participant's two shares, by input device](fig2_shares.png)

- **The bend follows the paddle, not a size in degrees.** A bend at a fixed 30° or a fixed 60° for both paddles recovers only about half of what the bend at the paddle's own edge gains over one share. In the left panel of the first figure the two paddles' curves run together up to 30°, where the narrow paddle's turns upward; the wide paddle's turns upward at 60°.
- **Inside the paddle the two widths behave alike in degrees (from the diagnosis).** A move leaves 40 to 50% of the error uncorrected with either paddle. Beyond the edge, what is left over stops growing, at about half of the paddle's half-width: 15° for the narrow paddle and 35° for the wide one.
- **The two shares are separate traits.** Across participants they correlate +0.14.

**Where this is weaker than it sounds.**

- **The fixed-edge controls are weak for the 15 non-keyboard users.** For them an edge at 30° costs 0.003 ± 0.002 (10 / 5) and an edge at 60° costs 0.007 ± 0.003 (11 / 4), against 0.019 and 0.020 for keyboard users. That there is a bend is solid in both groups. That it sits at the paddle's own edge, and not at some fixed size, rests mostly on the keyboard users.
- **"Two shares with a sharp bend" is one shape that fits.** A smooth curve that steepens near the edge was not tried.
- **For 9 of 30 participants `share_outside` is above 1,** which means they overshoot the part beyond the edge. The model allows this.

### 3. A Bayesian learner also learns less with the wide paddle; what it cannot produce is the edge

**Why it is third.** It is the same data as observation 2, read as a test against the learner in the paper. An earlier version of this note said people do the opposite of a Bayesian learner. That was wrong, and this section replaces it.

- **What a Bayesian learner predicts.** The instructions told participants to use the large paddle when the beams are widely scattered and the small one when they are tightly focused. So the wide paddle announces a belief that the beams are noisy, and a learner who believes that should trust each beam less and correct a smaller share of the error. With the task's true values the ideal steady share is about 0.75 at noise SD 10 and about 0.39 at noise SD 30 (our calculation from the drift SD of 15). Less correction with the wide paddle is therefore what a Bayesian learner predicts too.
- **People go the same way, by less.** Variant D gives each paddle width its own single share and has no edge. Its fitted share is 0.60 with the narrow paddle and 0.50 with the wide one, smaller with the wide paddle for 22 of 30 participants (12 of 15 keyboard users, 10 of 15 others).
- **The shape is what a share per width cannot do.** A believed noise level gives one share for every size of error at a given width. People instead leave the same amount uncorrected, in degrees, with either paddle while the error is inside the narrow paddle, and the two widths separate only beyond 30° (from the diagnosis). D is worse than `tolerance_zone` by 0.025 ± 0.005, for 29 of 30, with the same count of 13 numbers, and it is no better than one share for everything (B).
- **The share rises with the size of the error** (0.48 inside, 0.87 beyond the edge). For a learner tracking only the noise level, a large error is a sign of wide scatter and a reason to correct less.
- **Model-free, at matched errors (from the diagnosis).** For errors of 60° to 90°, a miss with either paddle, moves cover 0.74 of the error with the narrow paddle and 0.53 with the wide one: a difference of −0.22 ± 0.03, lower with the wide paddle for 25 of 28 participants. For errors of 30° to 60°, a miss with the narrow paddle and a catch with the wide one, people move 95% of the time with the narrow paddle and 77% with the wide, and cover 0.61 against 0.50 of the error when they do. Both readings predict this direction.
- **The gap between widths stays within each true noise level (from the diagnosis).** This check used the hidden noise SD, which no model sees. It does not rule out the believed noise level, which is what the width announces.

**Where this is weaker than it sounds.**

- **A Bayesian learner that expects occasional jumps was not built.** Such a learner corrects more when an error is large compared with the spread it expects, and the paddle width announces that spread, so its bend would also move with the width. Our controls cannot tell that learner from a tolerance zone. The instructions said the direction shifts gradually and not abruptly, but participants need not have believed it.
- **The width is chosen, not assigned.** Every comparison between widths compares situations the participant sorted themselves into.
- **`evidence_mult_width` already found less learning on wide-paddle trials** and its notes read that as a learner who believes the noise is high. That reading has the direction right. The edge fits better: once the bend sits at the paddle's own edge, a separate term for width has a weight of zero and buys nothing (−0.001 ± 0.002, from the diagnosis).

### 4. The inside share drifts with the person's own recent updating

**Why it is fourth.** It is smaller than the first three, 0.013, but nearly everyone shows it and both device groups show it equally.

- **Without the drift:** +0.013 ± 0.002, worse for 26 of 30 (variant E; keyboard users +0.012, others +0.013).
- **`recent_gain` is positive for 29 of 30 participants,** with a median of 0.40. Someone who has just been making large corrections makes a larger one next time.
- **The memory is short.** About 5 moves. Averaging over the whole block so far does a third as well, and the single previous response carries nothing (from the diagnosis).
- **It acts on the inside share.** Letting it scale the whole error instead is worse for 26 of 30 (chosen inside training blocks).

**What the drift is not.**

- **It is not an estimate of the noise level.** A learner tracking the noise should correct less when recent beams have been erratic. People's update fraction does fall then, for 27 of 30, but by about 0.05 between the two noise levels, where an ideal learner's would fall by about 0.36. As a predictor, recent beam variability is worth 0.002 on its own and nothing once the person's own recent update fraction is in (from the diagnosis).
- **It is not the miss rate, and it is not time within the block** (from the diagnosis).
- **What it is, is open.** It could be a slowly wandering willingness to correct, or a stand-in for something about recent trials that the model does not see.

### 5. Whether to move follows the same edge, with a longer memory for habit

**Why it is fifth.** Most of this was established by `response_by_position`. The new part is small.

- **The first four numbers are `response_by_position`'s formula.** The chance of moving rises with where the beam landed relative to the paddle's edge (`slope` is positive for all 30), and after a miss people nearly always move. The edge that sets how much is learned also sets whether anything is learned.
- **New here: persistence lasts longer than one response.** `stay_rate` is negative for 27 of 30. Without it the model is 0.010 ± 0.003 worse (25 / 5, variant G). `response_by_position`'s notes listed this as something it got wrong.
- **On held-out blocks the move rates line up.** By error in half paddle widths, observed against expected: 0.46 against 0.43 for 0 to 0.25, 0.62 against 0.59 for 0.25 to 0.5, 0.74 against 0.74 for 0.5 to 0.75, 0.84 against 0.84 for 0.75 to 1, and 0.96 against 0.95 beyond the edge.

## What is execution, not learning

- **Half the participants used the arrow keys.** While a key is held the paddle moves 1.5° per frame at 60 frames a second, 90° per second (from the authors' task code, `tasks/infer-pred-task.js`). A single tap already moves it several degrees. For these 15 people only 6% of moves are under 5°, against 17.5% for the others, and after errors of 5° to 15° they move 7.5° to 9° whatever the error (from the diagnosis).
- **The model's one number for this is `min_move_deg`.** The executed distance is √(intended² + `min_move_deg`²). With the median value of 5.4°, an intended shift of 5° becomes 7.3° and one of 20° becomes 20.7°: small moves are stretched and large ones are left alone.
- **By device.** The median is 7.1° for keyboard users and 3.3° for the others. Without the term the model is 0.017 ± 0.004 worse (21 / 9, variant F). Nearly all of that is keyboard users: +0.029 (13 / 2), against +0.004 (8 / 7) for the others.
- **It is not purely a keyboard effect.** `min_move_deg` is above 3° for 9 of the 15 non-keyboard users. Some reluctance to make very small moves is there with a mouse too.
- **Why it matters for the learning claim.** Without this term, the stretched small moves of keyboard users would be read as a large `share_inside`. With it, the shares are fitted on what the person intended.
- **The scatter differs by device too.** The narrow width is 2.3° for keyboard users and 5.5° for the others. That is also about the hand, not about learning.

## What goes against the claim, and the model's limits

**Against the claim**

- **A belief with a very short memory, with the edge applied, is slightly better.** Variant A2 aims at the learner's ideal location, splits (ideal − paddle) at the paddle's edge, and chooses the noise SD per fold. It scores 3.206, which is 0.004 ± 0.001 better than `tolerance_zone` (better for 21, worse for 9), with one more number. Its folds choose noise SDs of 2 to 8, where the learner is almost the last beam plus about a tenth of older beams. With the noise SD fixed at 17 the same variant is 0.073 worse, for all 30.
- **So the fair statement is this.** A separate belief with a realistic memory is clearly rejected. A faint trace of older beams, worth 0.002 to 0.004, is not ruled out, and is not in the model.
- **8.5% of moves go away from the beam** (27% after errors under 10°). The model's aim is always toward the beam, so it can only put these in the wide scatter. Whatever causes them is not in the model.

**Where it predicts badly**

- **Moves under 5° are predicted worse than by `response_landing`** (by 0.009 per response): the minimum-move term makes them unlikely. Moves of 20° to 40° are slightly worse too (0.005).
- **Small errors are over-corrected.** After errors of 5° to 15° the model's moves cover 0.78 of the error against 0.72 observed, a side effect of the same term.
- **The wide paddle's move rate is under-predicted for mid-sized errors:** 0.54 and 0.64 observed at 10° to 20° and 20° to 30°, 0.50 and 0.61 expected.
- **3 of 30 participants are predicted worse than by `response_landing`,** by 0.034 at most.

**How far it is from the best available prediction**

- **A purely descriptive mixture with no learning hypothesis reaches 3.147.** It was given to us and is not in this repository. It fits 263 numbers per participant and averages several fits. `tolerance_zone`, with 13, is 0.064 ± 0.008 behind it, for all 30 participants. It closes 39% of the gap between `response_landing` and that mixture.
- **What that lead consists of, according to our diagnosis of the mixture.** A richer history of stays and moves in the move decision; a mix of move types that changes from trial to trial (ordinary moves, wider ones, small fixed steps, jumps onto the beam); and averaging several fits. Its own rule for the aim, with ten terms, was worth 0.015 more than "paddle plus a share of the last error" in the diagnosis, and an aim built from the edge and the drift did as well as it there.
- **So the remaining gap is mostly about describing responses, not about learning.**

**How the model was built**

- **Design choices were made inside the training blocks.** Which stay-history column to use, the two memory lengths, the form of the execution term and the penalty were each chosen by cross-validation within every fold's 12 training blocks, pooled over folds and participants, one choice for everybody. No held-out block scored a model fitted to it, and the held-out score was computed once for the final model. This makes the row less flattered than `response_landing`'s, whose shapes were chosen on held-out scores. Two qualifications: across the five folds every block took part in choosing, and the starting form of the model came from a diagnosis that had seen all the data.
- **The fits are penalised.** A small fixed penalty (0.1 × half the sum of squared move-decision and aim weights) is the same for everyone. The engine's models are not penalised. Inside the training blocks the penalty was worth about 0.0006.
- **Three fixed constants were never varied:** the neutral update fraction of 0.6, the rule that only moves after errors over 5° count toward the recent update fraction, and the 15° distance scale of the scatter.
- **A flat "lapse" scatter was left out.** Inside the training blocks it gained 0.004 ± 0.002 but helped 15 participants and hurt 15, short of the rule set in advance (about 0.005 with most participants agreeing). Its held-out score was not computed.
- **Widths are not comparable number for number with `response_landing`'s.** Here a width has 1° added in quadrature before it is used, where `response_landing` uses the width as it is and stops it at 1°. For widths of a few degrees the two agree closely. One participant's `wide_sd_deg` is 722, which is a flat scatter and not a width.
- **13 fitted numbers per participant,** the same count as `response_landing`.

## How the observations relate to the model

| Part of the model | Observation it is there to capture |
| :-- | :-- |
| No learner; the aim starts from the paddle and uses only the last beam | 1: no belief apart from the paddle |
| Two shares, split at the paddle's own edge (`share_inside`, `share_outside`) | 2 and 3: the edge sets how much is learned; less with the wide paddle |
| `recent_gain` | 4: the inside share drifts with recent updating |
| `floor`, `slope`, `moved_last_time`, `after_miss`, `stay_rate` | 5: whether to move follows the edge and habit |
| `min_move_deg` | Execution: small moves are rare, mostly with the arrow keys |
| Two widths that grow with distance | From `response_landing`: short moves land tightly, a minority of landings are wide |

What the model leaves out: older beams (0.002 to 0.004), moves away from the beam, a lapse scatter, and any account of why the inside share drifts.

## Results

Scores are held-out log loss over the 30 participants; lower is better. The full table is in `results.md`, two folders up.

| Model | Fitted numbers | Held-out log loss | `tolerance_zone` minus it | `tolerance_zone` better / worse |
| :-- | :-: | :-: | :-: | :-: |
| `tolerance_zone` | 13 | 3.210 ± 0.104 | | |
| `response_landing` | 13 | 3.251 ± 0.102 | −0.041 ± 0.007 | 27 / 3 |
| `response_by_position` | 6 | 3.429 ± 0.108 | −0.219 ± 0.015 | 30 / 0 |
| `constant_noise` (the baseline) | 4 | 3.485 ± 0.105 | −0.275 ± 0.016 | 30 / 0 |

- **Against `response_landing`** the median participant gains 0.035, the range is a gain of 0.140 to a loss of 0.034, and the three largest gains are 30% of the total.
- **Keyboard users gain more:** 0.058 ± 0.011 against 0.024 ± 0.007 for the others. They supply 70% of the gain.
- **Where the gain is.** Moves of 10° to 20° supply 90% of it, moves of 5° to 10° 20%, and stays 19%; moves under 5° and of 20° to 40° give some back (−21% and −11%). Loss on moves falls from 4.03 to 3.98 per response and on stays from 1.46 to 1.43.
- **The move decision alone** costs 0.336 per response, against 0.351 in `response_landing`.

All twelve variants, each minus `tolerance_zone` (positive = the variant is worse):

| Variant | Fitted numbers | Held-out | Difference | Worse / better | Keyboard users | Others |
| :-- | :-: | :-: | :-: | :-: | :-: | :-: |
| A: hidden Bayesian belief, noise SD chosen per fold | 13 | 3.231 | +0.021 ± 0.004 | 25 / 5 | +0.028 | +0.014 |
| A2: the same, with the paddle's edge applied | 14 | 3.206 | −0.004 ± 0.001 | 9 / 21 | −0.006 | −0.002 |
| B: one share, no edge | 12 | 3.235 | +0.025 ± 0.004 | 28 / 2 | +0.034 | +0.015 |
| C: edge fixed at 30° | 13 | 3.222 | +0.011 ± 0.003 | 22 / 8 | +0.019 | +0.003 |
| C: edge fixed at 60° | 13 | 3.224 | +0.014 ± 0.003 | 24 / 6 | +0.020 | +0.007 |
| D: one share per width, no edge | 13 | 3.235 | +0.025 ± 0.005 | 29 / 1 | +0.030 | +0.020 |
| E: no drift of the inside share | 12 | 3.223 | +0.013 ± 0.002 | 26 / 4 | +0.012 | +0.013 |
| F: no execution term | 12 | 3.227 | +0.017 ± 0.004 | 21 / 9 | +0.029 | +0.004 |
| G: no stay history | 12 | 3.220 | +0.010 ± 0.003 | 25 / 5 | +0.011 | +0.010 |
| A with noise SD fixed at 17 (added later) | 12 | 3.291 | +0.081 ± 0.009 | 30 / 0 | +0.088 | +0.073 |
| A2 with noise SD fixed at 17 (added later) | 13 | 3.284 | +0.073 ± 0.009 | 30 / 0 | +0.079 | +0.068 |
| H: plus a share of the previous beam (added later) | 14 | 3.208 | −0.002 ± 0.001 | 12 / 18 | −0.003 | −0.001 |

Landings on held-out blocks, for every response that moved. "Aim" is the model's own; "expects" is what its fitted scatter implies.

| Length of the move the model aims at | Moves | Observed spread around the aim | Model expects |
| :-- | :-: | :-: | :-: |
| 0 to 5° | 2,301 | 14.2° | 13.7° |
| 5 to 10° | 7,198 | 11.2° | 10.8° |
| 10 to 20° | 10,619 | 11.6° | 12.4° |
| 20 to 40° | 7,107 | 17.1° | 17.9° |
| Over 40° | 3,835 | 32.0° | 33.2° |

- **Landings within 5° of the aim:** 43.9% observed, 44.1% expected.
- **Landings the model rates rarer than a 3-SD event:** 0.38%, where 0.27% would be exactly right.
- **On average the aim is neither short nor long:** landings fall +0.02° beyond it along the error.

The run takes under 10 seconds; the variants take about 2 minutes.
