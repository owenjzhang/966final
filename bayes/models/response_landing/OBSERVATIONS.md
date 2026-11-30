# Where does the paddle land when it moves? What the data show

This note records what we observed about where participants put the paddle on the responses where they move it. The observations are ordered from most to least important for predicting behaviour. They are the reason `response_landing`, the model in this folder, has the form it has; the last sections say which observation each part of that form is there to capture, and how the model scores.

The companion note, [`../response_by_position/OBSERVATIONS.md`](../response_by_position/OBSERVATIONS.md), covers the other half of a response: whether the paddle moves at all.

## How to read this note

- **The data.** Random-walk environment, 30 participants, 15 blocks each. A *response* is the paddle setting chosen after a beam has landed. There are 99 scored responses per block and 44,550 in total.
- **"Moved"** means the paddle's location changed at all between two trials. 69.8% of responses are moves. The first response of each block is left out of the descriptive numbers, which leaves 30,669 moves. The median move is 15.5°; 7% are 3° or less and 14% are more than 40°. The main numbers were rechecked with "moved" meaning a change of more than 1° and of more than 3°; where the definition matters, the text says so.
- **Three locations.** *Old* is where the paddle was before the response. *Beam* is where the beam just landed. *Ideal* is where the learner says the paddle should go next. For the descriptive numbers the learner is `constant_noise`'s, fitted without the block being described.
- **Fractions of the way.** "The fraction of the way from the old location to the beam" is a regression slope through zero of (landing − old) on (beam − old), computed for each participant and then averaged, ± the standard error across participants. "Landing relative to the ideal" is the same for (landing − ideal) on (beam − ideal): 0 means on the ideal location, 1 means on the beam, and a negative value means short of the ideal, on the side away from the beam.
- **Position on the paddle** is the size of the error (the distance from the paddle's centre to the beam) divided by half the paddle's width: 0 at the centre, 1 at the edge, above 1 for a miss.
- **Held-out differences.** Several observations are backed by a difference in held-out log loss between two versions of the response model. These come from trial fits made while exploring the data: the learner is held at each participant's `constant_noise` fit, the chance of moving follows `response_by_position`'s formula, and only the rule for where a move lands is changed, with the folds and scored responses that `results.md` uses. Fitted this way the unchanged model scores 3.4295, the same as `response_by_position`'s row in `results.md`. A difference is the mean across participants ± its standard error, with the number of participants it is better for. Negative is better. None of these are scores of the model in this folder; those are in the Results section at the end.

## The observations, most important first

### 1. How precisely a move lands depends on how far it has to go

**Why it is first.** Letting the width of the scatter grow with the distance from the old location to the aim, with one extra fitted number, improves held-out log loss by 0.057 ± 0.007 (better for 28 of 30). No other single change is worth as much.

![Spread of landings around the aim, by how far the move has to go](fig1_spread_by_distance.png)

- **Short moves land tightly and long ones loosely.** The spread (SD) of landings around the learner's ideal location, by how far that ideal is from the old location:

| Distance the move has to go | Moves | Spread around the ideal (SD) | Median distance from the ideal |
| :-- | :-: | :-: | :-: |
| 0 to 5° | 3,764 | 11.9° | 6.5° |
| 5 to 10° | 4,434 | 12.1° | 4.9° |
| 10 to 20° | 8,354 | 12.3° | 5.8° |
| 20 to 40° | 9,634 | 17.7° | 9.9° |
| Over 40° | 4,483 | 30.9° | 17.0° |

- **It holds for every participant.** For moves with more than 40° to go, the median participant's spread is 25.1°; for moves with less than 20° to go it is 10.2°. The first is larger for all 30.
- **One fixed width cannot describe this.** Every earlier model gives a participant a single width. For the median participant it is 14.4°, which is too wide for the short moves that make up most of the data and far too narrow for the long ones (left panel of the figure).

**Where this is weaker than it sounds.**

- Below about 20° the spread is flat, at about 12°. The growth is in the longer moves.
- The form used later, a width that grows as a power of (1 + distance ÷ 15), is one smooth curve that fits; nothing in the data singles it out.
- The same pattern would appear if the spread followed the size of the error and not the length of the move, since the two go together. They were not tested against each other.

### 2. A move is held back toward where the paddle already was, most after small errors

**Why it is second.** Letting the aim be pulled toward the old location improves held-out log loss by 0.024 ± 0.005 on its own (better for 26 of 30). With a pull toward the beam as well it is 0.041 ± 0.008 (26 of 30), and with both pulls allowed to change with position on the paddle, 0.069 ± 0.009 (29 of 30).

- **People do not go as far as the learner would.** They move 0.60 ± 0.02 of the way from the old location to the beam; the learner's ideal location is 0.68 of the way.
- **The old location has its own weight.** Writing the landing as the old location plus *a* × (beam − old) plus *b* × (ideal − old), and fitting *a* and *b* for each participant, gives 0.55 ± 0.04 on the beam, 0.08 ± 0.05 on the learner's ideal location, and so 0.38 ± 0.03 left on the old location. That last weight is positive for all 30 participants.
- **The learner's ideal location adds little once the old location and the beam are known:** its weight of 0.08 is positive for 20 participants and negative for 10.
- **The pull is strongest after small errors.** In the fitted model of this folder, the weight pulling the aim back toward the old location, for the median participant, is 0.58 when the beam landed at the paddle's centre, 0.44 at a typical error (0.7 of the way to the edge), 0.37 at the edge, and 0.26 when the beam missed by half a paddle's half-width. It is positive for all 30 participants up to the edge, and it weakens as the error grows for 28.
- **It is a stable property of a person.** That weight varies by 0.03 (standard deviation) across a participant's five folds, against 0.15 between participants.

**Where this is weaker than it sounds.**

- "Held back toward the old location" has more than one reading, and the fits cannot tell them apart. It could be partial adjustment (people go only part of the way). It could be that a person's belief sits at their paddle, so that after a run of stays they start from the paddle and not from where a learner that kept updating would be. Or it could be a share of small corrective tweaks mixed in with full moves.
- The pull toward the beam cannot be separated from how fast the learner updates; see observation 6.

### 3. A minority of landings are far wider than the rest

**Why it is third.** A second, wider scatter around the same aim improves held-out log loss by 0.044 ± 0.006 on its own (better for 29 of 30), and by 0.036 ± 0.009 on top of a width that grows with distance (26 of 30).

![How far landings fall from the aim](fig2_distance_from_aim.png)

- **The landings are not bell-shaped.** Measured in each participant's own spread around the ideal location, 22.9% of moves land more than one SD away (a bell curve gives 31.7%), 1.34% more than three (0.27%), and 0.50% more than four (0.006%). Most landings are closer than a bell curve of the same spread allows, and a few are much farther.
- **Observation 1 does not explain it away.** Giving each participant a different spread for each range of distance still leaves 1.07% of moves beyond three SD and 0.40% beyond four.
- **In the fitted model** the wide landings are, for the median participant, 16% of moves (half of the participants between 4% and 19%), with 2.9 times the width of the rest.

**Where this is weaker than it sounds.**

- Two widths are a description of the shape. Nothing shows that the wide landings are a distinct kind of response, such as guesses or lapses.
- For two participants the fitted share of wide landings is above one half, so for them the roles are reversed: a minority of very exact landings among ordinary ones.

### 4. On average people land on the learner's ideal location, with no overshoot toward the beam

**Why it is fourth.** It is a null result, but it rules out the first thing one would try. Shifting the aim a fixed part of the way from the ideal location toward the beam improves held-out log loss by 0.0005 ± 0.0002.

- **Overall the landing is on the ideal location:** relative to it, +0.00 ± 0.02 of the way to the beam (above zero for 14 participants of 30). After a caught beam it is +0.00 ± 0.06 and after a missed one −0.01 ± 0.02.
- **The definition of "moved" does not matter here:** +0.02 ± 0.02 with moves of more than 1°, +0.03 ± 0.02 with more than 3°.
- **The average hides a pattern by position on the paddle,** which is what observation 2's dependence on position captures:

| Where the beam landed | Moves | Landing relative to the ideal (0 = ideal, 1 = beam) | Participants above 0 |
| :-- | :-: | :-: | :-: |
| Central quarter of the paddle | 5,390 | +0.59 ± 0.20 | 25 of 28 |
| Second quarter | 6,122 | +0.37 ± 0.09 | 26 of 29 |
| Third quarter | 5,463 | −0.08 ± 0.06 | 12 of 30 |
| Outer quarter | 4,240 | −0.22 ± 0.07 | 4 of 30 |
| Missed by up to half the half-width | 5,400 | −0.21 ± 0.04 | 5 of 30 |
| Missed by more | 4,054 | +0.14 ± 0.05 | 21 of 30 |

  After a beam near the paddle's centre, where the beam and the old location are close together, people land between the ideal location and the beam. After a beam near the edge or just outside it they stop short of the ideal.

### 5. The learner's surprise adds little once the first three observations are in

**Why it is fifth.** This was the question the exploration started from: after a surprising beam, do people overshoot toward it? A mix of the ideal location and the beam whose weight depends on the learner's surprise improves held-out log loss by 0.008 ± 0.003 as the only change (better for 22 of 30). Added to pulls that already depend on position on the paddle, it is 0.003 ± 0.002 (16 of 30).

- **By size of surprise** (how far the beam landed from where the learner expected it, in units of the spread the learner predicted), the landing relative to the ideal location is −0.19 ± 0.15 when the surprise is under 1, −0.09 ± 0.07 from 1 to 2, and +0.04 ± 0.03 above 2. So people stop slightly short of the ideal after unsurprising beams and reach it after very surprising ones, but the first two figures are not distinguishable from zero.
- **Whether the beam was caught adds less still:** separate mixes after a catch and after a miss are worth 0.003 ± 0.001.

### 6. A rule with no learner does nearly as well

**Why it is last among the positive findings.** It does not improve prediction; it changes what the model's success can be taken to mean.

- **In the trial fits,** aiming a fixed fraction of the way from the old location to the beam, with no learner at all, scores 0.026 ± 0.009 better than aiming at the learner's ideal location (better for 21 of 30). Letting that fraction depend on position on the paddle gives 0.052 ± 0.009 (29 of 30). The learner's ideal location with both pulls depending on position is 0.017 ± 0.004 better than that (24 of 30). So the learner adds something, about a quarter of what the landing rule adds in total.
- **In the model of this folder the learner's speed hardly matters.** If every participant is given the same noise SD, the held-out score stays between 3.252 and 3.255 for any value from 2 to 60. For `response_by_position` the same exercise ranges from 3.45 to 3.71. A learner with noise SD 2 moves its ideal location 0.98 of the way to each new beam, which is no memory of earlier beams at all; one with noise SD 60 moves it 0.22 of the way. The two score the same because the pull toward the beam makes up the difference: its median fitted weight goes from −1.0 at noise SD 2 to +0.55 at 60.
- **What this shows.** To predict where a move will land, it is nearly enough to know where the paddle is and where the beam just landed.
- **What it does not show.** It does not show that people ignore earlier beams. The paddle's own location carries that history: it is where the person last chose to put it. What the data do not support is the model's picture of a separate belief that keeps updating on every beam while the paddle stays put.

### 7. Things that do not matter for where a move lands

- **A fixed shift toward the beam:** 0.0005 ± 0.0002 (observation 4).
- **Whether the beam was caught:** 0.003 ± 0.001 (observation 5).
- **The learner's surprise, beyond position on the paddle:** 0.003 ± 0.002 (observation 5).

## What the earlier models get wrong, in these terms

Every model before this one aims each move at the learner's ideal location and scatters landings around it with one width per participant. On held-out blocks, for moves of more than 1°, with `response_by_position` as the example:

| | Observed | `response_by_position` expects |
| :-- | :-: | :-: |
| Landings within 5° of the aim | 34.6% | 27.3% |
| Median distance from the aim | 7.7° | 9.8° |
| Spread around the aim, moves with under 5° to go | 12.4° | 15.9° |
| Spread around the aim, moves with 10 to 20° to go | 12.2° | 16.4° |
| Spread around the aim, moves with over 40° to go | 30.6° | 19.9° |
| Landings the model rates rarer than a 3-SD event | 1.32% | 0.27% |
| Landings the model rates rarer than a 4-SD event | 0.40% | 0.006% |

It expects too few landings close to the aim, too few far from it, and the wrong dependence on distance. Its loss on moved responses is 4.29 per response, against 1.45 on responses that stayed, and moves are 70% of responses.

## What none of this explains

- **Moves when there is almost nowhere to go.** When the model's aim is within 5° of the old location and the person moves anyway, they land 6.2° from the aim (median) where the model expects 4.6°, and the spread is 12.8° against 10.8°. These are probably moves for a reason the model does not see.
- **Long moves.** For moves of more than 40° the loss is still 5.04 per response (it was 5.11). The model's gain is almost all on moves of 2° to 20°.
- **The far tail.** Even with two widths, 0.08% of landings are rarer than a 4-SD event under the model, against 0.006% if it were exactly right. The worst single held-out response costs 68 nats.
- **Why the pull exists.** The three readings under observation 2 make different predictions about, for example, what happens after a run of stays, and have not been tested against each other.
- **How fast people learn.** Observation 6: once the aim can be pulled toward the beam, the learner's own speed is not determined by the data.
- **Whether a move happens at all.** That is the other note. What it lists as unexplained there (memory beyond the previous response, persistence after a miss) is unchanged by this model.

## How these observations relate to the model in this folder

`response_landing` keeps `response_by_position`'s formula for whether the paddle moves, and changes what happens when it does:

> **Aim** = ideal + (`mix_beam` + `mix_beam_error` × *x*) × (beam − ideal) + (`mix_old` + `mix_old_error` × *x*) × (old − ideal),
>
> where *x* is position on the paddle, capped at 2, minus 0.7.
>
> **Scatter:** a share `wide_share` of landings scatter around the aim with width `wide_sd_deg`, and the rest with width `move_sd_deg`. Both widths are multiplied by (1 + distance ÷ 15) to the power `distance_power`, where distance is how far the aim is from the old location, in degrees.

| Part of the model | Observation it is there to capture |
| :-- | :-- |
| Widths that grow with distance (`distance_power`) | 1: short moves land tightly, long ones loosely |
| A pull toward the old location (`mix_old`) | 2: moves are held back toward where the paddle was |
| That pull changing with position (`mix_old_error`) | 2 and 4: the pull is strongest after small errors |
| Two widths (`wide_share`, `wide_sd_deg`) | 3: a minority of landings are far wider |
| A pull toward the beam, changing with position (`mix_beam`, `mix_beam_error`) | 4: nearer the beam than the ideal after beams near the centre. Also 6: it lets the aim go faster or slower than the learner |
| No term for surprise or for caught against missed | 5 and 7: they add little |

What the model leaves out:

- **The learner's surprise** (0.003 ± 0.002 in the trial fits).
- **A scatter that differs after a catch and after a miss.** The spread around the ideal is 13.8° after a caught beam and 24.5° after a missed one, but misses also mean longer moves, and the two were not separated.
- **Any account of why** the pull or the wide landings exist.

One thing to keep in mind when reading its fitted numbers: `mix_beam`, `mix_beam_error` and the learner's noise SD do nearly the same job (observation 6), so none of the three means anything on its own. `mix_old`, `mix_old_error` and the four scatter numbers are well determined.

## Results

`response_landing` has been run on the engine, with the noise SD fitted together with the twelve response numbers. Scores are held-out log loss over the 30 participants; lower is better. The full write-up is in `results.md`, two folders up.

| Model | Fitted numbers | Held-out log loss | Change from `constant_noise` | Participants better / worse |
| :-- | :-: | :-: | :-: | :-: |
| `response_landing` | 13 | 3.251 ± 0.102 | −0.234 ± 0.013 | 30 / 0 |
| `response_by_position` (same chance of moving; aimed at the ideal, one width) | 6 | 3.429 ± 0.108 | −0.056 ± 0.007 | 29 / 1 |
| `constant_noise` (the paper's response model) | 4 | 3.485 ± 0.105 | | |

- **It is 0.178 ± 0.012 better than `response_by_position`,** for all 30 participants. The smallest individual gain is 0.042 and the largest 0.399; the median is 0.182, and the three largest are 17% of the total.
- **All of the gain is on responses that moved.** Their loss falls from 4.29 to 4.03 per response. On responses that stayed it is unchanged (1.45 and 1.46).
- **Most of it is on small and medium moves:** 90% of the gain is on moves of 2° to 20°.

The two parts separately, from test runs made while building the engine support (they have no model folder):

| What is changed from `response_by_position` | Fitted numbers | Held-out log loss | Gain |
| :-- | :-: | :-: | :-: |
| The aim only, with one width | 10 | 3.358 | 0.072 ± 0.010 |
| The scatter only, aimed at the ideal | 9 | 3.336 | 0.094 ± 0.008 |
| Both, without the pull toward the beam | 11 | 3.255 | 0.175 ± 0.012 |
| Both (`response_landing`) | 13 | 3.251 | 0.178 ± 0.012 |

The two parts are separate improvements: the scatter adds 0.107 ± 0.011 to the aim, and the aim adds 0.085 ± 0.010 to the scatter. The pull toward the beam adds 0.004 ± 0.002 (better for 20 participants, worse for 10).

The fitted numbers, taking each participant's median over their five folds:

| Number | Median across participants | Middle half of participants |
| :-- | :-: | :-: |
| `mix_old` (pull toward the old location after a typical error) | 0.44 | 0.30 to 0.54 |
| `mix_old_error` (how it changes per unit of position) | −0.16 | −0.25 to −0.11 |
| `mix_beam` (pull toward the beam after a typical error) | 0.46 | 0.17 to 0.61 |
| `mix_beam_error` | −0.11 | −0.53 to +0.04 |
| `move_sd_deg` (narrow width, for a move with nowhere to go) | 5.0° | 3.3° to 6.0° |
| `wide_sd_deg` (wide width, likewise) | 12.9° | 9.8° to 21.7° |
| `wide_share` | 0.16 | 0.04 to 0.19 |
| `distance_power` | 0.79 | 0.53 to 0.94 |

For the median participant the narrow width is 5° for a move with nowhere to go, 9° with 20° to go, and 13° with 40° to go; the wide width is 13°, 26° and 39°.

Which observations the fit bears out, on held-out blocks, for moves of more than 1°:

- **Observation 1, width by distance.** The spread of landings around the model's aim, observed against expected: 11.2° against 11.3° for moves with 5 to 10° to go, 11.7° against 13.1° for 10 to 20°, 17.4° against 18.2° for 20 to 40°, and 30.5° against 30.3° beyond 40° (right panel of the first figure).
- **Observation 2, the pull.** `mix_old` is positive for all 30 participants and `mix_old_error` negative for 28. The model's aim is 0.62 of the way from the old location to the beam, against 0.60 observed; the ideal location of its own learner is 0.73 of the way.
- **Observation 3, the shape.** 40.9% of landings are within 5° of the aim, and the model expects 40.8%. It rates 0.38% of landings as rarer than a 3-SD event, where 0.27% would be exactly right and `response_by_position` has 1.32% (right panel of the second figure).
- **Observation 6, the learner.** The fitted noise SD runs from 2.4 to 60 across the 150 participant-folds, with a median of 11.8, and sits at its upper limit of 60 in 15. Within a participant it varies between folds seven times as much as in `response_by_position`. The pull toward the beam moves with it (their correlation across folds is 0.63). Neither should be read as a measurement.
