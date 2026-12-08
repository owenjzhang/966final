# Predicting paddle location: held-out log loss

Random-walk environment, 30 participants. Lower is better.

| Model | Source | Description | Fitted parameters | Held-out log loss | Change from `constant_noise` | Participants better / worse |
| :-- | :-- | :-- | :-: | :-: | :-: | :-: |
| [`tolerance_zone`](models/tolerance_zone/) | ours | No Bayesian learner. The paddle is the belief: after each beam it is shifted by a share of the error, a modest share of the part inside the paddle and nearly all of the part beyond the paddle's own edge. The inside share drifts with the person's own recent updating. Whether to move follows the same edge and recent habit; one number covers the rarity of very small moves; the scatter is `response_landing`'s | 13 | 3.210 ± 0.104 | −0.275 ± 0.016 | 30 / 0 |
| [`response_landing`](models/response_landing/) | ours | `response_by_position` with a new rule for where the paddle lands when it moves: the aim is pulled back toward the paddle's old location and toward the last beam, and the scatter around it has two widths that grow with the length of the move | 13 | 3.251 ± 0.102 | −0.234 ± 0.013 | 30 / 0 |
| [`response_by_position_width`](models/response_by_position_width/) | ours | `response_by_position` with its four numbers fitted separately for the narrow and the wide paddle | 10 | 3.428 ± 0.108 | −0.058 ± 0.007 | 30 / 0 |
| [`response_by_position`](models/response_by_position/) | ours | `constant_noise` with the chance of moving the paddle following where the last beam landed on the paddle and whether the paddle moved last time | 6 | 3.429 ± 0.108 | −0.056 ± 0.007 | 29 / 1 |
| [`response_by_outcome`](models/response_by_outcome/) | ours | `constant_noise` with the chance of moving the paddle fitted separately after a missed beam and after a caught one | 6 | 3.468 ± 0.108 | −0.018 ± 0.006 | 27 / 3 |
| [`evidence_mult_near_miss`](models/evidence_mult_near_miss/) | ours | `evidence_mult` with separate multipliers for near misses and far misses, and a fitted margin that separates them | 7 | 3.473 ± 0.106 | −0.012 ± 0.003 | 25 / 5 |
| [`evidence_mult_width`](models/evidence_mult_width/) | ours | `evidence_mult` with the evidence weighted by outcome (caught or missed) and paddle width (narrow or wide) | 7 | 3.473 ± 0.105 | −0.012 ± 0.003 | 24 / 6 |
| [`confidence_by_outcome_width`](models/confidence_by_outcome_width/) | ours | `confidence_by_outcome` with four powers: for a caught or a missed beam, with the narrow or the wide paddle | 8 | 3.477 ± 0.105 | −0.008 ± 0.002 | 25 / 5 |
| [`evidence_mult`](models/evidence_mult/) | ours | `constant_noise` plus one fitted multiplier on the evidence from missed beams | 5 | 3.482 ± 0.105 | −0.004 ± 0.001 | 20 / 10 |
| [`evidence_mult_streak`](models/evidence_mult_streak/) | ours | `evidence_mult` with separate multipliers for a first miss and a repeated miss | 6 | 3.482 ± 0.105 | −0.003 ± 0.001 | 16 / 14 |
| [`confidence_by_outcome`](models/confidence_by_outcome/) | ours | `constant_noise` with the whole belief sharpened or flattened after each beam: one fitted power after a caught beam, another after a missed one | 6 | 3.484 ± 0.105 | −0.0010 ± 0.0008 | 15 / 15 |
| [`constant_noise_authors_grid`](models/constant_noise_authors_grid/) | authors (rerun by us) | The baseline model with its noise SD chosen from the authors' 18 values instead of fitted freely | 4 | 3.485 ± 0.105 | −0.0003 ± 0.0006 | 18 / 12 |
| [**`constant_noise`**](models/constant_noise/) (baseline) | authors (rerun by us) | The authors' best model: no tracking of the noise level, one fitted noise SD per person. Rerun with our code and fitted to location only | 4 | 3.485 ± 0.105 | | |
| Random-walk, constant noise † | authors | The same model, as scored in the authors' own result files | 4 | 3.491 ± 0.105 | +0.005 ± 0.002 | 11 / 19 |
| Random-walk, fitted noise levels † | authors | Main model with the low and high noise SDs fitted per person | 5 | 3.500 ± 0.105 | +0.014 ± 0.004 | 10 / 20 |
| Random-walk, fitted drift-to-noise ratio | authors | Main model with one fitted number that speeds up or slows down learning | 4 | 3.500 ± 0.104 | +0.015 ± 0.004 | 8 / 22 |
| Delta rule | authors | Fixed learning rate, no Bayesian inference, same response model | 4 | 3.515 ± 0.103 | +0.029 ± 0.008 | 7 / 23 |
| [`baseline_paper`](models/baseline_paper/) | authors (rerun by us) | The authors' main random-walk model, rerun with our code and fitted to location only | 3 | 3.523 ± 0.104 | +0.038 ± 0.007 | 2 / 28 |
| Random-walk, main model † | authors | The same model, as scored in the authors' own result files | 3 | 3.523 ± 0.104 | +0.038 ± 0.007 | 2 / 28 |
| Change-point model † | authors | Main model that assumes the mean jumps instead of drifting | 3 | 3.675 ± 0.111 | +0.190 ± 0.020 | 0 / 30 |

`constant_noise` is the baseline: it is the best of the authors' models, and every model of ours but `tolerance_zone` is built on it. All but `tolerance_zone`, `response_landing` and the two `response_by_position` models contain it as a special case. The last three keep its learner and replace its formula for the chance of moving, and `response_landing` also replaces its rule for where a move lands. `tolerance_zone` has no learner at all: it keeps `response_by_position`'s formula for the chance of moving and `response_landing`'s shape of scatter, and replaces the learner with a rule that shifts the paddle by a share of the last error. The last two columns compare each model with the baseline, participant by participant; negative is better.

The Source column says whose model it is. Rows marked "authors" are read from the result files in the paper's code repository and were not rerun by us. `baseline_paper`, `constant_noise` and `constant_noise_authors_grid` are authors' models that we reran ourselves. `tolerance_zone`, the four `response` models, the four `evidence_mult` models and the two `confidence` models are ours. † marks models the authors fitted to location and width together (see the notes on the authors' models).

How to read the top of the table:

- **`tolerance_zone` is the best row, and it stands for a claim about learning that its notes test against rivals.** It is 0.275 ± 0.016 better than the baseline (30 of 30 participants) and 0.041 ± 0.007 better than `response_landing` (27 of 30), with the same count of 13 fitted numbers and no Bayesian learner. Its claim has three parts, each tested by a control in its notes: people keep no belief apart from the paddle (a Bayesian belief with a realistic memory as the aim is 0.081 worse, for all 30); the paddle's own edge sets how much is learned (one share for the whole error is 0.025 worse, for 28); and a learner that only believes in a noise level per paddle width, which also corrects less with the wide paddle, cannot stand in for the edge (one share per width is 0.025 worse, for 29).
- **Read that row with its own cautions,** which its notes spell out. A belief with a very short memory and the same edge is 0.004 better, so a faint trace of older beams is not ruled out. 70% of its gain over `response_landing` comes from the 15 participants who used the arrow keys, and part of that is one number that describes the hand, not learning. Its fits carry a small fixed penalty, unlike the other rows'. And a purely descriptive mixture with no learning hypothesis, which we were given and which is not in this table, reaches 3.147.
- **`response_landing` is second, far ahead of everything below it.** It is 0.234 ± 0.013 better than the baseline and 0.178 ± 0.012 better than `response_by_position`, the model it is built on, in both cases for all 30 participants. Its gain over the baseline is four times that of any model below it. It was the first model to change where the paddle goes when it moves; all of its gain over `response_by_position` is on responses that moved.
- **Read that row with four cautions,** which its notes spell out. It has 13 fitted numbers per participant, against 4 to 10 for the others. The shapes in its landing rule (a straight line in position on the paddle, a power of distance, two widths) were chosen while looking at these participants' data, although every score in the table is held-out. Its pull toward the paddle's old location has more than one reading. And its learner's noise SD is not pinned down by the data, so the model says little about how fast people learn.
- **The two `response_by_position` models come next, well ahead of the rest.** `response_by_position` is 0.056 ± 0.007 better than the baseline, for 29 of the 30 participants, and 0.038 ± 0.005 better than `response_by_outcome`, for 28. Its gain over the baseline is about three times that of any model below it. Both change only the chance of moving the paddle, not where it goes.
- **Fitting the formula separately for each paddle adds nothing detectable:** `response_by_position_width` is 0.002 ± 0.003 better than `response_by_position`, with four more fitted numbers. It helps participants who used both paddles a lot and hurts those who rarely used one of them.
- **The next three rows cannot be told apart.** `response_by_outcome` is 0.006 ± 0.006 ahead of each of the two models below it, and those two differ by 0.0002 ± 0.0028.
- **Those three clearly beat the baseline,** by 0.012 to 0.018, and for 24 to 27 of the 30 participants.
- **`confidence_by_outcome_width` is next,** 0.008 ± 0.002 better than the baseline and better for 25 participants. Its gain comes from the paddle width, the same pattern `evidence_mult_width` captures with one parameter fewer and a score 0.003 ± 0.002 better.
- **`evidence_mult` and `evidence_mult_streak` add little:** 0.003 to 0.004, with the gain concentrated in a few participants.
- **`confidence_by_outcome` does not beat the baseline:** 0.0010 ± 0.0008, better for 15 participants and worse for 15. The idea it tests, that a catch sharpens the belief and a miss flattens it, is not supported.
- **How the baseline's noise SD is fitted makes no difference:** freely or from the authors' 18 values, the scores agree to within 0.0003 ± 0.0006.

## How the number is computed

- **What is predicted:** the participant's next paddle location, as a probability density over the circle. Paddle width is not predicted.
- **Log loss:** the mean negative log density of the location the participant actually chose, in nats, with the density taken per degree. A uniform density over the circle scores ln 360 = 5.886.
- **Held out:** 5-fold cross-validation over each participant's 15 blocks (fold *f* holds out blocks *f*, *f*+5, *f*+10). Parameters are fitted per participant on the 12 training blocks and scored on the other 3.
- **Responses scored:** the paddle on trials 2 to 100 of every block, which is 99 per block, 1,485 per participant, and 44,550 in total.
- **Reported value:** the mean across participants ± the standard error of that mean.
- **Change from `constant_noise`:** the mean of each participant's own difference from the baseline ± its standard error. Participants differ from each other far more than models do, so this column, not the overlap of the two ± ranges, is the one to read when comparing models.
- **Participants better / worse:** how many of the 30 score better and how many worse than the baseline on held-out blocks.

How the parameters are fitted, for the models run on our engine (every linked row except `baseline_paper`, which has its own simple fit, and `tolerance_zone`, described in the last bullet):

- **Two kinds of parameter.** A model has learner parameters (the noise SD and any evidence multipliers or confidence powers), which set where the paddle ideally goes, and response parameters, which set how the participant's actual paddle scatters around that: whether it moves at all, and how widely it lands around the ideal location when it does (`move_sd_deg`). In most models the chance of moving is the paper's formula with its two numbers, `sigma_resp` and `p_stay_lapse`.
- **Response parameters** are fitted by maximum likelihood for every learner setting that is tried.
- **The two `response_by_position` models use their own formula for the chance of moving.** Its log odds are a sum of terms, each a fitted number times a quantity known from the trial (see their notes). Each fitted number is kept between −12 and 12, and the chance of moving is kept between 0.0001 and 0.9999 whatever the numbers say, so that one response the fit called impossible cannot cost more than about 9 nats. A number at 12 means the participant always moved in that situation in the training blocks; read it as "always", not as a size.
- **`response_landing` uses that formula and adds eight numbers for where a move lands:** four weights that set the aim and four numbers that set the scatter around it (see its notes). They are fitted by maximum likelihood together with the other response numbers, from nine starting points per fold with the best kept, because this likelihood has more than one peak. Each number has limits: the aim weights as listed in the model's notes, either width from 1.0° to 223°, the share of wide landings from 0.0003 to 0.95, and the power of distance from −0.5 to 2.5.
- **Learner parameters** are real numbers within bounds: the noise SD from 2 to 60 (the authors' range), evidence multipliers from 1/64 to 64, and confidence powers from 1/8 to 8. For each participant and fold, a search picks the values with the highest likelihood on the training blocks. Held-out blocks are never used to choose anything.
- **The search.** It tries steps up and down in each parameter, moves to the best improvement, and halves the step size until the steps are about 1%. Finer steps would be pointless: the ideal paddle sits on a 0.1° grid, so the training likelihood itself moves in small jumps.
- **Where it starts.** Each model starts from the fitted values of the simpler model it contains: `evidence_mult`, `response_by_outcome`, `response_by_position` and `confidence_by_outcome` from `constant_noise`; `response_by_position_width` and `response_landing` from `response_by_position`; the streak, near-miss and width models from `evidence_mult`; and `confidence_by_outcome_width` from `confidence_by_outcome`. So no model can fit its training blocks worse than the model it contains, and none does in any of the 150 participant-folds. (`response_by_position` takes only its starting noise SD from `constant_noise`, which it does not contain.) `constant_noise` starts from the authors' 18 noise SDs. The two confidence models also start from a spread of other settings, because their training likelihood has more than one good region (see their notes).
- **Parameters the data cannot pin down.** If a parameter makes no difference to a fold's training fit (a multiplier for a kind of trial that does not occur in those blocks), it stays at the simpler model's value. This applies in two participant-folds of `evidence_mult_width`, three of `confidence_by_outcome_width`, and two of `response_by_position_width` (where the participant never used the wide paddle in the training blocks, so its four numbers stay at `response_by_position`'s).
- **A parameter that another one can stand in for.** In `response_landing` the noise SD and the pull toward the beam do nearly the same job, so the search's choice of noise SD is close to arbitrary there: it ends at the upper limit of 60 in 15 of the 150 participant-folds and differs from `response_by_position`'s by more than a factor of 1.5 in 136. The held-out score does not depend on it (see that model's notes).
- **`constant_noise_authors_grid`** is the exception: its noise SD is the best of the authors' 18 values, with no further search.
- **`tolerance_zone` does not use the engine.** It has no learner, so there is nothing to search over: all 13 numbers are fitted together, per participant and fold, by maximum likelihood on the training blocks with a small fixed penalty (0.1 × half the sum of the squared move-decision and aim weights, the same for everyone), from four starting points with the best kept. The code is `core/rule.py`. No other row's fit is penalised; inside the training blocks the penalty was worth about 0.0006. The move-decision weights are kept between −12 and 12 as in the `response_by_position` models (none reaches a limit), the chance of moving between 0.0001 and 0.9999, and no landing can be more exact than a paddle that was not moved.

To regenerate a row, run `python3 evaluate.py` in the model's folder under `models/`; it writes `results.json` there. A model that starts from another needs that one's `results.json` to exist first. `tolerance_zone`'s controls are run by `python3 variants.py` in its folder, which writes `variants.json`. [README.md](README.md) describes the layout and how to add a model.

## Notes on `constant_noise` (the baseline)

- **The model.** The authors' random-walk learner with noise tracking removed: it assumes a drift SD of 15 (the true value) and one noise SD per person that never changes. On top is the paper's response model with its three location parameters.
- **Fitted values.** The noise SD has a median of 16.5 across the 150 participant-folds, with half of them between 11.5 and 20.5 and a range of 2.1 to 32. None sits on a bound.
- **Free versus gridded noise SD.** Fitting the noise SD freely raises the training log likelihood by a median of 0.5 nats per fold over the best of the authors' 18 values, and changes the held-out score by +0.0003 ± 0.0006 (better for 12 participants, worse for 18). That is no difference. The freely fitted version is the baseline so that it is fitted the same way as the models built on it.
- **Against the authors' own score.** The authors' result files give 3.491 for this model. Ours is 0.005 ± 0.002 better, because we fit location alone and they fit location and width together. With the authors' own fitted parameters, our code reproduces their held-out location scores on all 150 participant-folds to within 2e-11.
- **Against the authors' main model.** It beats `baseline_paper` by 0.038 ± 0.007, and for 28 of the 30 participants.

## Our models against `evidence_mult`

The streak, near-miss and width models each contain `evidence_mult` as a special case, so this is the direct test of whether their extra parameters earn their place. Negative is better.

| Model | Change from `evidence_mult` | Participants better / worse |
| :-- | :-: | :-: |
| `evidence_mult_near_miss` | −0.008 ± 0.002 | 23 / 7 |
| `evidence_mult_width` | −0.008 ± 0.002 | 21 / 9 |
| `evidence_mult_streak` | +0.0007 ± 0.0004 | 9 / 21 |

`response_by_outcome` does not contain `evidence_mult` (it has no multiplier). It is 0.014 ± 0.006 better, for 22 participants against 8. `response_by_position` does not contain it either, and is 0.052 ± 0.007 better, for 29 participants against 1. `response_landing` is 0.230 ± 0.013 better, for all 30, and `tolerance_zone` 0.271 ± 0.016 better, for all 30.

The two confidence models do not contain it either. `confidence_by_outcome_width` is 0.005 ± 0.002 better than `evidence_mult`, for 19 participants against 11, and `confidence_by_outcome` is 0.003 ± 0.001 worse, for 20 participants against 10.

## Notes on `tolerance_zone`

- **What it is.** A model with no Bayesian learner. It says that people keep no belief apart from the paddle, and that after each beam they shift the paddle by a share of the error (the distance from the paddle's centre to the beam). The paddle's own edge splits that error in two:
  - intended shift = `share_inside` × (the part of the error inside the paddle) + `share_outside` × (the part beyond the paddle's edge). With the narrow paddle and an error of 50°, 30° is inside and 20° beyond; with the wide paddle all 50° is inside.
  - `share_inside` is not fixed: it is `share_inside` + `recent_gain` × (recent update fraction − 0.6), where the recent update fraction is a running average of move ÷ error over about the person's last 5 moves in the block.
  - whether to move: `response_by_position`'s four numbers, plus `stay_rate` × (the share of about the last 10 responses that were stays).
  - carrying out the move: the executed distance is √(intended² + `min_move_deg`²), so very small moves are rare.
  - scatter: `response_landing`'s two widths growing with the length of the move.

  That is 13 numbers: 3 for learning, 5 for whether to move, 1 for carrying out the move, 4 for scatter.
- **The claim.** The paddle is a tolerance zone. An error the paddle tolerates is corrected modestly, the excess beyond its edge almost in full, so the same error teaches less with the wide paddle. A Bayesian learner that takes the wide paddle because it believes the beams are widely scattered also learns less with it, but by one share for every size of error, with no edge.
- **Why.** [OBSERVATIONS.md](models/tolerance_zone/OBSERVATIONS.md) lists the evidence, most important first, with two figures, and says what goes against the claim.
- **Where it came from.** We were given a purely descriptive model, a mixture with 263 fitted numbers per participant and no learning hypothesis, that scores 3.147. It is not in this repository or this table. We took it apart to see which of its ingredients were about learning, and built this model from those: the bend at the paddle's edge, the drift of the share, and the absence of any memory beyond the paddle and the last beam.
- **It does not contain any other row,** and no other row contains it.

Scores:

- **3.210 ± 0.104.** That is 0.041 ± 0.007 better than `response_landing` (27 participants better, 3 worse, by 0.034 at most), 0.219 ± 0.015 better than `response_by_position` (30 / 0) and 0.275 ± 0.016 better than `constant_noise` (30 / 0).
- **Against `response_landing`** the median participant gains 0.035 and the three largest gains are 30% of the total. Moves of 10° to 20° supply 90% of the gain; moves under 5° are predicted worse (they take back 21%).
- **Against the descriptive mixture** it is 0.064 ± 0.008 worse, for all 30 participants. It closes 39% of the gap between `response_landing` and that mixture. By our diagnosis the rest of the mixture's lead is a richer history of stays and moves, a mix of move types that changes from trial to trial, and averaging several fits, not a better account of learning.

The controls. Each is the same model with one piece changed, scored with the same folds; the difference is the control minus `tolerance_zone`, so positive means the control is worse. The first nine were declared before the model was scored; the last three were added after seeing A2.

| Control | Fitted numbers | Held-out | Minus `tolerance_zone` | Worse / better |
| :-- | :-: | :-: | :-: | :-: |
| A: the aim is a share of (Bayesian ideal − paddle), noise SD chosen per fold | 13 | 3.231 | +0.021 ± 0.004 | 25 / 5 |
| A2: the same, with the paddle's edge applied to (ideal − paddle) | 14 | 3.206 | −0.004 ± 0.001 | 9 / 21 |
| B: one share for the whole error, no edge | 12 | 3.235 | +0.025 ± 0.004 | 28 / 2 |
| C: the edge fixed at 30° for both paddles | 13 | 3.222 | +0.011 ± 0.003 | 22 / 8 |
| C: the edge fixed at 60° for both paddles | 13 | 3.224 | +0.014 ± 0.003 | 24 / 6 |
| D: one share per paddle width, no edge | 13 | 3.235 | +0.025 ± 0.005 | 29 / 1 |
| E: the inside share does not drift | 12 | 3.223 | +0.013 ± 0.002 | 26 / 4 |
| F: no `min_move_deg` | 12 | 3.227 | +0.017 ± 0.004 | 21 / 9 |
| G: no `stay_rate` | 12 | 3.220 | +0.010 ± 0.003 | 25 / 5 |
| A with the noise SD fixed at 17 (added later) | 12 | 3.291 | +0.081 ± 0.009 | 30 / 0 |
| A2 with the noise SD fixed at 17 (added later) | 13 | 3.284 | +0.073 ± 0.009 | 30 / 0 |
| H: plus a share of the beam before last (added later) | 14 | 3.208 | −0.002 ± 0.001 | 12 / 18 |

What the controls show:

- **No belief with a real memory.** A Bayesian learner at the noise SD `constant_noise` fits (about 17) is 0.081 worse as the aim, for all 30, and still 0.073 worse with the edge applied. Left to choose, the training folds pick a noise SD of 2 to 8 in 144 of 150 cases and never above 12; at those settings the learner is almost the last beam.
- **The edge is the paddle's own.** `share_outside` is larger than `share_inside` for all 30 participants and in 144 of the 150 folds (medians 0.87 and 0.48). One share costs 0.025. A bend at a fixed 30° or 60° recovers only about half of that.
- **A share per width is not enough.** With one share per width (D), the fitted share is smaller with the wide paddle for 22 of 30 (0.50 against 0.60). A Bayesian learner predicts that direction too (about 0.39 against 0.75 for an ideal one), so the direction does not separate the two. The shape does: D is 0.025 worse than the edge and no better than one share for everything.
- **The drift is real.** `recent_gain` is positive for 29 of 30 and worth 0.013.
- **Both input devices.** 15 participants moved only in multiples of 1.5°, the step of the arrow keys in the authors' task code. `share_outside` is the larger for 15 of 15 of them and 15 of 15 of the others, and B and D are worse for at least 14 of 15 in each group.

The fitted numbers, taking each participant's mean over their five folds:

| Number | Median across participants | Middle half of participants | Keyboard users | Others |
| :-- | :-: | :-: | :-: | :-: |
| `share_inside` | 0.48 | 0.41 to 0.55 | 0.44 | 0.53 |
| `share_outside` | 0.87 | 0.77 to 1.06 | 0.83 | 0.95 |
| `recent_gain` | 0.40 | 0.30 to 0.48 | 0.36 | 0.43 |
| `floor` | −1.14 | −1.93 to +0.08 | −0.80 | −1.59 |
| `slope` | +5.10 | +3.88 to +5.68 | +5.08 | +5.13 |
| `moved_last_time` | +0.86 | +0.42 to +1.38 | +0.80 | +1.16 |
| `after_miss` | +4.43 | +3.84 to +5.48 | +4.85 | +4.15 |
| `stay_rate` | −2.76 | −3.47 to −1.13 | −2.75 | −2.92 |
| `min_move_deg` | 5.4° | 2.5° to 7.2° | 7.1° | 3.3° |
| `move_sd_deg` | 3.1° | 2.3° to 5.9° | 2.3° | 5.5° |
| `wide_sd_deg` | 10.1° | 6.0° to 19.8° | 6.2° | 14.8° |
| `wide_share` | 0.19 | 0.07 to 0.25 | 0.19 | 0.18 |
| `distance_power` | +0.92 | +0.76 to +1.20 | +1.11 | +0.84 |

- **The shares are stable within a person:** `share_inside` varies by 0.01 and `share_outside` by 0.03 (standard deviation) across a participant's five folds, against 0.13 and 0.18 between participants. No move-decision or aim weight is at a limit in any fold.
- **The widths are not comparable number for number with `response_landing`'s.** Here a width has 1° added in quadrature before it is used. One participant's `wide_sd_deg` is 722, a flat scatter.

Cautions:

- **A faint trace of older beams is not ruled out.** A2, a belief with a very short memory and the edge applied, is 0.004 ± 0.001 better (21 of 30) with one more number; H, which adds the beam before last directly, is 0.002 ± 0.001 better (18 of 30). The claim that survives is "no belief with a realistic memory", not "nothing but the last beam".
- **Part of the gain is the input device.** Keyboard users supply 70% of the gain over `response_landing`. `min_move_deg` is worth 0.029 for them and 0.004 for the others. It is there so that the stretched small moves of a key tap are not read as learning, but it is above 3° for 9 of the 15 others too, so it is not purely a keyboard effect. The device was not recorded; it is inferred from the 1.5° steps.
- **The own-edge result leans on keyboard users.** For the 15 others a fixed edge at 30° costs only 0.003 ± 0.002 and at 60° 0.007 ± 0.003. That the share is larger beyond a bend holds in both groups; that the bend sits exactly at each paddle's own edge is less sure for them.
- **How its design was chosen.** Which stay-history column, the two memory lengths, the form of the execution term and the penalty were chosen by cross-validation inside each fold's 12 training blocks, never on held-out blocks, and the held-out score was computed once. So this row is less flattered by choices than `response_landing`'s. Across the five folds every block did take part in choosing, and the model's starting form came from a diagnosis that had seen all the data.
- **Penalised fits, and fixed constants.** The small penalty is the same for everyone and no other row has one. Three constants were never varied: the neutral update fraction 0.6, the rule that only moves after errors over 5° count toward the recent update fraction, and the scatter's 15° scale.
- **What it predicts badly.** Moves under 5° (worse than `response_landing` by 0.009 per response) and the 8.5% of moves that go away from the beam, which it can only put in the wide scatter. With the wide paddle it under-predicts moving after errors of 10° to 30° by 3 to 4 points.
- **A flat lapse scatter was left out** by a rule set in advance: inside the training blocks it gained 0.004 ± 0.002 with participants split 15 / 15. Its held-out score was not computed.

Landings on held-out blocks, for every response that moved: 43.9% are within 5° of the model's aim and it expects 44.1%; it rates 0.38% as rarer than a 3-SD event, where 0.27% would be exactly right. The spread around the aim, observed against expected, is 14.2° against 13.7° for moves aimed under 5° away, 11.2° against 10.8° for 5° to 10°, 11.6° against 12.4° for 10° to 20°, 17.1° against 17.9° for 20° to 40°, and 32.0° against 33.2° beyond.

Fitting: all 13 numbers together by penalised maximum likelihood, four starting points per fold, in under 10 seconds for everything. See "How the number is computed" above.

## Notes on `response_landing`

- **What it changes.** The learner is `constant_noise`'s and the chance of moving follows `response_by_position`'s formula. The change is where the paddle lands when it does move. Every other model aims a move at the learner's ideal location and scatters the landings around it with one width per participant. This one has a fitted aim and a fitted shape of scatter:
  - aim = ideal + (`mix_beam` + `mix_beam_error` × *x*) × (beam − ideal) + (`mix_old` + `mix_old_error` × *x*) × (old − ideal). *Beam* is where the last beam landed and *old* is where the paddle was. *x* is *r* − 0.7 with *r* capped at 2, where *r* is the error as a fraction of half the paddle's width, as in `response_by_position`. So `mix_beam` and `mix_old` are the pulls after a typical error, and the two `_error` numbers say how the pulls change as the beam lands farther out.
  - scatter: a share `wide_share` of landings scatter around the aim with width `wide_sd_deg` and the rest with width `move_sd_deg`. Both widths are multiplied by (1 + distance ÷ 15°) to the power `distance_power`, where distance is how far the aim is from the paddle's old location.

  That is twelve response numbers (four for the chance of moving, four for the aim, four for the scatter) and one learner parameter.
- **Why.** [OBSERVATIONS.md](models/response_landing/OBSERVATIONS.md) lists what the data show about where moves land, most important first. In short: short moves land tightly and long moves loosely; moves are held back toward where the paddle already was, most after small errors; and a minority of landings are far wider than the rest.
- **It starts from `response_by_position`** (no pulls, one width) and never fits the training blocks worse. It fits them better in every participant-fold, by at least 53 nats and by a median of 224.

Four cautions, and one difference from the version that was explored:

- **Thirteen fitted numbers per participant.** That is as many as `tolerance_zone` and more than any other model here, fitted on 1,188 training responses per fold. The score is held-out, so extra numbers are not rewarded for fitting noise, and the gain holds for every participant; but the comparison with a 4- or 6-number model is not like for like.
- **The shapes were chosen with the data in view.** The model came out of exploratory fits of about a dozen landing rules to these same participants and folds, and it combines the ones that scored best. The straight line in position on the paddle, the power of distance with its scale of 15°, and the use of two widths were all picked that way. Each score is held-out with respect to the fitted numbers, but not with respect to that choice, so the score is somewhat flattering; by how much is not known. The simplest ingredients are large on their own (a width that grows with distance, one extra number, was worth 0.057 in those fits, and a constant pull toward the old location 0.024), so most of the gain does not hinge on the fine choices.
- **The pull toward the old location has more than one reading.** It could mean that people go only part of the way; that their belief sits at their paddle and not where a learner that updates on every beam would be; or that small corrective tweaks are mixed in with full moves. The fits of this model do not separate these. `tolerance_zone` was built to test the second reading, and its controls support it.
- **The learner's noise SD is not pinned down.** A pull toward the beam and a faster learner do nearly the same thing, so the fitted noise SD, `mix_beam` and `mix_beam_error` have no meaning one by one (details below). The score is not affected. The conclusion that is affected is anything about how fast people learn.
- **One deliberate difference from the explored version.** Here neither width can be narrower than 1.0°, the exactness of a paddle that was not moved. Without that limit a fit can call every stay a very exact move to the old location and gain likelihood from the narrower peak alone; a test fit of that kind turned up when the engine support was built. The limit is reached in 1 of the 150 participant-folds.

Scores:

- **The gain is large and holds for everyone.** It is 0.178 ± 0.012 better than `response_by_position` and 0.234 ± 0.013 better than `constant_noise`, in both cases for all 30 participants. Against `response_by_position` the median participant gains 0.182, the smallest gain is 0.042, 29 participants gain more than 0.05, and the three largest gains are 17% of the total.
- **All of it is on responses that moved.** Their loss falls from 4.29 to 4.03 per response. On the 30% of responses that stayed it is unchanged (1.45 before, 1.46 after).
- **Most of it is on small and medium moves.** Moves of 2° to 20° give 90% of the gain (the loss on moves of 2° to 5° falls from 4.33 to 3.73, on 5° to 10° from 4.26 to 3.75, on 10° to 20° from 4.21 to 3.89). Moves of more than 20° improve by 0.05 to 0.07 per response and give 9%.
- **After a catch and after a miss.** Responses that follow a caught beam give 64% of the gain (3.10 to 2.96) and those that follow a missed one 36% (4.52 to 4.24).
- **No single response dominates.** The worst held-out response costs 68 nats (57 in `response_by_position`), and the 20 worst together are 1.0% of the score (1.5%).

The aim and the scatter separately. These rows are from test runs made when the engine support was built, with the same protocol; they have no model folder. The last row is the model itself, which those tests reproduce exactly.

| What is changed from `response_by_position` | Fitted numbers | Held-out log loss | Change from `response_by_position` | Participants better / worse |
| :-- | :-: | :-: | :-: | :-: |
| The aim only, with one width | 10 | 3.358 | −0.072 ± 0.010 | 29 / 1 |
| The scatter only, aimed at the ideal location | 9 | 3.336 | −0.094 ± 0.008 | 30 / 0 |
| Both, without the pull toward the beam | 11 | 3.255 | −0.175 ± 0.012 | 30 / 0 |
| Both (`response_landing`) | 13 | 3.251 | −0.178 ± 0.012 | 30 / 0 |

- **The two parts are separate improvements.** The scatter adds 0.107 ± 0.011 to the aim (30 / 0), and the aim adds 0.085 ± 0.010 to the scatter (29 / 1). Each is worth slightly more with the other in place: the two alone sum to 0.166 and together give 0.178.
- **The pull toward the beam adds almost nothing:** 0.004 ± 0.002, better for 20 participants and worse for 10, with two more numbers. Without it the search makes the learner fast instead (median noise SD 4.9), which does the same job.

The fitted numbers, taking each participant's median over their five folds:

| Number | Limits | Median across participants | Middle half of participants | Folds at a limit (of 150) |
| :-- | :-: | :-: | :-: | :-: |
| `mix_old` | −1 to 1.5 | +0.44 | +0.30 to +0.54 | 0 |
| `mix_old_error` | −2 to 2 | −0.16 | −0.25 to −0.11 | 0 |
| `mix_beam` | −1 to 2 | +0.46 | +0.17 to +0.61 | 15 at −1, from 7 participants |
| `mix_beam_error` | −2 to 2 | −0.11 | −0.53 to +0.04 | 11 at −2, from 5 participants; 1 at +2 |
| `move_sd_deg` | 1.0° to 223° | 5.0° | 3.3° to 6.0° | 1 at 1.0° |
| `wide_sd_deg` | up to 223° | 12.9° | 9.8° to 21.7° | 0 |
| `wide_share` | 0.0003 to 0.95 | 0.16 | 0.04 to 0.19 | 0 |
| `distance_power` | −0.5 to 2.5 | +0.79 | +0.53 to +0.94 | 0 |

- **The pull toward the old location is there for everyone.** `mix_old` is positive for all 30 participants, and `mix_old_error` is negative for 28, so the pull weakens as the beam lands farther out. For the median participant the weight is 0.58 after a beam at the paddle's centre, 0.44 after a typical error, 0.37 at the edge, 0.26 after a miss by half of the paddle's half-width, and 0.18 after misses of a full half-width or more.
- **It is stable within a person.** `mix_old` varies by 0.03 (standard deviation) across a participant's five folds, against 0.15 between participants; `mix_old_error` by 0.03 against 0.13.
- **The scatter, for the median participant.** A move with nowhere to go lands with a width of 5° (narrow) or 13° (wide); with 20° to go, 9° or 26°; with 40° to go, 13° or 39°. The wide landings are 16% of moves and about three times as wide as the rest. `distance_power` is positive for 29 participants; a value of 1 would mean widths in proportion to distance. It varies by 0.07 across a participant's folds against 0.39 between participants.
- **For two participants the wide share is above one half,** so the roles are swapped: a minority of very exact landings among ordinary ones.
- **The numbers for the chance of moving hardly change.** Their medians are −2.39, +5.04, +1.37 and +3.78, against −2.67, +5.15, +1.29 and +3.81 in `response_by_position`. Folds at the limit of 12: 7, 13, 9 and 29.
- **`mix_beam` and `mix_beam_error` are not stable.** `mix_beam` varies by 0.23 across a participant's folds. It sits at its lower limit only in folds where the fitted noise SD is under 6, where the learner's ideal location is nearly on the last beam and a negative weight pulls the aim back from it.

The learner's noise SD, and why not to read it:

- **It scatters over its whole range.** Across the 150 participant-folds the fitted noise SD has a median of 11.8, with half between 5.2 and 34.7, and it is at its upper limit of 60 in 15 (from 7 participants). In `response_by_position` half are between 11.5 and 20.5 and none is above 32. It differs from `response_by_position`'s value by more than a factor of 1.5 in 136 folds.
- **It is not stable within a person.** For 11 participants the five folds' values span more than a factor of 2, against 1 participant in `response_by_position`.
- **It moves together with the pull toward the beam.** Across folds, the correlation of `mix_beam` with the logarithm of the noise SD is 0.63.
- **The score does not care.** In the tests made when the engine support was built, every participant was given the same noise SD and the response numbers were refitted. The held-out score was between 3.252 and 3.255 for every value from 2 to 60, and a fold's training likelihood changed by a median of 9.5 nats over that range. The same exercise moves `response_by_position` from 3.45 to 3.71 and its training likelihood by 383 nats.
- **What that means.** At noise SD 2 the learner's ideal location moves 0.98 of the way to each new beam, so it remembers nothing of earlier beams; at 60 it moves 0.22 of the way. The model predicts equally well with either, because the fitted pulls make up the difference (median `mix_beam` −1.0 at noise SD 2, +0.55 at 60). To predict where a move lands it is nearly enough to know where the paddle is and where the beam just landed. This does not show that people ignore earlier beams, since the paddle's own location carries that history; it shows that this model cannot say how fast the learner behind the paddle is.

Landings on held-out blocks, for moves of more than 1° (29,905 responses). "Aim" is each model's own; "expects" is what the model's fitted scatter implies.

| | Observed, `response_landing` | It expects | Observed, `response_by_position` | It expects |
| :-- | :-: | :-: | :-: | :-: |
| Spread around the aim, under 5° to go | 12.8° | 10.8° | 12.4° | 15.9° |
| Spread, 5 to 10° to go | 11.2° | 11.3° | 12.2° | 16.0° |
| Spread, 10 to 20° to go | 11.7° | 13.1° | 12.2° | 16.4° |
| Spread, 20 to 40° to go | 17.4° | 18.2° | 17.7° | 17.7° |
| Spread, over 40° to go | 30.5° | 30.3° | 30.6° | 19.9° |
| Median distance from the aim | 6.5° | 6.4° | 7.7° | 9.8° |
| Landings within 5° of the aim | 40.9% | 40.8% | 34.6% | 27.3% |
| Landings rated rarer than a 3-SD event | 0.38% | 0.27% | 1.32% | 0.27% |
| Landings rated rarer than a 4-SD event | 0.08% | 0.006% | 0.40% | 0.006% |

What it fixes:

- **The width at each length of move.** `response_by_position` expects a spread of 16° to 20° at every distance, where the data go from 12° to 31°. This model is within 1.5° of the data everywhere except the shortest moves.
- **How many landings are close.** 41% of landings are within 5° of its aim and it expects 41%; `response_by_position` expects 27% and sees 35%.
- **How far people go.** Its aim is 0.62 of the way from the old location to the beam, against 0.60 observed. The ideal location of its own learner is 0.73 of the way.

What it still gets wrong:

- **Moves with almost nowhere to go.** When the aim is within 5° of the old location and the person moves anyway, the landing is a median of 6.2° from the aim where the model expects 4.6°.
- **Long moves.** The loss on moves of more than 40° is still 5.04 per response.
- **The far tail.** Landings it rates rarer than a 4-SD event are 0.08% of moves, more than ten times what exact calibration would give, though a fifth of `response_by_position`'s.
- **Whether the paddle moves** is as in `response_by_position`, with the same shortcomings (memory beyond the previous response, persistence after a miss).

Fitting: the noise SD is fitted freely, starting from `response_by_position`'s value and from the authors' 18 values, and for each noise SD tried the twelve response numbers are fitted from nine starting points. 105 noise SDs are tried per participant on average, and the run takes 43 seconds on 8 cores.

## Notes on `response_by_position`

- **What it changes.** The learner is `constant_noise`'s, untouched. The change is the formula for the chance of moving the paddle. The paper's formula sees only the size of the last error. This one has two cases:
  - after a caught beam, log odds of moving = `floor` + `slope` × *r* + `moved_last_time` × (the paddle moved on the previous response), where *r* is the error as a fraction of half the paddle's width, so 0 at the paddle's centre and 1 at its edge;
  - after a missed beam, log odds of moving = `after_miss`, one constant.

  The same four numbers serve both paddles. The scatter around the ideal location when the paddle does move (`move_sd_deg`) is as before. That is five response numbers and one learner parameter.
- **Why.** [OBSERVATIONS.md](models/response_by_position/OBSERVATIONS.md) lists what the movement data show, most important first. In short: whether people move follows where the beam landed relative to the paddle's edge, not the size of the error; a move tends to follow a move and a stay a stay; and after a miss people almost always move, however badly the beam missed.
- **It does not contain `constant_noise`.** It replaces the paper's formula instead of extending it, so nothing guarantees a better fit. On the training blocks it fits worse than `constant_noise` in 5 of the 150 participant-folds, all from one participant, who is also the one participant it scores worse for on held-out blocks (by 0.007).
- **The gain is large and broad.** It is 0.056 ± 0.007 better than `constant_noise` (29 participants better, 1 worse) and 0.038 ± 0.005 better than `response_by_outcome` (28 / 2). Against the baseline the median participant gains 0.042, 28 participants gain more than 0.01, and the three largest gains are 26% of the total. For comparison, `response_by_outcome`'s median gain was 0.005 and its top three were 55%.
- **Where the gain is.** Of the gain over `constant_noise`, 80% is on responses that follow a caught beam and 59% is on responses where the paddle stayed put: the model is much better at saying when people will not move. After a miss it does exactly as well as `response_by_outcome` (4.52 per response for both, against 4.57 for `constant_noise`), with one number where that model uses two. Of its gain over `response_by_outcome`, 99% is after caught beams.
- **The learner and the scatter are unchanged.** The fitted noise SD is within 0.5% of `constant_noise`'s in 115 of the 150 folds and within 10% in all of them, and `move_sd_deg` has the same median (14.3 against 14.2). The model changes whether people move, not where they go: the loss on responses that did move goes only from 4.32 to 4.29.
- **Fitting.** The noise SD is fitted freely, starting from `constant_noise`'s value and from the authors' 18 values; the four numbers start at zero. The run takes under a second on 8 cores.

The fitted numbers, taking each participant's median over their five folds:

| Number | Median across participants | Middle half of participants | Folds at the limit of 12 (of 150) |
| :-- | :-: | :-: | :-: |
| `floor` | −2.67 | −3.24 to −1.22 | 7, from 3 participants |
| `slope` | +5.15 | +3.97 to +6.21 | 10, from 2 participants |
| `moved_last_time` | +1.29 | +0.90 to +1.83 | 2, from 2 participants |
| `after_miss` | +3.81 | +2.75 to +4.87 | 19, from 7 participants |

- **As chances of moving,** for the median participant: 7% after a dead-centre catch when the previous response was a stay and 20% when it was a move; 62% and 84% for a beam caught halfway to the edge; 93% and 98.5% for a beam caught right at the edge; 98% after a miss.
- **`slope` is positive for all 30 participants and `moved_last_time` for 28.**
- **Participants differ most in the floor.** The chance of moving after a dead-centre catch that follows a stay runs from 0.3% to nearly 100% across participants; its middle half is 4% to 23%.
- **The numbers are stable within a person.** Across a participant's five folds each number varies by 0.1 to 0.25 (standard deviation), against 1.2 to 2.5 between participants.
- **A number at 12 means "always".** Seven participants moved after every missed beam in some fold's training blocks, which puts `after_miss` at its limit there. No number sits at −12.

Move rates on held-out blocks, where each block is predicted with numbers fitted without it. The last column is the per-paddle version of the model, described in the next section.

| Situation | Responses | Observed | `constant_noise` | `response_by_outcome` | `response_by_position` | `response_by_position_width` |
| :-- | :-: | :-: | :-: | :-: | :-: | :-: |
| After a missed beam | 10,222 | 95.6% | 88.2% | 95.1% | 95.3% | 95.2% |
| After a caught beam | 34,328 | 62.1% | 62.7% | 59.9% | 60.2% | 60.2% |
| Narrow paddle, 5 to 10° inside the edge | 2,338 | 74.0% | 71.6% | 65.6% | 74.5% | 75.7% |
| Narrow paddle, 2.5 to 5° inside | 973 | 80.7% | 74.8% | 67.5% | 79.9% | 81.2% |
| Narrow paddle, 0 to 2.5° inside | 848 | 86.2% | 78.4% | 71.1% | 84.7% | 85.8% |
| Narrow paddle, 0 to 2.5° outside | 875 | 94.6% | 79.2% | 92.9% | 94.9% | 94.5% |
| Wide paddle, 5 to 10° inside the edge | 699 | 88.4% | 89.4% | 82.8% | 89.7% | 87.8% |
| Wide paddle, 0 to 2.5° inside | 296 | 93.9% | 90.5% | 84.1% | 93.1% | 91.7% |
| Wide paddle, 0 to 2.5° outside | 269 | 97.8% | 90.9% | 96.4% | 95.9% | 96.8% |
| Narrow paddle, error under 5° | 3,277 | 35.4% | 25.9% | 26.2% | 33.8% | 31.4% |
| Wide paddle, error under 5° | 2,411 | 44.0% | 34.3% | 35.0% | 40.1% | 41.4% |
| Wide paddle, caught in the central quarter | 6,899 | 50.1% | 50.7% | 50.6% | 45.3% | 46.5% |
| Caught, previous response a stay | 10,606 | 33.3% | 47.9% | 43.5% | 32.7% | 32.9% |
| Caught, previous response a move | 23,594 | 75.0% | 69.3% | 67.2% | 72.6% | 72.5% |
| Caught, after exactly one stay | 4,783 | 44.0% | 52.9% | 49.6% | 38.7% | 39.1% |
| Caught, after six or more stays in a row | 1,251 | 13.3% | 38.5% | 31.9% | 21.0% | 20.9% |
| Missed, previous response a stay | 2,730 | 90.1% | 82.2% | 93.2% | 93.6% | 93.5% |
| Missed, previous response a move | 7,170 | 97.5% | 90.2% | 95.8% | 95.9% | 95.8% |

What it fixes:

- **Caught beams near the edge.** In the last 5° inside the narrow paddle's edge the model is within 1 to 2 points of the data, where `constant_noise` is 6 to 8 points low and `response_by_outcome` 13 to 15. Per participant, the average distance between predicted and observed there falls to 5 points, from 11 and 15.
- **The step at the edge.** Within 5° either side of the edge the move rate rises by 8.0 ± 3.0 points. The model predicts 8.7; `constant_noise` predicts 2.8 and `response_by_outcome` 19.4.
- **Staying after a stay.** After a stay people move on 33% of caught beams; the model says 33%, where the two earlier formulas say 48% and 44%.
- **The smallest errors,** mostly: for the narrow paddle 34% predicted against 35% observed, where both earlier formulas say 26%.

What it still gets wrong:

- **Persistence lasts longer than one response.** The formula looks only at the previous response. After exactly one stay it predicts too little moving (39% against 44%), and after six or more stays in a row too much (21% against 13%). A memory of several past responses would fit both; `tolerance_zone` adds one (the share of about the last 10 responses that were stays), worth 0.010 ± 0.003 there.
- **Persistence after a miss is left out.** After a missed beam people move 97.5% of the time if their previous response was a move and 90.1% if it was a stay. The single constant predicts 96% and 94%.
- **The two paddles do not line up exactly.** With the wide paddle people move more after beams near the centre than the shared numbers predict (50% observed against 45% in the central quarter) and somewhat less near the edge. The per-paddle version below addresses this.
- **The first response of a block** is treated as following a stay, and is underpredicted (73% observed against 54%). That is only 128 responses.
- **Where the paddle lands when it does move** is untouched: a move is aimed at the learner's ideal location and scatters around it with one width. `response_landing` changes that, and gains three times as much again.

Combining it with the learner-side models has not been run on the engine. In a prototype that held the learner at the fitted values of `evidence_mult_near_miss` or `evidence_mult_width` and refitted an almost identical formula (the same terms, with the previous-response term also applied after misses), the learner-side gain was the same as under the paper's formula: 0.012 ± 0.003 and 0.011 ± 0.003, better for 25 of the 30 participants each. So the two kinds of improvement appear to add, which would put a combined model near 3.418; that is an estimate from the prototype, not a result.

## Notes on `response_by_position_width`

- **What it changes.** The same formula as `response_by_position`, with its four numbers fitted separately for responses that follow a trial with the narrow paddle and responses that follow a trial with the wide one: eight numbers. The learner and `move_sd_deg` are shared. That is nine response numbers and one learner parameter.
- **Contains `response_by_position`** (the two sets equal), and starts from its fitted values, so it never fits the training blocks worse. A paddle that a participant did not use in a fold's training blocks keeps `response_by_position`'s numbers; that applies in 2 of the 150 participant-folds.
- **The extra four numbers do not earn their place overall.** It is 0.002 ± 0.003 better than `response_by_position`, better for 20 participants and worse for 10 (p = 0.55). On the training blocks it gains 10.5 nats of log likelihood per fold; on the held-out blocks, 0.5.
- **It helps people who used both paddles and hurts people who did not.** For the 21 participants who used each paddle on 20% to 80% of their responses it is 0.006 ± 0.002 better, and better for 17 of them. For the other 9 it is 0.010 ± 0.006 worse, and worse for 6. The largest loss, 0.052, is a participant who used the wide paddle on 5% of responses.
- **Thin data is the reason.** Five participants used the wide paddle on under 5% of responses and one used the narrow paddle on under 5%. In 7 participant-folds one paddle has at most 10 training responses, and in 26 at most 60. Missed beams with the wide paddle are rarer still (24 participant-folds have fewer than 10 in training) and are almost always followed by a move, so `after_miss` for the wide paddle sits at its limit ("always moved") in 71 of the 150 folds. Numbers fitted on so little predict the held-out blocks poorly.
- **What differs between the paddles,** among the participants who used both and whose numbers are off the limits: with the wide paddle the `floor` is higher (by 0.81 ± 0.22, for 15 of 19) and the `slope` is shallower (by 2.17 ± 0.63, for 15 of 18). `moved_last_time` and `after_miss` do not differ. So position relative to the edge lines the two paddles up to a first approximation, not exactly: with the wide paddle people are more willing to move after a beam near the centre, and the rise toward the edge is gentler.
- **Its predictions** are in the last column of the table above. It is closer than `response_by_position` in the centre of the wide paddle (46.5% against 45.3%, with 50.1% observed), and otherwise within a point or two of it.
- **Fitting.** The noise SD is fitted freely, starting from `response_by_position`'s value and from the authors' 18 values. The run takes under a second on 8 cores.

A version that shared the paddles' numbers by default and let them differ only for participants with enough data on both would probably keep the gain without the loss; it has not been tried.

## Notes on `response_by_outcome`

The two `response_by_position` models supersede this one. They do as well after a miss, with one number where this model uses two, and they fix the thing this model made worse: caught beams near the paddle's edge. The notes below are kept because they show what led to those models.

- **What it changes.** The learner is `constant_noise`'s, untouched. The change is in the response model. In the paper's model the chance of moving the paddle depends only on how far the last beam landed from it, through `sigma_resp` and `p_stay_lapse`. Here those two numbers are fitted twice: once for responses that follow a missed beam and once for responses that follow a caught one. The scatter around the ideal location when the paddle moves (`move_sd_deg`) is shared. That is five response parameters and one learner parameter.
- **Contains `constant_noise`** (the two pairs equal).
- **Why.** People move the paddle about 95% of the time after any miss, however narrow. `constant_noise` sees only the size of the error and predicts 88%.
- **It closes that gap.** After a miss, the observed move rate is 95.6%; on held-out blocks `constant_noise` predicts 88.2% and this model 95.1%. Per participant, the average distance between the predicted and observed move rate after a miss falls from 7.4 points to 0.9.
- **Who benefits.** It beats `constant_noise` for 27 participants and loses for 3, by 0.002 at most. The gain is uneven: the median participant improves by 0.005, and the three largest gains (0.047, 0.101 and 0.142) are 55% of the total.
- **Where the gain is.** Responses that follow a miss are 23% of responses and give 62% of the gain (0.047 better per response). Responses that follow a catch give the rest (0.009 better per response).
- **What the fitted values say.** After a miss the chance of moving is essentially one number, a ceiling: the median participant moves 98% of the time whatever the size of the miss. After a catch the ceiling is 90% for the median participant, and the chance still rises with the size of the error. The stay probability is higher after a catch than after a miss for 24 of the 30 participants.
- **`sigma_resp` after a miss is often not pinned down.** It sits at its lower limit of 1 in 78 of the 150 folds. After a miss the error is at least half the paddle's width (30° or more), and at that size the move probability no longer depends on `sigma_resp` once it is small, so every small value fits equally well. Read it as "always at the ceiling", not as a measured 1.
- **The learner and the scatter are unchanged.** The fitted noise SD is within 5% of `constant_noise`'s in 149 of the 150 folds and identical in 132, and `move_sd_deg` has the same median (14.2). The model changes whether people move, not where they go.
- **Against the best evidence models.** It is 0.006 ± 0.006 better than `evidence_mult_near_miss` (better for 16 participants, worse for 14) and 0.006 ± 0.006 better than `evidence_mult_width` (13 / 17). Neither difference is distinguishable from zero. Those models change where the learner thinks the paddle should go and this one changes whether it moves, so the two kinds of change could be combined.
- **Fitting.** The noise SD is fitted freely, starting from `constant_noise`'s value and from the authors' 18 values. The run takes about 2 seconds.

What it still gets wrong is caught beams near the paddle's edge. Move rates on held-out blocks, where each block is predicted with parameters fitted without it:

| Where the beam landed, relative to the paddle's edge | Trials | Observed | `constant_noise` | `response_by_outcome` |
| :-- | :-: | :-: | :-: | :-: |
| 10 to 15° inside (caught) | 3,427 | 72.5% | 71.3% | 66.8% |
| 5 to 10° inside | 3,037 | 77.3% | 75.7% | 69.5% |
| 2.5 to 5° inside | 1,278 | 83.8% | 78.6% | 71.5% |
| 0 to 2.5° inside | 1,144 | 88.2% | 81.5% | 74.5% |
| 0 to 2.5° outside (missed) | 1,144 | 95.4% | 82.0% | 93.8% |
| 2.5 to 5° outside | 985 | 95.8% | 84.2% | 93.9% |
| 5 to 10° outside | 1,594 | 95.4% | 85.0% | 94.8% |
| More than 30° outside | 2,634 | 95.6% | 93.1% | 95.9% |

- **People move more as a caught beam nears the edge:** from 77% at 5 to 10° inside to 88% in the last 2.5°. The model has no notion of the edge for caught beams. With misses no longer pulling its curve up, it now sits 8 to 14 points below the data there, where `constant_noise` sits 2 to 7 points below.
- **Its score there is worse:** in the last 5° inside the edge the held-out loss is 0.03 worse than `constant_noise`'s, against 0.09 better in the first 5° outside.
- **The jump at the edge is overdone:** the model predicts a rise of 19 points across the edge where the data show 8.
- **The smallest errors are unchanged:** for caught beams under 5° of error, 39% of responses are moves and both models predict 30%.

So what matters in the data is how close to the edge the beam landed, on both sides, and not only whether it was caught.

## Notes on `evidence_mult`

- **Base model.** It is built on `constant_noise`: one noise SD per person, drift SD fixed at 15, and no tracking of low versus high noise.
- **What it adds.** When the learner updates its belief on a beam the participant's paddle missed, that beam's likelihood is raised to `miss_evidence_mult`. Above 1 means a bigger correction after a miss than after a catch, below 1 a smaller one, and 1 is `constant_noise` exactly.
- **Why there is no hit multiplier.** With a single noise level, multiplying the evidence from caught beams does exactly what changing the noise SD does, so the two cannot be told apart. Settings that differ only in that trade-off give identical ideal locations (0 differences in 12,000 trials), and in an earlier run, fitting a hit multiplier as well changed the score by 0.0003. It is therefore fixed at 1.
- **Width is an input.** Whether a beam was caught is read from the participant's actual paddle location and width. Width is still not predicted. The same holds for every model built on this one, and for `response_by_outcome`.
- **The multiplier adds little.** Per participant, `evidence_mult` is 0.004 ± 0.001 better than `constant_noise`, for 20 participants against 10. The median participant gains 0.001, and the three largest gains (0.021 to 0.024) are 57% of the total.
- **No consistent direction.** The fitted multiplier has a median of 0.99, with half of the folds between 0.70 and 1.37. It is above 1 in 70 of the 150 folds and below 1 in 76. Averaged over a participant's folds, it is clearly above 1 (over 1.2) for 10 participants and clearly below (under 0.83) for 11. No fit comes near the bounds: the range is 0.21 to 5.7.
- **Earlier versions.** `evidence_mult` was first built on `baseline_paper` with separate hit and miss multipliers and scored 3.497. On `constant_noise`, with the multiplier chosen from 13 values, it scored 3.4824; fitted freely it scores 3.4815.

## Notes on `evidence_mult_near_miss`

- **What it adds.** Missed beams are split by how far outside the paddle they landed. A miss is near if the beam was less than `near_miss_margin` degrees beyond the paddle's edge, and far otherwise. Near and far misses each get their own multiplier. The margin is one of 3, 7, 12, 18, 27 or 42 degrees, chosen per participant and fold like the other learner parameters; those six values cut all misses into seven roughly equal groups.
- **Contains `evidence_mult`.** With the two multipliers equal it is `evidence_mult` exactly, whatever the margin.
- **The effect has a consistent direction.** Far misses are weighted more than near misses for 24 of the 30 participants, by a median factor of 2.2. The near multiplier has a median of 0.67 (half of the folds between 0.43 and 1.08) and the far multiplier 1.39 (0.74 to 2.18). Participants correct more than the constant-noise learner after a beam lands far from the paddle, and less after one that just misses.
- **Who benefits.** It beats `evidence_mult` for 23 participants and loses for 7 (by 0.007 at most). The three largest gains (0.032 to 0.050) are 49% of the total.
- **Very large far multipliers in three participants.** The far multiplier is above 8 in 11 folds, all from three participants, and at its upper bound of 64 in 2 of them. A multiplier that large means the belief jumps almost all the way to a far-missed beam.
- **The margin is often at its largest values.** It is 42 in 40 of the 150 folds and 27 in 36, so for many participants "near" covers most misses and "far" means only the largest ones. Larger margins cannot be tried without changing the engine, which allows 8 kinds of trial per model.
- **Fitting.** The search starts from `evidence_mult`'s fit once for each margin, because the margin does nothing until the two multipliers differ. About 1,300 settings are tried per participant.

## Notes on `evidence_mult_width`

- **What it adds.** The evidence from each beam is weighted according to whether the participant's paddle caught it and whether that paddle was narrow (60) or wide (120). That is four kinds of trial. Beams caught with the narrow paddle keep multiplier 1, and the other three kinds each get a multiplier relative to them. A fourth free multiplier would only rescale the noise SD.
- **Contains `evidence_mult`** (the caught-wide multiplier at 1 and the two miss multipliers equal).
- **The effect has a consistent direction.** Evidence on wide-paddle trials is weighted less. The multiplier for beams caught with the wide paddle has a median of 0.51 (half of the folds between 0.31 and 0.88) and is clearly below 1 (under 0.83) for 22 participants, against 4 clearly above. For beams missed with the wide paddle the median is 0.41 (0.27 to 0.68), clearly below 1 for 26 participants and above for 4. Participants learn less from a beam when they have chosen the wide paddle, which is what a person who believes the noise is currently high should do. The constant-noise learner has no such belief, and the paddle width supplies it. (`tolerance_zone` later gave a second reading of the same pattern: with the wide paddle more of the error falls inside the paddle, where little is corrected. Both readings predict less learning with the wide paddle; the edge fits the shape better. Its notes compare the two.)
- **Misses with the narrow paddle lean the same way, more weakly:** median 0.80, clearly below 1 for 18 participants and clearly above for 8.
- **Who benefits.** It beats `evidence_mult` for 21 participants and loses for 9 (by 0.009 at most). The gain is spread more evenly than in the other models: the three largest gains are 34% of the total.
- **Thin data for some participants.** Seven participants have a kind of trial with fewer than 10 trials in some fold's training blocks. For six of them it is a wide-paddle kind (one participant used the wide paddle on 6 trials in total), and one participant used the narrow paddle on only 51. Their fitted values for those kinds are noise.
- **Two folds with no wide-paddle trials at all.** For two participants, one fold's training blocks contain no wide-paddle trial, so the two wide-paddle multipliers cannot affect the training fit. They are left at `evidence_mult`'s values there (1 for caught, the miss multiplier for missed).
- **Extreme values.** A wide-paddle multiplier falls outside 1/8 to 8 in some fold for ten participants. Some of these are the thin-data cases. Others are participants fitted with a small noise SD together with very small multipliers on the other three kinds of trial, which describes someone who follows the beam closely after a catch with the narrow paddle and far less otherwise. The noise SD sits at its lower limit of 2 in 8 folds, from three participants.
- **Several optima.** For many participants the training likelihood has several separate peaks, including participants with plenty of data. The search therefore starts from two places, `evidence_mult`'s fit and the result of a quick search over a coarse grid, and keeps the better end point. The fitted multipliers are one good solution among several. The held-out score has not depended on which: every search strategy tried during development scored between 3.473 and 3.474.
- **Fitting.** About 2,800 settings are tried per participant, most of them for the second starting point, which makes this the slowest model (about a minute on 4 cores).
- **Earlier version.** It was first fitted as four noise SDs, one per kind of trial, each chosen from the authors' 18 values, and scored 3.4746.

## Notes on `evidence_mult_streak`

- **What it adds.** The miss multiplier is split by the previous trial of the same block: one multiplier for a first miss (the previous beam was caught, or this is the block's first trial) and one for a repeated miss (the previous beam was also missed). Only this trial's and the previous trial's outcomes are used.
- **Contains `evidence_mult`** (the two multipliers equal).
- **It does not help.** It is 0.0007 ± 0.0004 worse than `evidence_mult` on held-out blocks, and worse for 21 of the 30 participants, although it always fits the training blocks at least as well. Against `constant_noise` it is 0.003 ± 0.001 better, for 16 participants against 14.
- **A slight lean with no payoff.** The repeated-miss multiplier is the larger of the two in 91 folds and the smaller in 57, and its median is 1.06 against 0.99 for a first miss. Averaged over a participant's folds, the ratio is clearly above 1 for 10 participants and clearly below for 5. Whatever tendency that reflects, it does not carry over to held-out blocks.
- **Thin data.** Repeated misses are 7.5% of trials, and one participant has only 33.

## Notes on `confidence_by_outcome`

- **What it adds.** After the learner has updated its belief on a beam, the whole belief is raised to a power and renormalized: one power after a caught beam, another after a missed one. A power above 1 sharpens the belief, so the following beams move it less; below 1 flattens it, so they move it more; 1 leaves it alone. Unlike an evidence multiplier, a power does not move the current best guess. It changes how the learner reacts to the beams that come after. Each power is fitted between 1/8 and 8.
- **The idea being tested.** A catch builds confidence (a power above 1) and a miss weakens it (a power below 1). Both powers are fitted freely, so the data decide.
- **Contains `constant_noise`** (both powers 1).
- **It does not help.** On held-out blocks it is 0.0010 ± 0.0008 better than `constant_noise`, better for 15 participants and worse for 15. On the training blocks it gains 4.6 nats per fold on average (0.004 per response), and that does not carry over.
- **The idea is not supported.** Averaged over each participant's folds, the catch power is above 1 with the miss power below 1 for 4 of the 30 participants, and the reverse holds for 2. For 17 both powers are below 1, and for 7 both are above 1. The catch power is the larger of the two for 19 participants and the smaller for 11 (median ratio 1.24), a lean in the expected direction that is not reliable (p = 0.39) and brings no gain in prediction.
- **The powers mostly act as a second speed setting, tangled with the noise SD.** A power applied after every beam changes how fast the learner updates, which is what the noise SD already does. The fits fall into two regions. In 84 of the 150 participant-folds the noise SD is 35 or more (in 47 it is at its upper limit of 60) and both powers are about 0.4. In the other 66 the noise SD is moderate and both powers are about 2. Thirteen participants have folds in both regions. In `constant_noise` the fitted noise SD never exceeds 32. In development tests on a grid, with one common power, any value from 0.5 to 8 fitted the training blocks within about 1 to 3 nats of the best once the noise SD was readjusted.
- **So the fitted values are not individually pinned down.** A participant's two powers vary across their own five folds by a factor of about 1.5 to 1.7 on average. Do not read the noise SD or either power as a stable trait.
- **Bounds.** The miss power is at 1/8 in 4 folds and at 8 in 1, and the catch power is at 8 in 3.
- **Fitting.** A climb from `constant_noise`'s fit alone often misses the second region, so the search starts from ten settings: `constant_noise`'s fit, that fit with unequal powers either way round, and seven settings spread over both regions. About 2,300 settings are tried per participant. Compared with an earlier fit on a grid of 25 values per power, it fits the training blocks at least as well in 146 of the 150 participant-folds and falls short by 0.1 to 0.3 nats in the other 4.
- **Cost.** A setting with any power below 1 takes about twice as long as one without, because the belief's far tails have to be recomputed exactly before they are flattened. The run takes about a minute on 6 cores.

## Notes on `confidence_by_outcome_width`

- **What it adds.** The same confidence powers, but four of them: for a caught or a missed beam, with the narrow (60) or the wide (120) paddle.
- **Contains `constant_noise`** (all four powers 1) and `confidence_by_outcome` (equal powers for the two widths).
- **It helps, and the paddle width is what helps.** On held-out blocks it is 0.008 ± 0.002 better than `constant_noise` (better for 25 participants, worse for 5) and 0.007 ± 0.002 better than `confidence_by_outcome` (20 / 10). The median participant gains 0.005, and the three largest gains (0.027 to 0.045) are 46% of the total.
- **Direction of the effect.** The powers after wide-paddle trials are about twice those after narrow-paddle trials. Averaged over each participant's folds, the ratio has a median of 1.8 for caught beams (above 1 for 28 participants) and 2.1 for missed beams (above 1 for 23). So the belief stays tighter after a trial played with the wide paddle, and the following beams move it less. This is the pattern `evidence_mult_width` found, where evidence on wide-paddle trials is weighted about half as much.
- **Caught versus missed still shows nothing.** Within each width the catch power is not reliably larger than the miss power: the median ratio is 0.89 for the narrow paddle (larger for 12 participants, smaller for 17) and 0.97 for the wide paddle (15 and 15). The pattern "catch above 1, miss below 1" holds for one participant with each paddle.
- **It does not beat the evidence-multiplier version.** `evidence_mult_width` is 0.003 ± 0.002 better (better for 18 participants, worse for 12), with one parameter fewer. The two models describe the same thing, less learning around wide-paddle trials, in two ways; the data do not separate them clearly, and the simpler one scores slightly better.
- **The same tangle with the noise SD.** The fitted noise SD is at its upper limit of 60 in 76 of the 150 folds, with the two narrow-paddle powers near 0.4. Read the ratios between powers, not their individual values.
- **Thin data.** Seven participants rarely use one of the paddles, so 25 participant-folds have a kind of trial with fewer than 10 trials in the training blocks, and the fitted power for that kind is noise.
- **Powers left at the simpler model's value.** In two participant-folds the training blocks contain no wide-paddle trial at all, while the held-out blocks do (40 and 6 such trials). The wide-paddle powers make no difference to the fit there, and they are left at `confidence_by_outcome`'s values. In one further fold the learner already follows the last beam (noise SD at 2), and one power makes no difference for that reason.
- **Fitting.** The search starts from `confidence_by_outcome`'s fit, from that fit tilted towards larger powers for one paddle width or the other, and from the same seven settings spread over both regions. About 6,200 settings are tried per participant, which makes this the slowest model (about three minutes on 6 cores). Compared with an earlier fit on a grid of 25 values per power, it fits the training blocks at least as well in 144 of the 150 participant-folds and falls short by at most 0.25 nats in the other 6. Adding a start from a quick search over a coarse grid, as `evidence_mult_width` does, removed those shortfalls, tried 43% more settings, and left the held-out score unchanged, so it is not used.

## Notes on `baseline_paper` (the authors' main model)

- It is a self-contained Python reimplementation of the paper's main random-walk model: the learner tracks whether the noise is low or high and infers how fast the mean drifts.
- The learner still picks a width when it maximizes expected reward, as in the paper, but only its location is used.
- The three fitted parameters are the paper's `sigma_resp`, `p_stay_lapse` and `move_sd_deg`. The paper's fourth, `epsilon_w`, only concerns width and is dropped. The learner itself has no fitted parameters.
- The authors fit location and width jointly and their result files give 3.523 for location on held-out blocks. With their fitted parameters, this code reproduces their held-out location scores on all 150 participant-folds to within 2e-12.

## Notes on the engine

- **What runs on it.** Every linked row except `baseline_paper` and `tolerance_zone` runs on the shared engine in [`core/`](core/): a fast C++ learner and response fit, with the search over learner parameters on top. `tolerance_zone` has no learner and runs on `core/rule.py`, plain vectorised Python with exact gradients.
- **Checks.** `python3 core/check.py` runs seventeen checks and must print `PASS`. They compare the engine with a plain Python definition of the learner, with `baseline_paper`, with the authors' own constant-noise fits, and with slow Python fits of each response model (the paper's formula, the same with response groups, the formula built from supplied terms that the `response_by_position` models use, and the landing rule that `response_landing` uses); they test the searches against exhaustive ones on small cases; and the seventeenth compares the rule code with its own plain definition (log densities, gradients, the density's integral over the circle, and a fit's training likelihood).
- **Three ways to model the response.** A model can use the paper's formula, optionally fitted separately for groups of trials (`response_by_outcome`); replace the chance of moving with a formula built from terms it supplies (the `response_by_position` models); and, with the second, also say where a move lands, by supplying pulls on the aim and choosing one of four shapes of scatter (`response_landing`). [README.md](README.md) describes each.
- **Run times,** as recorded in each `results.json` from the last runs. On 4 cores: `constant_noise_authors_grid` 0.4 s, `constant_noise` 1 s, `response_by_outcome` 2 s, `evidence_mult` 4 s, `evidence_mult_streak` 6 s, `evidence_mult_near_miss` 26 s, `evidence_mult_width` 61 s. On 6 cores: `confidence_by_outcome` 64 s, `confidence_by_outcome_width` 173 s. On 8 cores: `response_by_position` 0.7 s, `response_by_position_width` 0.8 s, `response_landing` 43 s. `tolerance_zone`, off the engine, takes under 10 s, and its twelve controls about 2 minutes. One participant at one learner setting takes about 2.7 ms, 4.9 ms with two response groups, 3.4 ms and 3.9 ms in the two `response_by_position` models, and 5.4 ms on average in the confidence models. In `response_landing` it takes 105 ms, because twelve response numbers are fitted from nine starting points each time; that is about 30 times `response_by_position`'s cost per setting, and its search also tries twice as many settings (3,154 against 1,531).
- **How the free search was validated.** On a one-parameter model it reaches the best of all 337 possible noise SD steps while trying about a sixth of them (this is one of the checks). In development tests on `evidence_mult`, `evidence_mult_streak` and `evidence_mult_near_miss`, no participant-fold ended more than 0.5 nats of training likelihood short of the best fit any method found. For `evidence_mult_width`, 2 of 150 did, which is the several-optima problem described in its notes. The two confidence models were compared with earlier fits on grids instead: the free search fits the training blocks at least as well in 146 and 144 of the 150 participant-folds, and is at most 0.3 nats short in the rest.
- **How the landing fit was validated.** These figures are from the development tests of the engine's landing support and were not rerun for this document. The likelihood has several peaks, so each fold is fitted from nine starting points. Against the best of 100 to 150 random starts per fold, at several fixed noise SDs, that fit was within 0.01 nats in 1,048 of 1,050 fold fits and 0.12 nats short at worst. With the noise SD held at `constant_noise`'s fitted values, the engine scored 3.2539 where the exploratory Python fit of the same model, which has no lower limit on the widths, scored 3.2540.
- **Free fitting versus the earlier grids.** Before the free search, each model chose its learner parameters from coarse grids: the authors' 18 noise SDs, and 13 multiplier values or 25 confidence-power values from 1/8 to 8. Refitting freely moved no model's held-out score by a detectable amount:

| Model | On the grids | Fitted freely | Change per participant |
| :-- | :-: | :-: | :-: |
| `constant_noise` | 3.4851 | 3.4854 | +0.0003 ± 0.0006 |
| `response_by_outcome` | 3.4676 | 3.4678 | +0.0001 ± 0.0007 |
| `evidence_mult` | 3.4824 | 3.4815 | −0.0009 ± 0.0007 |
| `evidence_mult_streak` | 3.4835 | 3.4822 | −0.0013 ± 0.0008 |
| `evidence_mult_near_miss` | 3.4729 | 3.4733 | +0.0003 ± 0.0005 |
| `evidence_mult_width` | 3.4746 | 3.4735 | −0.0011 ± 0.0008 |
| `confidence_by_outcome` | 3.4848 | 3.4844 | −0.0005 ± 0.0002 |
| `confidence_by_outcome_width` | 3.4775 | 3.4769 | −0.0006 ± 0.0003 |

  So the grids were not holding the scores back. What free fitting changes is the fitted values themselves, which are no longer rounded to a grid or stopped at 1/8 and 8.

## Notes on the authors' models

- **Where the numbers come from.** The cross-validation summaries under `results/model_fitting/` in https://github.com/cedricfoucault/infer-pred (commit `c729930`), column `heldout_angle_only_log_likelihood_per_transition`, random-walk dataset. The copy of the paper we have (version 1, [`infer-pred-paper-v1.pdf`](../infer-pred-paper-v1.pdf)) predates all model fitting and reports none of them.
- **Comparable protocol.** They use the same 30 participants, the same 5 folds and the same 1,485 scored responses per participant as our runs, so the "change" column is a per-participant difference like ours.
- **† Fitted to location and width together.** These fits maximize the joint likelihood of location and width and include one extra width-only parameter (`epsilon_w`), which is not counted in the table. Only the location part of the held-out score is shown. For the main random-walk model this makes almost no difference (the authors' joint fit scores 3.5232, our location-only `baseline_paper` 3.5229), but for the other † rows a location-only fit could score somewhat better than shown. The two unmarked authors' rows were fitted to location only, exactly like ours.
- **Random-walk, main model.** The same model as `baseline_paper`, as run by the authors: 3.5232 against our 3.5229.
- **Random-walk, constant noise.** The same model as `constant_noise_authors_grid`, which chooses the noise SD from the same 18 values. Ours fits location only and scores 3.4851 against the authors' 3.4906 from their joint fit, 0.005 ± 0.002 better per participant.
- **Random-walk, fitted noise levels.** The main model, with its two noise SDs (10 and 30) replaced by a fitted pair: an overall scale between 0.2 and 2, and a high-to-low ratio between 1.5 and 6.
- **Random-walk, fitted drift-to-noise ratio.** The main model with one fitted number *r* between 0.05 and 4.25: both drift SDs are multiplied by √*r* and both noise SDs divided by √*r*. Larger *r* means faster learning.
- **Delta rule.** The ideal location moves a fixed fraction (fitted between 0.05 and 0.95) of the way toward each beam. The response model on top is unchanged.
- **Change-point model.** The authors' main model for their other experiment, applied to the random-walk data.
- **Authors' models with no held-out score.** The hybrid change-point/random-walk mixture and the two fixed-noise models (noise SD pinned at 10 or at 30) were only fitted to all blocks at once, so they have no held-out number. A fixed-drift variant exists as a config file but was never fitted.
