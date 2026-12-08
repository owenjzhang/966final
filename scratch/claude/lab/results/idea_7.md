# Idea 7: paddle width as a readout of confidence

**The log losses in this file are for predicting the next paddle width, a two-way choice. They are not comparable with the location log losses in `bayes/results.md` or in the other idea files.** Here 0.693 is a coin flip and 0 is perfect.

## Verdict

The idea "a catch builds confidence, a miss weakens it" shows up clearly in the width people choose, far more clearly than it did in the confidence-power models. After a miss with the narrow paddle, people switch to the wide one 36% of the time, against 5% after a catch. After a catch with the wide paddle, they switch to the narrow one 15% of the time, against 2% after a miss. Both effects go the same way in all 21 participants who use both paddles.

Three qualifications matter:

- **It is graded, not hit-or-miss.** The chance of widening rises steadily with how far the beam landed from the paddle, with no jump at the paddle's edge. Once that distance is in the model, whether the beam was caught adds nothing detectable.
- **Points and reward surprise add nothing.** The points received, the reward prediction error, and the points the other paddle would have earned all fail to improve on the plain outcome.
- **What width reads out looks like "how scattered do I expect the beams to be", not "how sure am I where the mean is".** Width tracks the hidden noise level and the noise belief of the authors' main learner, and people correct their location *less* with the wide paddle. The confidence powers modelled the other kind of confidence, where a miss should lead to *bigger* corrections, which is why they found nothing.

## What was tested

- **What is predicted:** whether the participant's paddle on trial *t* + 1 is the wide one, given everything up to and including trial *t*'s beam.
- **Protocol:** the same as everywhere else. 30 participants, 15 blocks, 5 folds over blocks, the width on trials 2 to 100 of each block (1,485 responses per participant), fitted per participant on a fold's 12 training blocks and scored on its 3 held-out blocks.
- **Score:** the mean negative log probability of the width actually chosen, in nats per response.
- **Models:** the log odds of choosing wide are a weighted sum of columns, with weights limited to ±12 and the probability kept between 0.0001 and 0.9999. The authors' rule has its own form (below).
- **Both-paddle participants:** the 21 who used each width on 20 to 80% of trials. The tests only mean something for them, so they are the main group. Results for all 30 are given too.

## What the width choices look like

- **Use.** The wide paddle is used on 46.5% of trials overall, but from 0.4% to 96.6% across participants. Of the 9 outside the both-paddle group, 6 use the wide paddle on under 15% of trials and 3 on over 80%.
- **Width is very sticky.** It changes on 9.1% of responses; the paddle's location changes on 69.8%. Runs of the same width have a median of 4 trials and a mean of 10, and 29% of blocks have no width change at all. So "same as last time" is the baseline to beat.

Switching after the last outcome, both-paddle participants, averaged within participant:

| Paddle on trial *t* | After a catch | After a miss | Difference | Participants showing it |
| :-- | :-: | :-: | :-: | :-: |
| Narrow: share switching to wide | 4.9% | 36.4% | +31.5 ± 3.8 points | 21 of 21 |
| Wide: share switching to narrow | 14.6% | 2.1% | +12.5 ± 1.8 points | 21 of 21 |

The same thing by how far the beam landed from the paddle's centre (degrees):

| Narrow paddle (edge at 30) | 0–10 | 10–20 | 20–30 | 30–40 | 40–50 | 50–60 | 60–90 | over 90 |
| :-- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| Share switching to wide | 2.5% | 4.3% | 9.6% | 18.3% | 35.9% | 47.2% | 62.7% | 58.6% |

| Wide paddle (edge at 60) | 0–10 | 10–20 | 20–30 | 30–40 | 40–50 | 50–60 | 60–75 | over 75 |
| :-- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| Share switching to narrow | 23.8% | 18.4% | 12.8% | 7.5% | 5.8% | 2.3% | 1.9% | 2.3% |

Both rise or fall smoothly through the paddle's edge. A beam that just misses the narrow paddle leads to widening 18% of the time; one that misses by 30 degrees or more, about 60%.

## Baselines

| Model | Fitted numbers | Loss, both-paddle (21) | Loss, all 30 |
| :-- | :-: | :-: | :-: |
| The participant's base rate | 1 | 0.679 | 0.551 |
| Main learner's best width, with an error rate | 1 | 0.617 | 0.637 |
| Same as last time, one switch rate | 1 | 0.350 | 0.255 |
| **Stickiness: a switch rate per width** | 2 | 0.347 | 0.259 |
| Authors' rule | 3 | 0.314 | 0.230 |

- **Main learner's best width.** The authors' main learner tracks whether the noise is low or high, and so has a best width that changes. Used alone, it beats the base rate (by 0.062 ± 0.009) but is far worse than stickiness, because it changes its mind more freely than people do.
- **Authors' rule.** The paddle is moved with the paper's chance; if moved, the width is the main learner's best one, otherwise the previous one, and either way the other width is chosen with a fitted error rate. It beats stickiness by 0.033 ± 0.004 (20 of 21 better).
- **Why the constant-noise learner is not used here.** It is the baseline everywhere else, but its noise SD and drift are fixed, so after the first ten trials of a block the spread of its prediction never varies by more than 0.3 degrees. It has no changing confidence to compare with.

## One thing added to stickiness

Both-paddle participants. Each model has three fitted numbers. "Change" is from the stickiness baseline (0.347), paired within participant.

| Added to stickiness | Loss | Change | Better / worse |
| :-- | :-: | :-: | :-: |
| Error as a fraction of half the paddle's width | 0.276 | −0.071 ± 0.009 | 20 / 1 |
| Beam's distance from the learner's prediction, in its SDs | 0.280 | −0.066 ± 0.008 | 20 / 1 |
| Size of the error, in degrees | 0.283 | −0.064 ± 0.009 | 20 / 1 |
| Learner's surprise at the beam | 0.287 | −0.059 ± 0.008 | 20 / 1 |
| Last outcome (caught or missed) | 0.298 | −0.049 ± 0.007 | 20 / 1 |
| Points received | 0.298 | −0.049 ± 0.007 | 20 / 1 |
| Reward prediction error | 0.302 | −0.045 ± 0.007 | 21 / 0 |
| Main learner's expected gain from the wide paddle | 0.302 | −0.045 ± 0.006 | 20 / 1 |
| Main learner's spread of prediction | 0.302 | −0.045 ± 0.006 | 20 / 1 |
| Main learner's chance that noise is high | 0.309 | −0.038 ± 0.005 | 21 / 0 |
| Main learner's best width | 0.319 | −0.028 ± 0.004 | 20 / 1 |
| Running average of recent misses (half-life 5 trials) | 0.344 | −0.003 ± 0.001 | 15 / 6 |

Every measure of "how far off was the beam" beats the plain outcome. Points received is no better than the outcome, and the reward prediction error is slightly worse.

## What carries the effect

The next table starts from a model with a separate chance for each combination of previous width and last outcome (four numbers; loss 0.298), which is the most the last outcome can say. Each row adds one thing to it.

| Added to width × outcome | Extra change | Better / worse |
| :-- | :-: | :-: |
| Beam's distance from the learner's prediction | −0.025 ± 0.003 | 20 / 1 |
| Error as a fraction of half the paddle's width | −0.024 ± 0.004 | 20 / 1 |
| Size of the error | −0.022 ± 0.004 | 20 / 1 |
| Learner's surprise | −0.020 ± 0.003 | 19 / 2 |
| Main learner's expected gain from the wide paddle | −0.017 ± 0.003 | 21 / 0 |
| Main learner's spread of prediction | −0.016 ± 0.003 | 20 / 1 |
| Main learner's chance that noise is high | −0.015 ± 0.002 | 20 / 1 |
| Outcomes of the three trials before | −0.005 ± 0.002 | 17 / 4 |
| Running average of recent widths | −0.004 ± 0.002 | 11 / 10 |
| Running average of recent misses, half-life 2 | −0.004 ± 0.001 | 18 / 3 |
| The hidden noise level itself (not knowable to the participant) | −0.003 ± 0.001 | 17 / 4 |
| Running average of recent points | −0.003 ± 0.001 | 15 / 6 |
| Points the other paddle would have earned | −0.002 ± 0.001 | 11 / 10 |
| Reward prediction error | −0.0005 ± 0.0005 | 9 / 12 |

What this shows:

- **How far off the beam was matters beyond the outcome.** The four distance measures add 0.020 to 0.025 each and cannot be told apart: surprise against error size differs by 0.002 ± 0.002. So the data do not say whether the distance is measured from the paddle or from the learner's prediction.
- **The outcome adds nothing beyond distance.** With error relative to the paddle in the model, adding the caught-or-missed terms changes the loss by −0.0015 ± 0.0009 (11 better, 10 worse).
- **Reward prediction error adds nothing beyond the outcome.** Nor do the points the other paddle would have earned.
- **The learner's uncertainty adds something of its own.** With both error size and the main learner's expected gain, the loss is 0.270. Removing the gain costs 0.006 ± 0.002 (20 of 21), and removing error size costs 0.012 ± 0.002 (19 of 21). Both survive, and error size carries more.
- **History beyond the last trial is small.** The three earlier outcomes add 0.005, with weights that fade quickly (in log odds: +0.88 for the trial before, +0.25 and +0.16 for the two before that, against +2.9 for the last trial).

The best model tried (width × outcome, error size, the main learner's gain, and running averages of misses and widths; 8 numbers) scores 0.265 for the both-paddle group, which is 0.082 ± 0.010 below stickiness. Adding everything else on top moves it by 0.0015 ± 0.0010.

## Direction and consistency

Chances of choosing the wide paddle next, for the median both-paddle participant (from the width × outcome model):

| | After a catch | After a miss |
| :-- | :-: | :-: |
| Narrow paddle | 1.8% | 32.7% |
| Wide paddle | 86.0% | 99.9% |

- **Sign.** The weight on a miss is positive for all 21 both-paddle participants. The weight on error size is positive for all 21.
- **Asymmetry.** A miss with the narrow paddle leads to widening about twice as often as a catch with the wide paddle leads to narrowing (36% against 15%). Catches are about three times as common as misses, so the two flows roughly balance.
- **Does it last?** Somewhat. From the narrow paddle after a miss, people widen 44.3% of the time if the trial before was also missed, against 34.1% if it was caught (+10.2 ± 3.1 points, 16 of 21). From the wide paddle after a catch, they narrow 17.3% of the time if the trial before was also caught, against 7.0% if it was missed (+10.3 ± 1.9 points, 20 of 21). In predictive terms this is the 0.005 in the table above.

## Width, the noise level, and the learner's uncertainty

- **Width follows the real noise level.** Both-paddle participants use the wide paddle on 62.8% of trials when the hidden noise is high and 41.9% when it is low (+20.9 ± 1.8 points, 20 of 21).
- **It follows the main learner's belief too.** They choose wide 67.5% of the time when the main learner's best width is wide and 30.0% when it is narrow (+37.6 ± 2.9 points, 20 of 21). The correlation between the learner's probability of high noise and the next width is positive for all 21 (median 0.44).
- **But the learner is a weaker description than the last error.** Stickiness plus the learner's gain scores the same as stickiness plus the outcome (difference 0.004 ± 0.005), and worse than stickiness plus error size. The authors' rule is 0.016 ± 0.005 worse than stickiness plus the outcome (15 of 21 worse).

So the participants' confidence and the main learner's are related but not the same thing. People widen in response to the most recent error more sharply than a learner that averages evidence over many trials would.

## Width and how far people then move

Among responses where the paddle moved, both-paddle participants, share of the error corrected:

| Size of the error | Narrow paddle | Wide paddle | Difference |
| :-- | :-: | :-: | :-: |
| 10 to 30 degrees (caught with either paddle) | 0.64 | 0.66 | −0.02 ± 0.04 |
| Over 60 degrees (missed with either paddle) | 0.73 | 0.59 | +0.14 ± 0.03 (18 of 21) |

After a large miss, people correct less when they were using the wide paddle. That agrees with `evidence_mult_width` in `bayes/results.md`, where evidence on wide-paddle trials is weighted about half as much. Choosing the wide paddle goes with treating a beam as less informative, which is what believing the noise is high should do. (Errors of 30 to 60 degrees are left out: there the narrow paddle missed and the wide one caught, so the comparison is confounded.)

## All 30 participants

| Model | Loss | Change from stickiness | Better / worse |
| :-- | :-: | :-: | :-: |
| Stickiness | 0.259 | | |
| Width × outcome | 0.226 | −0.033 ± 0.007 | 20 / 10 |
| + error size + main learner's gain | 0.208 | −0.051 ± 0.010 | 20 / 10 |

The 10 who get worse include all 9 outside the both-paddle group. Their width almost never changes (stickiness alone scores 0.054 for them), so every extra number fits noise and costs a little (0.003 to 0.034 on average, depending on the model).

## Caveats

- **Exploratory, not an engine result.** These are logistic fits in the test harness, not models in `bayes/models/`.
- **The surprise and reward prediction error come from the constant-noise learner,** which does not track the noise level. A reward prediction error computed from a learner that does might behave differently; that was not tried.
- **The main learner is the authors' with its built-in settings,** not fitted to each participant. A fitted one might predict width better.
- **The distance measures are highly correlated,** so the data cannot say which one people respond to.
- **Nine participants carry no information** about switching, because they hardly ever switch.
- **This predicts width, not location.** It says what width reveals about confidence; it does not by itself improve the location models. The natural use is the one `evidence_mult_width` already makes: the width in force on a trial tells the learner how much weight that trial's beam should get.

## Files

All in `966/final/scratch/claude/lab/`. Run from `scratch/claude`.

| File | What it does |
| :-- | :-- |
| `ideas/width_features.py` | Builds the main learner's per-trial quantities and the hidden noise level (`results/width_cache.npz`) |
| `ideas/width_describe.py` | The descriptive numbers (`results/width_describe_output.txt`) |
| `ideas/width_models.py` | Fits every model (`results/width_models_output.txt`, `results/idea_7_width_results.json`); about 30 seconds |
| `ideas/width_summary.py` | Paired comparisons, fitted weights, binned switch rates (`results/width_summary_output.txt`) |
