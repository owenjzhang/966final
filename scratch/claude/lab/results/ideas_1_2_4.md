# Ideas 1, 2 and 4: points, reward prediction error, and loss asymmetry

Three exploratory ideas about reward, tested with the `lab` harness. None of them improves on the current best formula by a detectable amount, and where an effect appears it turns out to be paddle width or the caught/missed outcome under another name.

| Idea | Verdict |
| :-- | :-- |
| 1. Behaviour scales with points, not with hit or miss | Not supported |
| 2. Behaviour follows the reward prediction error | Not supported |
| 4. Losses loom larger than gains | Cannot tell in the chance of moving; not supported in the evidence |

These are test scores from a Python harness, not engine runs. Everything here was produced by `lab/ideas/reward_move.py`, `reward_evidence.py`, `reward_check.py` and `reward_report.py`; the full printed output is in `reward_report_output.txt`.

## How the tests were run

**Scoring.** The same protocol as `bayes/results.md`: 30 participants, 5 folds over blocks, held-out log loss of the next paddle location (lower is better). Changes are per participant, with their standard error; "better / worse" counts participants; p-values are Wilcoxon signed-rank. Differences under about 0.003 are not findings.

**Two places an idea can act.**

- **The chance of moving the paddle.** The reference is the current best formula, called `position` here (3.4295, six fitted numbers): after a caught beam, log odds of moving = floor + slope × *r* + *m* × (moved on the previous response), with *r* the error as a fraction of half the paddle's width; after a missed beam, one constant. The learner is held at the `constant_noise` fit. Each idea is tried three ways: added to this formula, in place of the part of the formula it competes with, and without the position terms at all.
- **The weight of the evidence in the learner.** The beam's likelihood is raised to a multiplier before the belief is updated; above 1 means a bigger correction. The noise SD is refitted in every such model, and the reference is the same response formula with its noise SD refitted (`position_refit`, 3.4294, or `paper_refit`, 3.4853).

**Units.** Points and reward prediction errors are in tens of points. The reward prediction error is the points received (+10 narrow catch, +5 wide catch, −10 miss) minus the points the learner expected from the participant's paddle before the beam landed.

**Decided before looking at results.** The primary test of each idea is the first row of its table. Every variant that was run is listed, including two control variants added after the first results (marked).

## Three facts that limit what these tests can show

- **Points and paddle width are the same variable for caught beams.** A catch pays 10 with the narrow paddle and 5 with the wide one, and nothing else. So "a wide catch is a partial disappointment" and "behaviour differs with the wide paddle" cannot be told apart by fit alone, only by the direction and size of the effect. Trials are 36% narrow catches, 41% wide catches and 23% misses. Six participants used one paddle on more than 95% of trials and say nothing about this.
- **The sign of the reward prediction error is the outcome.** It is positive after every catch and negative after every miss. Its correlation with caught/missed is 0.91, and 90% of its variance is between the three kinds of trial. Only 10% is within a kind, and that part is just the expected points with the sign flipped.
- **Expected points come from the model's learner,** not from anything the participant reported. If the participant's own expectation differs, the reward prediction error is mismeasured.

## Idea 1: points lost, not hit or miss

If reward drives behaviour, a wide-paddle catch (5 points) should sit between a narrow-paddle catch (10) and a miss (−10): a quarter of the way to a miss.

### In the chance of moving

| Variant | Fitted numbers | Held-out log loss | Change from `position` | Better / worse | p |
| :-- | :-: | :-: | :-: | :-: | :-: |
| Best formula plus a points column (the same as giving wide catches their own floor) | 7 | 3.4274 | −0.0021 ± 0.0017 | 14 / 16 | 0.54 |
| Points in place of the caught/missed split: one constant plus a weight on points | 6 | 3.4474 | +0.0179 ± 0.0037 | 8 / 22 | <0.001 |

- **Adding points does nothing detectable,** and the fitted weight has no consistent direction: among the 24 participants who used both paddles, a wide catch makes moving less likely for 13 and more likely for 11.
- **Forcing the points scale is clearly worse.** Replacing "caught or missed" with points loses 0.018, and is 0.020 ± 0.005 worse than the free version (worse for 23 of 30). A wide catch does not behave like a quarter of a miss; at the same position relative to the paddle's edge it behaves like a narrow catch.

Without the position terms (log odds = constant + weight × size of the error, plus the term shown):

| Variant | Fitted numbers | Held-out log loss | Change from the paper's formula (3.4854) | Better / worse | p |
| :-- | :-: | :-: | :-: | :-: | :-: |
| Error size only | 4 | 3.4815 | −0.0039 ± 0.0060 | 15 / 15 | 0.57 |
| Error size plus a shift after a miss | 5 | 3.4713 | −0.0141 ± 0.0077 | 19 / 11 | 0.09 |
| Error size plus a weight on points | 5 | 3.4743 | −0.0111 ± 0.0072 | 17 / 13 | 0.15 |
| Error size plus free shifts after a miss and after a wide catch | 6 | 3.4595 | −0.0259 ± 0.0080 | 25 / 5 | 0.001 |

- **Points are no better than the binary outcome here either** (0.003 ± 0.002 worse).
- **The free version looks like a real effect but points the wrong way.** A wide catch makes moving *less* likely (21 of 24 participants), where the reward idea predicts more. This is the known position effect: at the same error size, a beam is relatively nearer the centre of a wide paddle. Once position relative to the edge is in the formula (the first table), the effect is gone.

### As an evidence weight

Response formula: the current best. Multipliers are relative to a narrow-paddle catch.

| Variant | Fitted numbers | Held-out log loss | Change from `position_refit` | Better / worse | p |
| :-- | :-: | :-: | :-: | :-: | :-: |
| Evidence scales with points lost: one number, a wide catch gets a quarter of a miss's log multiplier | 7 | 3.4262 | −0.0032 ± 0.0013 | 17 / 13 | 0.09 |
| Missed beams get their own multiplier (the binary version; this is `evidence_mult`) | 7 | 3.4261 | −0.0033 ± 0.0013 | 16 / 14 | 0.11 |
| Free multipliers for misses and for wide catches | 8 | 3.4251 | −0.0043 ± 0.0013 | 18 / 12 | 0.01 |
| Free multipliers for narrow misses, wide misses and wide catches (this is `evidence_mult_width`) | 9 | 3.4182 | −0.0113 ± 0.0025 | 25 / 5 | <0.001 |

- **The points rule is indistinguishable from the binary rule** (difference 0.0001), and its one number has no consistent sign (positive for 14 participants, negative for 16).
- **The free version is clearly better than the points rule** (three free multipliers: 0.008 ± 0.002 better, for 23 of 30), and its ordering is not the points ordering. Median multipliers: narrow miss 0.85, wide catch 0.57, wide miss 0.48. A wide catch, which pays +5, is down-weighted more than a narrow miss, which costs 10; and two outcomes that both cost 10 (narrow and wide misses) get very different weights.
- **Where a wide catch falls:** between a narrow catch and a miss, as the idea requires, for 7 of the 24 two-paddle participants; below both for 13; above both for 4.

So the evidence follows paddle width (less weight when the wide paddle is in use), not points. With the paper's response formula the picture is the same: points rule 3.4818, binary 3.4817, two free 3.4806, three free 3.4732, against 3.4853.

As a check on the method, two of these fits were rescored with the engine's exact learner; the scores agree to about 0.0001 for every participant.

### Verdict: not supported

A wide catch is not treated as a partial disappointment. In the chance of moving it behaves like a narrow catch at the same relative position. In the evidence it is weighted *less*, as is everything that happens with the wide paddle, which is the paddle-width pattern already known, and the points scale fits worse than leaving the kinds of trial free.

## Idea 2: reward prediction error

### In the chance of moving

| Variant | Fitted numbers | Held-out log loss | Change from `position` | Better / worse | p |
| :-- | :-: | :-: | :-: | :-: | :-: |
| Best formula plus the reward prediction error | 7 | 3.4275 | −0.0020 ± 0.0012 | 16 / 14 | 0.48 |
| The same, capped at 10 points either way | 7 | 3.4274 | −0.0021 ± 0.0012 | 16 / 14 | 0.35 |
| Best formula plus expected points only | 7 | 3.4292 | −0.0003 ± 0.0004 | 15 / 15 | 0.70 |
| Best formula plus points received and points expected, separate weights | 8 | 3.4275 | −0.0020 ± 0.0016 | 17 / 13 | 0.48 |
| Reward prediction error in place of the caught/missed split | 6 | 3.4634 | +0.0339 ± 0.0055 | 2 / 28 | <0.001 |
| Reward prediction error in place of both position and the split | 5 | 3.5207 | +0.0912 ± 0.0106 | 1 / 29 | <0.001 |
| No position terms: error size plus the reward prediction error | 5 | 3.4752 | (−0.0101 ± 0.0070 from the paper's formula) | 20 / 10 | 0.16 |

- **Added to the best formula it does nothing detectable,** exactly as much as plain points (the two differ by 0.0001), and its weight has no consistent sign (positive for 16, negative for 14).
- **The part that is new, the learner's expectation, contributes nothing** (−0.0003).
- **As a replacement it is much worse.** In place of the caught/missed split it loses 0.034, more than points did. On its own, without position, it is worse than the paper's original formula by 0.035.
- **Without position terms it is no better than caught/missed** (0.004 ± 0.002 worse).

### As an evidence weight

Response formula: the current best.

| Variant | Fitted numbers | Held-out log loss | Change from `position_refit` | Better / worse | p |
| :-- | :-: | :-: | :-: | :-: | :-: |
| Log multiplier = *k* × reward prediction error | 7 | 3.4264 | −0.0030 ± 0.0013 | 16 / 14 | 0.21 |
| A multiplier for misses plus *k* × reward prediction error | 8 | 3.4249 | −0.0045 ± 0.0019 | 16 / 14 | 0.17 |
| Log multiplier = *k* × expected points only | 7 | 3.4293 | −0.0001 ± 0.0006 | 9 / 21 | 0.24 |
| Control, added later: free multipliers per kind of trial plus *k* × reward prediction error | 10 | 3.4189 | −0.0105 ± 0.0026 | 22 / 8 | <0.001 |

- **The rule does what the binary miss multiplier does, no more** (3.4264 against 3.4261), and *k* has no consistent sign (positive for 16, negative for 14).
- **It adds nothing to a miss multiplier** (−0.0012 ± 0.0014) **and nothing to free kinds** (+0.0007 ± 0.0012; the control row is slightly worse than free kinds alone at 3.4182).
- **Expected points alone do nothing.**
- In the "miss plus prediction error" model the two numbers trade off against each other and many sit at their limits, so their fitted values should not be read.

With the paper's response formula: 3.4821, 3.4804 and 3.4853 for the first three rows, against 3.4853.

### Verdict: not supported

The reward prediction error carries almost no information beyond the outcome itself, because its sign is the outcome and most of its size is the kind of trial. The one new ingredient, how many points the learner expected, has no detectable effect on either the chance of moving or the evidence.

## Idea 4: losses loom larger

A catch is always better than expected and a miss always worse, so "separate weights for positive and negative reward prediction errors" means one weight on the size of the gain after a catch and one on the size of the loss after a miss.

### In the chance of moving

| Variant | Fitted numbers | Held-out log loss | Change from `position` | Better / worse | p |
| :-- | :-: | :-: | :-: | :-: | :-: |
| Best formula plus separate gain and loss weights | 8 | 3.4275 | −0.0020 ± 0.0012 | 15 / 15 | 0.60 |
| Separate gain and loss weights in place of the caught/missed split | 7 | 3.4450 | +0.0155 ± 0.0046 | 6 / 24 | 0.001 |
| No position terms: error size plus separate gain and loss weights | 6 | 3.4628 | (−0.0226 ± 0.0079 from the paper's formula) | 23 / 7 | 0.005 |

- **Added to the best formula, splitting the weight adds nothing** over a single weight (0.0000 ± 0.0004), and neither weight has a consistent sign.
- **In place of the caught/missed split, the loss weight is far larger than the gain weight:** median +4.0 against −0.5 in log odds per ten points, larger in size for 27 of 30 participants, and at its limit in 48 of 150 folds. Splitting the weight is 0.018 better than a single weight there.
- **But that is the outcome, not loss aversion.** Because gains are catches and losses are misses, a large loss weight says only that people almost always move after a miss (about 95% of the time) and often stay after a catch. The model with the plain caught/missed constants fits better (by 0.016), and once those constants are present the size of the loss has no effect.

### As an evidence weight

Response formula: the current best.

| Variant | Fitted numbers | Held-out log loss | Change from `position_refit` | Better / worse | p |
| :-- | :-: | :-: | :-: | :-: | :-: |
| Separate gain and loss weights | 8 | 3.4229 | −0.0066 ± 0.0016 | 22 / 8 | <0.001 |
| Control, added later: free multipliers per kind of trial plus separate gain and loss weights | 11 | 3.4165 | −0.0129 ± 0.0027 | 24 / 6 | <0.001 |

- **This is the one variant in the whole set with a clear gain** over the reference (0.007), and it beats the single prediction-error weight by 0.004 ± 0.001 (21 of 30).
- **It is paddle width again.** The gain weight is positive for 25 of 30 participants (median +0.94, at its limit in 24 folds): the bigger the gain, the more the beam counts. Narrow catches are large gains (5.4 points on average) and wide catches small ones (1.0), so this rule gives a wide catch about two thirds the weight of a narrow one, which is what the free multipliers found directly (0.57). The loss weight is small (median +0.22).
- **It adds nothing once kinds of trial are free:** free kinds alone score 3.4182, better than this rule by 0.005 ± 0.002, and adding the gain and loss weights to them changes the score by −0.0016 ± 0.0015.
- **The direction is the opposite of the idea.** Per point, gains move the evidence more than losses do; the loss weight exceeds the gain weight for 4 of 30 participants.

With the paper's response formula: 3.4784 against 3.4853, the same pattern.

### Verdict

- **Chance of moving: cannot tell.** People do respond far more strongly to a miss than to a catch, but a loss and a miss are the same event in this task, and the reaction to a miss is at a ceiling whatever its size. Nothing here separates loss aversion from "the beam visibly missed".
- **Evidence: not supported.** The apparent effect is the paddle-width pattern, it goes in the opposite direction, and it disappears when the kinds of trial are free.

## What is uncertain

- **The learner is held fixed in the chance-of-moving tests** (at the `constant_noise` fit) and is the harness's bell-curve learner in the evidence tests. The harness reproduces the engine to about 0.001 per participant, and the cross-check above found 0.0001, but none of these numbers is an engine run.
- **Many variants were run** (34 fits), so one or two small p-values are expected by chance. The verdicts rest on the pattern across variants, not on any single p-value.
- **Two reference points differ slightly from the paper's formula.** The "no position terms" rows use a plain logistic curve in error size, because the paper's formula cannot take an added column; that curve alone scores 3.4815 against the paper's 3.4854.
- **Numbers at their limits.** Weights in the chance of moving are fitted between −12 and 12, multipliers per kind of trial between 1/64 and 64, and prediction-error rules between about 1/20 and 20 per ten points. Where a note above says a number is "at its limit", read it as "as large as allowed", not as a size.
- **Not tested:** a participant-specific expectation of reward (for example a running average of their own recent points) in place of the learner's, and reward effects on paddle width or on where the paddle lands. Those belong to other ideas in the list.

## A side result

The row "free multipliers for narrow misses, wide misses and wide catches" with the current best response formula scores 3.4182. That is the combination of the best move formula with the paddle-width evidence weighting, which `bayes/results.md` could only estimate (about 3.418). It is 0.011 ± 0.003 better than the best formula alone, for 25 of 30 participants.
