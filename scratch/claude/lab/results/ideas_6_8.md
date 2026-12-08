# Ideas 6 and 8: does surprise change the belief, and where does the paddle land?

Two exploratory ideas, tested with the harness in `scratch/claude/lab/` and scored like `bayes/results.md`: 30 participants, five folds over blocks, held-out log loss of the next paddle location. Lower is better. Nothing here was run in the engine or changes `bayes/`; these are test scores from Python fits.

**In short**

- **Idea 6 (surprise flattens the belief): not supported.** A confidence rule driven by the size of the surprise changes the score by 0.001, its direction is not consistent across participants, and an exact check with the engine agrees. Weighting the surprising beam itself more heavily does help a little (0.009), but that gain shrinks to 0.002 once the landing point is modelled, so it is mostly the next finding seen from another angle.
- **Idea 8 (where the paddle lands): the largest effect found so far, but not because of surprise.** Two things about a move are badly described by the current model, and fixing both takes the score from 3.430 to **3.254**, better for all 30 participants:
  1. A move is aimed partway between the learner's ideal location, the beam and **the paddle's old location**, not at the ideal location alone. The pull toward the old location is there for 29 of 30 participants.
  2. The scatter around the aim is **not one bell curve**. It grows with the length of the move and has a share of much wider landings.
- Surprise, the variable the idea asked about, adds 0.003 ± 0.002 once those two are in.

The comparison point throughout is the current best move formula (`response_by_position`: after a caught beam, log odds of moving = floor + slope × relative error + a term for having moved on the previous response; after a missed beam, a constant), refitted in the harness: **3.4295**. `constant_noise` is 3.4854.

---

## Idea 8: where the paddle lands when it moves

### What the data look like

All moved responses on held-out blocks (30,669; the first response of each block is left out), with the `constant_noise` learner of the fold that held the block out. "Old" is the paddle's location before the move, "ideal" the learner's ideal location, "beam" where the beam just landed. Each fraction is a regression slope within participants.

| Group | Responses | Fraction of the way from old to beam | Same for the learner's ideal | Landing relative to the ideal (0 = on the ideal, 1 = on the beam) | SD of landing around the ideal |
| :-- | :-: | :-: | :-: | :-: | :-: |
| All | 30,669 | 0.60 ± 0.02 | 0.68 | +0.00 ± 0.02 | 17.8° |
| Beam caught | 21,215 | 0.55 ± 0.03 | 0.69 | +0.00 ± 0.06 | 13.8° |
| Beam missed | 9,454 | 0.61 ± 0.02 | 0.68 | −0.01 ± 0.02 | 24.5° |
| Surprise \|z\| under 1 | 16,828 | 0.59 ± 0.03 | 0.80 | −0.19 ± 0.15 | 15.0° |
| Surprise \|z\| 1 to 2 | 9,136 | 0.60 ± 0.03 | 0.66 | −0.09 ± 0.07 | 17.0° |
| Surprise \|z\| over 2 | 4,705 | 0.61 ± 0.03 | 0.63 | +0.04 ± 0.03 | 26.4° |
| Error 0 to 10° | 4,909 | 0.70 | 0.65 | +0.80 ± 0.09 | 13.5° |
| Error 10 to 20° | 5,989 | 0.63 | 0.68 | +0.37 ± 0.15 | 11.6° |
| Error 30 to 45° | 6,477 | 0.57 | 0.68 | −0.18 ± 0.05 | 16.0° |
| Error 60 to 90° | 3,092 | 0.62 | 0.68 | −0.04 ± 0.04 | 25.4° |

(\|z\| is how far the beam landed from where the learner expected it, in units of the spread it predicted. Finer bins are in `landing_describe_output.txt`.)

What stands out:

- **On average people land on the ideal location**, neither short of it nor past it, and this is the same after a catch and after a miss. There is no general overshoot toward the beam.
- **They move a little less far than the learner would**: 0.60 of the way to the beam against the learner's 0.68.
- **Surprise changes this only slightly, and noisily.** After unsurprising beams they land a little short of the ideal (−0.19 ± 0.15); after very surprising ones they land on it (+0.04 ± 0.03).
- **The scatter is the bigger story.** Its SD is 12° for moves that have less than 20° to go, 18° for 20 to 40°, and 31° beyond that. Measured in each participant's own SD, 1.3% of landings are more than 3 SD from the ideal (a bell curve gives 0.3%) and 0.5% more than 4 SD (a bell curve gives 0.006%).
- A direct regression of the landing point on the beam and the ideal location, both measured from the old location, gives a weight of 0.52 on the beam and only 0.08 on the ideal, which leaves 0.41 on the old location. The old location's weight is positive for all 30 participants.

### Landing rules and scatter shapes

Every variant keeps the move formula above and the learner fixed, starts from the base formula's fit, and changes only where a move is aimed or how it scatters. The primary test, chosen before any fitting, was L2. Variants marked † were added after seeing earlier results.

| Variant | What changes | Fitted numbers | Held-out log loss | Change from base | Better / worse | Loss on moved responses |
| :-- | :-- | :-: | :-: | :-: | :-: | :-: |
| Base (`response_by_position`) | | 5 | 3.4295 | | | 4.286 |
| **Where a move is aimed** | | | | | | |
| L1 | A fixed mix of ideal and beam | 6 | 3.4290 | −0.0005 ± 0.0002 | 20 / 10 | 4.286 |
| L2 (primary) | Mix of ideal and beam, weight depends on surprise | 7 | 3.4213 | −0.0082 ± 0.0026 | 22 / 8 | 4.275 |
| L3 | Mix of ideal and beam, separate weights after a catch and a miss | 7 | 3.4267 | −0.0028 ± 0.0008 | 21 / 9 | 4.282 |
| L4 | Mix of ideal and beam, weight depends on error relative to the paddle | 7 | 3.4228 | −0.0067 ± 0.0022 | 19 / 11 | 4.277 |
| L9 † | Mix of ideal and the old paddle location | 6 | 3.4058 | −0.0237 ± 0.0052 | 26 / 4 | 4.252 |
| L5 | Mix of three points: ideal, beam, old location | 7 | 3.3884 | −0.0411 ± 0.0076 | 26 / 4 | 4.227 |
| L7 † | L5 with the beam's weight depending on surprise | 8 | 3.3812 | −0.0483 ± 0.0076 | 29 / 1 | 4.217 |
| L6 | L5 with both weights depending on the relative error | 9 | 3.3609 | −0.0686 ± 0.0093 | 29 / 1 | 4.187 |
| L8 † | L6 plus a surprise term on the beam's weight | 10 | 3.3578 | −0.0717 ± 0.0093 | 29 / 1 | 4.182 |
| L10 † | No learner: a fixed fraction of the way from old location to beam | 6 | 3.4039 | −0.0256 ± 0.0086 | 21 / 9 | 4.249 |
| L11 † | No learner: that fraction depends on the relative error | 7 | 3.3778 | −0.0518 ± 0.0090 | 29 / 1 | 4.211 |
| **How a move scatters** | | | | | | |
| S1 | Two widths: a narrow scatter plus a share of much wider landings | 7 | 3.3860 | −0.0435 ± 0.0057 | 29 / 1 | 4.223 |
| S2 | One width that grows with the distance the move has to go | 6 | 3.3729 | −0.0566 ± 0.0073 | 28 / 2 | 4.204 |
| S3 | Both: two widths, growing with distance | 8 | 3.3373 | −0.0922 ± 0.0073 | 30 / 0 | 4.153 |
| **Both together** | | | | | | |
| C1 | L2 with S3 | 10 | 3.3294 | −0.1001 ± 0.0071 | 30 / 0 | 4.141 |
| C2 | L5 with S3 | 10 | 3.2681 | −0.1614 ± 0.0119 | 30 / 0 | 4.052 |
| **C3** | L6 with S3 | 12 | **3.2540** | −0.1755 ± 0.0120 | 30 / 0 | 4.032 |

The loss on responses that stayed barely changes in any variant (1.453 to 1.460).

Comparisons between variants, per participant:

| Question | Difference | Better / worse |
| :-- | :-: | :-: |
| Does surprise add to the three-point mix? (L7 against L5) | −0.0072 ± 0.0024 | 19 / 11 |
| Does surprise add once the mix depends on error size? (L8 against L6) | −0.0030 ± 0.0016 | 16 / 14 |
| Does the surprise mix add to the better scatter? (C1 against S3) | −0.0079 ± 0.0025 | 24 / 6 |
| Does the landing rule add to the better scatter? (C3 against S3) | −0.0833 ± 0.0098 | 29 / 1 |
| Does the better scatter add to the landing rule? (C3 against L6) | −0.1069 ± 0.0102 | 30 / 0 |

### What the fitted numbers say

- **The pull toward the old location is real and stable.** In L5 the aim is the ideal location, shifted 0.31 of the way toward the beam and 0.22 of the way toward the old location (medians). The old location's weight is positive for 29 of 30 participants and hardly moves across a participant's folds (SD 0.02, against 0.14 between participants).
- **It is strongest after small errors.** In L6 the old location's weight falls as the error grows, for 29 of 30 participants: about 0.6 when the beam landed at the paddle's centre, 0.45 at a typical error, 0.25 when the beam missed by half a paddle.
- **The weight on the beam is a learning rate in disguise.** Refitting the learner's noise SD together with the old-location weight does as well as the three-point mix (3.3874 against 3.3863; difference 0.0011 ± 0.0007). The fitted noise SD drops from a median of 16.5 to 8.8, lower in 145 of 150 folds. So the picture is a learner that updates faster than `constant_noise` says, with responses held back toward where the paddle already is.
- **A fixed mix toward the beam alone does nothing** (0.0005, or 0.002 with the noise SD refitted). The gain is not a general learning-rate change.
- **A rule with no learner at all beats the base.** Aiming a fixed 0.62 of the way from the old location to the beam (L10) scores 3.4039, better than aiming at the Bayesian learner's ideal location. The learner still adds something on top (L6 against L11: 0.017).
- **The scatter.** With one width, the fitted SD is 14.3° (median). With two widths that grow with distance (S3), a move that has nowhere to go scatters by 5.5°, the wide component is 14.5° and holds 7% of landings (medians), and the width grows roughly as (1 + distance / 15) to the power 0.74. The growth with distance is there for all 30 participants.
- **Where the gain is.** For the combined model, about 90% of it is on moves of 2 to 20°. On moves longer than 40° the landing rule alone is worse than the base (+0.16 per response), and is only better once the scatter is fixed too.

### Verdict on idea 8

- **The question as asked: after a surprising miss, do people overshoot toward the beam or undershoot?** Neither, to a first approximation. On average they land on the learner's ideal location. Looked at closely, they land slightly short of it after unsurprising beams and reach it after very surprising ones (weight on the beam −0.15 at typical surprise, rising by 0.10 per unit of surprise, positive slope for 22 of 30). That is worth 0.008 as the only change, and 0.003 ± 0.002 once the landing rule accounts for the old location and the size of the error. Caught and missed beams do not differ (0.003).
- **What the idea uncovered instead** is much larger: the old paddle location pulls the landing point, and the scatter has the wrong shape. These are separate improvements. Their gains are slightly more than additive (0.069 and 0.092 separately, 0.176 together), and each adds about as much with the other in place as without.
- **How much of the remaining misfit it recovers.** The loss on moved responses was 4.32 under the paper's move formula and 4.29 under the current best one. The landing rule and scatter together take it to 4.03.

### Cautions

- **Test scores, not engine results.** The learner is held at `constant_noise`'s fit and the fits are in Python. For the three reference formulas this setup matched the engine to within 0.001 per participant.
- **The winning variants were not all chosen in advance.** L2 was the primary test; L5, L6 and S1 to S3 were planned alongside it; L7 to L11 were added after seeing results. All scores are on held-out blocks, so the size of the effect is not in doubt, but the particular form (linear in relative error, power law in distance, two widths) is one reasonable choice among several.
- **"Pulled toward the old location" has more than one reading.** It could be partial adjustment, a belief that is itself anchored on the paddle (people who did not move may not have updated), or many small corrective tweaks. The fits cannot tell these apart. That a rule with no learner does so well points toward the second.
- **C3 fits 12 numbers per participant** on about 1,190 responses. It still wins held-out for all 30.
- **Building it into the engine** would need a response model whose aim is a weighted mix of supplied locations and whose scatter can vary by response; the engine's current response model has one aim (the ideal) and one width.

---

## Idea 6: surprise changes the next trial, not this one

### The test

After each beam the learner's belief is raised to a confidence power (above 1 sharpens it, below 1 flattens it), and the power depends on how surprising the beam was:

log(power) = level + slope × (\|z\| − 0.8)

where \|z\| is the distance from the beam to where the learner expected it, in units of the spread it predicted, and 0.8 is the average for a well-calibrated learner. A negative slope is the hypothesis: surprise flattens the belief, so the learner reacts more to what comes next. The noise SD is refitted with it, because a power applied after every beam does nearly the same job as the noise SD; for the same reason the level is not informative and the slope is what is tested.

The same hypothesis stated differently was tested alongside: the surprising beam itself gets more weight (a bigger correction now), log(evidence multiplier) = slope × (\|z\| − 0.8).

Both go through the harness's bell-curve learner, compared with the same move formula with only the noise SD refitted. The primary variant, chosen before fitting, was P1 with the current best move formula.

### Results

| Variant | What depends on surprise | Fitted numbers | Held-out log loss | Change from the same formula with noise SD refitted | Better / worse | Trials with a belief wider than 45° |
| :-- | :-- | :-: | :-: | :-: | :-: | :-: |
| **Current best move formula** (noise SD refitted: 3.4294) | | | | | | |
| P1 (primary) | Confidence power, level and slope | 8 | 3.4282 | −0.0012 ± 0.0010 | 13 / 17 | 39% |
| P2 | Confidence power, slope only (level fixed at 1) | 7 | 3.4281 | −0.0013 ± 0.0009 | 15 / 15 | 0.1% |
| P3 | Confidence power, using the beam's log probability instead of \|z\| | 8 | 3.4283 | −0.0011 ± 0.0010 | 16 / 14 | 13% |
| E1 | Evidence multiplier, slope on \|z\| | 7 | 3.4206 | −0.0088 ± 0.0031 | 20 / 10 | 0% |
| E2 | Evidence multiplier, using the log probability | 7 | 3.4206 | −0.0088 ± 0.0030 | 21 / 9 | 0% |
| PE | Both: confidence power and evidence multiplier | 9 | 3.4196 | −0.0098 ± 0.0035 | 19 / 11 | 36% |
| **The paper's move formula** (noise SD refitted: 3.4853) | | | | | | |
| P1 | Confidence power, level and slope | 6 | 3.4841 | −0.0012 ± 0.0010 | 13 / 17 | 39% |
| P2 | Confidence power, slope only | 5 | 3.4840 | −0.0013 ± 0.0009 | 16 / 14 | 0.1% |
| E1 | Evidence multiplier, slope on \|z\| | 5 | 3.4765 | −0.0088 ± 0.0031 | 20 / 10 | 0% |

The last column matters because the bell-curve learner stops matching the engine's learner once a belief is wider than about 45°. P1, P3 and PE spend a lot of time there (a free level lets the fit trade a very large noise SD against a low power, as the earlier confidence models did), so their numbers are not reliable to better than a few thousandths. P2, E1 and E2 are in the range where the approximation is exact.

**Exact check with the engine.** The confidence rule was repeated with the engine's own learner, which is exact for powers that differ between up to eight kinds of trial. The kinds were four levels of surprise (\|z\| under 0.5, 0.5 to 1.2, 1.2 to 2, over 2), with the power following the same rule, searched over a small grid of noise SD, level and slope:

| Search | Held-out log loss | Change from noise SD only (same grid) | Better / worse |
| :-- | :-: | :-: | :-: |
| Noise SD only | 3.4295 | | |
| Plus slope (level fixed at 1) | 3.4279 | −0.0016 ± 0.0008 | 17 / 10 |
| Plus level and slope | 3.4284 | −0.0011 ± 0.0010 | 18 / 10 |

The exact check agrees with the approximate fits: about 0.001, not distinguishable from zero. The slope it picks is positive in 77 folds, negative in 39 and zero in 34.

**The evidence rule, checked.** For E1 the bell-curve learner was compared with the exact learner given the same per-trial evidence multipliers, on 3,000 trials from six participants including the four with the steepest fitted slopes. The ideal locations never differ by more than 0.05°, which is rounding. So E1's score does not depend on the approximation.

**Does the evidence rule survive once the landing point is modelled?** With the landing rule L6 from idea 8 in place and the noise SD refitted (3.3577), adding the evidence rule gives 3.3556: −0.0021 ± 0.0018, better for 16 and worse for 14.

### What the fitted numbers say

- **Confidence slope.** The median is positive (+0.20 in P2, +0.33 in P1), which is the opposite of the hypothesis: if anything, a surprising beam is followed by a slightly sharper belief. But it is not pinned down. It is negative for 12 participants and positive for 18, it varies by 0.17 to 0.26 across a participant's own folds, and it sits on its upper limit in 10 to 12 folds.
- **Evidence slope.** The median is +0.15 (positive for 22 of 30 participants), and it is stable: it varies by 0.07 across a participant's folds and 0.33 between participants. A beam three predicted spreads away gets about 1.4 times the weight of a typical one, and one that lands exactly where expected about 0.9 times.

### Verdict on idea 6

- **Surprise does not flatten the belief for the next trial.** Whether written with a free level, a fixed level, or the log probability, and with either move formula, the confidence rule changes the score by about 0.001, the direction is not consistent across participants, and the exact engine check agrees. This matches the earlier confidence models, which found the same nothing with outcome in place of surprise.
- **Surprise does change the response to the surprising beam itself, a little.** Weighting a beam's evidence by its surprise is worth 0.009 ± 0.003 (better for 20, worse for 10), in a consistent direction: more surprising beams count for more. So of the two ways of stating the idea, the data prefer "a bigger correction now" over "a flatter belief afterwards".
- **But most of that is the landing-point misfit seen through the learner.** Once the aim of a move accounts for the old paddle location and the size of the error, the evidence rule adds 0.002 ± 0.002. The same happened to the surprise term in the landing rule itself (0.008 alone, 0.003 with the richer rule). The two surprise effects are the same 0.008 to 0.009 counted twice, and neither clearly survives a better description of where the paddle lands.

### Cautions

- **The confidence fits with a free level are approximate** (a third of trials outside the bell-curve learner's reliable range). The conclusion rests on the slope-only fit and on the exact engine check, which do not have that problem.
- **The exact check bins surprise by the plain learner's beliefs**, not by the modified learner's own, and searches a small grid. It is a check on the size of the effect, not a full fit.
- **A null here is a null for this rule.** A belief in occasional jumps could act in other ways (for example through a learner that mixes a drifting and a jumping account of the beam); this test covers confidence and evidence weights that vary smoothly with surprise.

---

## Files

| File | What it does |
| :-- | :-- |
| `lab/ideas/landing_describe.py` | The descriptive tables for idea 8 (output in `lab/results/landing_describe_output.txt`) |
| `lab/ideas/landing_models.py` | Every landing rule and scatter shape (`landing_models_output.txt`; one `landing_*.json` per variant) |
| `lab/ideas/confidence_models.py` | The confidence and evidence rules (`confidence_position_output.txt`, `confidence_paper_output.txt`; `confidence_*.json`) |
| `lab/ideas/confidence_exact.py` | The engine-exact check of the confidence rule (`confidence_exact_output.txt`) |
| `lab/ideas/confidence_with_landing.py` | The evidence rule on top of the landing rule, and the exact spot check of E1 |

Fitted values and per-response held-out log densities for every variant are in `lab/cache/landing_*.npz` and `lab/cache/confidence_*.npz`.
