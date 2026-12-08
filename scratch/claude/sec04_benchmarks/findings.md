# Section 04 — Yardsticks: what is achievable on these sequences, and where participants lose points

Scripts: `core.py` (scoring, agents, grid ideal observer), `run.py` (all numbers → `results.json`, `tables/`),
`figs.py` (figures), `check_grid.py` (grid-resolution check). Runtime ≈ 10 s in total.

Score convention: "score per block" includes the 110 starting points (as in the paper and `B.score`);
"points earned" = score − 110. All agents are run on the 100 distinct sequences and see exactly what a
participant sees (paddle on trial t uses only obs[0..t−1]). Trial 0 carries no information: heuristics
put the paddle at 0°, the ideal observer picks the large paddle (EV −5 vs −6.67 for a random small paddle).
Location learners start with loc[1] = obs[0].

## Headline findings

- **[basic]** Humans score **446.8 ± 11.2** per block (mean ± s.e.m., n = 30; matches the paper's 447 ± 11), hit rate 77.1 ± 1.4 %, large paddle 46.5 ± 4.8 % of trials. Reference ladder on the same 100 sequences (mean score per block, ± SD over sequences): oracle on the true mean with the best width per regime **830 ± 77**; ideal Bayesian observer **573 ± 85**; best fixed-α delta rule (α = 0.6) with a fixed width 521 (small) / 499 (large); paddle on the last beam 451 (small) / 459 (large); never move (paddle fixed at 0°) −381 (large). The average human sits at the level of "paddle on the last beam with a fixed width" (`fig04_1_ladder`).
- **[basic]** Humans earn **0.735 ± 0.025** of the points the ideal observer (IO) earns on their own 15 sequences (median 0.76, range 0.35–0.92; points earned excl. the 110 base) and 0.47 ± 0.015 of the oracle's. **All 30 participants are below the IO** (mean shortfall 122 ± 12 points/block, range 36–333; paired t(29) = −10.1, p < 1e−10). The best participant is still 36 points/block below.
- **[interesting]** Beating the IO on a single block is luck: 38 of 450 blocks (8.4 %; 19 of 30 participants have at least one) beat the IO's realised score on the same sequence (by up to 140 points), but only 9 blocks do so when both are scored by *expected* points under the true generative distribution (beam noise removed). Block scores are noisy: the IO's own SD over sequences is 85 points.
- **[interesting]** Sequence sets differ in difficulty: the IO's mean score on each participant's 15 sequences ranges **524–625** (SD 21), and human block scores correlate with the IO's score on the same sequence (r = 0.45 pooled over 450 blocks, 0.57 after centring per participant). Compare participants via the IO-normalised fraction, not raw score.
- **[interesting]** **Shortfall decomposition** (H = human; e = human locations + IO-optimal width at those locations; IO). Of the 122 points/block lost: **48 ± 7 (39 %) are width choice** (H → e: same paddle positions, Bayes-optimal width for them) and **74 ± 7 (61 %) are paddle location** (e → IO). Every participant gains from both steps (30/30). The Shapley split of the 2×2 location × width swap gives location 91 ± 10, width 31 ± 4, with a positive interaction of 18 ± 6 (IO widths are worth more on IO locations). Noise-free (expected-points) scoring gives the same picture: width 43, location 69 of a 112 total (`fig04_4_decomposition`).
- **[interesting]** Participants use the large paddle **too little for how well they track**, especially in the high-variance regime. Given their own locations, the IO-optimal width is large on 45 % of low- and **80 %** of high-variance trials; humans use it on 39 % / **54 %**. In hindsight from their own prediction errors, the large paddle is the better constant choice in the high regime for **all 30** participants (own EV large − small = +2.1 pts/trial on average), and the small paddle in the low regime for 27/30. Simply using the large paddle always would have *raised* the score of 17/30 participants (+13 points/block on average); always-small lowers all 30 (−57).
- **[interesting]** Width logic is not the Kalman picture. Because the IO is uncertain about the regime, its predictive distribution is a heavy-tailed mixture: median predictive SD is 26.6° on low- and 34.8° on high-variance trials (vs. 20.0° / 38.4° for a regime-told Kalman filter), and it switches to the large paddle at a predictive SD of ≈ 31–32°, not at the Gaussian break-even of 27.2°. It uses the large paddle on 24 % of low- and 70 % of high-variance trials and needs a median of 3 (to high) / 4 (to low) trials after a true switch to change width (511 switches).
- **[interesting]** Knowing the regime is worth ~50 points/block: a Kalman filter told the regime (gains 0.75/0.39) with the oracle width scores 625 vs. 573 for the IO (−54 ± 2 in expected points); giving the IO's own locations the oracle width already yields 607 (+34). Knowing the 5–40 run-length constraint is worth **nothing**: 572.2 vs 573.0 realised (+1.5 ± 0.9 expected), although it makes P(high) slightly better calibrated (Brier 0.179 vs 0.185).
- **[basic]** Fixed-α delta rule: best single α = 0.6 (oracle width: 610; small: 521; large-only optimum α = 0.35: 505); low-variance trials alone want α ≈ 0.75, high-variance trials α ≈ 0.35 (Kalman gains 0.75/0.39) (`fig04_2_alpha_sweep`). The score curve is flat between α ≈ 0.4 and 0.85 (≥ 585 with oracle width) but falls steeply below 0.2. Humans earn 5.19 ± 0.10 pts/trial on low- and 1.46 ± 0.17 on high-variance trials vs. the IO's 6.59 / 2.57 — relatively worse in the high regime.
- **[basic]** Humans track the mean less precisely than any sensible learner: mean |paddle − hmean| = 21.4° vs. 16.9° (IO), 16.5° (regime-told Kalman), 20.6° (paddle on last beam). The two lowest scorers (282 and 292 points/block) almost never use the large paddle (5 % and 0 %) and lose points on high-variance trials (−0.5 and −1.1 pts/trial).

## Section draft

This section gives reference points for reading the human numbers: what score is achievable on these exact sequences with the information participants had, and where the human points go. Everything is built from the task description; the agents see only past beams and are scored with the task's rules. Because only 100 sequences exist and each participant saw 15 of them, every yardstick is computed per sequence and compared with each participant on the same sequences.

**The ladder** (`fig04_1_ladder`). The absolute ceiling is an oracle that sits on the true mean and picks the better width for the true regime: 830 points/block. With zero tracking error the small paddle is worth 9.95 pts/trial in the low regime (vs 5.00 large) and the large paddle 4.32 in the high regime (vs 3.65 small), so the oracle's ceiling comes mostly from low-variance trials. The realistic ceiling is the ideal Bayesian observer (IO): an exact filter on a 0.5° grid × two variance states, with the nominal process (random-walk SD 15°, hazard 1/16, wrapped-Normal noise SD 10 or 30), choosing on each trial the paddle location and width that maximise expected points under its predictive distribution. It scores 573 ± 85 (SD over sequences). Humans score 447 ± 11 — the level of simply placing the paddle on the last beam with a fixed width (451–459), and well below the best fixed-α delta rule (521 with the small paddle). A paddle fixed at 0° scores −381, and a random paddle loses 5–6.7 points per trial, so humans are far above chance.

**The IO is well behaved** (`fig04_6_io_validation`). Its predictive P(high) is calibrated (observed frequency follows the diagonal across deciles), the probability-integral transform of the next beam under its predictive is flat (KS p = 0.50; 50/80/95 % central intervals cover 50.3/79.9/94.8 % of beams), and its own expected score (570) matches its realised score (573). The result is unchanged on a 1° or 0.25° grid. Two features matter for interpretation. First, regime uncertainty is substantial: the IO's P(high) often sits between 0.2 and 0.8, it uses the large paddle on 24 % of low-variance trials, and it takes 3–4 trials to change width after a true switch. Second, its predictive distribution is a heavy-tailed mixture, so the predictive SD at which it prefers the large paddle (≈ 31°) is not the Gaussian break-even (27.2°). Knowing the regime would add ≈ 50 points/block; knowing the 5–40 run-length rule adds nothing measurable.

**Learning rate** (`fig04_2_alpha_sweep`). A delta rule with a single learning rate peaks at α = 0.6 and is forgiving between 0.4 and 0.85; the low regime alone wants ≈ 0.75 and the high regime ≈ 0.35, matching the Kalman gains. With the oracle width, a fixed α = 0.6 (610) beats the IO (573): knowing the regime for the width decision is worth more than optimal learning-rate modulation. Humans' points per trial are below the delta rule's for every α from 0.3 to 1 in both regimes, and their gap to the IO is proportionally larger in the high regime (1.46 vs 2.57 pts/trial) than in the low regime (5.19 vs 6.59).

**Humans relative to the IO** (`fig04_3_human_vs_io`). Per participant, the score as a fraction of the IO's points on the same sequences is 0.74 ± 0.03 (range 0.35–0.92); no participant reaches the IO on average. About 8 % of individual blocks beat the IO, but almost none do once beam noise is removed by scoring expected points, so block-level wins are luck. The IO's score on a participant's sequence set varies by ±21 points across participants, enough to reorder them, which is why the fraction is the better per-participant measure.

**Where the points go** (`fig04_4_decomposition`). I re-scored each participant's trials with counterfactual widths and locations on the same beams. The cleanest decomposition is sequential and has no interaction term: first keep the human's paddle positions but give them the width the IO's beliefs say is best *at that position* (e), then move to the IO's positions and widths. Step 1 (width) recovers 48 ± 7 points/block, step 2 (location) the remaining 74 ± 7 of the 122. Both are positive for every participant and strongly correlated with the total shortfall across participants (r = 0.89, 0.88). The 2×2 swap (human/IO location × human/IO width) depends on the order — location 82 or 101, width 40 or 22 — because of an interaction of 18; its Shapley average is location 91, width 31. Either way, location error is the larger part, and width choice is a large and avoidable part.

Is width choice sensible given each person's own tracking? Not quite. With their own prediction errors, the large paddle is the better choice in the high regime for every participant (they land within ±60° on 83 % but within ±30° on only 51 % of high-variance trials), yet participants use it on only 54 % of those trials, and six use it on < 20 %. Using the oracle-regime width at their own locations would add 48 points/block (28/30 improve); the best constant width per regime in hindsight adds 51. In the low regime the small paddle is right for 27/30, but because humans track less accurately than the IO (RMS prediction error 27.9° on low-variance trials, right at the 27.2° Gaussian break-even), the IO-optimal width at their positions is large on 45 % of low-variance trials, slightly more than the 39 % they use.

**Example block** (`fig04_5_example_block`): a participant at the median IO fraction (participant 8, block 8, sequence 28; human 460 vs IO 475) shows the typical pattern: the human paddle lags and overshoots the mean more than the IO's, and the human holds one width for long stretches (here large on trials 2–16, small on 17–49, large on 50–99) while the IO's width follows its P(high) trial by trial.

## Figures

- `figs/fig04_1_ladder.pdf` — Score per block (points, including the 110 starting points) of each reference agent on the 100 distinct sequences (dot = mean over sequences, bar = ± 1 SD over sequences), and the 30 participants (dots = participant mean over their 15 blocks; red tick = group mean 447). Aqua = ideal observers; dark grey = agents with privileged knowledge (true mean or true regime); light grey = simple heuristics without privileged knowledge. Takeaway: the average human lands at the level of "paddle on the last beam with a fixed width", 126 points below the IO and 383 below the oracle.
- `figs/fig04_2_alpha_sweep.pdf` — (a) Score per block of a fixed-α delta rule vs α (0.05–1.0, step 0.05) with always-small, always-large, or oracle (large iff SD 30) width, on the 100 sequences; dashed aqua = IO (573); black line and band = human mean ± s.e.m. (n = 30). (b) Points per trial for the delta rule with oracle width, separately on low- (blue) and high-variance (orange) trials; dots = best α per regime (0.75, 0.35); dashed = IO, dotted = human mean on the same regime; triangles at the bottom = mean over participants of each participant's median update/prediction-error ratio (trials with |PE| > 5°), a crude reference only. Takeaway: any α from 0.4 to 0.85 beats humans comfortably; regimes prefer different α but the score is flat near the optimum.
- `figs/fig04_3_human_vs_io.pdf` — (a) Each participant's mean score per block vs the IO's mean score on the same 15 sequences (n = 30; dashed = identity). (b) Points earned (excl. 110) as a fraction of the IO's and of the oracle's on the same sequences; red = mean. (c) Histogram of human − IO score for all 450 blocks (same sequence). Takeaway: everyone is below the IO; block-level wins (38/450) are beam-noise luck.
- `figs/fig04_4_decomposition.pdf` — (a) Per participant (sorted by total), points per block lost relative to the IO split into width choice (human → human locations with the IO-optimal width at those locations) and paddle location (→ IO); black ticks = Shapley location share of the 2×2 location × width swap. (b) Per participant and regime, fraction of trials with the large paddle vs the difference in points/trial the large minus the small paddle would have earned given the participant's own prediction errors in that regime (n = 30 per regime). Takeaway: ~60 % of the shortfall is location, ~40 % width; in the high regime the large paddle is better for everyone but is used on only about half the trials.
- `figs/fig04_5_example_block.pdf` — One block (participant 8, block 8, sequence 28; the participant at the median IO fraction, block near their mean score with several regime switches). (a) IO, (b) participant: beams (grey dots = hits, red × = misses), generative mean (violet), paddle extent (orange band), true high-variance trials shaded. (c) IO predictive P(high) (aqua), true regime (shading), human large-paddle choice (black step). Angles unwrapped along the generative mean. Takeaway: the IO's width follows its regime belief trial by trial; the human holds a width for long stretches and lags the mean.
- `figs/fig04_6_io_validation.pdf` — (a) Calibration of the IO's predictive P(high) on trial t (before seeing obs[t]) against the true regime; deciles with ≥ 30 trials; nominal (aqua) and run-length-aware (violet) observers; 9,900 trials (trial 0 excluded). (b) Histogram of the probability-integral transform of each beam under the IO predictive (circular CDF cut at predictive mean − 180°); flat = calibrated. (c) Fraction of trials on which the IO picks the large paddle vs its predictive SD (1° bins, ≥ 20 trials); dashed = Gaussian break-even 27.2°. Takeaway: the IO is calibrated; its width threshold is ≈ 31°, not 27.2°, because its predictive is a heavy-tailed mixture.

## Tables

**Yardsticks on the 100 sequences** (score per block incl. 110; full list `tables/yardstick_ladder.csv`)

| agent | score (mean ± SD over seqs) | hit rate | % large (low / high regime) | mean abs. tracking error (°) |
| :-- | --: | --: | --: | --: |
| Oracle: true mean, best width per regime | 830 ± 77 | 0.98 | 0 / 100 | 0 |
| Kalman told regime (0.75/0.39), oracle width | 625 ± 85 | 0.86 | 0 / 100 | 16.5 |
| Delta rule α = 0.6, oracle width | 610 ± 91 | 0.86 | 0 / 100 | 17.3 |
| **Ideal observer (hazard 1/16)** | **573 ± 85** | 0.84 | 24 / 70 | 16.9 |
| Ideal observer knowing 5–40 run lengths | 572 ± 85 | 0.83 | 23 / 70 | 16.9 |
| Delta rule α = 0.6, always small / large | 521 / 499 | 0.71 / 0.93 | 0 or 100 | 17.3 |
| Paddle on last beam, small / large / oracle width | 451 / 459 / 557 | 0.67 / 0.90 / 0.82 | – | 20.6 |
| **Humans** (mean ± s.e.m. over 30) | **447 ± 11** | 0.77 | 39 / 54 | 21.4 |
| Never move (paddle fixed at 0°), large | −381 ± 356 | 0.34 | 100 / 100 | 89.4 |

**Closed-form reference values** (Gaussian errors, steady state; `tables/closed_form_reference.csv`). "track SD" = SD of paddle − hmean; "pred SD" = SD of beam − paddle; P = capture probability; EV = expected points per trial (better width in bold).

| regime | agent | gain | track SD | pred SD | P small / large | EV small / large |
| :-- | :-- | --: | --: | --: | --: | --: |
| low (10) | oracle (paddle on hmean) | – | 0 | 10.0 | 0.997 / 1.000 | **9.95** / 5.00 |
| low (10) | Kalman, regime known | 0.75 | 17.3 | 20.0 | 0.866 / 0.997 | **7.33** / 4.96 |
| low (10) | paddle on last beam | 1 | 18.0 | 20.6 | 0.854 / 0.996 | **7.09** / 4.95 |
| high (30) | oracle (paddle on hmean) | – | 0 | 30.0 | 0.683 / 0.954 | 3.65 / **4.32** |
| high (30) | Kalman, regime known | 0.39 | 24.0 | 38.4 | 0.565 / 0.882 | 1.30 / **3.22** |
| high (30) | paddle on last beam | 1 | 33.5 | 45.0 | 0.495 / 0.818 | −0.10 / **2.26** |

Break-even: the large paddle is better when the (Gaussian) predictive SD exceeds **27.2°** (there P(|e|<30) = 0.729, P(|e|<60) = 0.972, EV = 4.59 for both). Break-even hit rates: small paddle > 0.5, large paddle > 2/3. Random (uninformed) paddle: −6.67 (small) / −5.0 (large) pts/trial. Kalman: steady prior variance P = (q + √(q² + 4qr))/2 = 300 (low) / 576 (high), gain P/(P + r).

**Counterfactual re-scoring of the human trials** (score per block, mean ± s.e.m. over 30; `tables/counterfactual_summary.csv`; per participant `tables/counterfactual_scores_by_sub.csv`)

| counterfactual (location + width) | realised | expected (noise-free) | participants improved |
| :-- | --: | --: | --: |
| H: human + human | 446.8 ± 11.2 | 454.1 ± 10.7 | – |
| d1: human + always small | 390.3 ± 10.6 | 395.0 | 0 |
| d2: human + always large | 459.9 ± 5.1 | 464.3 | 17 |
| a: human + IO widths | 468.5 ± 9.1 | 472.5 | 22 |
| e: human + IO-optimal width at human location | 495.0 ± 6.2 | 497.2 | 30 |
| c2: human + oracle-regime width | 495.0 ± 9.5 | 501.2 | 28 |
| c: human + best constant width per regime (hindsight, own errors) | 497.5 ± 8.9 | 503.3 | 29 |
| b: IO + human widths | 528.9 ± 4.8 | 530.9 | 30 |
| IO + IO | 569.0 ± 3.8 | 566.5 | 30 |
| f: true mean + human widths | 715.6 ± 11.5 | 715.5 | 30 |

**Decomposition of the shortfall IO − H** (points per block, mean ± s.e.m., n = 30; realised scoring; `tables/decomposition_realized_by_sub.csv`, expected-points version `decomposition_expected_by_sub.csv`)

| scheme | location | width | interaction |
| :-- | --: | --: | --: |
| sequential H → e → IO (primary) | 74.0 ± 6.7 | 48.2 ± 6.9 | none by construction |
| swap location first (H → b → IO) | 82.2 ± 10.6 | 40.1 ± 3.4 | absorbed into width |
| swap width first (H → a → IO) | 100.5 ± 9.6 | 21.7 ± 6.3 | absorbed into location |
| Shapley average of the two orders | 91.3 ± 9.7 | 30.9 ± 4.1 | IO − a − b + H = 18.4 ± 5.7, split equally |

`tables/ideal_observer_by_seq.csv`: per-trial IO output for the 100 sequences (seq, trial, io_loc [deg, 0.5° grid], io_large, io_p_high [predictive, before obs[t]], io_pred_sd [SD of the predictive about its circular mean, deg], io_points).

## Modelling implications

- Use the IO-normalised score (fraction of IO points on the same sequences) to compare participants or model fits; raw scores carry ±21 points of sequence-set luck and ~85 points of per-block beam noise.
- A model that reproduces human scores needs both worse-than-optimal tracking (mean |paddle − hmean| 21° vs 17°) and under-use of the large paddle in the high regime; each accounts for a large share of the shortfall.
- The IO itself is uncertain about the regime (large on 24 % of low-variance trials; 3–4 trials to switch width): judge human width choices against the IO's P(high), not the true regime. `ideal_observer_by_seq.csv` provides it.
- Width decisions depend on the full predictive distribution, not its SD: under regime uncertainty the IO switches at ≈ 31° predictive SD, not the 27.2° Gaussian break-even. A model that thresholds a Gaussian predictive SD will behave differently.
- Score is flat in α between 0.4 and 0.85, so score alone constrains learning rates weakly; fit to trial-by-trial updates.
- The 5–40 run-length knowledge is worth nothing for score; a normative model does not need it.

## Caveats and checks

- The scoring function reproduces every human `points` value exactly (assert in `run.py`); human mean 446.8 ± 11.2, hit 77.1 %, large 46.5 ± 4.8 % match the paper (447 ± 11, 77 %, 46 ± 5 %).
- Closed-form Kalman values reproduce the brief (gain 0.75/0.39; predictive SD 20.0/38.4°). Empirical regime-told Kalman with oracle width (625) is consistent with the closed form ((7.33 + 3.22)/2 × 100 + 110 ≈ 637, minus start-up trials and the wrapped/finite-sample differences).
- IO grid: identical decisions at 0.5° and 0.25° (width agreement 100 %, max P(high) difference 2e−13); 1° grid gives 572.3 vs 573.0 (`check_grid_log.txt`). The IO's mean self-predicted EV (570) matches its realised (573) and expected-under-truth (568) scores.
- Generative check: interior variance runs on the 100 sequences are 5–40 trials with a pile-up at exactly 40 (36 of 411 runs), consistent with hazard 0 below 5, 1/16 from 5 to 39, forced switch at 40 — this is the rule used for the constrained IO. The first run of each block also respects 5–40.
- The IO is optimal under the *nominal* process; real sequences have constrained run lengths and integer-rounded hmean; the constrained variant shows this costs nothing. The regime-told Kalman and the delta rule with oracle width beat the IO only because they are given the true regime.
- Step "e" picks the best width for an observer with the IO's beliefs at the human's location, not with the participant's own beliefs. The hindsight-constant version (c: true regime, each person's own error distribution) gives a similar +51.
- Every key comparison was repeated with expected points under the true generative distribution (beam noise removed), with the same conclusions (tables list both).
- The human "median update/PE" values in `fig04_2_alpha_sweep` b are a crude reference (several participants have a median of exactly 0 because many trials have no update); learning rates belong to another section.
- Trial 0 is uninformative for everyone; the heuristics' arbitrary trial-0 placement matters for at most one trial per block.
