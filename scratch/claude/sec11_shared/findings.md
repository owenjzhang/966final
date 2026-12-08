# Section 11 — Different people, identical stimuli

Scripts: `a1_pairs.py` (pairwise agreement), `a2_ceiling.py` (leave-one-out consensus / noise ceilings), `a2b_decomp.py` (trial-level variance decomposition), `a3_crowd_scores.py` (crowd paddle, score variance decomposition, sequence luck, block position), `a4_trial_resolved.py` (event-locked agreement), `a5_ideal.py` and `a5b_io_check.py` (comparison with sec04's ideal observer), `a6_position.py` (block position at fixed stimulus), and `f1`–`f5` (figures). `run_all.sh` regenerates everything in about 20 s; printed outputs are in `tables/log_*.txt`. Unless stated otherwise, the agreement and ceiling analyses exclude trial 0 of each block: the paddle there is placed before any beam is seen, and 129/450 blocks start at exactly 0°.

> **Second-pass corrections (supersede numbers below; `section.tex` is authoritative).** Width stimulus-locked share uses the variance-share ICC (0.15): split 26/16/9/49 %; update 42 %, tracking error 58 % stimulus-locked. Update ceiling: ~0.4 unscaled (0.39 on the 17 sequences with >=7 viewers, 0.31 all-sequence fit), ~0.5 rescaled (r1 0.51). Tracking error 0.56 unscaled / 0.64 rescaled. Location limit ~19.0 deg. Like-for-like on the 17-sequence set the ideal observer is at, not beyond, the ceiling (RMSE 20.0 deg; unscaled R2 0.42 upd / 0.57 err); the heterogeneity inference is withdrawn. Crowd-IO 9.5 vs individual 18.2 deg; crowd-hmean 23.4 vs 28.0 deg (RMS over trials). Own-vs-regime per participant 57.8 %, kappa 0.15. See `tables/log_a7_fixes.txt`.

## Headline findings

- **[basic]** The 450 blocks use 100 sequences. Each sequence was seen by 1–10 participants (median 4, mean 4.5; 3 sequences by only one person), and never twice by the same person. `obs`, `hmean` and `hsd` are identical across viewers of a sequence (checked trial by trial), which gives 973 same-sequence block pairs. Sequence identity is unrelated to block position: r = 0.05 between `seq` and `block`, and r = 0.04 between block position and sequence difficulty.
- **[basic]** Two people on the same sequence keep their paddles close together: the median trial-wise |paddle A − paddle B| is 12° (pooled, trials 1–99), with 85 % of trials within 30°. On different sequences the median is 90°, i.e. uniform. The trial-by-trial correlations below are computed over pairs within each participant, then given as mean ± s.e.m. over n = 30:
  - tracking error `err_mean`: r = 0.645 ± 0.013
  - update `upd_c`: r = 0.509 ± 0.016
  - prediction error `pe`: r = 0.780 ± 0.009, inflated because both PEs share the same `obs`
  - all three are about 0.00 for pairs on different sequences.
- **[interesting]** **Noise ceiling.** A model that depends only on the stimulus history can explain at most about **51 % of the trial-wise variance in updates** (corr² ceiling = pairwise r = 0.51; about 0.39 without rescaling). It can explain at most about **64 % of the variance in tracking error**. It cannot predict paddle location better than **RMSE ≈ 19°**. That figure is extrapolated from 26.8° with 1 other viewer and 20.5° with 6 others, using a fit of √(a + b/k). The remaining half or so of the update variance is participant-specific.
- **[interesting]** **The ideal observer (sec04) sits almost at that ceiling.** It is closer to each human (RMS 17.7°) than the consensus of the other humans is (19.2°). Its tracking error correlates with each person's at r = 0.78 (r² 0.61; ceiling 0.64). Its updates correlate with each person's at r = 0.67 (r² 0.45; ceiling 0.51). On sequences seen by 3 or more people, the human crowd paddle is 9.2° RMS from the ideal observer's location, while individuals are 17.0° from it. For location, the stimulus-determined part of human behaviour is close to normative tracking. What remains is individual noise and style.
- **[interesting]** **Width is mostly personal, not stimulus-driven.**
  - Two people on the same sequence choose the same width on 54.0 ± 0.9 % of trials (κ = 0.09 ± 0.01). A null that keeps each person's base rate gives 49.6 %, and a null with base rates plus regime sensitivity gives 50.6 %.
  - Each person agrees more with the true regime (57.1 %, κ = 0.13) than with another person.
  - Trial-level width variance splits into 26 % between participants, 16 % between blocks of the same participant (not shared with other viewers of the sequence), 14 % stimulus-locked and 44 % idiosyncratic.
  - The majority width of k = 1–6 others predicts a held-out person's width with only 52–54 % accuracy. The person's own base rate (from their other blocks) gives 69 %. Adding the consensus or the true regime gives 71 %, and adding their own previous width gives 91 %.
- **[interesting]** **Sequence difficulty is the largest single source of block-score variance.** A crossed random-effects model (REML, n = 450) gives sequence 35 %, participant 26 % and residual 39 % (SDs of 67, 57 and 70 points). The sequence effect is reliable (split-half r = 0.71). It is predicted by:
  - the realised beam noise (r = −0.70 with RMS |obs − hmean|)
  - the fraction of high-variance trials (r = −0.58)
  - not by the number of variance switches (r = −0.02).

  Five sequence properties together explain 52 % of the sequence effects.
- **[interesting]** **Luck of the draw.** The 15 sequences a participant drew shift their mean block score by −42 to +18 points (shrunken BLUP estimates; SD 13.5 points/block). The noisier fixed-effect estimates give −55 to +23. Over the session that is −£0.32 to +£0.14 of bonus, and it accounts for about 5–9 % of the between-participant variance in mean score. Rankings change little: Spearman ρ = 0.95 between raw and sequence-adjusted means; median rank change 2, maximum 5.
- **[interesting]** **Wisdom of the crowd.** I took the 85 sequences seen by 3 or more people and built a "crowd paddle" from the circular-mean location and the majority width.
  - It scores 512 against 449 for the average individual (paired t(84) = 12.6) and beats 75 % of individual blocks.
  - A crowd built only from the *other* viewers still beats the mean score of 26 of 30 participants (507 ± 4 vs 446 ± 11).
  - Almost all the gain comes from averaging locations: crowd location with the person's own width scores 497, own location with crowd width scores 455.
  - The ideal observer is still better (568; the crowd beats it on 18 % of sequences).
- **[interesting]** **Where people disagree.**
  - At block start: paddle disagreement drops from 55° at trial 0 to about 20° by trials 3–5, then plateaus near 17°.
  - In high variance: it is larger in the high-variance regime (19.6° vs 15.6°, paired t(29) = 12.4) and rises from about 14° to 20° within 2–3 trials after a low→high switch.
  - After surprising beams: it rises steeply with the surprise of the previous beam, from 13° when that beam landed within 10° of the crowd paddle to 43° when it landed more than 90° away. People react very differently to outliers.
  - Width disagreement is lowest at the end of a low-variance stretch (0.42) and rises to about 0.49 within about 5 trials after a low→high switch.
- **[basic]** **Practice at fixed stimulus.** With participant and sequence fixed effects, score rises by 2.8 ± 0.9 points per block position. The per-participant slopes of sequence-adjusted score average 2.1 ± 0.9 (t(29) = 2.3, p = 0.03). Later blocks also sit slightly closer to the consensus of others (−0.23° per block).

## Section draft

**Why this matters.** The experiment reuses its stimuli. There are 450 blocks but only 100 distinct beam sequences, each shown to 1–10 different people (median 4). Owen's models will be functions of the beam history, so this design measures directly how much of behaviour such a model could ever capture. If two people who saw exactly the same beams still do different things, no stimulus-driven model can predict both. The agreement between people is therefore a *noise ceiling*.

**How close are two people on the same beams?** Very close for location (`overlay_shared_sequences`). On the two most-shared sequences, the ten and nine paddle traces form a tight bundle that follows the beams with a lag. Across all 973 same-sequence block pairs, two paddles are a median 12° apart, against 90° (chance) for different sequences (`pairwise_agreement` a). The informative numbers are correlations of stimulus-locked quantities. Tracking error (paddle − generative mean) correlates at r = 0.65 between two people, and trial-wise update at r = 0.51. The PE correlation (0.78) looks better, but mostly reflects the shared beam position. Width is a different story (`pairwise_agreement` c). Two people agree on only 54 % of trials, barely above the 50 % expected from their base rates and regime sensitivities. Each person agrees more with the true regime (57 %) than with another person.

**Noise ceilings.** For each block I predicted the participant from the leave-one-out consensus of the other viewers of that sequence: their circular-mean paddle, mean update and majority width. I varied the number of others, k (`noise_ceiling`).
- Location: RMSE falls from 27° (k = 1) to 20.5° (k = 6) and extrapolates to about 19° for an infinite crowd. For comparison, the RMS distance to the generative mean is 28°.
- Updates: the squared correlation with the mean of k people follows the Spearman–Brown prediction (0.26 predicted and observed at k = 1; 0.44 vs 0.42 at k = 6). It levels off at the pairwise correlation, 0.51.

Put plainly: **a model that is a deterministic function of the stimulus could at best explain about half of the variance in trial-wise updates and about 0.64 of the variance in tracking errors. For width, the consensus predicts barely above chance.** The rest is participant-specific strategy or noise.

How much of that rest is stable style?
- Updates: rescaling the crowd update by the participant's own gain (fit on their other blocks) raises cross-validated R² from 0.27 to 0.36, at the actual k of about 4. A model that sees the participant's own previous paddle beats any stimulus-only model. A delta rule on their own PE reaches R² = 0.62, and adding the crowd's target adds nothing (`noise_ceiling` d). Location errors carry forward: once someone is off the crowd, their next update corrects from where *they* are.
- Width: the stable parts dominate. Of the trial-level width variance, 26 % is the person's base rate, 16 % is block-to-block drift within the person (not shared with others on the same sequence), and only 14 % is locked to the stimulus. The personal base rate plus the previous width predicts 91 % of choices. That persistence belongs to the participant, not the stimulus.

**Is the crowd closer to the truth?** Yes.
- The crowd paddle scores 512 against 449 for individuals and beats 75 % of blocks (`sequence_difficulty_crowd_luck` c).
- It is 25° RMS from the generative mean, against 29° for individuals.
- It is only 9° from sec04's ideal observer, against 17° for individuals. The ideal observer predicts a held-out person slightly better than the consensus of the other humans does (`noise_ceiling` a, b). For location, the shared stimulus-driven part of human behaviour looks like a noisy copy of the normative tracker.
- The ideal observer's p(high) also ranks a person's large/small choices within a block better (AUC 0.73) than the consensus of others (0.64) or the true regime (0.59). So the width signal exists, but it is weak and swamped by personal biases.

**Sequences differ a lot in difficulty.** In a crossed participant × sequence decomposition of block score, the sequence explains more variance (35 %) than the participant (26 %) (`sequence_difficulty_crowd_luck` a). Hard sequences have noisier realised beams and more high-variance trials (b); the number of switches does not matter. Each person drew 15 of the 100 sequences, so their mean score carries ±13 points per block of luck, worth up to £0.32 of bonus. Rankings barely change after adjusting for it (d).

**Where disagreement happens** (`agreement_trial_resolved`). At block start, people need 3–5 trials to converge. They diverge in the high-variance regime and right after a switch into it, and most of all after a surprising beam. How people react to outliers (jump to them or ignore them) is the most individual part of location behaviour. Width disagreement grows after a low→high switch, as some people move to the large paddle and others do not.

**Order effects.** The same sequence scores about 2.8 more points for each later block position it is seen at (with participant and sequence fixed effects). This is a modest practice effect.

## Figures

- `figs/overlay_shared_sequences.pdf` — The two most-shared sequences: (a) seq 30, 10 viewers; (b) seq 7, 9 viewers.
  - Upper panels: angles relative to the unwrapped generative mean (violet line); grey dots = beams; thin orange lines = each participant's paddle centre (plotted as generative mean + `err_mean`); black line = circular mean of all viewers' paddles; orange shading = high-variance regime.
  - Lower strips: one row per participant, labelled with the block position (0–14) at which they saw the sequence; green = small paddle, magenta = large; black ticks = variance switches.
  - Takeaway: locations form a tight bundle that follows the beams, while width choices are mostly per-person bands with weak regime locking.
- `figs/pairwise_agreement.pdf`
  - (a) Distribution of trial-wise |paddle A − paddle B| (trials 1–99, pooled), for the 973 same-sequence block pairs and for 4000 random pairs of different participants on different sequences.
  - (b) Trial-by-trial correlation between two people's tracking errors, updates and PEs. Dots = participants (mean over all pairs involving them, n = 30); open circles = mean ± 95 % CI; black = same sequence, grey = different sequences.
  - (c) Fraction of trials on which two people chose the same width. Columns: same-sequence pairs; different-sequence pairs; base-rate null (pᵢpⱼ + (1−pᵢ)(1−pⱼ)); regime null (each person's own P(large | regime)); and each person's agreement with the true regime (large = high).
  - Takeaway: locations are strongly stimulus-locked; widths barely agree beyond base rates.
- `figs/noise_ceiling.pdf` — How well the leave-one-participant-out consensus of k other viewers predicts the held-out participant. Up to 30 random subsets per k; averaged within participant, then mean ± s.e.m. over participants.
  - (a) RMSE of paddle location. Filled = sequences with ≥7 viewers (k ≤ 6, same blocks at every k); open squares = all sequences; dashed = fit √(a + b/k); dotted = extrapolated limit; solid = RMS distance to the generative mean; diamond = ideal observer.
  - (b) Variance explained in update (black) and tracking error (violet). Filled = unscaled R²; open = corr² of the update; dashed = Spearman–Brown prediction from the pairwise r; dotted = ceiling (pairwise r); diamonds = ideal-observer corr² (drawn at k = 20 for display only).
  - (c) Accuracy of predicting large vs small from the majority of k others, against personal-style baselines (leave-one-block-out logistic models).
  - (d) Cross-validated R² of `upd_c` per participant, for stimulus-only predictors vs predictors that use the participant's own paddle.
  - Takeaway: stimulus-only models are capped at about half of the update variance and near chance for width, and the ideal observer is already near the location ceiling.
- `figs/agreement_trial_resolved.pdf` — Mean pairwise paddle distance (top row) and probability that two widths differ (bottom row), plotted against:
  - (a, d) trial in block;
  - (b, e) trials since a variance switch (orange = low→high, blue = high→low);
  - (c, f) the surprise of the previous beam relative to the crowd paddle.

  Values are mean ± s.e.m. over n = 30 participants, each averaged over all same-sequence pairs involving them. Trial 0 is included in a and d. Takeaway: people diverge at block start, in high variance, and above all after surprising beams.
- `figs/sequence_difficulty_crowd_luck.pdf`
  - (a) Variance shares for block score (crossed random effects, n = 450) and for trial-level width, update and tracking error (trials 1–99).
  - (b) Sequence fixed effect on score vs realised RMS beam noise, n = 100 sequences; colour = fraction of high-variance trials; marker size = number of viewers.
  - (c) Crowd-paddle score vs individual block scores on the 85 sequences with ≥3 viewers.
  - (d) Each participant's mean block score before and after subtracting the shrunken (BLUP) effects of the 15 sequences they drew; red / green = luck below −15 / above +10 points per block.
  - Takeaway: the sequence matters more than the person for block score; the crowd beats most individuals; luck is real but rarely reorders participants.

## Tables

Pairwise agreement (trials 1–99; per-participant means over pairs, mean ± s.e.m., n = 30)

| quantity | same sequence | different sequences |
| :-- | --: | --: |
| median \|paddle diff\| (deg) | 12.8 ± 0.3 | 90.4 ± 0.3 |
| fraction of trials within 30° | 0.85 ± 0.01 | 0.16 |
| r(tracking error) | 0.645 ± 0.013 | 0.003 |
| r(update `upd_c`) | 0.509 ± 0.016 | 0.005 |
| r(PE) — inflated by shared obs | 0.780 ± 0.009 | 0.005 |
| width agreement | 0.540 ± 0.009 | 0.503 ± 0.003 |
| width null: base rates / regime + base rates | 0.496 / 0.506 | — |
| width κ (pair) vs κ (own width, regime) | 0.090 ± 0.013 vs 0.131 ± 0.010 | 0.002 |

Noise ceilings (stimulus-only predictors)

| target | ceiling (k → ∞) | observed at k = 6 | ideal observer |
| :-- | --: | --: | --: |
| paddle location RMSE | ≈ 19.0° (fit) | 20.5° | 17.7° |
| update corr² | 0.51 (pairwise r) | 0.42 | 0.45 |
| update R², unscaled | ≈ 0.39 (fit) | 0.29 | 0.42 |
| tracking-error corr² / R² | 0.64 / ≈ 0.56 | — / 0.54 | 0.61 / 0.60 |
| width | Brier → 0.235 (chance 0.25) | majority accuracy 0.54 | within-block AUC 0.73 (consensus 0.64, regime 0.59) |

Width predictors (leave-one-block-out within participant; mean over n = 30)

| model | accuracy | log-loss |
| :-- | --: | --: |
| consensus of others only | 0.56 | 0.75 |
| own base rate | 0.69 | 0.55 |
| own base rate + true regime | 0.71 | 0.54 |
| own base rate + consensus | 0.71 | 0.53 |
| + own previous width | 0.91 | 0.25 |

Block-score variance (crossed random effects, REML)

| source | share | SD (points) |
| :-- | --: | --: |
| participant | 26 % | 57 |
| sequence | 35 % | 67 |
| residual | 39 % | 70 |

Adjusted R² of two-way OLS: participant only 0.25, sequence only 0.32, both 0.60.

Correlates of the sequence effect (Pearson, n = 100 sequences)

| sequence property | r |
| :-- | --: |
| RMS realised noise | −0.70 |
| fraction of high-variance trials | −0.58 |
| beams > 60° from the mean | −0.53 |
| path length of the mean | −0.22 |
| number of switches | −0.02 |
| net displacement of the mean | 0.00 |

Full tables: `tables/seq_effect_correlates.csv`, `tables/sequence_properties.csv`, `tables/sequence_luck_per_sub.csv`, `tables/wisdom_of_crowd_by_seq.csv`, `tables/consensus_by_k.csv`, `tables/style_vs_noise_summary.csv`, `tables/trial_variance_decomposition.csv`.

## Modelling implications

- Score models against the ceiling, not against 1. For trial-wise updates, a stimulus-only model with R² ≈ 0.4–0.5 is about as good as it gets, and the ideal observer already reaches corr² 0.45. Differences between good models will be small. To do better, use per-participant parameters and above all condition on the participant's *own* previous paddle (an own-PE delta rule reaches R² 0.62).
- Simulate models on the actual sequences and on the participant's own history. Updates are driven by the person's own PE, which carries their own past deviations.
- Width needs a participant-level bias, block-level drift and a strong own-choice persistence term before any stimulus term matters; the stimulus-locked share is only about 14 % of trial variance. A model that maps only the stimulus to P(large) will look poor, however good its variance inference.
- Compare scores within sequence, or include sequence effects. The sequence explains more score variance than the participant, so raw score differences between people or conditions are confounded with the sequences they drew.
- The ideal observer's location is a good stand-in for the "stimulus-determined" part of human location. Human deviations from it are individual (r ≈ 0 across people), largest after outlier beams, and larger in high variance.
- A natural test for a model: fit it on the other participants, predict a held-out participant, and see whether it does as well as the other participants' consensus.
- There is a small practice effect at fixed stimulus (+2–3 points per block position).

## Caveats and checks

- Stimulus identity across viewers: `obs`, `hmean` and `hsd` each have exactly one value per (seq, trial).
- The ceiling extrapolations assume exchangeable viewers (a common signal plus independent noise).
  - The Spearman–Brown prediction from the pairwise r matches the observed corr² of updates: 0.26 vs 0.26 at k = 1 and 0.44 vs 0.42 at k = 6. The shortfall at large k hints at mild heterogeneity among viewers.
  - The a + b/k fits use only k = 1–6, so the unscaled limits (RMSE 19.0°, update R² 0.39) are rough; the all-sequences fit gives 18.6° and 0.31.
  - The ideal observer is *closer* to each person (17.7°) than the extrapolated infinite crowd (19°). Viewers therefore differ systematically (e.g. in learning rate), and the human consensus is a noisy, slightly biased estimate of the stimulus-driven component. Treat the ceilings as approximate (±0.05).
- κ for width (0.09) is lower than the within-block ICC (0.24) because about 30 % of blocks use a single width throughout, which gives κ = 0 for any pair involving them. The ICC weights blocks by their within-block variance.
- Leave-one-block-out AUCs of base-rate models come out below 0.5. This is an artefact: the training base rate for a held-out block is anti-correlated with that block's own rate. I therefore report within-block AUC when comparing consensus, regime and ideal observer.
- Trial 0 is excluded from the ceilings and pairwise statistics. Including it lowers the correlations by about 0.03 (r_upd 0.47, r_err 0.62).
- Luck: the fixed-effect estimates for sequences with 1–2 viewers absorb residual noise, so I also computed shrunken BLUP and leave-one-out estimates; the BLUP SD (13.5) is the conservative number. The spread is consistent with random assignment (about 20 points/block expected from the fixed-effect sizes).
- Block-position p-values from OLS with fixed effects treat blocks as independent; quote the participant-level test (t(29) = 2.3, p = 0.03). The early-vs-late difference in distance to consensus is weak (p = 0.06).
- Nulls: neither the number of variance switches (r = −0.02) nor the net displacement of the mean (r = 0.00) predicts sequence difficulty. How much a person uses the large paddle in a block is not shared with others who saw the same sequence (ICC of block-mean width −0.003), so it is not set by the sequence.
- Every number above is printed in `tables/log_*.txt` by the scripts.
