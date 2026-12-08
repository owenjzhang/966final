# Section 9 — Individual differences: the 30 participants as individuals

Scripts (run in order): `metrics.py` → `analysis.py` (log in `analysis_log.txt`) → `counterfactual_width.py` → `figures.py` → `table_md.py`.
Main table: `tables/participant_metrics.csv` (one row per `sub`, with `sub_id`).

## Headline findings

- **[basic]** Participants differ a lot and stably. Block score ranges 282–541 points/block across participants (mean 447 ± 11 s.e.m., SD 61; n = 30), reproducing the paper's 447 ± 11. Almost every behavioural metric has split-half reliability (odd vs even blocks, Spearman-Brown) ≥ 0.86, most ≥ 0.93 (e.g. P(large) 0.98, no-move fraction 1.00, width switches/100 trials 0.99, learning rate 0.95, tracking-error SD 0.92, score 0.86). The between-person differences are therefore real traits rather than noise. The exceptions, which carry **no reliable** individual signal, are the regime difference in learning rate (LR low − LR high: reliability 0.36, 95 % CI −0.31 to 0.72), the score slope across blocks (0.43) and the block-to-block score SD (0.56).
- **[interesting]** **Between-person score differences come from tracking precision plus width policy. Learning rate plays no part.** Tracking-error SD (SD of `err_mean`, paddle − generative mean) alone gives Spearman ρ = −0.81 with score (univariate R² = 0.78). Adding P(large) brings it to R² = 0.87. A 5-predictor OLS (z-scored track SD, P(large), width sensitivity, keyboard, s/trial) reaches R² = 0.93 (leave-one-out CV R² = 0.89). General dominance shares of that R² are: track SD 0.40, s/trial 0.18, width sensitivity 0.17, P(large) 0.14, device 0.04. The mean learning rate (slope of `upd_c` on `pe`) has ρ = −0.00 with score, and the no-move fraction has ρ = −0.01.
- **[interesting]** **Tracking error is driven by *update noise*, not by the gain.** Update noise is the residual SD of `upd_c` around each person's linear fit on `pe`. Its correlation with tracking-error SD is ρ = 0.92 (robust MAD version ρ = 0.80). Learning rate (ρ = 0.02) and no-move fraction (ρ = 0.03) are unrelated to tracking error. Good participants are *consistent* updaters, whatever their gain. The noisiest are s14 (36°) and s15 (27°); the cleanest are s28 and s0 (9°).
- **[interesting]** **There are three discrete width "policies", and the always-small one is costly.** 22 participants mix widths, 6 almost always use the small paddle (P(large) < 0.15: s3, 14, 15, 19, 21, 27) and 2 almost always use the large one (> 0.85: s1, s2). The fixed-small group scores 360 vs 471 for mixers (Mann-Whitney p = 1e-4): 4 of the bottom 6 places, and all 6 rank in the bottom 10. A counterfactual keeps each person's paddle placements and fixes the width for every trial. All-large beats all-small for **29/30** participants, and the always-small users lose 49–127 points/block relative to all-large. Only 13/30 participants beat their own best fixed-width counterfactual; the best scorers gain up to +41 (s6), and that gain correlates with width sensitivity (ρ = 0.60).
- **[interesting]** **"Win-stay" stickiness is a huge, reliable trait, and it does not affect score.** The fraction of trials with no paddle move (|`upd_c`| < 0.01°) ranges from 0.3 % (s3) to 70 % (s4), mean 30 %. It occurs almost only after hits: P(no move | hit) averages 0.39 (range 0.01–0.91) against 0.04 after misses, and it is highest when the beam landed in the inner half of the paddle. Reliability is 1.00, yet ρ with score is −0.01.
- **[interesting]** **Width use is regime-sensitive in most people, but some switch width block by block instead.** Width sensitivity P(large | high SD) − P(large | low SD) is 0.15 ± 0.02 (Wilcoxon p = 5e-7; > 0.05 in 20/30). Width-switch rates run from 0.1 to 29 per 100 trials. Some participants (s8, s9, s29, s22) change P(large) between blocks with almost no within-block regime tracking (`fingerprint_width.png`). In total 20 % of the 450 blocks are played entirely with the small paddle and 12 % entirely with the large one (≤ 2 of 100 trials with the other width).
- **[interesting]** **There are no clean types.** In a PCA of 14 standardised behavioural metrics, 3 components exceed parallel analysis (31.7 %, 25.9 %, 16.7 %). PC1 is imprecision: tracking error, update noise and slowness against width engagement (ρ = −0.84 with score). PC2 is update magnitude (gain, full and over-updates; ρ = 0.05 with score). PC3 is stickiness (no-move, large jumps when moving). k-means silhouettes on PC1–3 are no better than a Gaussian null for k = 2–5 (all p ≥ 0.13). The structure is continuous, except for the fixed-width modes, which are categorical.
- **[basic]** Keyboard (n = 15) vs mouse (n = 15) is perfectly split by `on_grid`. Keyboard users score higher (468 vs 425, MWU p = 0.016), track better (track SD 28.1° vs 31.1°, p = 0.002), are faster (1.35 vs 1.57 s/trial, p = 0.003) and over-update less (4 % vs 13 % of |pe| > 10° trials, p = 4e-4). Device adds nothing to score once tracking error and pace are in the model (β = −1.5 points, p = 0.71).
- **[interesting]** Pace is strongly linked to precision: s/trial vs tracking SD gives ρ = 0.77 overall and holds within device (mouse ρ = 0.54, keyboard ρ = 0.49). Slower participants are *less* accurate.
- **[interesting]** Styles are mostly stable from early (blocks 0–4) to late (10–14): the across-person early–late ρ is 0.93 for width switching, 0.85 for pace and 0.78 for no-move. Group performance improves: score 431 → 465 (Wilcoxon p = 0.016), track SD 30.6 → 28.6° (p = 0.003), pace 1.58 → 1.42 s (p < 0.001), and block 0 averages 395 vs 451 for blocks 1–14. A permutation scan flags 6 participants with a discrete strategy change. s13, s10 and s15 flip from all-small to all-large paddles (at blocks 6, 3 and 13), and their hit rate goes from about 0.63 to about 0.89. s23 drops no-move from 0.57 to 0.19, s8 raises it from 0.23 to 0.50, and s21 starts catastrophically (block scores −70, 10) before recovering.

## Section draft

With only 30 participants, it pays to know each one. This section builds one row of descriptive metrics per participant (`tables/participant_metrics.csv`, defined below). It then asks three questions. Which differences are reliable? What explains who scores well? Do participants fall into types?

**How different are they, and is it real?** Block score per participant ranges from 282 (s21) to 541 (s11) points per block. Hit rate ranges 0.59–0.89 and P(large paddle) 0.00–0.97. The no-move fraction ranges 0.003–0.70, the learning rate (OLS slope of `upd_c` on `pe`) 0.38–0.81 and seconds per trial 1.15–1.91 (`metric_distributions.png`). To check that these are traits rather than noise, I recomputed every metric separately on odd and even blocks and Spearman-Brown-corrected the correlation (`tables/metric_reliability.csv`). Nearly everything is very reliable (0.86–1.00), so a modeller can treat these as stable per-person parameters. Three metrics are not reliable: the regime difference in learning rate (0.36), the across-block score slope (0.43) and the score variability (0.56). In particular, *individual differences in adapting the learning rate to the noise regime cannot be resolved*. The group shows no difference either (LR low 0.54 vs LR high 0.56, Wilcoxon p = 0.25, 15/30 higher in the low regime), whereas a known-regime Kalman filter would use 0.75 vs 0.39.

**What makes a good participant?** `correlation_matrix.png` shows the correlations among metrics. Score sits with tracking error, update noise and pace, and away from the learning-rate and no-move clusters. In `score_predictors.png`, tracking-error SD (25–38°) predicts score with ρ = −0.81 (panel a). Tracking error is in turn almost fully explained by update noise, the trial-to-trial scatter of updates around one's own linear rule (ρ = 0.92, panel b). The *slope* of the rule (panel c) is irrelevant to score (ρ = 0.00), and so is how often people stay put. The second ingredient is the width policy. A 5-predictor regression explains 93 % of between-person score variance (89 % cross-validated). About 40 % of that is tracking error, 31 % width use (P(large) plus width sensitivity) and 18 % pace. Treat this attribution softly, because n = 30 and the predictors are collinear (pace vs tracking ρ = 0.77). Keyboard users score 43 points higher, but this is fully carried by their better tracking and faster pace.

The width policy is where the clearest qualitative differences lie. Six participants almost never use the large paddle. All six are in the bottom ten, four of them in the bottom six. Keeping their placements but switching every trial to the large paddle would have earned these participants 49–127 more points per block (`tables/width_counterfactual.csv`). For 29 of 30 participants, all-large beats all-small at their own placement accuracy. The best participants beat both fixed-width counterfactuals by 16–41 points per block (top 7) by choosing the large paddle more in the high-noise regime and after misses.

**Are there types?** A PCA of 14 standardised behavioural metrics (`pca_participants.png`) gives three interpretable dimensions:
1. Imprecision/slowness, with s14, s21, s15 and s13 at the high end and s28, s5, s11 and s16 at the low end.
2. Update magnitude: s12, s20, s3 and s6 make big, often full or over-shooting updates; s8, s29, s9 and s27 make small ones.
3. Stickiness: s4, s17, s19 and s25 often stay put and then jump; s10, s1, s2 and s3 move on nearly every trial.

Only PC1 relates to score. Clustering is no better than for a Gaussian cloud of the same shape, so I would not name update-style types; update style varies continuously. The width policy is the exception, with real categorical modes (fixed-small, fixed-large, mixed), plus a sub-style that switches width block by block rather than with the regime (s8, s9, s29, s22). The two fingerprint pages let you meet everyone. `fingerprint_updates.png` shows each person's update-vs-pe cloud with per-regime slopes, no-move %, update noise and P(large) per regime. `fingerprint_width.png` shows P(large) per block in each regime.

**Profiles.**
- *s11* (keyboard, 541, best) is the textbook good participant. Updates are partial and consistent (slope 0.58, noise 11.9°, only 18 % no-move), and P(large) rises from 0.24 in the low regime to 0.52 in the high regime. It is also among the fastest (1.18 s/trial).
- *s6* (mouse, 521, best mouse user) gets there by heavy width use: 28 width switches per 100 trials, P(large) 0.60/0.76 and the largest gain over fixed width (+41).
- *s4* (mouse, 448) is the stickiest: 70 % no-move trials and 84 % after hits, with median 28° jumps when it moves (`example_traces.png`). It still scores near the median.
- *s2* (mouse, 454) uses the large paddle on 97 % of trials. It has the highest hit rate (0.89) but only median score, and after 12 % of its |pe| > 10° trials it moves the wrong way (21 % of all its moves), mostly small shifts after hits.
- *s14* (mouse, 292) and *s21* (keyboard, 282) are the two worst. Both always use the small paddle, have the noisiest updates (36° and 23°) and are the slowest (1.9 s/trial). s21's moves have a fixed ~15–18° size, and 22 % of them go against the prediction error. s21's first two blocks score −70 and 10, after which it climbs to 300–500.
- *s13* is the clearest strategy switcher. It used the small paddle in blocks 0–5 and the large one from block 6 onwards (`strategy_changes.png`), and its hit rate went from 0.65 to 0.88.

**Over time**, styles persist (`stability_early_late.png`): early–late ρ is 0.78–0.93 for no-move, width switching and pace. Everyone gets somewhat faster and more precise, and block 0 is a clear warm-up (395 vs 451 points). Beyond s13, s10 (all-large from block 3) and s15 (from block 13) also flip their width policy wholesale, and s23 sheds most of its staying-put within 3 blocks.

## Figures

- `figs/metric_distributions.png` — One dot per participant (n = 30; violet = keyboard, yellow = mouse) for 16 metrics, computed on all 15 blocks; the black bar is the median. Below each panel is the split-half reliability (odd vs even blocks, Pearson r with Spearman-Brown correction), in red when < 0.7. Takeaway: large, reliable spread on nearly every metric, except the regime difference in learning rate and the score slope.
- `figs/correlation_matrix.png` — Spearman ρ across the 30 participants among 20 metrics, ordered by average-linkage clustering on 1 − |ρ|, with |ρ| ≥ 0.5 printed. Takeaway: score clusters with tracking error, update noise and pace; learning rate, no-move and width metrics form their own blocks.
- `figs/score_predictors.png` — (a) score vs tracking-error SD; (b) tracking-error SD vs update noise (residual SD of `upd_c` on `pe`); (c) score vs learning rate. Points are participants labelled by `sub`. Colour shows device; marker shows width policy (circle = mixed, square = P(large) < 0.15, diamond = > 0.85). Takeaway: score tracks precision, precision tracks update consistency, and gain is irrelevant.
- `figs/pca_participants.png` — PCA of 14 z-scored behavioural metrics (n = 30). Panels (a) PC1 vs PC2 and (b) PC1 vs PC3 use the same labels, colours and markers as above; (c) shows the loadings. Takeaway: there are three continuous dimensions (imprecision, update magnitude, stickiness) and no clusters; only PC1 relates to score.
- `figs/fingerprint_updates.png` — One panel per participant, sorted by score. The title gives `sub`, device (K/M) and mean score. Each panel plots the update after trial t against pe on trial t (pooled over 15 blocks; blue = low-SD trials, orange = high-SD; |pe| ≤ 90° shown). Solid lines are per-regime OLS slopes and the dashed line is the full update. Text shows the no-move %, update noise and P(large) per regime. Takeaway: participants differ visibly in dead zones (horizontal band at 0), slope and scatter. s1 and s21 show fixed-size steps independent of pe.
- `figs/fingerprint_width.png` — One panel per participant, sorted by score, showing P(large) per block on low-SD (blue) and high-SD (orange) trials; `sw` = width switches per 100 trials. Takeaway: regime-tracking mixers, fixed-width users, block-by-block switchers and three wholesale policy flips are all visible.
- `figs/stability_early_late.png` — Each participant's metric in blocks 0–4 (x) vs blocks 10–14 (y), with the identity line dashed and ρ across participants. Participants with notable changes are labelled. Takeaway: styles persist, except for a handful of identifiable switchers.
- `figs/strategy_changes.png` — Per-block series for the 6 participants flagged by the change-point scan: P(large) for s13, s10 and s15; no-move fraction for s23 and s8; block score for s21. Takeaway: some participants change strategy discretely, so a stationary per-person model will misfit them.
- `figs/example_traces.png` — One median-scoring block for each of s11 (best), s4 (sticky), s2 (fixed large) and s14 (worst mouse user). Grey dots are beams (open = missed), the violet line is the generative mean (unwrapped), orange bars are the paddle (centre ± half-width) and grey shading marks high-SD trials. Takeaway: the strategies in the fingerprints are visible in raw behaviour.

## Tables

All 30 participants, sorted by score. K/M = keyboard/mouse. Hit = fraction of beams captured. P(L) lo/hi = P(large paddle) in the low/high-SD regime. Track SD = SD of `err_mean` (deg). LR = OLS slope of `upd_c` on `pe`. Upd noise = residual SD of that fit (deg). Win-stay = P(no move | hit). s/trial = median over blocks of (finishBlock − startBlock)/100. "vs best fixed width" = actual score − best of the all-small/all-large counterfactual at the same placements (points/block). Also in `tables/participant_table.md`.

| sub | dev | score | hit | P(L) lo / hi | track SD | LR | upd noise | win-stay | s/trial | vs best fixed width |
| --: | :-: | --: | --: | :-: | --: | --: | --: | --: | --: | --: |
| 11 | K | 541 | 0.79 | 0.24 / 0.52 | 26.1 | 0.58 | 11.9 | 0.22 | 1.18 | +39 |
| 6 | M | 521 | 0.86 | 0.60 / 0.76 | 26.5 | 0.64 | 12.5 | 0.29 | 1.18 | +41 |
| 7 | K | 516 | 0.81 | 0.33 / 0.62 | 26.9 | 0.48 | 11.8 | 0.63 | 1.28 | +32 |
| 28 | K | 515 | 0.84 | 0.47 / 0.75 | 25.1 | 0.53 | 9.1 | 0.30 | 1.29 | +20 |
| 23 | K | 511 | 0.85 | 0.56 / 0.81 | 27.2 | 0.62 | 11.3 | 0.31 | 1.33 | +31 |
| 0 | K | 509 | 0.82 | 0.46 / 0.64 | 25.3 | 0.49 | 9.2 | 0.22 | 1.29 | +16 |
| 16 | K | 506 | 0.80 | 0.35 / 0.58 | 26.3 | 0.56 | 9.7 | 0.24 | 1.17 | +19 |
| 25 | K | 485 | 0.81 | 0.46 / 0.66 | 28.6 | 0.67 | 14.6 | 0.59 | 1.44 | +8 |
| 24 | M | 474 | 0.82 | 0.53 / 0.73 | 29.8 | 0.38 | 13.9 | 0.24 | 1.58 | +7 |
| 18 | K | 473 | 0.79 | 0.38 / 0.57 | 28.5 | 0.50 | 16.1 | 0.44 | 1.60 | +9 |
| 9 | K | 472 | 0.76 | 0.27 / 0.44 | 26.2 | 0.53 | 9.5 | 0.45 | 1.32 | -12 |
| 5 | K | 469 | 0.75 | 0.22 / 0.49 | 27.1 | 0.50 | 13.8 | 0.13 | 1.15 | -8 |
| 8 | K | 464 | 0.78 | 0.44 / 0.49 | 28.6 | 0.41 | 13.0 | 0.54 | 1.27 | -22 |
| 22 | M | 458 | 0.78 | 0.37 / 0.59 | 28.8 | 0.74 | 14.1 | 0.02 | 1.57 | -3 |
| 2 | M | 454 | 0.89 | 0.97 / 0.96 | 29.6 | 0.50 | 17.3 | 0.06 | 1.60 | -2 |
| 4 | M | 448 | 0.80 | 0.52 / 0.66 | 30.1 | 0.51 | 17.5 | 0.84 | 1.68 | +5 |
| 29 | K | 446 | 0.82 | 0.61 / 0.74 | 28.8 | 0.40 | 11.1 | 0.75 | 1.30 | -23 |
| 17 | M | 445 | 0.78 | 0.38 / 0.68 | 32.6 | 0.69 | 20.8 | 0.75 | 1.83 | +19 |
| 26 | M | 444 | 0.75 | 0.26 / 0.58 | 30.1 | 0.44 | 21.4 | 0.41 | 1.47 | -7 |
| 20 | M | 437 | 0.79 | 0.50 / 0.75 | 33.4 | 0.76 | 26.0 | 0.42 | 1.57 | +11 |
| 27 | M | 435 | 0.67 | 0.02 / 0.03 | 27.7 | 0.44 | 13.2 | 0.55 | 1.32 | -49 |
| 13 | M | 427 | 0.79 | 0.61 / 0.60 | 31.1 | 0.62 | 22.9 | 0.45 | 1.77 | -13 |
| 1 | K | 421 | 0.86 | 0.95 / 0.92 | 32.3 | 0.40 | 19.2 | 0.04 | 1.32 | -10 |
| 19 | K | 415 | 0.66 | 0.02 / 0.07 | 26.8 | 0.59 | 10.3 | 0.91 | 1.31 | -79 |
| 12 | M | 410 | 0.73 | 0.25 / 0.55 | 31.4 | 0.76 | 17.9 | 0.08 | 1.34 | -34 |
| 10 | M | 398 | 0.83 | 0.82 / 0.84 | 32.2 | 0.48 | 19.5 | 0.01 | 1.57 | -24 |
| 3 | M | 369 | 0.63 | 0.02 / 0.03 | 31.1 | 0.81 | 17.2 | 0.01 | 1.56 | -74 |
| 15 | M | 366 | 0.66 | 0.12 / 0.15 | 33.7 | 0.69 | 26.6 | 0.31 | 1.66 | -63 |
| 14 | M | 292 | 0.59 | 0.01 / 0.00 | 37.8 | 0.49 | 36.3 | 0.65 | 1.89 | -108 |
| 21 | K | 282 | 0.60 | 0.03 / 0.06 | 37.6 | 0.42 | 23.1 | 0.81 | 1.91 | -127 |

Reliability and what predicts score (selected; full lists in `tables/metric_reliability.csv`, `tables/score_correlations.csv`):

| metric | mean (range) over 30 | split-half rel. (SB) | early–late ρ | ρ with score |
| :-- | :-- | --: | --: | --: |
| Tracking-error SD (deg) | 29.6 (25.1–37.8) | 0.92 | 0.57 | −0.81 |
| Update noise (deg) | 16.4 (9.1–36.3) | 0.94 | 0.65 | −0.72 |
| Width switches / 100 trials | 9.1 (0.1–29.3) | 0.99 | 0.93 | 0.66 |
| Seconds per trial | 1.46 (1.15–1.91) | 0.97 | 0.85 | −0.60 |
| Width sensitivity | 0.15 (−0.03–0.32) | 0.90 | 0.60 | 0.53 |
| P(large) | 0.47 (0.00–0.97) | 0.98 | 0.48 | 0.34 |
| Learning rate (slope) | 0.55 (0.38–0.81) | 0.95 | 0.54 | −0.00 |
| No-move fraction | 0.30 (0.003–0.70) | 1.00 | 0.78 | −0.01 |
| LR low − LR high | −0.02 (−0.20–0.15) | 0.36 | −0.07 | 0.33 |
| Score slope (points/block) | 2.8 (−12.5–25.6) | 0.43 | 0.06 | −0.15 |

**Metric definitions** (per participant, all 15 blocks unless stated; "update rows" = trials with non-NaN `upd_c`, i.e. trials 0–98, 1,485 per person):
- `score`: mean block score from `B` (= 110 + sum of points). `score_sd`: SD over 15 blocks. `score_slope`: OLS slope of block score on block index.
- `hit`: fraction of trials captured; `hit_lo`/`hit_hi` by regime.
- `p_large`: fraction of trials with the 120° paddle; `p_large_lo`/`p_large_hi` by regime (`hsd` 10/30). `width_sens` = `p_large_hi − p_large_lo`.
- `width_switch_100`: 100 × fraction of within-block consecutive trial pairs where the width changed.
- `large_after_miss`: P(large | previous trial missed) − P(large | previous hit).
- `track_sd` (`_lo`, `_hi`): SD of `err_mean` = cdiff(betloc, hmean). `abs_pe_lo`/`hi`: mean |pe| by regime.
- `lr` (`_lo`, `_hi`): OLS slope (with intercept) of `upd_c` on `pe` over update rows (by regime of trial t). `lr_diff` = `lr_lo − lr_hi`. `lr_median_ratio`: median of `upd_c/pe` over update rows with |pe| > 10°.
- `no_move`: fraction of update rows with |`upd_c`| < 0.01°. `no_move_hit`/`no_move_miss`: the same, conditional on `hit` on trial t.
- `full_upd`, `partial_upd`, `over_upd`, `wrong_dir`: among update rows with |pe| > 10°, the fraction with ratio `upd_c/pe` in [0.9, 1.1], (0.1, 0.9), > 1.1, and < −0.1.
- `med_abs_upd_move`: median |`upd_c`| over update rows with |`upd_c`| ≥ 0.01°.
- `upd_resid_sd`: SD of residuals of the per-person linear fit `upd_c ~ pe` (all update rows, no-move included). `upd_resid_mad` = 1.4826 × MAD of the same residuals. `upd_r2` = R² of that fit.
- `on_grid`: mean of `on_grid`; `keyboard` = `on_grid` > 0.5. `kbd_step_frac`: fraction of moving updates whose raw `upd` is an exact multiple of 1.5°.
- `secs_trial`: median over blocks of (finishBlock − startBlock)/100 s from `load_events()`.
- PCs: `PC1`–`PC3` in `tables/participant_metrics_with_pcs.csv`. Signs are set so that + means larger tracking error, larger learning rate and more no-move respectively.

## Modelling implications

- Fit per-participant parameters. The traits are highly reliable (split-half ≥ 0.9), so pooling across participants will average over really different behaviour (e.g. 0.3 %–70 % no-move trials, P(large) 0.00–0.97).
- What separates good from bad participants is **update noise / tracking precision**, not the gain. A model with a deterministic delta rule and a free learning rate will not capture between-person score differences. It needs a per-person update/motor noise term, and ideally a pace or attention covariate. Gain and noise are separate dimensions (PC2 vs PC1).
- **Win-stay** (no move after a hit, especially a central hit) is a major, person-specific component of the update rule (P(no move | hit) 0.01–0.91, against 0.04 after misses). It needs an explicit mechanism, such as a hit-gated update or a dead zone, rather than being absorbed into a lower learning rate.
- Do not try to estimate individual regime-specific learning rates: LR low − LR high is unreliable (0.36) and ≈ 0 on average.
- The width choice needs a per-person bias term (fixed-small, fixed-large, mixed) on top of any regime- or uncertainty-driven component. Some participants switch width between blocks rather than with the regime, and 3 change width policy discretely mid-session (s13, s10, s15). Consider letting the width bias vary by block, or excluding or flagging these participants.
- Treat block 0 as warm-up (−55 points vs later blocks). s21's blocks 0–1 (−70, 10 points; track SD 59° and 56°) look like task confusion; consider excluding them in sensitivity analyses.
- Device matters for the motor layer (keyboard positions are on a 1.5° grid; mouse users over-update more), but not for score once precision is accounted for.

## Caveats and checks

- The score offset was checked: block score = 110 + sum of trial points for all 450 blocks (`counterfactual_width.py`). The per-participant mean score reproduces the brief (447 ± 11).
- Device: the per-block `on_grid` table (`tables/device_by_block.csv`) shows no participant switching device for a whole block. s8 (keyboard) has 3 blocks with off-grid stretches. In blocks 1 and 7 these are pure 1.5° steps from an off-grid origin (one mouse/trackpad nudge, then keys). In block 5 about half of 54 off-grid updates are non-1.5° moves, i.e. real mouse use for ~25 trials. Overall, 96 % of s8's moving updates are 1.5° multiples. s4 (mouse) sits motionless at 0° for its first 18 trials of block 7; that is where its on-grid values come from.
- The tracking error ↔ update noise link is partly mechanical, since noisy updates produce noisy paddle positions. The informative part is that the *slope* does not matter (ρ = 0.02). Update noise includes no-move trials and occasional wrap-related large errors; the robust MAD version gives the same picture (ρ = 0.80 with track SD).
- The regression attribution uses n = 30 with collinear predictors (s/trial vs track SD ρ = 0.77; P(large) vs width sens). The dominance shares are descriptive. The behavioural-only model (update noise, LR, no-move, P(large), width sens, device, pace) gives R² = 0.85, with update noise, P(large) and width sensitivity significant and LR, no-move and device not.
- The width counterfactual holds placements fixed, but placement might differ under a different width (e.g. less care with the large paddle). It is an approximate bound and not a policy evaluation.
- Strategy-change flags come from a best single split over blocks 3–12 of per-block metrics, compared with 1,000 block-order permutations. Flags need p < 0.01 plus a minimum size (Δ P(large) > 0.3, Δ no-move > 0.25, Δ LR > 0.2). With 120 tests about 1 false positive is expected at p < 0.01, but the three width flips are unambiguous (Δ 0.68–0.97). `tables/strategy_change_scan.csv` has all of them.
- Nulls: learning rate vs score ρ = −0.00 (a quadratic lr→track SD fit hints at a weak optimum near 0.57, R² for score 0.14); no-move vs score ρ = −0.01; device has no effect beyond tracking and pace (p = 0.71); clustering is no better than a Gaussian null (k = 2–5, p ≥ 0.13). Bimodality coefficients are > 0.555 only for width sensitivity (0.58) and switch rate (0.59), and both are driven by the fixed-width group.
- s14's `hit_large` (0.50) rests on only a handful of large-paddle trials; ignore it.
