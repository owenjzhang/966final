# Section 06 — Paddle location: how participants track the mean

Scripts (run in order; later ones read tables written by earlier ones): `a01_moves.py`, `a02_lr.py`,
`a03_mixture.py`, `a04_kernel.py`, `a05_tracking.py`, `a06_dynamics.py`, `check_regime_lr.py`
(helpers in `loc_common.py`). Every printed number is in `tables/a0*_*.txt` / `check_regime_lr.txt`.

Definitions used throughout. `upd_c[t]` = circular paddle displacement from trial t to t+1, i.e. the
update made after seeing beam t. There are 44,550 such updates (the last trial of a block has none).
`pe[t]` = beam − paddle on trial t. A **move** is |upd_c| ≥ 1.5° (one keyboard step; this also removes
mouse jitter). **Learning rate (LR)** = the per-participant OLS slope of upd_c on pe through the origin,
Σ(u·pe)/Σpe², unless stated otherwise. "Regime" = the generative SD on trial t, which participants never
see. n = 30 participants. Values are mean ± s.e.m. across participants unless marked "pooled".

## Headline findings

- **[interesting] The learning rate does not change with the variance regime.** LR is 0.54 ± 0.03 in
  low variance and 0.56 ± 0.02 in high variance (paired t p = 0.20; 15/30 participants lower in high).
  The steady-state Kalman gains are 0.75 and 0.39, a ratio of 0.52. The participants' median high/low
  ratio is 1.01. So people under-update when variance is low and over-update when it is high.
  - The null holds for every estimator tried: ratio of sums, moves only, |pe| ≤ 90°.
  - It holds on trials ≥ 5 after a switch: 0.52 vs 0.54, p = 0.33.
  - It holds around switches: the LR does not change from before to after a switch, in either
    direction.
  - At matched |pe|, LR in the high regime is lower by 0.02–0.08. That gap disappears once paddle width
    is controlled: the pe × high interaction is −0.002 ± 0.015, p = 0.91.
- **[interesting] The paddle width chosen on trial t predicts the next location update more than the
  regime does.** After a large paddle, LR is lower by 0.13 ± 0.02 (small 0.62 vs large 0.49; 27/30
  participants). This holds at matched |pe|:
  - |pe| ≤ 30° (both widths hit): 0.16 ± 0.03.
  - |pe| > 60° (both widths miss): 0.10 ± 0.03.
  - 30–60° (small misses, large hits): 0.19 ± 0.03.

  So most of the "less updating after a hit" effect comes from |pe| and width. Any reward effect on
  top is small, ≈ 0.03–0.08.
- **[basic] About a third of updates are exactly zero.** Pooled, 30.2 % of updates are exactly 0 and
  32.6 % are < 1.5°.
  - Per participant, the < 1.5° fraction is 0.33 ± 0.04, ranging from 0.03 to 0.71.
  - Keyboard users (0.34) and mouse users (0.31) do not differ (Mann–Whitney p = 0.65).
  - P(move) is much lower after a hit (0.58) than after a miss (0.95).
  - P(move) is also lower after a large paddle, and lower right after a no-move trial. With log|pe|
    controlled, the logit coefficient for "moved on the previous trial" is +1.09 ± 0.09, positive in
    29/30 participants.
- **[interesting] The dead zone is soft and wide, and it accounts for the rise of LR with |pe|.**
  - P(move) rises smoothly from 0.34 at |pe| < 5° to 0.96 at |pe| > 60°.
  - The |pe| at which a participant reaches P(move) = 0.5 has median 10° (IQR 1–18°, range 0–41°).
  - Over all trials, LR climbs from ≈ 0.3 (|pe| < 5°) to ≈ 0.6 (|pe| > 60°).
  - Among moved trials only, LR is flat at ≈ 0.6 beyond 30°.

  So the conditional mean update is convex near zero (the dead zone) and linear after that. It does
  not saturate up to ≈ 100°.
- **[interesting] When people move, the step is partial, and its size has a single mode rather than
  being 0-or-1.** Breakdown for |pe| > 10°:

  | update | share |
  | :-- | :-- |
  | no move | 23 % |
  | partial (ratio 0.25–0.75) | 41 % |
  | ≈ full (0.75–1.25) | 20 % |
  | tiny (< 0.25) | 7 % |
  | overshoot (> 1.25) | 5 % |
  | away from the beam | 3 % |

  - Among moved trials, the ratio update/pe has median 0.59 (IQR 0.38–0.85).
  - The per-participant mode is 0.54 (IQR 0.44–0.62). Only 2/30 participants have a mode near 1.
  - Only 8 % of updates land within 3° of the last beam.

  The pattern is therefore a spike at 0 plus a broad partial update with one peak. It is not a mixture
  of 0 and 1.
- **[interesting] Individual differences in LR come from step size, not from how often people move.**
  - Across participants, LR correlates with LR on moved trials (ρ = 0.90). It does not correlate with
    P(move) (ρ = 0.26, p = 0.17).
  - LR is a stable trait: split-half r (odd vs even blocks) is 0.90, and LR ranges from 0.38 to 0.81.
  - The individual regime effect (LR low − LR high) is not reliable: split-half r = 0.24.
- **[interesting] Looking further back than one trial, the updates follow a plain delta rule.**
  - A free kernel over the last 8 beams has weights 0.54, 0.24, 0.10, 0.05, 0.03, …
  - These are almost exactly α(1−α)^k with α = 0.545 (R² 0.889, vs 0.891 for the free kernel).
  - The kernel is the same in both regimes (α = 0.544 in each).
  - There is no momentum. The coefficient on the previous update is 0.001 ± 0.009; on the previous pe,
    0.008 ± 0.006.
  - A skipped update is not made up later. After a no-move, the weight on the previous beam is
    0.018 ± 0.013. A model with a hidden belief that the paddle later catches up to predicts 0.23. A
    model in which the paddle is the belief predicts 0.00.
- **[basic] Tracking error and lag.** The RMS of paddle − generative mean is 23.8 ± 0.5° in low
  variance and 30.8 ± 0.8° in high variance. Reference rules run on the same beams:

  | reference rule | low | high |
  | :-- | :-- | :-- |
  | noiseless delta rule, α = 0.55 | 18.6° | 24.4° |
  | regime-aware Kalman gains | 18.0° | 23.2° |
  | jump to the last beam | 19.4° | 33.0° |

  - Participants are 5–6° worse than a noiseless delta rule with their own α. Using the wrong α costs
    only ≈ 1°.
  - The paddle lags the mean exactly as a delta rule does. Signed error against the recent drift
    direction is −12.0° (delta rule: −11.9°).
  - There is no constant bias: the mean signed error is +0.6°.
- **[basic] There is no learning across the session.** LR is flat over the 15 blocks (slope
  −0.003 ± 0.002 per block, p = 0.19) and within blocks. Blocks 0–2 vs 12–14: 0.57 vs 0.54, p = 0.48.
  The regime difference does not emerge with practice either.

## Section draft

The paddle position is the main response that learning models get fitted to. This section describes
the raw update `upd_c` (paddle on trial t+1 minus paddle on trial t) and how it relates to the
prediction error `pe` on trial t. As a reference point, a Kalman filter tuned to the task would update
by a fixed fraction of the error: 0.75 in the low-variance regime and 0.39 in the high-variance one.

**No-move trials.** A third of the updates are zero (`f1_moves`). On 30 % of trials the paddle stays
exactly where it was, and participants range from 3 % to 70 %. This is not a keyboard artefact.
Keyboard users (1.5° steps) and mouse users have similar rates, and mouse users rarely make jitter moves
below 1.5° (4.7 % of their trials).

Whether the paddle moves depends smoothly on |pe| (`f1_moves` b). About a third of trials with
|pe| < 5° still produce a move, and almost all trials with |pe| > 60° do. For the median participant
the 50 % point is around 10°. A hit makes a move less likely (0.58 vs 0.95). Part of this is |pe| and
part is the large paddle: at the same |pe|, participants move less often after a large paddle.
No-moves also cluster in time: one no-move makes another more likely, even at the same |pe|.

**Update vs prediction error.** `f2_update_vs_pe` shows, for each regime, the distribution of the
update at each value of pe. It has two parts: a horizontal band at zero (the no-moves) and a diagonal
ridge between "no update" and "full update". The mean update is close to linear in pe. Its slope is
shallower than 0.75 in low variance and steeper than 0.39 in high variance.

Plotted against |pe| (panel c), the effective LR rises from about 0.3 to 0.6. The rise comes entirely
from the dead zone. On trials with a move, LR is about 0.6 at every |pe| above 30°. There is no
saturation for large errors.

**Estimator.** I use the OLS slope through the origin, for three reasons:

- for a Kalman or delta-rule learner, it equals the gain;
- it is not inflated by the ratio update/pe on trials where |pe| is tiny;
- the fitted intercepts are negligible (median |intercept| 0.4°).

Other estimators rank the participants the same way (ρ ≥ 0.88 for Huber and ratio-of-sums), but they
give different levels (`f3_lr_per_participant` c). The median of single-trial ratios is pulled toward
0 by the no-moves (mean 0.43), and the moves-only slope is higher (0.62). When comparing with the
paper's "apparent learning rate" or with a model, apply the same estimator to simulated data.

**Regime.** The central fact is that the LR is the same in both regimes: 0.54 vs 0.56
(`f3_lr_per_participant` a). Normatively it should halve. Participants' LRs correlate strongly across
regimes (ρ = 0.74), and each regime has the higher LR for about half of the participants. The small
matched-|pe| reduction in the high regime goes away once paddle width is in the regression.

Paddle width has the strong relation (`f3_lr_per_participant` b). After choosing the large paddle,
participants update by about 0.13 less of the error at the same |pe|, whether that trial was a hit or a
miss. Participants choose the large paddle when they feel uncertain. So width is the one place where
something like regime shows up in the location updates.

**What a single update looks like.** Suppose people made all-or-none updates. Then the average LR of
~0.55 would describe no individual trial. `f4_ratio_mixture` and `f5_ratio_per_participant` show this
is not the case. Apart from the spike at zero, the single-trial ratio update/pe has a broad distribution
with one peak near each participant's own LR (per-participant mode 0.54). Only two participants have
their mode near 1, and only 8 % of updates land on the beam.

Participants differ in the weight on the zero spike. For some it dominates (e.g. P04, P17, P19, P29).
Others almost always move (P00, P03, P05). The spread of LR across participants comes from how far they
move, not from how often.

**Memory beyond one trial.** Alternatives to a delta rule would give earlier beams extra weight. Three
such alternatives are momentum, trend extrapolation, and a hidden belief that the paddle catches up to
later. The data show none of them:

- The kernel on the last 8 beams (`f6_kernel` a) is the exponential kernel of a delta rule with
  α ≈ 0.54, the same in both regimes.
- The previous pe and the previous update add nothing.
- After a no-move, the next update does not include the skipped error (`f6_kernel` b). A hidden-belief
  model predicts a weight of 0.23; the data give 0.02.
- Successive updates are slightly anti-correlated (r = −0.14), as a delta rule predicts.

**Tracking quality.** Participants track the mean with an RMS error of 24° (low) and 31° (high)
(`f7_tracking`). That is 5–6° worse than a noiseless delta rule with the same α on the same beams.
Using one α in both regimes costs only about 1° compared with the best α per regime (0.70 / 0.40). Most
of the excess error therefore comes from trial-to-trial variability in the updates, not from the wrong
gain. The paddle lags the mean by as much as a delta rule with α ≈ 0.55 would, about 0.85 trials.

**Dynamics.** The LR does not change around variance switches (`f8_lr_dynamics` a). On low-to-high
switches, |pe| jumps from about 19° to 35° immediately, and the LR stays at 0.53–0.55. LR does not
change across blocks or within blocks either (`f8_lr_dynamics` b, c).

## Figures

- `figs/f1_moves.pdf`
  - (a) Fraction of updates with |upd_c| < 1.5° per participant, sorted. Bars: violet = keyboard,
    yellow = mouse. Black dots = fraction exactly 0.
  - (b) P(move ≥ 1.5° after trial t) against |pe| on trial t, by regime (blue low, orange high). Thin
    lines = the 30 participants (bins with ≥ 5 trials); thick = mean ± s.e.m. The x axis is linear
    below 10° and logarithmic above.
  - (c) Pooled density of |update| on moved trials, keyboard vs mouse (3° bins).
  - *Takeaway: a third of trials have no move, P(move) grows smoothly with |pe|, and individuals differ
    enormously.*
- `figs/f2_update_vs_pe.pdf`
  - (a, b) Pooled distribution of the update at each pe, for the low and high regime. Each 4° pe column
    is normalised; columns with < 40 trials are hidden.
    - Black = mean over participants of each participant's binned mean update (10° bins, ≥ 5 trials;
      shown where ≥ 15 participants contribute).
    - Green = Kalman-gain line. Dashed = full update.
  - (c) LR in |pe| bins, computed per participant as Σ(upd·sign pe)/Σ|pe|; mean ± s.e.m., n = 30.
    Solid = all trials, dotted = moves only. Dashed horizontals = Kalman gains.
  - *Takeaway: the mean update is roughly linear with slope ≈ 0.55 in both regimes, and the rise of
    LR with |pe| is the dead zone.*
- `figs/f3_lr_per_participant.pdf`
  - (a) Per-participant LR (OLS through the origin) in the low vs high regime. Lines connect
    participants; black = mean ± s.e.m.; green stars = Kalman gains 0.75 / 0.39.
  - (b) LR after a small paddle (green) vs a large one (magenta), within three |pe| bands: ≤ 30° (both
    widths hit), 30–60° (small misses, large hits), > 60° (both miss). Lines connect participants;
    n = 28–29 per band.
  - (c) Five LR estimators per participant. Dots coloured by device; black = mean ± s.e.m.
  - *Takeaway: no regime adaptation, a strong width effect, and the LR's level depends on the
    estimator.*
- `figs/f4_ratio_mixture.pdf`
  - (a) Pooled histogram of the single-trial ratio update/pe for |pe| > 10°, by regime. Values are
    clipped to [−0.5, 1.8], and the bin at 0 contains the no-moves. Dashed = mean OLS LR.
  - (b) For each participant (sorted by LR), the fraction of |pe| > 10° trials in each update category.
    Black line = LR.
  - *Takeaway: a spike at 0 plus a broad partial update with one peak, not a mixture of 0 and 1.*
- `figs/f5_ratio_per_participant.pdf`
  - The same histogram as f4a for each of the 30 participants: 0.1-wide bins, density, blue low and
    orange high. Dashed = that participant's LR; labels give the device.
  - *Takeaway: every participant shows the same two-part shape, with very different weight on the
    zero spike.*
- `figs/f6_kernel.pdf`
  - (a) Weights of the last 8 beams in paddle[t+1]. The regression is relative to paddle[t−7], done
    per participant on windows that lie entirely within one regime. Thin = participants, thick =
    mean ± s.e.m.
    - Dotted black = best exponential kernel (delta rule, α = 0.54).
    - Green = delta rules with the Kalman gains.
  - (b) Per-participant weight on (beam[t−1] − paddle[t]) in the regression upd ~ pe + that term,
    split by whether the paddle moved after trial t−1. Red = mean ± s.e.m.
    - Green diamond and violet triangle = the same regression on two simulated dead-zone models
      (α = 0.55, each participant's own P(move) curve).
    - Diamond: a hidden belief keeps updating, and the paddle later catches up to it.
    - Triangle: the belief equals the paddle.
  - *Takeaway: a delta rule that does not depend on the regime; a skipped update is lost.*
- `figs/f7_tracking.pdf`
  - (a) RMS(paddle − generative mean) per participant and regime, over trials ≥ 5 of each block.
    Reference rules are simulated on the same beams and starting points, without motor noise.
  - (b) Regression of paddle − mean on the last 7 generative steps (per participant, mean ± s.e.m.),
    compared with a delta rule (α = 0.55) and with Kalman gains 0.75 / 0.39.
  - *Takeaway: tracking is 5–6° worse than a noiseless delta rule, and the lag is the delta rule's
    lag.*
- `figs/f8_lr_dynamics.pdf`
  - (a) LR (OLS) by trial relative to a variance switch. Lag 0 = the first trial of the new regime.
    Each lag uses only trials in the run just before or just after that switch, and needs ≥ 8 trials
    per participant. Mean ± s.e.m., n = 30, 77.6 switches per participant. The Kalman gains are shown
    as step functions.
  - (b) LR by block and regime.
  - (c) LR by bin of trial within the block.
  - *Takeaway: the LR does not respond to switches, practice, or position in the block.*

## Tables

Learning rate (OLS, no intercept) by condition, mean ± s.e.m. over 30 participants:

| condition | LR | note |
| :-- | :-- | :-- |
| all trials | 0.554 ± 0.022 (range 0.38–0.81) | |
| low variance | 0.540 ± 0.026 | Kalman 0.75 |
| high variance | 0.561 ± 0.022 | Kalman 0.39 |
| after small paddle | 0.619 ± 0.021 | |
| after large paddle | 0.491 ± 0.026 | |
| after hit | 0.424 ± 0.033 | confounded with \|pe\| and width |
| after miss | 0.604 ± 0.023 | |
| moves only | 0.616 ± 0.022 | |
| keyboard / mouse | 0.51 / 0.60 | MWU p = 0.14 |

Single-update categories for |pe| > 10° (fraction of trials, mean over participants [range]):

| category | fraction |
| :-- | :-- |
| no move | 0.23 [0.01–0.63] |
| away from the beam | 0.03 [0.00–0.18] |
| tiny (ratio 0–0.25) | 0.07 |
| partial (0.25–0.75) | 0.41 [0.16–0.66] |
| ≈ full (0.75–1.25) | 0.20 [0.04–0.39] |
| overshoot (> 1.25) | 0.05 |

Tracking RMS error (deg), trials ≥ 5:

| rule | low | high |
| :-- | :-- | :-- |
| participants | 23.8 ± 0.5 | 30.8 ± 0.8 |
| delta α = 0.55 (noiseless) | 18.6 | 24.4 |
| best fixed α (0.70 / 0.40) | 18.0 | 23.3 |
| Kalman gains 0.75 / 0.39 | 18.0 | 23.2 |
| last beam (α = 1) | 19.4 | 33.0 |

CSV files, all in `tables/`:

- `lr_estimators_per_subject.csv`
- `lr_by_regime_per_subject.csv`
- `lr_vs_abs_pe.csv`
- `lr_by_band_width.csv`
- `moves_per_subject.csv`
- `mixture_categories_per_subject.csv`
- `kernel_*.csv`
- `tracking_rms_per_subject.csv`
- `event_locked_switch.csv`

## Modelling implications

- **Delta rule.** A fixed-α delta rule with α ≈ 0.55, the same in both regimes, captures the mean
  update, the kernel over past beams, the lag, and the absence of momentum. A model that adapts its
  gain to the variance regime (for example a Kalman filter with regime inference) predicts a 2× change
  in gain, and that change is not in the data. Such a model has to explain why it is missing, for
  instance through misestimated noise or because regime inference does not reach the gain.
- **Response stage.** A separate response stage is essential, with these features:
  - about 30 % zero updates;
  - P(move) increasing smoothly with |pe| (50 % point ≈ 10°, very large individual differences);
  - no-moves that cluster in time;
  - fewer moves after hits and after large paddles.

  Model the "move or not" decision separately from the step size.
- **No-moves are lost updates.** Either the paddle is the belief, or the belief is not updated on those
  trials. The data reject a model in which an internal belief keeps updating and the paddle catches up
  later.
- **Step size.** Given a move, the step is a noisy partial update: large spread of the ratio, 5 %
  overshoot, 3 % away from the beam. A reasonable likelihood is Gaussian update noise around α·pe plus
  a zero-inflation component. An all-or-none (0/1) mixture is not.
- **Width and location are coupled.** The paddle width on the current trial strongly predicts the next
  location update (−0.13 in LR). Joint models of width and location should allow for this coupling.
  Treating them as independent readouts of one belief would miss it.
- **Same estimator on data and simulations.** LR values from 0.43 to 0.62 come out of the same data
  depending on the estimator, so compare data and models through the same estimator applied to
  simulated data.
- **Per-participant parameters, no time trends.** Changes over the session and within blocks can be
  ignored for location updating. Between-participant differences in LR are large (0.38–0.81) and
  stable (split-half r = 0.90), so fit per-participant parameters.

## Caveats and checks

- **The regime null was checked five ways:**
  - with 5 estimators;
  - on trials ≥ 5 into a run;
  - in a per-participant regression with width and |pe| interactions (pe × high = −0.002 ± 0.015);
  - event-locked around switches;
  - against re-derived normative values: gains 0.750 / 0.390, predictive SD 20.0 / 38.4.

  All agree.
- **Regime is the true hsd on trial t**, which participants never see. The within-run analyses show
  this is not hiding an adaptation that appears with a delay.
- **Hit vs miss is fully determined by |pe| and width** (a hit means |pe| ≤ width/2). An outcome effect
  can only be separated in the 30–60° band, and there it is confounded with width. Width also matters
  where the outcome is fixed. The residual reward effect (≈ 0.03–0.08) is an estimate, not a clean
  test.
- **Definition of "no move".** Keyboard users can only move in 1.5° steps, so for them "no move" is
  unambiguous. For mouse users I used |upd| < 1.5°. The pooled fractions with exactly zero, < 0.5° and
  < 1.5° are 30.2 / 31.2 / 32.6 %, so the threshold matters little.
- **`upd` vs `upd_c`.** The raw unwrapped `upd` and the circular `upd_c` differ on 0.5 % of trials; on
  those trials the raw angle records a rotation the long way round. All analyses use `upd_c`. 2.7 % of
  moves exceed 90°.
- **Start of a block.** The first update of a block is large because of the initial paddle placement:
  median |upd| is 22° after trials 0–2 vs 9° later. Tracking-error numbers exclude trials 0–4. LR in
  the first 10 trials (0.59) is not significantly different from later (0.54, p = 0.12).
- **Reference simulations** (delta rules, dead-zone models) use the participants' actual beams and
  initial paddles. They are reference lines, not fitted models.
- **Null results:**
  - no momentum;
  - no lagged-pe effect;
  - no change in P(move) or LR across blocks;
  - no keyboard/mouse difference in no-move rate or LR (p ≥ 0.14);
  - no constant directional bias.
