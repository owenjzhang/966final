# Shared brief — random-walk experiment data overview

## What we are making and for whom

Owen is a student doing a computational-cognitive-science final project (MIT 9.66) that models human
behaviour in the **random-walk experiment (Experiment 2)** of Foucault, Weber & Hunt (2026, eLife),
"Environmental dynamics shape human learning: change points versus random walks". He asked for a PDF
that is a **comprehensive overview of the data**, so that he understands the data as well as possible:

1. the basic overview material that gives him a solid footing and a general sense of the data, and
2. the *interesting* things — structure, regularities, quirks, surprises, traps — that give a deeper
   understanding and that someone about to model this data would want to know.

You own one section of that overview. Think from Owen's point of view: what would he want to know about
this slice of the data, what would surprise him, what would bite him later if nobody told him? Be
curious: follow up on anything odd you see. Negative results ("I checked X, there is nothing") are worth
one line each. Describe the data; do not fit elaborate cognitive models (simple descriptive regressions
are fine).

You are one of ~13 parallel analysts, each with a different section. Stay inside your section's scope
(listed in your prompt); a neighbouring topic gets one sentence at most. I (the lead) assemble the PDF
from everyone's `findings.md` and figures.

## Hard rules

- Work only inside your own folder `/Users/owenjz/Workspace/Docs/966/final/scratch/claude/<your_section>/`.
  Read-only everywhere else. Do not modify `shared/`.
- **Ignore existing project work**: do not read `966/final/bayes/`, `proposal/`, `visualize/`,
  `notes.*`, `tldraw/`. Only the raw data, `shared/`, and (for task context only) the paper text at
  `scratch/claude/paper.txt` are in bounds.
- Only Experiment 2 (`data/random-walk-env`). Ignore the change-point experiment.
- Compute: keep it light and single-process (at most 2 worker processes). Many analysts run at once on
  one laptop. No job should run longer than a few minutes.
- No network access needed. Python 3.13 with numpy, pandas, scipy, matplotlib, statsmodels, sklearn.
- Every number you report must come from code you ran and saved in your folder. Re-derive, don't guess.
  If a number looks surprising, check it a second way before reporting it.

## The task (what participants did)

"Capture the beams": on each trial the participant positions a **paddle** on a circular ring (0–360°)
and picks its **width** — small (60°) or large (120°) — to predict where the next **beam** will land.
After they confirm, the beam appears. Points: **+10** if captured with the small paddle, **+5** if
captured with the large paddle, **−10** on a miss. Each block starts at 110 points. 30 participants ×
15 blocks × 100 trials = 45,000 trials. Bonus = £0.0005 per point. Self-paced (~1.5 s/trial).
Controls: keyboard (left/right arrows rotate, up/down change size, space confirms) or mouse/touchpad
(cursor rotates, scroll changes size, click confirms).

Generative process (hidden from participants):
- Beam angle `obs[t]` ~ wrapped Normal(`hmean[t]`, `hsd[t]`²).
- `hmean` follows a wrapped Gaussian **random walk with step SD 15°** per trial (stored rounded to integer degrees),
  initial value uniform on the circle.
- `hsd` switches between **10 (low)** and **30 (high)**; nominal switch probability 1/16 per trial, but
  run lengths were constrained to **5–40 trials**; initial state 50/50.
- Participants were told the mean changes gradually and that the star has a focused and a diffuse state
  that switch occasionally; they were NOT told rates, magnitudes, or variance levels.

Paper-reported Exp 2 summary: beams captured 77 ± 1 %, small/large paddle 54/46 ± 5 %, score 447 ± 11
points per block (mean ± s.e.m. over participants).

## Data you should use

Load the pre-built tidy tables (validated: block scores reconstruct exactly from the trials):

```python
import sys; sys.path.insert(0, '/Users/owenjz/Workspace/Docs/966/final/scratch/claude/shared')
from common import *          # load, load_events, cdiff, sem, boot_ci, C, CAT, SEQ, DIV, FULL_W, HALF_W, save, panel_label
T, B = load()
```

`T` (45,000 rows; one row per trial). Timing convention: on trial `t` the participant sets the paddle
(`betloc`, `betwid`) **before** seeing `obs[t]`; `obs[t]` was drawn from (`hmean[t]`, `hsd[t]`).

| column | meaning |
| :-- | :-- |
| `sub_id`, `sub` | Prolific-style pseudonymous ID; `sub` = 0..29 index (order of `subjects.csv`) |
| `block`, `trial`, `gtrial` | 0-based block (0–14), trial in block (0–99), `gtrial = 100*block + trial` |
| `seq` | sequence ID 0..99 — **only 100 distinct stimulus sequences exist; they are reused across participants** (each participant sees 15 distinct ones) |
| `obs`, `hmean`, `hsd`, `hi` | beam angle, generative mean, generative SD (10/30), `hi = (hsd==30)` |
| `betloc_raw` | paddle centre as stored: an **unwrapped** angle (range about −356…+359; can accumulate turns) |
| `betloc` | `betloc_raw % 360` |
| `betwid`, `large` | paddle width 60/120 (stored as 59.999…/119.999…, rounded here); `large = (betwid==120)` |
| `pe` | prediction error = `cdiff(obs, betloc)` (signed, degrees) |
| `err_mean` | tracking error = `cdiff(betloc, hmean)` |
| `noise` | `cdiff(obs, hmean)` |
| `hit`, `points` | captured iff `abs(pe) <= betwid/2`; +10/+5/−10 |
| `upd`, `upd_c` | update made after seeing `obs[t]`: `betloc[t+1] − betloc[t]`, from raw unwrapped values (`upd`) or shortest circular path (`upd_c`); NaN on the last trial of a block |
| `next_large`, `prev_large`, `prev_hit`, `prev_pe` | within-block shifts (NaN at block edges) |
| `d_hmean` | random-walk step into trial t: `cdiff(hmean[t], hmean[t−1])` |
| `hsd_switch` | 1 if `hsd[t] != hsd[t−1]` (within block) |
| `on_grid` | 1 if `betloc_raw` is a multiple of 1.5° (keyboard steps); per-participant mean is ~1 for keyboard users and ~0 for mouse users |

`B` (450 rows): `sub_id, sub, block, seq, score, pounds, totalScore, totalPounds`.
`load_events()` → dict `sub_id` → events (`startConsent, didAcceptConsent, startInstructions,
viewInstruction, submitQuizAnswers, startBlock, finishBlock`), each a list of `[time_ms_since_page_load, value]`.
There is **no per-trial timing** in the public data (only block start/finish).
Raw files: `/Users/owenjz/Workspace/Docs/966/final/data/random-walk-env/` (+ `data/README.md`).

A learning-rate style quantity, when you need one: `upd_c / pe` on the same row (update after trial t
divided by the prediction error on trial t). Everything is circular: always use `cdiff`.

Reference values under a known-regime steady-state Kalman filter (q = 15², r = 10² or 30²) — verify if
you rely on them: optimal gain 0.75 (low) / 0.39 (high); one-step predictive SD of the next beam 20.0°
(low) / 38.4° (high). The small paddle covers ±30°, the large ±60°.

## Statistics conventions

- The unit of inference is the **participant (n = 30)**, not the trial. Compute a statistic per
  participant, then report mean ± s.e.m. across participants (and/or median [IQR], range), with a
  bootstrap 95 % CI or a paired t / Wilcoxon test over participants when you make a claim. Pooled-trial
  numbers are fine as descriptives if labelled as pooled.
- Always state the exact definition and denominator behind a number (e.g. "updates with |upd_c| < 0.01°").
- Show the participant-level spread (dots/thin lines for the 30 participants) wherever feasible.

## Figure conventions (for a printed/letter-size PDF, light background)

- `from common import *` already applies the house style. Don't override fonts/sizes/colours.
- Sizes: full width `figsize=(FULL_W, h)` (6.5 in) or half width `(HALF_W, h)` (3.2 in). Figures are
  included at natural size, so do not make them larger. Typical heights 2.2–4.5 in; multi-panel
  small-multiples (e.g. 30 participants, 5×6) may be up to 8 in tall.
- Semantic colours from `C` — use the same role everywhere: `C['lo']` blue = low-variance regime,
  `C['hi']` orange = high-variance regime, `C['small']` green = small paddle, `C['large']` magenta =
  large paddle, `C['human']` ink = participants, `C['ideal']` aqua = ideal/normative benchmark,
  `C['kbd']` violet = keyboard users, `C['mouse']` yellow = mouse users, `C['grey']`/`C['light']` for
  context. In raw time-series plots: `C['obs']` grey dots = beams, `C['hmean']` violet line =
  generative mean, `C['paddle']` orange band = paddle. Magnitude → `SEQ` colormap; signed → `DIV`.
- One y-axis per panel (never dual axes). Thin marks, no chart borders, solid hairline grid (already
  styled). ≥2 series → a legend or direct labels. Axis labels with units (deg, trials, points). Short
  bold panel titles stating what the panel shows; panel letters via `panel_label(ax, 'a')`.
- No number on every data point. Rasterize dense scatters (`rasterized=True`).
- Save with `save(fig, '<your_section>/figs/<name>')` → writes `.pdf` (vector) and `.png`.
- **Look at every PNG you produce** (Read tool) and fix overlaps, clipped labels, unreadable panels
  before finishing. Prefer 3–6 strong figures over many weak ones; each figure must earn its place.

## Deliverables (in your folder)

1. Scripts that regenerate everything (`*.py`), figures in `figs/`, any tables as CSV in `tables/`.
2. **`findings.md`** with exactly these parts:
   - `## Headline findings` — 5–12 bullets, most important first, each with the concrete numbers,
     definitions, and n. Mark each as **[basic]** (orientation) or **[interesting]** (deeper/surprising).
   - `## Section draft` — the prose for your section as you would want Owen to read it (roughly
     500–1100 words, plain and direct, numbers inline, refer to figures by file name). Explain what
     each analysis is and why it matters before giving the result. No hype, no filler.
   - `## Figures` — for each figure: file name, a full self-contained caption (what is plotted, units,
     n, error bars), and the one-sentence takeaway.
   - `## Tables` — small markdown tables worth printing (≤ 12 rows each; bigger ones as CSV with a pointer).
   - `## Modelling implications` — bullets: what a modeller of this data should take from your section.
   - `## Caveats and checks` — how you sanity-checked the key numbers; anything uncertain; nulls.
3. Your final message back to me: ≤ 250 words — the 3–5 most important findings with numbers and
   anything that contradicts this brief or that another section should know. The detail lives in
   `findings.md`.
