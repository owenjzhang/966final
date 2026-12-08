# Section 02 — The session timeline (event logs)

Scripts: `analysis.py` (all numbers; output in `analysis_out.txt`), `checks.py` (robustness; `checks_out.txt`), `extra.py` (`extra_out.txt`), `figures.py`. Blocks are numbered 1–15 in the text (the data's `block` column is 0–14). Participant numbers are the `sub` index 0–29.

## Headline findings

- **[basic]** The event file has 7 event types and nothing else: `startConsent`, `didAcceptConsent`, `startInstructions` (1 each, value `null`), `viewInstruction` (value = instruction page index 0–14; 16–256 per participant, median 38), `submitQuizAnswers` (value = list of 4 answer letters; 1–13 per participant, 64 total), `startBlock`/`finishBlock` (value = 0-based block index; exactly 15 each). All 30 logs are complete, in order, with no block starting before the previous one finished and no negative durations. There is no per-trial timing and no end-of-session event after block 15.
- **[basic]** The paper's "2 min 34 s ± 5 s per block" is reproduced exactly as **mean ± s.e.m. over participants of each participant's mean block duration: 154.7 ± 5.5 s** (n = 30), i.e. 1.55 s/trial. But it is skewed: per-participant median 1.46 s/trial, range 1.16–2.52; pooled over 450 blocks the median block is 142 s (min 112 s, max 891 s). A session (page load to end of block 15) takes 57.7 ± 16.5 min (mean ± SD; median 55.5, range 36.9–111.9), of which the 15 blocks are 42.5 min on average (78 % of the session, median).
- **[interesting]** **Block 1 is much slower and pace keeps speeding up.** Block 1: 2.16 s/trial vs 1.50 for blocks 2–15 (paired t = 5.6, p = 5e-6; block 1 is the slowest block for 20/30 participants). After that, participants still speed up by 1.5 % per block (per-participant log-pace slope, 95 % CI −1.1 to −2.0 %; negative for 27/30); blocks 13–15 are 16 % faster than blocks 1–3. Median s/trial falls from 1.96 (block 1) to 1.31 (block 15).
- **[interesting]** **Pace is a stable trait linked to device and performance.** Keyboard users (n = 15, by `on_grid`) are faster than mouse users: 1.40 ± 0.06 vs 1.70 ± 0.08 s/trial (Mann–Whitney p = 0.004), and score more (468 ± 16 vs 425 ± 14 points/block, p = 0.016). Across all 30, slower participants score less (Spearman ρ = −0.56, p = 0.001) and track the generative mean worse (mean |betloc − hmean|: ρ = +0.74, p < 0.001). Pace and device are confounded: within each device group the pace–score correlation is only ρ = −0.24 (p ≈ 0.4, n = 15 each); with both in one OLS, pace keeps the effect and device drops to 0. Slow participants also spent longer on the instructions (ρ = +0.54, p = 0.002).
- **[interesting]** **Within a participant, slower blocks are blocks with more paddle movement, not clearly worse blocks.** After removing the group block profile, the per-participant Spearman ρ between block pace and mean |update| is +0.34 (95 % CI 0.22–0.45; 25/30 positive) and with the fraction of no-move trials (|upd_c| < 0.01°) it is −0.18 (CI −0.30 to −0.06). Pace vs block score: ρ = −0.12 (CI −0.23 to −0.01, Wilcoxon p = 0.045), and p = 0.067 after dropping block 1. Paddle-size choice is unrelated to pace (ρ = −0.04). The block's share of high-variance trials does not predict pace.
- **[interesting]** **The comprehension quiz:** answer key **D, D, A, C**, identical for all 30 (every final submission is DDAC). Only 13/30 passed first time; 12 needed 2 submissions, 2 needed 3, 2 needed 4, and participant 29 needed 13. Q1 is the hard one: 14/30 were wrong on the first attempt (13 of the 20 wrong Q1 answers were "C"). A failed submission sends the participant back to page 0 for a full re-read (always; checked for all 34 failures). The logs suggest only pass/fail feedback: people often changed answers that were already correct, one participant resubmitted an identical wrong answer set, and participant 29's 13 attempts look like trial-and-error search (they cycled through B, C, D on Q3 and changed a correct Q2 several times; the last submissions took 3–5 s on the quiz page).
- **[basic]** Needing more quiz attempts does not predict anything later: score, hit rate, large-paddle use and pace all ρ ≤ |0.13| (p > 0.48). Participant 29 scored 446 points/block, the group median (rank 17/30). Longer total instruction time (including re-reads) goes with lower score (ρ = −0.41, p = 0.023) and lower hit rate, which is mostly the slow-participant trait again.
- **[interesting]** **Long pauses happen, mostly between blocks, but at least one participant paused mid-block.** Between-block breaks: median 6.4 s (IQR 3.5–13.9, n = 420), 19 exceed 60 s; participant 25 took a 17.8-min break before block 13. Inside blocks: participant 14's block 14 lasted 14.8 min (4.7 × their median), and their blocks 4 and 5 lasted 7.9 and 6.6 min. Because only block start/finish are logged, a mid-block pause cannot be located within the block. 9/30 participants spent > 1 min on the consent page (up to 23 min).
- **[basic]** No fatigue or break effect beyond the block trend: the log break length before a block does not predict that block's score (within-participant mixed model, p = 0.24) and the block after each participant's longest break is not worse (+12 ± 15 points, p = 0.41). Longer breaks are followed by slightly slower blocks (p = 0.021). Elapsed minutes add nothing beyond block number (corr(block, elapsed) = 0.92).
- **[basic]** The timer is `performance.now()`-style: timestamps are fractional ms on a 0.1-ms grid for 28 participants and whole ms for participants 24 and 29 (probably a different browser, e.g. Firefox). The first event (`startConsent`) arrives 0.26–10.1 s after page load (median 1.1 s).
- **[basic]** Instruction pages 6 and 7 (interactive pages, probably the paddle practice) re-log `viewInstruction` in bursts (median 5 logs per visit on page 6, up to 16; median gap 31 ms). These 414 repeats (31 % of all `viewInstruction` events) are logging artefacts, not navigation. Participant 29 has one exact duplicate (same time, same page). Real backward navigation is rare: 20/30 never paged back.

## Section draft

**What the event logs are.** The only timing information in the public release is one small event file per participant. It records when the consent page opened and was accepted, when the instructions started, every instruction page shown (`viewInstruction`, value = page index), every quiz submission (value = the four answer letters), and the start and end of each block (value = block index 0–14). Times are milliseconds since the page loaded. The logs are clean: every participant has exactly 15 start/finish pairs in order, there are no overlaps or negative durations, and nothing happens after block 15 finishes. There is no per-trial timing, so "pace" can only be measured at the block level (block duration / 100 trials). Note that block duration includes everything that happened inside the block, pauses included.

**The shape of a session** (`session_gantt`). A typical session is about 55 minutes: roughly 20 s on consent, 6 minutes reading the instructions (median first pass; IQR 4–9 min), a quiz, about a minute on two post-quiz pages, then 15 blocks of about 2.5 minutes with breaks of a few seconds. The 15 blocks are about 78 % of the session. The spread is large (37–112 min). The long sessions come from four sources visible in the figure: long consent pages (four participants spent 14–23 min there, presumably away from the screen), repeated quiz failures, slow participants, and a few long pauses.

**Instructions and the quiz** (`instructions_quiz`). The instructions have 15 pages (0–14). Page 12 is the quiz, and pages 13–14 appear only after passing. Participants spend the longest on page 6 (median 46 s, an interactive page) and on the quiz page (61 s). The quiz has four multiple-choice questions, and the passing answer key is D-D-A-C for everyone. Fewer than half (13/30) passed first time. Q1 caused most failures (14/30 wrong at first, mostly answering C). Q2–Q4 tripped up 3–5 participants each. A failed attempt sends you back to page 0, and the re-read is fast (median 2–4 s per page, about 2.3 min per cycle), so people skim. The answer sequences suggest the quiz only said "fail", not which question was wrong. Participant 29 needed 13 submissions over 24 min and in the end seems to have searched the answer space. This does not matter much for modelling: the number of quiz attempts does not predict later score, hit rate, paddle-size use or pace, and participant 29 is an average performer.

**Pace across the session** (`pace_blocks_breaks`). The paper's 2 min 34 s ± 5 s per block is the mean ± s.e.m. across participants (we get 154.7 ± 5.5 s), and it is pulled up by slow participants and long blocks. The median participant takes 1.46 s per trial. The clearest temporal pattern is that block 1 is slow (2.16 s/trial vs 1.50 for the rest), and pace keeps improving by about 1.5 % per block through block 15 (27/30 participants speed up). The variability is split roughly equally between participants and between blocks within a participant (log-pace variance 0.026 between, 0.030 within). Breaks between blocks are short (median 6.4 s), and 78 of 420 are under 3 s, so most people click straight on. A few are long: 11 participants took at least one break over a minute. Two kinds of outlier matter. Participant 25 took an 18-minute break before block 13. Participant 14 has three blocks lasting 7–15 minutes, which must contain pauses within the block. Those trials cannot be identified from the public data.

**Pace and behaviour** (`pace_vs_performance`). Between participants, pace is a trait that goes with performance: slower people score less (ρ = −0.56) and keep the paddle further from the generative mean (ρ = +0.74). Device is tangled up with this. Keyboard users are 0.3 s/trial faster and score about 43 points more per block, but within each device group the pace–score correlation is weak (ρ = −0.24, n = 15 each). With 30 people we cannot separate "slow" from "mouse". Within a participant, the strongest link is mechanical: blocks in which they moved the paddle more (larger mean |update|, fewer no-move trials) took longer. The slower blocks are only slightly worse (ρ ≈ −0.1, borderline). I found no fatigue signal tied to time: break length, the post-longest-break block, and elapsed minutes do not predict score beyond the block trend.

## Figures

- **`figs/session_gantt.pdf`** — One row per participant (label = `sub` index + K/M for keyboard/mouse by `on_grid`), sorted by total session duration (page load to end of block 15). Light grey = consent page; grey = instructions up to the first quiz submission; tan = instruction re-reads after failed submissions; blue = post-quiz pages 13–14 up to block 1; black/dark grey = the 15 task blocks (alternating shade); gaps = between-block breaks. Red/green ticks = failed/passing quiz submissions. Annotations mark the longest consent page (23 min, participant 23), participant 29's 13 submissions, participant 25's 17.8-min break, and participant 14's 14.8-min block. *Takeaway:* sessions are mostly 40–60 min of evenly paced blocks, and the long sessions come from consent dwell, quiz failures, slow participants and a few long pauses.
- **`figs/pace_blocks_breaks.pdf`** — (a) Seconds per trial (block duration / 100, log axis) for each of the 30 participants across the 15 blocks (thin lines; violet = keyboard, yellow = mouse). Bold = median over participants, dashed = mean. (b) Histogram of the 420 between-block breaks (finishBlock k → startBlock k+1, log axis), with the median line. *Takeaway:* block 1 is ~45 % slower, pace then improves slowly through the session, and breaks are usually a few seconds with a long tail out to 18 min.
- **`figs/pace_vs_performance.pdf`** — (a) Per-participant mean s/trial vs mean block score (points), coloured by device (n = 15 + 15). (b) The same pace vs mean absolute tracking error |betloc − hmean| (deg). (c) Within-participant Spearman ρ between block pace (log s/trial) and block-level measures, after subtracting the group-average block profile from both. Grey dots = participants, black = mean with bootstrap 95 % CI (n = 30). *Takeaway:* slow participants (mostly mouse users) do worse; within a person, slow blocks are mainly blocks with more paddle movement.
- **`figs/instructions_quiz.pdf`** — (a) Number of quiz submissions needed to pass (n = 30). (b) Number of participants wrong on each question at the first attempt (red) and at any attempt (grey); answer key in the axis labels. (c) Time on each instruction page during the first pass (s, log axis; dots = participants, bar = median). Page 0 is the page shown at `startInstructions`, page 12 is the quiz page (time until submission), and pages 13–14 come after the passing submission. (d) Participant 29's 13 submissions, cell = answer given (green correct, red wrong). *Takeaway:* the quiz was a real filter (57 % failed at least once), driven mostly by Q1, and the retry behaviour suggests pass/fail feedback only.

## Tables

Session phases (seconds unless stated; over n = 30 participants; full table `tables/participant_timeline.csv`):

| quantity | median | IQR / range |
| :-- | --: | :-- |
| consent page | 18.9 s | range 1.6–1381 s; 9 participants > 60 s |
| instructions, first pass (to 1st quiz submit) | 6.1 min | IQR 3.9–8.6, range 1.7–35.6 min |
| instructions incl. re-reads (to passing submit) | 8.5 min | range 1.9–44.5 min |
| passing quiz → block 1 start | 55.6 s | range 5.5–412 s |
| mean block duration | 146.0 s | range 115.9–252.3 s (mean ± sem 154.7 ± 5.5) |
| between-block break (pooled, n = 420) | 6.4 s | IQR 3.5–13.9, max 1065 s |
| task (block 1 start → block 15 end) | 40.4 min | range 31.2–66.6 min |
| whole session (page load → block 15 end) | 55.5 min | range 36.9–111.9 min |

Quiz (answer key D D A C; 64 submissions, 34 failed by 17 participants; `tables/quiz_attempts.csv`):

| question | wrong at 1st attempt | ever wrong | wrong answers given (all failed submissions) |
| :-- | --: | --: | :-- |
| Q1 (D) | 14 | 15 | C ×13, B ×5, A ×2 |
| Q2 (D) | 5 | 5 | C ×6, A ×5, B ×3 |
| Q3 (A) | 4 | 5 | B ×8, C ×5, D ×3 |
| Q4 (C) | 3 | 3 | D ×2, blank ×1 (participant 4 submitted only 3 answers) |

Pace by device (mean ± s.e.m. over participants):

| | keyboard (n = 15) | mouse (n = 15) | Mann–Whitney p |
| :-- | --: | --: | --: |
| s / trial | 1.40 ± 0.06 | 1.70 ± 0.08 | 0.004 |
| score / block | 468 ± 16 | 425 ± 14 | 0.016 |
| hit rate | 0.78 ± 0.02 | 0.76 ± 0.02 | 0.32 |
| frac. large paddle | 0.47 ± 0.06 | 0.46 ± 0.08 | 0.90 |

Per-page first-pass dwell: `tables/page_dwell.csv`. Block-level timing joined with behaviour: `tables/blocks_timing_behaviour.csv`.

## Modelling implications

- Treat block 1 differently. It is slow (2.2 vs 1.5 s/trial) as well as the learning block; consider fitting with and without it.
- There is no trial-level RT, so models cannot use response times. Block pace is a usable per-participant covariate (stable trait, correlated with score and tracking error), but it is confounded with input device.
- Mouse vs keyboard changes both pace and update magnitude (mouse users make larger |updates|: 18.2 vs 13.8 deg, p = 0.014). Include device as a participant-level factor, or at least check model parameters against it.
- Within a participant, slower blocks contain more paddle movement. Time cost and movement cost may matter, and a "stay" (no-move) policy is also a time-saving policy.
- Quiz performance and instruction time do not need to enter a model: failing the quiz does not predict later behaviour. Participant 29 (13 attempts) need not be excluded on that basis.
- Participant 14's blocks 4, 5 and 14 (7–15 min) contain within-block pauses at unknown trials. If a model is sensitive to temporal continuity (e.g. memory decay in real time), flag those blocks. Participant 25's 18-min break sits between blocks, where every block restarts anyway.
- No time-on-task fatigue signal was found, so a stationary model across blocks (apart from the learning trend covered elsewhere) is defensible from the timing side.

## Caveats and checks

- **Paper pace check:** mean ± s.e.m. of per-participant mean block duration = 154.7 ± 5.48 s, matching "2 min 34 s ± 5 s". Pooled mean over 450 blocks gives the same mean (equal blocks per participant). The per-participant median-based figure is 145.8 s.
- **Answer key** inferred from the final submission of every participant: all 30 end on DDAC, and every non-DDAC submission was followed by a return to page 0 (checked for all 34), while every DDAC submission was followed by page 13. We do not have the question texts, so we cannot say what Q1 asked; the paper says the quiz covered how beam direction and spread change and how paddle size affects scoring.
- **"Pass/fail feedback only"** is an inference from behaviour (changing correct answers: P(correct stays correct) = 0.94, n = 83 transitions; identical resubmission by participant 17), not from documentation.
- **Within-participant speed–accuracy:** the primary analysis is rank-based (per-participant Spearman after subtracting the group block profile). A linear mixed model on raw log pace (score ~ within-participant log pace + block, random intercepts) gave a non-significant pace coefficient (p = 0.63) and convergence warnings; it is dominated by participant 14's extreme blocks. The pace–score link is therefore weak and not robust. The pace–|update| link is robust (per-participant OLS slope t = 3.97; rank method CI 0.22–0.45).
- **Between-participant pace–score:** Spearman −0.56, with the median block instead of the mean −0.60, and without the slowest 3 participants −0.47 (p = 0.014). It is weak within each device group.
- **Device** is classified by per-participant mean `on_grid` > 0.5 (values are ≈0 or ≈1; participant 8 is 0.94 and counted as keyboard).
- **Stimulus sequence does not drive pace:** the SD across the 100 sequences of mean within-participant log pace (0.084) is no larger than under a label permutation (null 0.090, p = 0.66).
- **Nulls:** quiz attempts vs any performance measure (|ρ| ≤ 0.13); consent time vs anything (|ρ| ≤ 0.16); break length vs next-block score (p = 0.24); break length vs block number (mean per-participant ρ = −0.11, p = 0.12); elapsed minutes beyond block number (p = 0.57).
- Gaps inside blocks are invisible. A slow block could be uniformly slow or contain one long pause, so per-block s/trial is an average including pauses.
