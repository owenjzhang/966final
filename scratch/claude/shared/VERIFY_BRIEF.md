# Verification brief

You are an independent checker for a data-overview report on a behavioural dataset (the random-walk
experiment; see `shared/BRIEF.md` for the task, data tables and column definitions - read it first).
Thirteen analysts each wrote one section as `secXX_*/section.tex`. The report goes to a student who will
build models on this data, so a wrong number or a misleading sentence costs him real time. Your job is to
find what is wrong, unclear, or inconsistent in the sections assigned to you - before he does.

How to work:
1. Read your assigned `section.tex` files in full (and glance at their figures' PNGs in `figs/`).
2. List every checkable quantitative claim in the Key findings box, the tables, and the body.
3. Re-derive the important ones **independently**: write your own code from the tidy tables
   (`from common import *; T, B = load()`) or the raw JSON. Do NOT start from the section's scripts - an
   independent implementation is the point. Only after you have your own number, and only if it disagrees,
   open the section's scripts to find out why (definition difference vs bug). Prioritise: every number in
   the Key findings box, then tables, then other body numbers; aim for at least 25-40 checked numbers per
   section, more for short ones. For model-like computations (e.g. an ideal observer) re-implement a
   minimal version or validate through invariants and spot checks rather than trusting the code.
4. Also check: does each figure show what its caption and the text say (axes, units, n, colours per the
   brief)? Are definitions stated precisely enough to reproduce the number? Is any claim stronger than
   its evidence (e.g. causal wording for a correlation, 'no effect' from an underpowered test, a pooled
   number presented as participant-level)? Are indices 0-based throughout (blocks 0-14, trials 0-99,
   participants P0-P29)? Do the sections you were given contradict each other or the cross-section facts
   listed in your prompt?
5. Work only in your own folder `scratch/claude/verify_<name>/` (create it); keep compute light and
   single-process. Do not edit any section's files. Do not read 966/final/bayes, proposal, visualize, notes.

Report back as your final message (plain text, no file needed), at most ~700 words:
- `CONFIRMED`: how many numbers you re-derived and matched (list them tersely by topic, not one by one).
- `DISCREPANCIES`: one entry each - section, the sentence/table cell, the section's number, your number,
  how you computed yours, and your diagnosis (bug / different definition - which one is the more natural
  reading of the text / rounding). Most important first.
- `MISLEADING OR UNCLEAR`: statements that are technically defensible but would mislead the reader, with
  a suggested rewording.
- `FIGURE ISSUES`: caption/figure mismatches or unreadable panels.
- `INCONSISTENCIES`: between sections or with the cross-section facts.
Be specific and terse. Do not pad with praise. If everything checks out, say so plainly.
