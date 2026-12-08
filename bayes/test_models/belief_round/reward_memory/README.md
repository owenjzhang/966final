# Does a missed beam change what the next beam is learned against?

A miss-dependent correction improved prediction of the next paddle. Carrying the same change forward into later beliefs did not improve prediction over a one-step correction. The estimated durable advantage was −0.000345 nats per location, with a participant-paired 95% interval of [−0.000900, +0.000210]. Positive gains mean higher held-out log density.

| Held-out comparison | Gain in nats/location | 95% interval | Participants better / tied / worse |
| --- | ---: | --- | ---: |
| Durable over immediate, primary | −0.000345 | [−0.000900, +0.000210] | 10 / 3 / 17 |
| Durable over immediate, both at immediate-arm parameters | −0.000036 | [−0.000374, +0.000302] | 11 / 3 / 16 |
| Immediate over unbiased | +0.001625 | [+0.000596, +0.002654] | 21 / 3 / 6 |
| Durable over unbiased | +0.001280 | [+0.000284, +0.002276] | 20 / 3 / 7 |
| Persistent response policy over immediate | +0.000181 | [−0.000222, +0.000585] | 12 / 10 / 8 |
| Durable over persistent response policy | −0.000526 | [−0.001141, +0.000089] | 10 / 1 / 19 |

The primary paired two-sided t test gives p = .2143. The mean held-out negative log densities were 3.374594 for the unbiased model, 3.372969 for immediate, 3.373313 for durable and 3.372787 for the persistent policy. The 95% intervals in this report are unadjusted. Each of 30 participants contributed 1,485 location responses, split into five within-participant folds of three held-out blocks. All estimates refer to location density in degrees.

## Mechanisms and fitting

A missed beam contributes its likelihood raised to β. Each caught beam has exponent one. The durable observer propagates the resulting posterior. The immediate observer applies the same exponent to a copy for the current decision, while its continuing belief uses the ordinary likelihood. The all-unbiased arm fixes β at one. The additional policy carries a decaying sum of past miss-induced target shifts, then applies that offset to the target of an unbiased observer. Its retention parameter can be 0, .25, .5 or .75. Zero reproduces the immediate arm. A fixed matched-parameter comparison replays the durable model at the immediate model's selected SD, β and motor parameters.

The circular learner uses `bayes/core` with 15° drift SD. For each person and fold, the candidates share the same ten observation noise settings (nine grid points between 2° and 60° plus the archive's continuously fitted SD, with duplicates possible). At each noise SD the models inherit the existing fold's training-only partial correction relative to the actual current paddle, two scatter widths and mixing share. The movement gate was likewise fitted on training blocks. These nuisance parameters were estimated under unbiased updating and were fixed conditional on SD for these tests. The fitted SD can change between arms. Selection maximizes training log density minus 2(log β)² across β = 2^(j/2), j from −4 through +4. This parameter penalization does not enter held-out scores. The persistent policy selects its decay by the same criterion on the same training blocks.

In the durable model, six participants' median fitted β was below one, seven equaled one and 17 exceeded one. Counts for the immediate model were 5, 8 and 17. Two of 150 fold choices were at a β boundary in either model. The persistent policy selected zero retention on 71 folds, .25 on 17, .5 on 17 and .75 on 45.

## What happens after more evidence arrives?

These secondary comparisons hold all parameters equal at the immediate fit. At a current hit the immediate observer's target equals the ordinary observer's target. Intervening hits therefore let us measure effects of past misses separately from the one-step miss tilt. The action split uses the actual change of paddle between the missed beam and the following hit, before scoring the next response.

| Matched durable over immediate | Responses | Gain | Participant-paired 95% interval |
| --- | ---: | ---: | --- |
| Current miss | 10,222 | −0.000150 | [−0.000911, +0.000612] |
| One intervening hit since last miss | 6,763 | +0.000465 | [−0.001287, +0.002217] |
| Two intervening hits | 5,048 | −0.000188 | [−0.000496, +0.000119] |
| Three or more intervening hits | 21,862 | −0.000006 | [−0.000018, +0.000006] |
| First intervening hit, paddle moved ≤2° | 308 | −0.004032 | [−0.009375, +0.001311] |
| First intervening hit, paddle moved >2° | 6,455 | +0.000531 | [−0.001241, +0.002303] |
| First intervening hit, preceding miss 30–60° from paddle | 3,732 | +0.000012 | [−0.000680, +0.000703] |

The last three rows are subsets of the one-hit row. Blocks without any past or current miss contribute to the primary comparison and have no delay category. Subset estimates weight each participant with observations equally. The small-movement subgroup includes 29 participants. No delayed subgroup established a durable advantage.

The observation-likelihood power is equivalent to a change of assumed measurement variance for this constant-SD filter. Beam-to-paddle distance and width determine hit status. A one-step score gain therefore permits immediate motor adjustment, a rational subjective reliability change, or sensitivity to beam/paddle geometry. A stronger experiment would hold the beam sequence, paddle and width fixed, independently manipulate feedback, then measure beliefs before and after a new beam. A later belief report and a matched location response would distinguish belief change from an enduring preference about where to place the paddle.

## Replication and checks

Run `python3 -B evaluate.py`, `python3 -B policy.py`, `python3 -B report.py` and `python3 -B verify.py` in that order. All numerical libraries run with one thread. The private `.work` directory contains intermediate results. `results.json` contains every fold fit, participant-paired differences and subgroup counts. `heldout.npz` stores `subjects` in the original engine order and one log density per participant/block/response for `baseline`, `durable`, `immediate`, `durable_at_immediate` and `policy_trace`. Two additional `aim_` arrays contain the matched targets in degrees. Scores use response index t for the paddle chosen after beam t.

All held-out densities replayed exactly. The neutral model reproduced the archived action-anchored observer to within 1.2 × 10⁻¹⁴ nats per response, and 608 separately reconstructed one-step prefixes reproduced the immediate branch's target. In a synthetic sequence the models aimed at 23.2° after a miss, then diverged at the next hit to 22.0° (durable) and 20.1° (immediate and unbiased). Exact values appear in `checks.json`. The design and peer challenge are in `../../../../comms/reward_memory.md`.
