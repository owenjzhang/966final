# Two hypotheses about how decisions shape later learning

## Findings

Width provided a small predictive gain on average. The participant-level interval includes zero. The selective-revision model usually chose a full Bayesian update, and its held-out score closely matched the control. Across the two primary comparisons, neither mechanism showed a statistically clear improvement.

| Hypothesis | Movement rule | Matched control | Modified learner | Modified minus control (95% paired interval) |
| --- | --- | ---: | ---: | ---: |
| Chosen width as evidence about noise | Authors’ | 3.48931 | 3.48559 | −0.00372 [−0.00850, +0.00107] |
| Chosen width as evidence about noise | A2 | 3.20513 | 3.20454 | −0.00059 [−0.00164, +0.00047] |
| Selective revision by expected payoff | Authors’ | 3.49068 | 3.49033 | −0.00035 [−0.00086, +0.00015] |
| Selective revision by expected payoff | A2 | 3.20588 | 3.20592 | +0.00003 [−0.00004, +0.00010] |

Scores are nats per held-out next-paddle location, averaged over 30 participants and 44,550 responses. The A2 rows are the primary tests. Their two-sided paired p-values are .265 and .326, respectively, and both are .530 after Holm adjustment. Intervals in the table are individual 95% intervals. Many participants tied because training chose the mechanism-off setting. For width on A2, 8 participants improved, 6 worsened, and 16 tied. For selective revision, 29 tied and one worsened.

The width control can track two noise levels from the beams alone. This accounts for its different baseline. All four comparisons matched the learner grids within each test. The archived authors’ constant-noise refit searched observation noise more finely and scored **3.48538**, close to the width model’s **3.48559** under the authors’ movement rule.

### Did earlier trials carry the effect forward?

- **Width.** Across 4,020 width switches, keeping past width information lowered A2 loss by 0.00441 ± 0.00322 (paired SE) versus using the same fitted parameters and only the current width cue. The direction agrees with the proposed carryover, with substantial uncertainty. Width can also reveal the participant’s existing uncertainty. [Width model, verification and results](width_as_evidence/README.md)
- **Selective revision.** A2 chose a full update in 147 of 150 training folds. Across 12,889 responses following a catch and a stay, retaining the selective update increased loss by 0.00025 ± 0.00025 versus selective updating for the immediate aim alone. These data provide little support for a lasting effect of this expected-payoff rule. [Selective-revision model, verification and results](selective_revision/README.md)

Both carryover comparisons froze the participant’s fit and changed the stored history. They are diagnostics. The distinction between learning and action still depends on the movement rules and learner forms tested.

## Comparisons specified before fitting

| Hypothesis | Change in the learner | What should carry forward? |
| --- | --- | --- |
| A chosen action conveys information about the decision maker’s own uncertainty. | The width chosen before a beam shifts the learner’s odds of a high-noise versus low-noise environment. A learner that estimates the same two noise levels from beam history provides the control. | Predictions immediately after a width switch can still depend on the width used for earlier observations. |
| People consolidate an observation more fully when acting on it has greater expected value. | Weight the full Bayesian revision by how much moving would improve expected payoff, holding the chosen width fixed. The control gives every observation a full update. | After a low-value opportunity to revise, the beam should exert less influence on the following decision. |

For each hypothesis, compare the modified learner with its own matched control twice. The first comparison uses the authors’ movement rule. The primary comparison uses the richer A2 movement rule, which already accounts for effects of the paddle edge on action. Each comparison uses the same data, scoring, response parameters and training protocol in both arms.

The primary effect is the mean of the 30 within-participant differences in held-out log loss (modified minus control). Negative favors the hypothesis. Report a two-sided paired t interval and Holm-adjusted p-value across the two primary tests. Folds supply out-of-sample predictions within a participant. The participant is the unit of uncertainty. Also report whether retaining the modification in memory improves later predictions relative to applying it only to the current response.

These comparisons are exploratory. Behavioral patterns and previous modeling results from these participants informed the hypotheses. Width was chosen by the participant, and can reflect beliefs the participant already had.
