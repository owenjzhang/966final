# Independent fitted weights after overshooting and undershooting

The participant-level median fitted weight was **1.41 after overshooting and 1.16 after undershooting**. Both exceeded one. Seventeen of 30 people had a higher median overshoot weight than undershoot weight. Nine showed the stricter pattern A > 1 > B, seven showed B > 1 > A, twelve had both medians above one, and two had both below one. Eight people showed A > 1 > B simultaneously in at least three of their training folds.

| Fitted parameter | Median across participants | Interquartile range |
| --- | ---: | ---: |
| A, weight on the next beam after overshooting | 1.408 | 0.843–2.520 |
| B, weight on the next beam after undershooting | 1.165 | 0.922–1.425 |
| A/B, paired within each fold | 1.193 | 0.551–1.900 |
| C, common fitted weight after either cue | 1.166 | 1.000–1.373 |

Each participant contributes their median across identified training folds. These interquartile ranges describe between-person variation. `participant_estimates.csv` provides each person's median and interquartile range across folds. `results.json` provides the underlying individual fits.

## Did the separate weights predict new choices?

| Model | Held-out negative log density per choice |
| --- | ---: |
| A and B fitted independently | 3.486891 |
| One freely fitted common C | 3.485721 |
| Ordinary weighting, A = B = 1 | 3.485384 |

| Held-out gain, first over second | Nats per choice | Participant-paired 95% CI | Better / tied / worse |
| --- | ---: | --- | ---: |
| Independent A and B over common C | −0.001170 | [−0.002644, +0.000304] | 6 / 0 / 24 |
| Independent A and B over unity | −0.001507 | [−0.003462, +0.000447] | 9 / 0 / 21 |
| Common C over unity | −0.000338 | [−0.001073, +0.000397] | 12 / 0 / 18 |

The independent model fit its training data at least as well as its common-weight and unity restrictions in all 150 folds. The separate parameters gave lower held-out log density on average. With 750 overshoot cues across 30 people, there is substantial uncertainty about A. Twenty-six training folds had fewer than five overshoots. One training fold had none. Its undefined A was set to one for scoring and excluded from A and paired-ratio summaries. Among the remaining 149 folds, 77 had A > B and 72 had A < B. The strict user pattern held in 35, its reverse in 41, both weights exceeded one in 58, and both were below one in 15.

## Fit and verification

The model multiplies the log likelihood of X(t+1) by A after P(t) overshot X(t), and by B after P(t) undershot it. Every other likelihood power is one. The full normalized, circular posterior is retained for subsequent trials. A and B are independent, positive, continuous parameters. The objective is the unpenalized training log likelihood. No prior, ordering assumption, reciprocal relationship, miss main effect or sign constraint enters the fit. Observation SD and the original three one-width motor parameters use their archived training-fold estimates. Each fit trained on 12 blocks and predicted the remaining three for the same person. The five folds cover all 44,550 next-paddle responses.

The exact core observer returns actions on a 0.1° decision grid, which makes the log likelihood locally flat. The optimizer searches in log₂ units, brackets one-dimensional peaks with adaptive bounded fits, starts continuous two-dimensional simplex searches from separated locations, refines both axes, then checks off-axis perturbations and finer simplexes. The median fold evaluated 452 distinct parameter pairs. The final fine search improved the training log likelihood by a median of zero and a maximum of 0.0223 nats in a 1,188-response training fold. Exact global maxima within each flat region are unidentified.

The broad numerical search range was 1/4,096 through 4,096. The number of fold estimates within 0.1 log₂ units of a bound was three for A, three for B and two for C. Extreme estimates are weakly identified. Extending the affected searches to 1/16,384 through 16,384 improved training log likelihood by at most 0.0292 nats per affected model/fold. The extended search changed the total held-out gain of the independent model over common C by less than 0.0000002 nats per choice. All saved scores replayed exactly, and 44,550 independently reconstructed circular-core targets agreed.

Run `python3 -B evaluate.py`, `python3 -B report.py`, then `python3 -B boundary.py`. `heldout.npz` contains arrays `free`, `blind`, `neutral`, all shaped 30 × 15 × 99 in `subjects` order. `boundary_checks.json` records the wider-range fits and comparisons. The companion pooled analysis estimates one pair of weights across people.

A [fixed-penalty sensitivity analysis](regularized/README.md) fits each participant independently with weakly regularized continuous weights. It includes a matched common-weight model and two additional fixed penalty strengths.
