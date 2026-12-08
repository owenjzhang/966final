# Three Bayesian learners for the random-walk paddle task

All three models scored about 3.206 nats per held-out paddle location. Their common Bayesian control achieved essentially the same score with each proposed learning mechanism switched off.

| Model | Mean held-out log loss | Change from matched control ± paired SE | Participants better / tied / worse |
| --- | ---: | ---: | ---: |
| Task-dependent compression | 3.20583 | −0.00005 ± 0.00042 | 3 / 25 / 2 |
| Last action as memory | 3.20602 | +0.00013 ± 0.00055 | 11 / 7 / 12 |
| Occasional source jumps | 3.20617 | +0.00028 ± 0.00052 | 4 / 22 / 4 |
| Matched Bayesian control (A2) | 3.20588 | | |
| Tolerance zone | 3.21013 | | |
| Authors’ constant-noise model, location-only refit | 3.48538 | | |

Lower loss is better. Each new model and its control were fitted on the same five folds for 30 participants. Each fold holds out three of the participant’s 15 blocks. Together the folds score 44,550 next-paddle locations once per model. The change column averages within-participant differences. All three runs reproduced the archived A2 mean to within 0.0000002 nats. [Original models and scores](../results.md)

A2 uses a constant-noise Bayesian filter with a fitted beam-noise SD and a fixed 15° drift SD. Its response rule splits the displacement from the paddle to the learner’s ideal position at the paddle edge. Each extension keeps the same move decision, aim terms, minimum movement size and landing scatter. This design tests whether a proposed change in learning improves predictions once the response rule can already account for the edge effect.

- **Task-dependent compression.** The learner pools two posteriors for a catch. One uses the exact beam angle and the other uses the probability of landing anywhere in the paddle interval. A miss retains its exact angle. Training selected full exact retention in 132 of 150 folds and 75% exact retention in the other 18. This implementation carries one pooled belief forward each trial. A learner that randomly retains a single code on each trial would require a different fit. [Model](compression/README.md) · [Results](compression/results.json)
- **Last action as memory.** Before the next beam arrives, the learner shifts its prior toward the visible paddle while preserving its dispersion. Training selected a positive weight in 75 of 150 folds. It also selected a beam-noise SD of 8° or less in 138 folds, giving the latest beam substantial influence even without recentering. [Model](action_memory/README.md) · [Results](action_memory/results.json)
- **Occasional source jumps.** Each displacement of the hidden source can come from an ordinary 15° drift or a broader 60° step. The learner infers the odds of the broader step after each observation. Training selected zero prior jump probability in 124 of 150 folds. The 60° jump size was fixed. [Model](causal_drift/README.md) · [Results](causal_drift/results.json)

The gains over the authors’ constant-noise benchmark already appear in A2. On this evaluation, none of the three additional mechanisms produced a clear improvement over that control.
