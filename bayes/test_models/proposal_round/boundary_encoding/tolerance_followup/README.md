# Does paddle tolerance change later learning?

This post-hoc follow-up was motivated by the predictive gain from a separate minimum-repair response model. It falls outside the ten primary tests. A model that compresses the covered portion of each error and stores that observation gained **0.06546 ± 0.00980 nats per response** over the original constant-noise model. A model that uses the compressed beam only to aim the current response gained **0.06316 ± 0.00997**. The incremental gain from storing the compressed observation was **0.00230 ± 0.00249**, with a paired 95% t interval of **−0.00279 to 0.00739**. The large improvement in predicting actions gives little evidence about what participants stored.

| Model | Held-out loss | Improvement over original ± paired SE | Participants better |
|---|---:|---:|---:|
| Original constant-noise model | 3.485384 | — | — |
| Compress current aim and stored evidence | 3.419925 | 0.065459 ± 0.009799 | 28/30 |
| Compress current aim, store actual beam | 3.422224 | 0.063160 ± 0.009974 | 29/30 |

Both alternatives shrink the signed part of the error falling within the chosen paddle by a fitted proportion and preserve the excess beyond the edge. With half-width 30° and retention 0.5, errors of 20° and 50° become displacements of 10° and 35°. The two models apply the same operation on today's beam and have the same flexibility. Each independently fits learner noise, retention, and the three original response parameters on training blocks. Across 150 folds, the durable model chose retention 0.5 or 0.75 on 134, and the transient model did so on 126. Median noise SD fell from 16.5° in the original to 6.9° and 6.1° respectively. Smaller fitted SD makes the present beam more influential, which can make the stored history less consequential. The durable model beat the transient model for 16 participants, lost for 13 and tied for one.

## One-trial carryover

For each scored response, hold the durable model's parameters, all preceding actions and the encoded current beam fixed. Starting from a clean history, change only whether the immediately preceding beam updated the prior in full or compressed form. Positive numbers favor storing that preceding beam in compressed form. Each subgroup gain first averages trials within a participant.

| Previous outcome and intervening response | Responses | One-trial gain ± paired SE |
|---|---:|---:|
| Catch | 33,976 | 0.00125 ± 0.00127 |
| Catch followed by a move | 21,087 | −0.00078 ± 0.00115 |
| Catch followed by a stay | 12,889 | 0.00653 ± 0.00183 |
| Miss | 10,124 | 0.00155 ± 0.00434 |

The clearest conditional difference occurred after a catch followed by a stay. The gain for all catches was small and uncertain. A stay was the participant's own intervening decision, so this subgroup can select for persistence in responding. The data do not distinguish persistent action preferences, belief changes, and perceptual compression in this subgroup. The fixed-parameter comparison of the whole durable history to the current-only history gained 0.00130 ± 0.00170 on all responses.

## Reproduce and audit

From this directory in the original checkout, with the original core's Apple clang/Accelerate environment, Python, NumPy and SciPy:

```sh
python3 -B evaluate.py
python3 -B verify.py
```

Each process uses a single compute thread. The script fits one person at a time; `--resume` reuses completed records. Both arms use the original core through the shared wrapper in the parent directory. Retention ran over five prespecified values. Each was evaluated on all 18 original noise seeds plus the exact per-fold training fit, with local noise refinement for the two best retention candidates. Finer changes in the joint optimum remain possible. The original and altered arms use the true beam for the authors' move/stay gate. Trial probabilities are densities per degree for the same 44,550 next locations.

`results.json` contains the paired contrasts, subgroup counts, per-subject losses at `subjects[i].heldout_nll`, and fold parameters. `heldout.npz` stores the trial log densities in participant, block, trial order. `checks.json` records exact reproduction of the 222,750 saved scores, 3,600 independent transient prefix checks, a maximum training reconstruction error of 1.4 × 10⁻¹² for the first participant's 15 fits, and synthetic examples, including zero retention. The original null reproduced 3.48538373699. `DESIGN.md` records the plan frozen before fitting.
