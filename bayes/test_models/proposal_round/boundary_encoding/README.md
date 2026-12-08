# Does categorical feedback displace the remembered beam?

Across 30 participants and 44,550 held-out next paddle locations, a learner that encoded catches farther inside and misses farther outside the paddle gained **0.00005 ± 0.00021 nats per response** against the authors’ fitted constant-noise model (mean paired gain ± SE). The gain was positive for 11 people, zero for four and negative for 15. The result gives little support for a persistent distortion of the proposed sign and shape.

| Model | Mean held-out loss | Gain of recursive categorical encoding over this model ± SE |
|---|---:|---:|
| Authors’ constant-noise model | 3.485384 | +0.000048 ± 0.000215 |
| Recursive categorical encoding | 3.485336 | — |
| Current-action-only categorical displacement, refitted | 3.485393 | +0.000057 ± 0.000114 |
| Recursive smooth displacement, refitted | 3.484967 | −0.000369 ± 0.000220 |
| Current-action-only displacement at the recursive parameters | 3.485515 | +0.000179 ± 0.000073 |

## What happens at the edge?

Within 5° of the edge, the effect of the distortion depended on which side of the wide paddle the beam landed. The original learner already aimed farther toward the beam than people moved on both sides. Encoding a wide catch inward reduced this difference. Encoding a wide miss outward increased it. Numbers below average participants within each cell. Outward displacement is signed toward the beam and calculated for observed moves only. The ideal aim is the move component's target, while scoring uses the full move/stay mixture.

| Width | Beam | Trials | Actual displacement | Original aim | Encoding aim | Gain over original ± SE |
|---|---|---:|---:|---:|---:|---:|
| 60° | Just inside | 1,821 | 16.5° | 18.1° | 17.2° | −0.0028 ± 0.0051 |
| 60° | Just outside | 1,631 | 18.5° | 22.0° | 23.0° | −0.0008 ± 0.0145 |
| 120° | Just inside | 601 | 27.7° | 39.9° | 39.1° | +0.0494 ± 0.0156 |
| 120° | Just outside | 498 | 29.9° | 42.8° | 43.7° | −0.0665 ± 0.0173 |

For the 26 participants with observations in all four cells, weighting each cell equally gave a gain of −0.0048 ± 0.0046 versus the original model. When a new unshifted beam followed a near-edge trial, recursive encoding gained +0.00083 ± 0.00072 over the refitted action-only model (2,745 responses). The gain was +0.00081 ± 0.00074 after a move (2,508 trials) and +0.00298 ± 0.00377 after a stay (237 trials, 22 participants). The frozen-parameter carryover gain was +0.00083 ± 0.00073. The small carryover difference and the performance of the smooth rival offer little evidence for a category-specific trace.

## Fit and limitations

Each arm starts with the original trained noise SD and response parameters available as a zero-displacement candidate. At each candidate, the same core optimizer refits all three response parameters using actual beam-to-paddle distance in the gate and the arm's ideal location for aiming. The noise search uses eight coarse SDs, each fold’s own archived continuous optimum, then three local refinements of the selected amplitude. The amplitude search is discrete and permits shifts in the hypothesized direction up to 12°. Of 150 folds, 89 selected zero displacement. The fixed band and shared coefficient across widths test a specific hypothesis and cannot exclude other encoding rules. These participants have been studied in earlier model searches. The wide-paddle pattern is consistent with the previously reported undershooting of larger corrections. Choice history, reward, and evidence geometry remain entangled in this observational task.

## Reproduction

From this directory on a system supported by the original core (Apple clang, Accelerate, Python and NumPy):

```sh
python3 -B evaluate.py
python3 -B verify.py
```

The script uses one worker. Add `--resume` to reuse participant results in `.work`. The per-person losses are in `results.json → subjects[i].heldout_nll` at keys `encoding`, `archived`, `transient` and `smooth`. The `folds` entries give test blocks, fitted parameters, training likelihoods for the fitted arms and held-out losses. `heldout.npz` contains trial log densities with shape [30, 15, 99] and the two main ideal-aim arrays. Positive differences under `summary.gain_encoding_over` favor encoding.

The synthetic check presents single beams 29° and 31° from a 60° paddle centre. A 6° amplitude maps them to 23.4° and 36.6°. In the synthetic sequence, the next undistorted beam leaves the recursive aim at 11.9° and the original and one-step aims at 13.4°. Prefix replays check both chronology and the action-only branch against the public core interface. All saved trial scores are rebuilt from the fitted folds. See `checks.json` and the prespecified `DESIGN.md`.
