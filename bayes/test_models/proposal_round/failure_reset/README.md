# Do failures make people discard the previous source estimate?

A miss-triggered reset improved the mean held-out next-location score by **0.00416 ± 0.00275 nats per response** over the authors’ constant-noise model (paired participant mean ± SE). Its 95% paired t interval for the gain spans −0.00147 to 0.00979. Ten participants improved, eight tied, and twelve worsened. The three largest individual gains account for the entire net gain. The results provide little evidence that failures specifically cause forgetting.

| Model | Held-out nats per response | Gain of failure-triggered reset over this model ± SE |
|---|---:|---:|
| Authors’ archived continuous constant-noise fit | 3.485384 | 0.004160 ± 0.002754 |
| Failure-triggered reset, primary | 3.481224 | — |
| Reset scaled by angular error | 3.481767 | 0.000543 ± 0.001132 |
| Reset with constant hazard | 3.480863 | −0.000361 ± 0.000659 |
| Immediate reset aim, ordinary memory, frozen parameters | 3.482480 | 0.001256 ± 0.001009 |
| Archived miss-specific evidence multiplier | 3.481509 | 0.000285 ± 0.002805 |

Each observer assumes ordinary 15° random-walk drift between beams. Let q be the predicted source distribution before the beam, U a uniform distribution over all 360 possible source locations, and L the likelihood of the observed beam at each location. The observer updates with L[(1−h)q+hU] and normalizes the result. A surprising beam can increase the posterior probability of the reset branch. Its likelihood is identical in both branches. An evidence multiplier instead changes the exponent of L. The alternative earlier source-jump filter allowed a broader 60° step under a constant hazard and preserved some information about previous location.

The primary model uses h=a on a miss and zero on a catch. The smooth rival uses h=a e²/(e²+45²), where e is unsigned beam error in degrees from the paddle centre, irrespective of paddle width. A third model uses h=a on every trial. All optimize the original expected reward over next locations and widths, then score the actual next location with the authors’ move/stay and landing distributions. Training chose a positive hazard in 82 of 150 folds for each of the first two models and 81 for the third. The primary model’s median positive hazard was 0.01. Averaging the fitted posterior reset probability over participants gives 5.29% on misses and 2.28% on misses within five degrees of the edge.

## Where a memory effect could appear

With identical synthetic beams, widening just one paddle turns a miss into a catch. A model with beam SD 20° and reset amplitude 0.8 aims at 50.6° after the narrow miss and 29.3° after the wide catch. The same next beam is caught in both sequences. Retaining the posterior gives next aims of 55.5° and 44.5°. An imitation that produces the immediate reset aim, then restores ordinary memory, gives 44.5° in both sequences. This distinguishes the models’ predictions.

In the data, carrying the reset posterior gained 0.00413 ± 0.00259 over the frozen immediate imitation at the 6,763 first catches after a miss, and 0.00123 ± 0.00096 at the 5,048 second consecutive catches. Both intervals include zero. Within five degrees of the edge, the primary model gained 0.00498 ± 0.00222 over the angular rival on the inside (2,422 trials) and lost 0.00146 ± 0.00178 on the outside (2,129 trials). These subgroup scores include carried beliefs and independently fitted nuisance parameters. The participant chose the width and centre, and a loss always signifies a miss. The edge comparison does not isolate the causal effect of monetary reward.

## Reproduction and checks

From this directory on a machine supporting the repository’s Clang/Accelerate core and Python with NumPy and SciPy, run:

```sh
python3 -B evaluate.py
python3 -B verify.py
```

Each of 30 participants contributes 15 blocks of 99 next locations. The five held-out partitions are block indices modulo five. For each fold we include its archived continuous SD and response parameters as the exact zero-hazard candidate. Positive-hazard fits screen fixed SD and hazard grids, add the fold’s archived SD, and locally refine the best positive pair. Each setting refits all three response parameters on the 12 training blocks. The joint learning-parameter search is approximate. Its grids and one-step refinement are identical across the three fitted hazard models. The immediate imitation uses the primary fit’s parameters without refitting. The results are exploratory, conditional on the authors’ response model.

`results.json` records fold choices, nuisance parameters, train log likelihoods for fitted models, and losses. Participant IDs are in `subjects[*].subject`; primary and archived losses are in each subject’s `heldout_nll.loss` and `heldout_nll.null`. In `heldout.npz`, keys `loss`, `null`, `angular`, `independent` and `transient` are log densities per degree in participant, block, and time order. Fitness summaries and diagnostics use positive losses, and differences in the JSON use primary minus comparator, so negative favors the primary model.

The learner matched an independent dense-grid filter and exhaustive reward search over 432 synthetic updates, including fractional-degree beams and circular wraparound. Future-input perturbations preserved predictions through the unchanged prefix. All 45,000 held-out zero-hazard aims matched the core, including the unused last aim of each block. Independent scoring reproduced all 222,750 held-out densities across five models within 9.4 × 10⁻¹³ nats. The null mean was 3.485383736994. The tests and numerical errors are recorded in `checks.json`. See `DESIGN.md` for the frozen comparison and peer challenge.
