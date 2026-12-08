# Does withholding an action interrupt learning from the beam?

Across 30 participants and 44,550 held-out paddle locations, discounting the evidence from a beam after a participant stayed improved the authors' predictions by **0.00019 ± 0.00046 nats per response** (paired participant SE). Eight participants improved, eight tied, and fourteen worsened. The estimated gain is small relative to the 0.02-nat reporting benchmark.

| Model | Mean held-out log loss | Stay model's gain over this model ± paired SE |
|---|---:|---:|
| Authors' continuously fitted constant-noise model | 3.485384 | 0.000192 ± 0.000458 |
| Discount past beams following a stay | 3.485191 | — |
| Discount every past beam | 3.485591 | 0.000400 ± 0.000489 |
| Discount past beams following a catch | 3.485587 | 0.000396 ± 0.000446 |

On each trial the filter uses the beam at full strength to predict the next paddle center. After scoring that location, it observes the participant's move or stay. If the center stayed, the filter recomputes the posterior from the pre-beam prior and the beam likelihood raised to a fitted retention weight. This posterior drifts forward by the usual 15°. A move retains the full posterior. The model never pulls the belief toward a paddle center, and it never gates the current response using the expected benefit of moving. Participant actions can mark differences in attention, motor preparation, and uncertainty, so conditional associations could not identify an effect of committing an action on memory.

The action-blind and catch-dependent rivals independently fit the same sensory SD, retention weight and original three response parameters. The unit-retention case contains the original filter. Unit retention won 79 of the 150 training folds for the stay model, 111 for general retention, and 128 for catch-contingent retention. Fourteen folds selected complete omission after stays. Eligible SDs were a common fixed grid and the training fold's own archived continuous optimum. The five-point retention grid and sparse SD grid approximate continuous optimization for the alternatives. Each of the five folds fit on twelve whole blocks and scored three. Within held-out blocks, the predictor could use the observed history through the current beam. The core's original probability of moving, one-degree stay spike, move landing precision and per-degree normalization were preserved.

## Matched carryover

The comparison matched prior stays to prior moves within participant, preceding paddle width, catch, and quarter-half-width bins of relative beam error. It covered 13,089 prior stays and 21,976 prior moves. The stay model's gain over general retention was 0.01698 nats after prior stays and 0.00012 after prior moves, giving a paired difference of 0.01686 ± 0.01846. The participant median difference was −0.00150. One participant with only two matched stays contributed a difference of +0.548 nats. The diagnostic has little precision despite the overall number of observations.

## Checks and reproduction

Run `python3 -B evaluate.py` and `python3 -B verify.py` from this directory in the project environment. The evaluator uses one worker. The default build directory is `codex/stay_memory_build` under the workspace root. Set `STAY_MEMORY_BUILD` to override it. The program uses the repository's existing core compiler settings and data.

The compiled filter reproduced the core's null aims exactly across all held-out blocks, and its worst null fold loss discrepancy was 8.44 × 10⁻¹⁵ nats per response. An independent dense transition matrix and exhaustive reward calculation agreed on every aim in the synthetic sequence at all five retention weights. Changing only whether the second response stayed left its own prediction at 18.8° and shifted the following aim from 17.9° to 22.5°. The independent likelihood implementation reproduced all 178,200 trial log densities to within 9.31 × 10⁻¹³ nats. Recomputed training log likelihoods agreed within 6.92 × 10⁻¹¹ total nats.

`DESIGN.md` records the model and diagnostic specified before fitting. `results.json` contains participant and fold losses, training likelihoods, nuisance parameters, and the matched estimates. Find per-person losses under `subjects[i].stay.heldout_loss`, `subjects[i].null.heldout_loss`, `subjects[i].general.heldout_loss`, and `subjects[i].catch.heldout_loss`. The same keys in `heldout.npz` (stay, null, general and catch) hold log densities with shape 30 × 15 × 99. `verification.json` records the independent likelihood reconstruction.
