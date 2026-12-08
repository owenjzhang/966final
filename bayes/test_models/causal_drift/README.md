# Occasional source displacements

The observer infers the beam source on a circular grid of 360 positions. Every trial introduces a new hidden indicator. With probability $1-h$, the source moves by a Gaussian step of SD 15°. With probability $h$, it moves by a broader step of SD 60°. Each step distribution is normalized over signed circular offsets. The beam is then drawn around that new source with a separate, fitted observation-noise SD. A jump changes the hidden location and can therefore affect the predictions made after later beams.

For each branch, the filter convolves the preceding source posterior with that branch's step distribution, then scores the new beam against the resulting location distribution. Bayes' rule gives the posterior odds of a jump as the prior odds multiplied by the two branches' beam likelihood ratio. The filter averages the branches using their posterior weights and carries the entire resulting distribution into the next step. Each block starts with a uniform location prior. The learner receives only the beam history.

For example, after beams at 359°, 2°, and 0.3°, the inferred jump probability is 5.6% with beam SD 17° and prior jump probability 12.5%. When the next beam lands at 97°, the probability rises to 94.0%, and the ideal next location moves to 87.8°. Ordinary drift gives an ideal location of 56.2° on the same sequence. A confirming beam at 99.5° now carries only a 6.3% probability of a *second* large step.

## Fit and comparison

The filter maximizes the task's predicted reward over the same 0.1° action grid and two possible paddle widths as the core learner. Only the location enters the response score. The response model applies the original A2 inside-edge share, outside-edge share and recent-gain term to the ideal location minus the current paddle. The move gate, minimum executed distance, two-component landing scatter, fitting bounds, regularization and starts are those of the existing tolerance-zone model. Actual paddle width and past responses enter these response terms.

Both models fit the beam-noise SD from 2°, 3°, 5°, 8°, 12°, 17°, 25°, 40° and 60°. The jump model also fits $h$ from 0, 1/32 and 1/8. Ordinary drift fixes $h=0$. The two step sizes are fixed design choices. Each of 30 participants contributes 15 independent blocks and 1,485 location responses. Each training fit uses 12 blocks and its held-out score uses three, with block indices taken modulo five. Training likelihood with the core response penalty determines the winning candidate in each fold. The jump model contains every control candidate and reuses its response fit.

Run `python3 -B evaluate.py --threads 3` in this directory. The script builds against the repository's core, checks the ordinary learner against the original on 27,000 actual trials, and checks the mixed filter against an independent direct-matrix update and exhaustive reward search. Temporary files stay in this directory during the run. The fold choices, response fits, held-out losses and comparison statistics are saved in `results.json`.

## Held-out results

Allowing source jumps raised the mean held-out loss from 3.205885 to 3.206167 nats per location. The paired difference was +0.000282 ± 0.000516 SEM, with 4 participants improving, 4 worsening and 22 tied. Training chose ordinary drift on 124 of the 150 folds, a jump probability of 1/32 on 10 folds and 1/8 on 16. The ordinary control reproduced the archived A2 participant losses to within 9 × 10⁻¹⁶ nats.

| Reference model | Jump-model loss minus reference, paired mean ± SEM | Participants better / worse / tied |
| --- | ---: | ---: |
| Matched ordinary drift (A2) | +0.00028 ± 0.00052 | 4 / 4 / 22 |
| Tolerance zone | −0.00396 ± 0.00116 | 19 / 11 / 0 |
| Response landing | −0.04493 ± 0.00755 | 27 / 3 / 0 |
| Constant noise | −0.27922 ± 0.01609 | 30 / 0 / 0 |
| Main paper model, location-only rerun | −0.31677 ± 0.01583 | 30 / 0 / 0 |

The filter distinguished large displacements when the fitted hazard was positive. Across those 26 folds' held-out trials, inferred jump probability averaged 4.4% for successive beams less than 30° apart (5,165 observations), 25.4% for separations of 30° to under 60° (1,759), and 86.4% for separations of 60° or more (720). These are the model's causal assignments. The paired location scores give no evidence that adding this jump mechanism improves prediction for this dataset.
