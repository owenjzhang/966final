# Does a near miss make someone more willing to revise?

A graded response to paddle-relative error and a tendency to move again after moving explain almost all of the improvement over the original model. Allowing the revision probability to jump from catch to miss accounts for **0.00064 nats per next location** (95% paired participant interval −0.00032 to 0.00160). The full model improves on the authors’ baseline by 0.05716 nats. About 1.1% of this sequential gain comes from the discrete boundary term.

| Response gate | Held-out loss | Gain over preceding row ± paired SE | People improved |
|---|---:|---:|---:|
| Original, using absolute error in degrees and a stay lapse | 3.485384 | — | — |
| Continuous error relative to paddle width | 3.446331 | 0.039053 ± 0.006665 | 28/30 |
| Same curve plus previous move | 3.428864 | 0.017467 ± 0.003808 | 26/30 |
| Same curve and previous move plus a miss indicator | 3.428220 | 0.000644 ± 0.000469 | 17/30 |

The prespecified primary comparison of the full and original models gains 0.057164 ± 0.007522 nats per response (95% CI 0.04178–0.07255, 29/30 improved). The first row-to-row improvement combines a new gate shape and the change from degrees to paddle-relative error. The matched final row-to-row comparison isolates the incremental predictive value of the jump. The order of terms matters for assigning shared improvements.

## A near catch versus a near miss

The held-out subset covers 3,376 previous beams within 10% of the chosen half-width from the edge (within 3° for the narrow and 6° for the wide paddle). The gain from the jump was 0.00426 ± 0.00323 nats per response there (95% CI −0.00236 to 0.01087, 13/30 improved). For a directly observable event, we also integrated both circular distributions to predict whether the next paddle would move more than 3°.

| Previous beam | Responses | Observed move >3° | Continuous prediction | Jump prediction | Jump gain in location score ± SE |
|---|---:|---:|---:|---:|---:|
| Just inside | 1,768 | 87.2% | 86.1% | 84.4% | −0.00296 ± 0.00224 |
| Just outside | 1,608 | 93.6% | 90.6% | 92.4% | 0.01180 ± 0.00581 |

The jump improves calibration outside the boundary and worsens it inside. Both models anticipate that the outside group will move more frequently because points within these finite bands have different errors. Estimating the discontinuity requires the model’s left and right limits at the same error. In the full model those limits differ by 5.77 percentage points on average, after holding previous-move status fixed and averaging over that participant’s held-out states. The full model estimates a positive mean probability difference for 19/30 people. In 29/150 training folds the jump coefficient reached its +12 bound. A near-ceiling move rate and flexibility in the neighboring slopes limit how precisely an individual jump can be estimated. The held-out comparison provides little evidence that the additional term is needed to predict new locations.

The participant-weighted near-edge gain was 0.00408 ± 0.00306 with the narrow paddle and 0.00576 ± 0.00676 with the wide paddle (28 people supplied wide-paddle edge trials). Gains by previous move and signed direction are saved in the results. Catch, reward, categorical visual feedback and the chosen paddle’s edge coincide. A predictive change in next actions cannot on its own identify reward as the cause or establish a change in updating beliefs. The neighboring boundary-encoding analysis proposed checking whether graded movement amplitude could mimic changes in willingness to revise; that motivated the observable >3° diagnostic above. Endpoint behavior alone cannot identify the latent move/stay decision.

## Model and validation

After beam t, every model uses the original constant-noise Bayesian learner with 15° drift and its reward-maximizing aim. The next paddle location follows the original stay spike (von Mises concentration 3,283) or the fitted single-width von Mises move distribution centered on that aim. The alternatives each replace the original gate with a bounded logistic probability (0.0001 through 0.9999). Relative error is the absolute circular beam-to-paddle angle divided by the chosen paddle’s half-width. The continuous linear predictor has independent slopes on [0, .75], [.75, 1], [1, 1.25], and [1.25, 2.5], joined at the knots and flat above 2.5. The previous-move coefficient is shared across catches and misses. A block starts with previous move set to zero. The extra jump applies exactly at and beyond 1.

The archived position gate (previously scored around 3.4295) allowed movement history only after catches and used constant move probability anywhere outside the edge. That earlier result identified the importance of relative position but did not measure the contribution of discontinuity against a matched continuous curve. All four gates here share the original aim and form of landing scatter. Observation noise and ordinary move SD can differ across fold-specific fits.

Each participant supplies 15 blocks of 100 trials. Each of five folds holds out three whole blocks at positions f, f+5 and f+10. The first 99 beam outcomes in each block predict the next 99 paddle locations. All parameters are selected on the 12 training blocks. For the alternatives, nine noise SDs from 2° to 60° are supplemented by the archived training-fold value, nested candidates, and local steps of 8, 3 and 1 on the core’s approximately 1% log-SD lattice. The local steps inspect each side once per scale. This is an approximate search; the globally optimal SD and response parameters are not guaranteed. The training loss includes every endpoint and evaluates the density per degree. The optimizer uses the core’s coefficient bounds and negligible numerical ridge. Unpenalized training likelihood selects the SD. The same-block predecessor is available at prediction time. Every held-out score averages first within participant.

Independent circular likelihood calculations reproduce every held-out trial score within 1.5 × 10⁻¹² nats and all original fold means within 1.5 × 10⁻¹⁴. All nested training checks passed. Changing future beams and paddle choices in a chronology check leaves the current gate inputs and Bayesian aim unchanged. In simulations with 8,000 training and 8,000 held-out transitions, a true jump of 1.8 log odds fitted to 2.00 and improved held-out loss by 0.00600. A true zero fitted to 0.11 and yielded a gain of 0.000015.

## Reproduction

From this directory, with the repository’s Clang/Accelerate toolchain, NumPy and SciPy, run the following.

```sh
python3 -B evaluate.py
python3 -B verify.py
```

DESIGN.md records the frozen comparisons. The strict JSON in results.json contains fold parameters, training likelihoods, test block indices, fold and participant losses, and participant-paired uncertainty. Participant IDs and primary/null losses are in subjects[].subject and subjects[].loss.jump/original. The compressed heldout.npz stores each arm’s per-degree log density, move probability and probability of moving over 3° on every held-out response, plus the geometry and observed endpoint flags. Arrays use participant, block and transition order. checks.json records the numerical, synthetic and chronology verifications.
