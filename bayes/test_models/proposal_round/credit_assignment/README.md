# Can widening rescue a missed beam?

The sharp change in counterfactual payoff at the unused paddle edge contributed **0.000004 nats per next location** over an equally flexible smooth error rule (paired SE 0.000028, 95% participant t interval −0.000052 to +0.000060). Both models gained about 0.050 over the authors’ rule. The gain follows the common response flexibility. These results provide little predictive evidence that people decide whether to relocate by assigning a missed catch to one decision dimension.

| Held-out location model | Mean loss in nats per next location | Gain over archived null |
|---|---:|---:|
| Archived constant-noise learner and response | 3.485384 | — |
| Current width, chosen-edge hit or miss, error and previous movement | 3.435485 | 0.049899 |
| Geometry plus smoothly varying alternative payoff | 3.435478 | 0.049905 |
| Geometry plus actual counterfactual payoff | 3.435474 | 0.049909 |

The primary beat the archived null for 28 of 30 people (paired gain 0.049909 ± 0.007264 SE). It beat the smooth rival for 14 of 30 (two-sided paired t test p = .885). Its gain over geometry alone was 0.000010 ± 0.000037. Lower loss is better. Each participant contributed 1,485 next locations held out by block.

## What the comparison tests

Every narrow miss loses 10 points. Relocating the narrow paddle to cover that beam would have gained 20 points relative to the miss. At the same center, widening would have gained 15 points for a beam strictly inside 60° and zero outside. Thus the center-minus-width advantage rises from 5 to 20 points at that alternative edge. The primary model predicts that the jump raises the odds of relocating next time. The rival smooths alternative catchability over a six-degree logistic scale. Both have the same number of fitted parameters and sign constraint. On wide misses, recentering gains 15 points and narrowing cannot rescue the miss. On hits the credit feature is zero. See DESIGN.md for the frozen model definitions and the peer challenge.

An original move/stay probability of zero stays zero. Otherwise, both arms add the same seven geometry and history terms to the log odds of the archived move probability. The extra coefficient multiplies the center-minus-width advantage divided by 20. The conditional move retains the ideal aim and fits the move-component concentration, bounded by the original circular-SD range of 0.5° to 40°. Stays retain concentration 3283. All densities are per degree. The primary location parameters in the JSON are intercept, wide, miss, wide times miss, caught relative error, miss overshoot (capped at three half-widths), previous movement, credit, and log move concentration. Geometry omits credit. The width logistic model has the same seven common terms, fits a separate intercept, and uses available widening gain divided by 15 in place of location credit.

## Check at the alternative edge

Within 8° on either side of 60°, 1,463 narrow misses covered all 30 people. Every miss had identical actual reward. The exact rule scored **0.000823 nats worse** than the smooth location rival (paired SE 0.000745). As a separate prediction, the exact rule gained 0.000045 ± 0.000051 nats per binary width choice overall and 0.000917 ± 0.001491 near this edge. Near-edge gains weight each person equally among those with an observation. The following unadjusted rates instead weight each trial equally.

| Narrow miss | Trials | Moved next | Widened next |
|---|---:|---:|---:|
| Inside alternative edge, 52° ≤ error < 60° | 844 | 95.0% | 24.5% |
| Outside alternative edge, 60° ≤ error ≤ 68° | 619 | 93.5% | 32.8% |

Movement is already common on both sides. These rates include ordinary dependence on error magnitude and participant differences. Width was chosen by the participant. Moreover, center gain is exactly determined by chosen width and miss status, which both models already include. The informative shape difference is the alternative-width payoff jump, which also has an exact geometric description. Neither reward processing nor a change in latent belief can be identified from this comparison.

## Reproduction and checks

From this directory run:

```sh
python3 -B evaluate.py
python3 -B verify.py
```

The run reads the archived constant-noise fold fits and exact cached ideal locations in scratch/claude/lab. The cache has zero recorded discrepancy from the engine. Each fold checks its SD, held-out block IDs and independently reconstructed null score. The two primary response nuisance parameters that define the baseline move curve and the learner SD retain their archived training values. All arms refit their additional response parameters on the other 12 blocks only. Coefficients use a unit Gaussian penalty and bounds of ±20, with credit additionally constrained nonnegative. The small optimization uses deterministic nested warm starts and analytic gradients. It does not search global optima or reprofile perceptual noise. Held-out log scores exclude the training penalty.

results.json contains subjects[].subject, subjects[].loss.{primary,null,rival,geometry} and every fold's fitted parameters, losses and held-out blocks. heldout.npz contains log densities and width log probabilities, indexed by participant, block, and preceding outcome. verify.py checks exact boundary cases, chronological predictor slicing, synthetic recovery of a positive effect (2.016 for a true 2.0), and reconstruction of every alternative held-out trial from the saved parameters. The maximum replay discrepancy was zero.
