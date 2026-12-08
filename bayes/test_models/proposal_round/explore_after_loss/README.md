# Does failure trigger exploration on the next move?

A model that assigned more broadly scattered responses after a miss scored 3.38246 nats per next paddle location. Allowing occasional broad responses with the same probability after misses and catches scored slightly better, at 3.38008. The data support movement-dependent scatter while giving little reason to interpret the broad component as exploration after failure.

| Model | Mean held-out loss | Gain from allowing miss-gated scatter, paired SE |
|---|---:|---:|
| Authors’ original constant-noise learner and response | 3.485384 | +0.10292 ± 0.00857 |
| Two widths that grow with intended movement, fixed broad share | 3.380084 | −0.00238 ± 0.00145 |
| Same two widths, broad share can increase after surprising beams | 3.385302 | +0.00284 ± 0.00610 |
| Same two widths, broad share can increase after misses | 3.382462 | — |

The prespecified comparison against surprise favored miss gating in 11 of 30 participants. The paired participant 95% t interval was −0.00964 to +0.01532 nats per response. One surprise fit estimated zero broad share for low-surprise beams and incurred a held-out loss 0.869 nats/response above the fixed-share control in that fold. The mean difference against the fixed-share control had a 95% interval of −0.00534 to +0.00058. Its apparent improvement over the authors’ original formula is accounted for by the pre-existing movement-precision model.

## Models and fitting

After beam t the authors’ learner picks the reward-maximizing aim for t+1. The original gate uses the absolute distance from beam t to paddle t. Conditional on staying, the next location follows a von Mises with concentration 3,283 centered on paddle t. Conditional on moving, the ordinary component has circular SD √(s₀² + k²A²) and the broad component has R times that width, both centered on the ideal. A is the distance from paddle t to that ideal. Neither outcome nor surprise changes the ideal.

The miss gate turns on when beam t lands on or outside paddle t’s edge. The surprise gate turns on when beam t’s negative log predictive density, evaluated before updating on it, exceeds the training threshold matching the training miss rate. The predictive density averages the Gaussian beam likelihood across 360 candidate source locations under the Bayesian prior. Every block starts with a uniform prior. Computing the predictive density uses no participant actions. The held-out rates of misses and high surprise were 22.95% and 22.99%, respectively. Two-thirds of misses were high-surprise beams.

The learner SD for both extensions was fixed at each fold’s archived training optimum from the two-width movement-precision model. For each extension we refitted the original gate threshold and lapse, floor SD, amplitude slope, broad ratio and both broad shares under the original [0, .95] share bound and the order constraint. We optimized the joint training likelihood from two starts, retaining the nested solution as a candidate. A zero increase is admissible and was estimated within 0.00001 on 100 of 150 miss fits. The comparison is conditional on the training-fitted learner SD and uses local response optimization. Each participant’s 15 blocks were partitioned modulo five. We scored all 99 within-block next responses for each block under per-degree densities.

## What happened near the edge?

For a descriptive check, take endpoints that moved more than 3° and express error relative to the ideal in units of the fixed-share model’s ordinary movement width. Positive error points back toward the old paddle. Within 5° of the chosen edge, 1,980 moves followed misses and 2,033 followed catches. The participant-averaged fraction that undershot by more than one ordinary width was 33.0% after misses and 26.2% after catches, a difference of 6.75 ± 1.99 percentage points. Overshoots by more than one ordinary width changed by −0.34 ± 1.38 points. This directional imbalance fits the peer’s proposed partial-adjustment account and limits a symmetric exploration interpretation.

Across all moved endpoints, absolute error was 0.058 ± 0.020 ordinary widths smaller following misses. The move into the paddle location on which a miss subsequently occurred already had 0.326 ± 0.059 ordinary widths greater absolute error than the move into a subsequent catch. The chosen location and width affect the resulting outcome. These descriptive contrasts select on observed movement and do not identify a causal effect of feedback or a belief update. Prior landing analyses also found directed adjustments toward the old paddle.

## Reproduction

From this folder, use Python with NumPy, SciPy and the project’s macOS clang/Accelerate toolchain.

```sh
python3 -B fit.py
python3 -B check.py
```

The evaluation reads the sibling movement_precision archived fits, original trial log densities and native response scorer. Compilation and caches use the workspace’s top-level codex folder. See DESIGN.md for the frozen choices. In results.json, subjects[].loss gives each participant’s four losses, and subjects[].folds includes training parameters, the surprise cut and held-out fold losses. In heldout.npz the four score arrays contain log densities in participant, block and within-block transition order. checks.json includes time-shift and near-edge diagnostics. Each four-entry descriptive vector gives signed error, absolute error, fraction above +1 width and fraction below −1 width, in that order.

Independent SciPy calculations reproduced all 178,200 trial predictions within 3.1 × 10⁻¹² nats. The original fold archive reproduces a mean loss of 3.485383736994. Perturbing future beams preserved every earlier predictive surprise. A synthetic example with broad shares of 0.10 and 0.55 recovered 0.097 and 0.576, and using the correct event improved fresh log scores over shifted event flags by 0.0954 nats/response.
