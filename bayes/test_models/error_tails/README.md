# Does ordinary beam noise have thinner tails than Gaussian?

Allowing the learner to choose a Gaussian or a quartic beam distribution on training blocks improved held-out paddle-location predictions. The selectable learner scored **3.477533 nats per response**, compared with **3.485384** for the authors’ continuously fitted constant-noise model. The paired difference was **−0.007851** (participant-bootstrap 95% interval **−0.013118 to −0.003187**). Requiring every learner to use the quartic emission gave a smaller gain whose interval included zero.

## What changes in the learner

The source drifts by a Gaussian step with SD 15°. A beam’s signed shortest angular distance from a candidate source is d. Its likelihood is proportional to exp(−|d/a|^p), where a = s sqrt[Γ(1/p)/Γ(3/p)]. The shape p is 2 or 4, and s is the unwrapped beam SD in both cases. The quartic has a flatter center and thinner tails. At fixed s, its log likelihood has a cubic slope in d, so small discrepancies can have less influence and sufficiently large discrepancies can have more.

The forecast uses that same distribution. For each of 360 possible source locations, integrate the beam density over each candidate 60° or 120° catch window, split across ±180° when it wraps, and weight catch/miss rewards by the resulting probability. Average over the predicted source distribution and maximize on the authors’ 0.1° paddle grid. As in the authors’ Gaussian implementation, probability beyond ±180° on the unwrapped line contributes no catch reward. This principal-angle convention differs slightly from a fully wrapped or renormalized circular emission, especially at the largest Gaussian SDs. The Gaussian branch runs the shared core code. The alternative updates beliefs and evaluates reward from the beam history without the participant’s paddle edge. The original response model still uses beam-to-paddle distance in its stay/move gate.

## Held-out performance

Each participant contributed 1,485 next-paddle responses across 15 independent blocks. The five folds held out blocks with a common block index modulo five, for 44,550 responses total. For each fold and shape we optimized the common beam SD on [2°, 60°] from the original 18 starting points and the archived training SD, re-bisecting the adjacent intervals in log SD to within 0.49%. The three response parameters were fitted on training responses at each candidate SD. The Gaussian and selectable models also considered the exact archived response parameters and SD. Selection used training likelihood only. The reported intervals use 20,000 paired participant bootstrap samples, seed 966. Lower NLL is better. Counts below are better/tied/worse participants.

| Model | Held-out NLL | Difference vs archived | Paired 95% interval | Counts | Difference vs matched Gaussian | Paired 95% interval | Counts |
|---|---:|---:|---|---|---:|---|---|
| Archived Gaussian | 3.485384 | — | — | — | — | — | — |
| Matched Gaussian refit | 3.485388 | +0.000004 | [−0.000075, +0.000078] | 10/3/17 | — | — | — |
| Quartic required | 3.480788 | −0.004596 | [−0.011001, +0.001633] | 19/0/11 | −0.004600 | [−0.010995, +0.001591] | 19/0/11 |
| Shape selected in training | **3.477533** | **−0.007851** | **[−0.013118, −0.003187]** | **19/0/11** | **−0.007855** | **[−0.013105, −0.003206]** | **17/7/6** |

Training selected the quartic in 96 of 150 folds. Sixteen participants selected it in all five folds, seven selected the Gaussian throughout, and seven varied across folds. Training folds for the same participant overlap. These counts describe fit stability and do not estimate the prevalence of distinct learning types. Median fitted beam SD was 16.46° for matched Gaussian, 18.11° for required quartic and 17.71° for the selected shape. The matched Gaussian kept the full saved parameter vector in 78 of 150 folds.

| Held-out fold | Archived Gaussian | Matched Gaussian | Required quartic | Selected shape |
|---:|---:|---:|---:|---:|
| 0 | 3.612637 | 3.612742 | 3.606347 | 3.606580 |
| 1 | 3.476051 | 3.476011 | 3.475163 | 3.470430 |
| 2 | 3.427801 | 3.427756 | 3.424953 | 3.420623 |
| 3 | 3.447601 | 3.447598 | 3.440889 | 3.435832 |
| 4 | 3.462829 | 3.462833 | 3.456586 | 3.454199 |

## Where the shape changes targeting

For both shapes, use the archived fit’s beam SD and response parameters. Before each held-out beam, measure its signed error from the Gaussian source prior’s circular mean and divide by the square root of the sum of beam variance and prior circular variance in squared degrees (−2 log R in radians squared). Exclude the first beam of each block, whose prior has no direction. The target shift is the change from each model’s preceding optimal paddle toward the signed innovation. Means give each participant equal weight.

| History-standardized innovation | Scored trials | Gaussian target shift | Quartic target shift | Quartic minus Gaussian next-choice NLL | 95% paired interval |
|---|---:|---:|---:|---:|---|
| Moderate, 0.5 ≤ abs(z) < 1.5 | 19,031 | 13.83° | 13.04° | −0.003843 | [−0.008192, +0.000116] |
| Large, abs(z) ≥ 2 | 5,202 | 41.17° | 45.23° | −0.005220 | [−0.060052, +0.046965] |

The target shifts are model predictions. The next-choice NLL uses observed paddle locations. Both subgroup intervals include zero, so the observed choices in each stratum alone do not resolve the predicted crossover. A controlled example holds ten preceding beams at 100° and assumes SD 20°. A new beam 15° away shifts the Gaussian/quartic targets 7.8°/7.7°, while a new beam 80° away shifts them 41.6°/49.1°. The changes are small near the center and become substantial in the tail. The full held-out comparison supports a flexible error-to-update relation within this model family. It cannot identify a person’s internal noise distribution or rule out a nonlinear updating heuristic.

## Reproduction and numerical checks

Run from this folder with Python, NumPy, SciPy and the repository’s macOS clang/Accelerate toolchain.

```sh
PYTHONDONTWRITEBYTECODE=1 python3 -B evaluate.py --workers 3
PYTHONDONTWRITEBYTECODE=1 python3 -B verify.py
```

[DESIGN.md](DESIGN.md) records the primary design frozen before alternative scoring. [results.json](results.json) contains every participant and fold’s held-out scores, fitted SD, shape, response parameters and training likelihood. [heldout.npz](heldout.npz) stores per-response log densities by subject, block and response, along with signed innovations and diagnostic shifts. Build files and restartable participant outputs live in the ignored .work folder.

[checks.json](checks.json) records the numerical tests. Numerical integrals recover unit unwrapped density mass and the specified variance (maximum absolute errors 1.3 × 10⁻¹³ and 1.9 × 10⁻¹² deg²). Direct quadrature agrees with the catch reward table to 6 × 10⁻¹² reward units. Independent positive-sum drift and exhaustive search across all 7,200 actions agree with the chosen width and grid location on wraparound and extreme-surprise synthetic sequences at SD 2°, 20° and 60°. The null produces the exact original core targets on all 45,000 archived-fold observations. Independent Python response likelihoods agree within 10⁻¹² nats on every held-out response for all four arms.

## Post-hoc check with movement-dependent response scatter

A separate fit lets the angular SD of a single movement component grow with the intended movement amplitude A, according to sqrt(s0² + k²A²). This changes one aspect of response variability while keeping the stay gate and each learner’s reward-maximizing aim. We ran this check after seeing the results above. For both beam shapes we refitted the beam SD and all four response parameters on training blocks with the same 18 SD seeds and refinement tolerance. We included the exact archived single-width signal-dependent fit from the movement_precision analysis and each shape’s fit from the primary analysis at k = 0.

| Beam model with movement-dependent scatter | Held-out NLL | Difference vs matched Gaussian | Participant-bootstrap 95% interval | Better/tied/worse |
|---|---:|---:|---|---|
| Archived signal-dependent Gaussian | 3.416312 | — | — | — |
| Matched Gaussian | 3.416270 | — | — | — |
| Quartic required | 3.413130 | −0.003140 | [−0.007390, +0.000828] | 18/0/12 |
| Shape selected in training | **3.410996** | **−0.005274** | **[−0.008814, −0.002287]** | **16/11/3** |

Against the archived signal-dependent Gaussian, selecting shape improved NLL by 0.005316 (paired difference −0.005316, interval [−0.008863, −0.002329], 20/0/10). Training chose quartic in 83/150 folds, with 14 participants always quartic, 11 always Gaussian and five mixed. The shape benefit therefore persists under this specific change to the execution model. Both comparisons reuse the same participant sample.

[ROBUSTNESS_DESIGN.md](ROBUSTNESS_DESIGN.md) records this additional comparison. Run `PYTHONDONTWRITEBYTECODE=1 python3 -B robustness.py` after the primary analysis and the sibling movement_precision analysis. The script compiles the sibling response scorer inside this folder’s .work directory. It checks every saved Gaussian fold against its archived score and independently evaluates the held-out likelihoods with SciPy and vectorized inversion of the circular SD relation. The largest trial-level disagreement was 3.8 × 10⁻¹² nats. [robustness_results.json](robustness_results.json) gives all subject and fold fits and [robustness_heldout.npz](robustness_heldout.npz) supplies all four arrays of per-response log density.
