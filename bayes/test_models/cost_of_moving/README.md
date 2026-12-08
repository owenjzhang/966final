# Does a movement have to earn its cost?

A participant might leave the paddle near its present position when moving all the way to the best catching location would earn few additional points. The cost model predicts the participant's next location using the expected points gained at each possible center and width, less a fitted cost per degree moved. A fixed-fraction control can also explain underreaching. For example, its 20% pullback means moving 80% of the way to the reward optimum on every move.

## Held-out results

**Charging for movement improved prediction over the authors’ model in 28 of 30 participants. A fixed fractional movement toward the reward optimum predicted better still, beating the cost model in 26 of 30.** This supports underreaching relative to the reward optimum. These data do not establish that people priced movements in task points.

| Action rule | Mean log loss | Improvement over authors | 95% paired interval |
| --- | ---: | ---: | ---: |
| Authors’ reward optimum | 3.48538 | — | — |
| Reward minus movement cost | 3.46099 | 0.02440 | [0.01320, 0.03560] |
| Fixed fraction toward reward optimum | 3.44323 | 0.04215 | [0.02578, 0.05853] |

Loss is nats per held-out next location, averaged over 30 participants and 44,550 locations. Each interval is a two-sided paired t interval over participants. The cost improvement had SE 0.00548 and unadjusted p = .000115. The fixed-fraction control gained a further 0.01775 over the cost model (SE 0.00442, 95% CI [0.00871, 0.02680], p = .000386). The training fits selected positive cost in 146 of 150 folds and positive fractional pullback in 140. None selected the highest positive cost. These are exploratory model comparisons on the original sample.

The cost model did relatively better after misses. Across the 10,222 responses after misses, its loss was 0.02541 lower than the fixed-fraction control’s. Across 34,328 responses after catches its loss was 0.03061 higher. Giving every participant equal weight within each stratum gave differences in the same directions (0.03888 lower and 0.02927 higher, respectively). These subgroup scores include both branches of the response model.

## Does payoff curvature explain when people move farther?

At a common 30° target displacement and a cost of 0.05 points per degree, ten identical simulated observations produced the following contrasts. Posterior curvature is the drop in expected reward near the optimal center, measured by the negative second difference at ±1° for the optimal width. A flatter peak makes undershooting cheaper in expected reward.

| Observation SD | Curvature (points/degree²) | Intended movement |
| ---: | ---: | ---: |
| 4° | 0.02016 | 27.5° |
| 12° | 0.01806 | 27.2° |
| 24° | 0.00381 | 17.0° |
| 40° | 0.00295 | 12.5° |

The human-data diagnostic used observations for which the unpenalized optimum at the cost model's fitted SD was 20–30° away. Each fold used its training-trial median curvature in that distance band to classify test trials. Results below are trial-weighted. The measured displacement is the signed actual change along the direction to the reward optimum, including stays. The intended displacement is conditional on the move branch.

| Held-out group | Responses | Mean curvature | Desired distance | Cost-model intended distance | Actual directed change | Cost gain over fraction |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Flatter | 3,824 | 0.01660 | 24.62° | 19.54° | 15.29° | −0.01319 |
| Steeper | 3,800 | 0.01675 | 24.49° | 19.46° | 14.57° | −0.01326 |

The observed strata offered little curvature contrast. The model predicted almost the same average movement in both groups and lost to fixed underreach in both. The stronger difference between synthetic observers demonstrates what the mechanism can predict when payoff curvature varies more.

## Model and comparison

The observer filters beam locations on the authors' 360-mean grid. Its observation SD is constant within a participant-fold and drift SD is 15°. The narrow and wide paddles earn 10 and 5 points for a catch respectively. A miss costs 10 points. For candidate centers on the authors' full 0.1° grid, the cost model chooses the largest value of

`expected points(center, width) − λ × circular distance(center, current paddle)`.

The cost is assessed on the planned displacement. The optimizer can choose either width, including the other width from the one used on the current trial. Neither the observed next width nor next paddle enters this calculation. The score is for next location only. Both alternatives keep the original beam-error-dependent gate and both von Mises response components, with one fitted SD for landing on the move branch. The original stay branch and a cost-adjusted move centered at the current paddle can both explain a near-stay. The behavioral fit therefore cannot identify a subjective effort cost.

Each participant contributes fifteen 100-trial blocks, with 99 next choices per block. The five folds hold out blocks with the same index modulo five. Every alternative includes that fold's exact archived ordinary fit, searches its own observation SD in [2°, 60°], and reestimates all three response parameters. SD takes steps of 1/8 octave across its range, followed by fold-specific ±1/16, ±1/32 and ±1/64-octave refinement at every policy value. Positive cost and fractional pullback are discrete policy grids specified in the protocol. Their values are the same for all participants. Selections maximize the training log likelihood.

For each candidate, the shared response optimizer sees two copies of the 12 training blocks and uses one copy to estimate the likelihood. This preserves its convergence routine while preventing the package's usual all-block warm start from seeing the three real test blocks. The unmodified profiler is used separately to verify the archived ordinary fit. Changing the held-out beams and alternating held-out paddle locations left the cost and fraction training scores and parameters exactly unchanged in the perturbation test. [Frozen protocol](DESIGN.md)

## Verification and reproduction

The native predictor uses the package's compiled single-state Bayesian update and canonical reward tables. It screens 2° cells using the package's bound on the second derivative of expected reward, with an additional allowance in the cell containing the old paddle, where the distance penalty changes slope. It checks remaining 0.1° centers at both widths using exact dot products. At zero cost it calls the original reward optimizer directly. An independent Python/SciPy filter and exhaustive search agreed on maximum net reward in all 336 synthetic checks, including off-grid old centers and wraparound. Later observations and actions did not affect earlier forecasts or other blocks. Reprofiling the 150 archived ordinary fits reproduced their response parameters and training and test scores exactly. Rescoring their held-out per-trial densities reproduced the archive's fold losses within 9 × 10⁻¹⁵ nats.

Run from this folder on the project's macOS/Apple-Clang toolchain. The final fit took 40.3 seconds with three single-thread workers. A separate run using the core’s standard numerical warm start selected identical learner SDs and action parameters in all 300 alternative fits and changed each overall log loss by less than 4 × 10⁻¹⁰. Intermediate data and build products go in `.work/`.

```sh
PYTHONDONTWRITEBYTECODE=1 python3 evaluate.py --workers 3
PYTHONDONTWRITEBYTECODE=1 python3 evaluate.py --check-only
```

[Fit and scoring code](evaluate.py) · [native action calculation](choice.cpp) · [independent checks](verify.py) · [check results](checks.json) · [all participant and fold fits](results.json) · [per-trial held-out log densities and diagnostic variables](heldout.npz)

The analysis reads the local random-walk blocks, canonical learner and response implementation, and archived continuous baseline. Participant order and block indexing follow the shared loader. [Source dataset](../../../data/random-walk-env) · [compiled learner](../../core/learner.hpp) · [response likelihood](../../core/response.hpp) · [independent direct filter](../../core/reference.py) · [archived ordinary fit](../../models/constant_noise/results.json)
