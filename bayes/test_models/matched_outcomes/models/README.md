# Does a missed beam still pull the paddle after another beam arrives?

The added Bayesian memory term did not improve held-out prediction in either environment. Its fitted coefficient had opposite signs across cohorts. The scope is the location of the second response after a focal near-edge outcome, conditional on the actual intervening paddle and new beam.

| Environment | Matched sequence–times | Pairs | Distinct scored choices | Motor loss | Motor + stored loss | Gain, nats/choice | 95% interval, both participants and sequence |
|---|---:|---:|---:|---:|---:|---:|---:|
| Random walk | 432 | 664 | 1,070 | 3.061615 | 3.061680 | −0.000065 | [−0.002549, +0.002339] |
| Change point | 322 | 623 | 899 | 2.288558 | 2.290260 | −0.001702 | [−0.014956, +0.004724] |

A positive gain favors adding the memory term. Each sequence–time has unit weight. A pair receives an equal share of that unit and its members split the share. Thus re-used controls and additional pairs from a crowded sequence–time cannot give that event greater weight. Every eligible observation entered, including unchanged paddles. The 30 people in each cohort contributed matches on 86 distinct random-walk trajectories and 79 change-point trajectories.

## What separates the models

Both models start from the same full posterior over beam source angle and noise. On a trial within 5° of the chosen paddle edge, they raise the sensory likelihood to 1.5 for a miss and 0.5 for a catch. At each trial, the ordinary history before the focal beam uses unit likelihood exponents. The current readout is the expected sine displacement of the source from the actual paddle, in degree units. Posterior averaging retains directional uncertainty. The response model learns the size of its readout coefficient. The chosen exponents specify an intervention, so this comparison does not establish that a half-unit change in exponent describes immediate human learning.

For the focal beam at trial t, the motor rival can retain the resulting immediate shift in its intended movement. Its fitted amplitude can depend on the magnitude of the actual movement into t+1 and the new beam error. It also has a separate lag-two motor offset, original signed catch or miss, original width and edge position, new beam error and intervening displacement. Both arms read the new beam at t+1 with the same immediate outcome rule. The stored arm adds one term that changes the prior *used to interpret the new beam*. Compute the difference between the posteriors after that beam with and without the focal tilt, project both onto the actual paddle at t+1, and estimate a signed coefficient on this difference. Holding the rest of the history fixed isolates the immediately preceding beam's contribution. Repeated reward tilts throughout the entire block would define another intervention.

The environmental prior comes from the prior replication analysis. A 3° grid tracks angle and two noise states with SD 10° and 30° and switch rate 1/16. The mean takes a 15° Gaussian walk in one cohort and resets uniformly with probability 1/16 in the other. The code reuses the replication loader and gate fitter and the shared bayes/core geometry, noise levels and drift. The new branching filter is checked against the replication at zero tilt and against a separately written dense filter at the two finite tilts.

Fit five folds of disjoint, randomly assigned exact full-sequence identities. Every participant who saw a test sequence and every trial in that sequence stays in the same test fold. Each participant's common response head uses all available transitions on their training sequences. It fits a move gate, movement center, and target-distance-dependent scatter. Each cohort's matched correction uses only matched members from its training sequences. Both correction heads include the motor covariates. Their fitted coefficients can change when the additional stored term enters. The zero correction is their regularization center. [Frozen analysis design](DESIGN.md)

## What the gain measures

For an unchanged paddle the log score is log P(stay). For a move it is log P(move) plus the wrapped-Cauchy log density of the signed angular displacement per degree. This defines probability relative to a unit atom at the old paddle plus angular Lebesgue measure in degrees. The gates coincide across candidates, so unchanged paddles contribute zero to their difference. A secondary calculation integrated each candidate's full location distribution into 360 one-degree bins centered on displacements from the old paddle. The resulting gains were +0.000041 nats in random walk and −0.001706 in change point. On just the trials that moved, the primary continuous gains were −0.000095 and −0.003614.

The paired-inclusion intervals in the table resample participant multiplicities and whole sequence multiplicities. Each pair mean receives the product of its two participant counts and its sequence count, in addition to its original fractional weight. The prespecified row-level implementation weights each scored member by its own participant count and sequence count, conditional on partner eligibility. Those 95% intervals were [−0.001779, +0.001556] and [−0.008464, +0.002770]. Both calculations use 10,000 multinomial draws and fixed out-of-fold predictions. They describe variation in which scored people and histories enter the test set. Re-estimation of all training parameters for a new population could add uncertainty.

## Magnitude, calibration and sensory-noise sensitivity

The fitted stored coefficients averaged −0.100 and +0.188 across held-out rows in random walk and change point. At unit coefficient the corresponding mean absolute single-trial shifts of a moving center would be 1.85° and 1.48°. At the fitted coefficients, setting only the stored component to zero would change moving centers by an average absolute 0.25° and 0.28°. The fitted motor rival compensates for most of this. Comparing the two separately fitted heads changes their predicted moving centers by an average absolute **0.075° and 0.168°**. Weighting the stay and move components to obtain the mean circular direction gives changes of 0.058° and 0.098°. Absolute errors of this all-choice point prediction were 7.324°/7.318° for the two random-walk models and 6.922°/6.930° for the change-point models.

Orienting toward the focal beam from the original paddle, the stored term alone predicts a signed miss-minus-catch difference of −0.37° and +0.53° in the moving center. Including the refitted motor terms changes these differences between models to −0.006° and −0.048°. A design-only regression predicted 89% and 71% of out-of-fold variance in the stored covariate from the motor correction covariates. This similarity limits how much behavior can separate the accounts.

The common gates predicted movement on 73.5% and 51.1% of matched responses, compared with 69.0% and 47.1% observed. The stored models' central 50% intervals covered 46.3% and 46.5% of actual moves. Their 90% intervals covered 98.3% and 93.2%, showing that the fitted tails were broad, particularly in the random-walk cohort. Refitting the full procedure at sensory SDs of 14° and 42° gave gains of −0.000753 [−0.003443, +0.001539] and −0.000291 [−0.002608, +0.001485]. The intervals here resample both matched participants and their sequence. Both the nominal and noisy observer estimates are compatible with a small predictive advantage or disadvantage.

## Recovery and verification

In each cohort, 120 simulations at each of three planted coefficients generated new stay/move decisions and new continuous angles on the real matched histories. Each distinct observation received a single simulated response even if used in several pairs. Simulations used the fitted motor head's out-of-fold centers, gates and scales and refitted both matched correction heads. They condition on the observed sequence of preceding paddles and trained background predictions. They do not simulate closed-loop behavior or retrain participant nuisances.

| Planted stored coefficient | Mean recovered, RW / CP | Mean held-out gain, RW / CP | Runs with gain > 0, RW / CP |
|---:|---:|---:|---:|
| 0 | +0.040 / −0.031 | −0.00037 / −0.00061 | 30 / 38 of 120 |
| 1 | +0.753 / +0.743 | +0.00335 / +0.00456 | 106 / 99 of 120 |
| 3 | +2.190 / +2.266 | +0.02824 / +0.04137 | 120 / 120 of 120 |

At the unit effect, 95% of simulated gains ranged from −0.00079 to +0.01158 in random walk and −0.00254 to +0.01570 in change point. A positive point estimate in these simulations is a weaker criterion than an uncertainty interval excluding zero. The experiment distinguishes a large planted displacement more readily than a small one. The estimates remain conditional on the chosen observer, motor policy, response noise and observed histories. [Full recovery distributions](recovery.json)

Zero perturbation made the three Bayesian branches equal. The replication's neutral moments agreed within 1.5 × 10⁻¹¹ degrees. A dense, independently implemented forward pass on sampled catch and miss histories reproduced the two perturbed updates within 1.1 × 10⁻¹⁴ degrees. Future observations did not change earlier moments. One-degree bins summed to unity, and direct numerical integration normalized the continuous moving density. Independent wrapped-Cauchy score replay agreed within 1.5 × 10⁻¹³ nats. Matching, fold separation, readout timing, background reconstruction and center replay are included in the checks. [Verification results](checks.json)

## Reproduction

From this directory run the following commands with Python, NumPy and SciPy. The four compressed archives contain the row and pair keys, fractional weights, folds, all branch moments, held-out log densities, movements, background parameters and matched model coefficients. The focal sequence index is zero-based and the flattened response index references the update after trial t+1.

```sh
python3 -B evaluate.py
python3 -B verify.py
python3 -B report.py
```

[Results and diagnostics](results.json) · [Fitting and scoring code](evaluate.py) · [Uncertainty and recovery code](report.py) · [Independent checks](verify.py)
