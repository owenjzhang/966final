# Individual overshoot and undershoot curves

The requested fits are in [the participant-by-participant report](individual/README.md). Each of the 30 participants has four independently estimated coefficients and separately fitted constant-weight and sign-blind comparison models. [All individual estimates](individual/participant_estimates.csv) · [150 training-fold fits](individual/fold_parameters.csv) · [Individual uncertainty](individual/participant_uncertainty.csv)

## Shared-cohort comparison

The shared curve is a separate reference fit. It assumes every person shares the same four evidence-weight coefficients, while retaining each person's original sensory and motor estimates. Let m be the earlier miss distance beyond the actual paddle edge and f=m/(m+30), with m in degrees. The descriptive fit to all 44,550 responses gave **A(m) = 1.359 exp(−0.146 f)** for overshoots and **B(m) = 1.251 exp(−0.401 f)** for undershoots. Unclassified earlier trials leave the exponent at one. The weights apply to the next independently observed beam. Thus the predicted response follows the observation that reveals the original miss by two paddle reports.

| Shared fitted likelihood power | At the edge | 15° beyond | 30° beyond | 60° beyond |
|---|---:|---:|---:|---:|
| Overshoot | 1.359 | 1.294 | 1.263 | 1.233 |
| Undershoot | 1.251 | 1.094 | 1.024 | 0.958 |

The shared four-parameter curve gained +0.000005 nats per held-out location over two constant independent class weights (95% participant-paired interval −0.000210 to +0.000221), −0.000058 [−0.000229, +0.000114] over a single sign-blind size curve, and +0.000121 [−0.000201, +0.000443] over neutral weighting. The apparent shapes in the descriptive fit gave little predictive advantage on new blocks.

Overshoots and undershoots supplied 750 and 2,857 cues. Only 42 overshoots and 83 undershoots exceeded 60°. A ±0.5 change in the overshoot log slope, compensated by an opposite intercept change to preserve the weight at the median 14.3° overshoot, cost just 0.48–0.67 log-likelihood units over all held-out-nuisance blocks used for description. The same perturbation about the median 12.9° undershoot cost 4.97–5.42 units. The overshoot intercept and slope can trade off substantially. This is a fixed-pivot sensitivity rather than a full likelihood profile.

## Computation

Five within-person block folds estimate each shared training curve on the 12 training blocks of all participants. Only the other three blocks are predicted. A separate descriptive estimate uses every block with that block's cross-fitted original observer SD and motor parameters. Optimization starts on a smooth circular-innovation Gaussian approximation and refines with the exact discretized circular Bayesian utility and original normalized one-width move/stay density. Fitting uses endpoint log powers at f=0 and f=1, each in [−log 16,+log 16], keeping both coefficients and directions free. The four-parameter fit always admits all nested solutions. Two independent optimization runs supplied constant shared baselines and the higher exact training likelihood was retained. Finite searches on the 0.1° reward grid do not guarantee a global optimum. Numerical replay agreed with the independent core within 1.2 × 10⁻¹² nats per trial. The participants, ranges and stimuli are the same as in the individual analysis. Shared-curve results and figures should be interpreted as one alternative pooling assumption.

Run `python3 -B evaluate.py` for the common curve and see the individual report for separate fits. `results.json` and `heldout.npz` here are shared-cohort outputs. The identically named files in `individual/` are participant-specific. `verify.py` replays both datasets and checks model nesting against the original core. [Model specification](DESIGN.md)
