# Two common exponents with positive, continuous support

## Protocol frozen before fitting

The overshoot exponent A and undershoot exponent B multiply only the next beam's Gaussian log likelihood after the corresponding eligible miss. Every other weight is exactly one. Beliefs reset across blocks; all 99 later paddle locations per block are scored. A and B are independent positive numbers bounded between 1/16 and 16; their order is unconstrained and the fit is unpenalized. The shared comparison estimates C on both eligible kinds, with unclassified weight one. The ordinary model has all weights one.

We maximize total location log density jointly over 30 participants. The primary descriptive estimate uses all 44,550 choices, each scored at its participant's original observation SD and motor settings estimated on the other 12 blocks (cross-fitted nuisance). These exponent estimates use all choices and are descriptive. For honest prediction, each of five grouped folds estimates A, B or C on all participants' 12 training blocks using that fold's archived nuisance fit, then scores only their three held-out blocks. Neither held-out choices nor all-data exponents initialize the CV search. The same people appear in training and test. Report participant-paired CV log-density gains and intervals.

Use the shared exact discrete circular filter and normalized original paper motor scorer. First optimize a smooth Gaussian/Kalman approximation continuously over the full domain to find a start, then directly optimize the exact circular filter objective over continuous log-exponents with derivative-free searches. Always try each nested setting. The core's 0.1° action optimization makes the exact objective nonsmooth; record search checks and avoid interpreting final decimal places. Obtain descriptive participant-cluster percentile intervals by resampling 30 whole participants and maximizing their pooled log likelihood on a locally interpolated two-dimensional exact log-likelihood surface. Check for envelope hits, replay interior test points and validate selected resamples by direct continuous exact optimization. Use reproducible multinomial bootstrap draws, at least 1,000. Report intervals for A, B and A/B. These conditional intervals keep the estimated nuisance parameters fixed. If the data favor A>B while B remains above one, do not call it evidence of undershoot downweighting.

## Secondary pooled results

The per-participant estimates are the primary analysis and are available in ../free_ab/participant_estimates.csv. The pooled analysis below deliberately assumes that all participants use the same exponents.

| Shared population parameter | All-data estimate | 95% participant-cluster percentile interval |
|---|---:|---:|
| A, evidence weight after an overshoot | 1.309 | 0.914–1.928 |
| B, evidence weight after an undershoot | 1.113 | 0.985–1.219 |
| A/B | 1.176 | 0.847–1.787 |

The single fitted common exponent C was 1.125. Constraining A=B cost 1.967 descriptive log-likelihood units across 44,550 choices. The two-weight point estimates are above one. They leave substantial uncertainty about the direction of either weight and their ratio.

| Model | Cross-validated negative log density per location |
|---|---:|
| Independent shared A and B | 3.485258 |
| One shared C | 3.485247 |
| Unweighted | 3.485384 |

Allowing two weights instead of one changed held-out log density by −0.0000109 [−0.0001549,+0.0001332] nats/location, paired p=.879 (11 of 30 participants better). Relative to unit weights, the change was +0.0001257 [−0.0002056,+0.0004570], p=.444 (18 better). One common C gained +0.0001365 [−0.0001889,+0.0004620], p=.398 (20 better). Each training-fold A was between 1.205 and 1.397 and each B was between 1.060 and 1.122. The training splits overlap, so those five selections cannot serve as five independent replications.

The exact optimizer evaluated 172–226 distinct parameter pairs per fit across its original/nested starts, oppositely directed simplexes and local probes. Every CV optimum improved the best nested quarter-octave grid point by at least 0.819 training nats. No point on the independent 13×13 descriptive uncertainty surface improved the descriptive optimum. On 2,000 resampled cohorts, no optimum reached the interpolation envelope. Six direct exact optimizations moved interpolated bootstrap parameters by at most 0.0694 log₂ units (4.9% in weight). Interpolation error for the nine off-grid likelihood checks was at most 0.412 total nats. Exact optimizer rounding and Monte Carlo uncertainty warrant reporting two or three significant digits. An independent reconstruction from the core's categorical filter and response evaluator agreed within 1.2e−12 nats per trial. To reproduce, run evaluate.py, uncertainty.py, verify.py with python3 -B in this directory. Bootstrap matrices, held-out trial log densities, fold parameters and numerical checks are saved alongside these scripts.

## Independent audit of the primary individual fits

The primary program passes one participant's 12 training blocks to the optimizer. Its only starting values depend on that participant's training likelihood or fixed constants. The other three blocks first enter the held-out prediction after the fitted A and B have been returned. For all 30 people and five folds, an independent audit reconstructed the sign codes from raw angles, matched the motor parameters/SD to that person's archived training fold, and recovered every model's training log likelihood and held-out score through the original core filter and likelihood implementation. Largest discrepancies were 2.73e−12 training nats and 1.16e−12 per held-out location. The five fold-specific parameter vectors are selected separately in each individual. Person-level A and B here are medians of that individual's identified training-fold estimates.

The median A across people was 1.408 (IQR 0.843–2.520) and median B was 1.165 (0.922–1.425). Seventeen had A>B, 13 had A<B, nine had A>1>B and seven had A<1<B. Another 12 had both above one and two had both below. With 149 identifiable fold pairs, A>B occurred in 77 and the reverse in 72. One fold had no training overshoot, so its neutral placeholder A=1 was excluded from person-level A. Twenty-six folds had fewer than five training overshoots. Three A and three B estimates lay within 0.1 log₂ units of the broad numerical bounds. The individual optimizer used a median 452 likelihood evaluations per fold, with three independently started simplexes in identified folds; the median final log-likelihood spread between starts was 0.027 nats and the maximum 2.44 before final coordinate and off-axis polishing.

For a direct identification check, we swept A at powers of two spanning [1/4096,4096] plus its reported fitted value while reoptimizing B. In the absence of overshoots (0 over, 62 under), every A gave identical predictions at fixed B; there is no identifiable A. In a fold with one overshoot and 56 undershoots, A values from 1/4096 through 1 were within two training nats of the reported optimum. In the most overshoot-rich fold (80 over, 92 under), the corresponding grid range still spanned 0.5–4. These illustrative likelihood contours are conditional descriptions of the training data. Run audit_individual.py with python3 -B to reproduce the independent replay and profiles in individual_audit.json.
