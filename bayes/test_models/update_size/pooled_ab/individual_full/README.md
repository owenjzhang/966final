# One descriptive A, B and C per participant

Fit each participant independently using every block. Each block uses the original paper motor parameters and sensory SD estimated from that participant's other 12 blocks in the established fold scheme. For each candidate A and B the exact circular learner multiplies the next beam likelihood by A following an overshoot and B following an undershoot, otherwise one. The separate comparator C uses a single common weight after either eligible miss. Fit unpenalized, unconstrained in direction, on the continuous log₂ scale inside the numerical envelope [−12,12]. These descriptive fits use the whole participant record. Their predictive performance is assessed only by the separate free_ab cross-validation.

Use exact scores from the core and trial-specific precomputed nuisance parameters. Start with the five fold-specific estimates, the shared optimum, unit coefficients, a two-dimensional broad search, and separately refine the best well-separated starts. Inspect the neighborhood of the best fit and retain tied solutions near ordinary evidence when possible. For each A or B hold it fixed and reoptimize the other parameter on the exact likelihood. A rough 95% likelihood support interval is the connected region around the best fit within 1.92 total nats; interpolation/bisection approximates crossings and broad anchors check for separated high-likelihood regions. Mark bounds still inside support as open. This is conditional likelihood support, not a coverage-calibrated interval. Counts refer to lagged triggers that actually can change a scored forecast. No participant supplies information for another's estimate.

## Results

[Full participant estimates and support ranges](participant_full_estimates.csv) has one row for each of the 30 people, with each fit based on that person's 1,485 locations. Columns A and B are the two-exponent fit. C is estimated separately under A=B. The ratio column is A/B. The recorded model scores are total descriptive log likelihoods for this person's 15 blocks.

| All-block estimate | Across-person median | Across-person IQR |
|---|---:|---:|
| A, overshoot | 1.332 | 0.906–3.330 |
| B, undershoot | 1.208 | 0.979–1.398 |
| C, shared | 1.219 | 1.009–1.383 |
| A/B | 1.222 | 0.561–1.879 |

A exceeded B in 17 participants, was smaller in 12 and tied for one participant at the upper search bound. Six people had the strict A>1>B point-estimate pattern, eight had A<1<B, 14 had both above one, and two had both below. These full-data fits give different counts from the medians of the five overlapping training-fold estimates. Only the latter folds produced independent held-out forecasts.

The approximate likelihood-support range for A included one in 26 people; three had ranges entirely above one and one below. For B, 21 ranges included one, five were above and four below. Only one person's two marginal ranges simultaneously supported A>1 and B<1. The equality A=B was inside the same 1.92-nat cutoff for 25 people. Of the other five, four had A>B and one had A<B. These individual thresholds are unadjusted and the two marginal intervals are not a joint 95% region.

Open interval flags denote a likelihood profile that remains within 1.92 nats at 1/4096 or 4096. The corresponding endpoint cell is blank. Four A profiles were open below and ten above, including one open on both sides. Two B profiles were open above and none below. A fitted weight at 4096 reflects the numerical search envelope and near saturation. No disconnected support was found at the checked grid points. Effective precision is lower than the decimal places retained in the CSV.

The original core's alternative fixed-condition learner independently reconstructed the 30 people's three descriptive log likelihoods to 2.73e−12 nats. Additional profile optimizations changed the attained maximum by at most 0.0032 nats. More intensive endpoint checks for six individuals placed each closed endpoint within 0.080 nats of its nominal 1.92-nat drop. The profiles use bisection to within 0.04 log₂ units. Run python3 -B evaluate.py and python3 -B verify.py to reproduce. profile_curves.json records the checked likelihoods and checks.json reports independent numerical checks.
