# How much of the previous move needed correcting?

**We fit a separate over/undershoot equation to every participant.** Knowing the fraction of the previous move that needed correction helped predict held-out choices relative to fitting two constant weights (+0.00135 nats per location, 95% CI +0.00013 to +0.00257). Allowing separate overshoot and undershoot coefficients scored slightly worse than a single fractional coefficient for the same person (−0.00030, CI −0.00062 to +0.00002). The fitted two-branch equation also scored close to the neutral observer. The 30 equations and their predictions are in the [individual coefficient and example table](participant_equations.csv).

## The fitted equation

Let D be the size of the person’s preceding paddle movement, and m the distance by which the missed beam lay outside the paddle’s successful interval. Both are in degrees. Use the shorter circular arc and require the movement and eventual beam displacement from the old paddle to have the same direction. An overshoot ended too far along that arc, while an undershoot stopped short. Retrospectively, the displacement closest to success was D − m after an overshoot and D + m after an undershoot. Because a catch requires the beam strictly inside the edge, these values are limiting displacements at the boundary. The fractional change the previous movement would have needed was therefore −m/D or +m/D.

For participant i, fit two continuous, freely signed coefficients. The fitted likelihood exponent for the **next new beam** is

```text
                         ⎧  2^[a_over,i  × m/(m + D)]    after overshooting
β for the next beam  =   ⎨  2^[a_under,i × m/(m + D)]    after undershooting
                         ⎩  1                            otherwise
```

A weight above one makes the next beam more influential in the participant’s circular source posterior. A weight below one makes it less influential. If the person acted on X[t−1], moved D, and then missed X[t], the tag changes the weight of X[t+1] and predicts P[t+2]. The weight concerns the next observation. The closest successful move concerns the earlier decision and uses hindsight. Stays, catches, ties, incompatible movement directions, and ambiguous antipodes receive neutral weight and retain their usual scores. At block starts all history resets.

The all-block individual estimates had median a_over = 2.648 (interquartile range 0.609–2.954) and median a_under = 0.416 (−0.326–1.243). Twenty-one people had a_over > a_under; ten had a_over > 0 > a_under. Across the actual held-out tags the geometric mean weights were 1.153 after overshoots and 1.077 after undershoots. The participant medians summarize substantial heterogeneity. The two rows below are the first two participants in the archive, each with their own descriptive fit.

| Participant | Over / under events | a_over | a_under | After overshooting by 10° on a 50° / 100° move | After undershooting by 10° on a 10° / 40° move |
|---|---:|---:|---:|---:|---:|
| 570157c6… | 8 / 102 | 2.926 | −0.616 | 1.402 / 1.202 | 0.808 / 0.918 |
| 5bd2a079… | 35 / 124 | −0.693 | 2.862 | 0.923 / 0.957 | 2.696 / 1.487 |
| Median of 30 individual predictions | | | | 1.358 / 1.182 | 1.155 / 1.059 |

A 10° correction after a 10° undershoot would have required doubling the previous move. The same correction after a 40° undershoot would have required adding one quarter. The overshoot examples use longer moves because every paddle has a half-width of at least 30°. In an overshoot, m = D − |u| − half-width, where u is the eventual beam’s displacement from the old paddle. Thus m < D and the fitted saturation factor m/(m + D) is below 0.5. Its largest observed value was 0.449, compared with 1.000 to rounding for undershoots. The asymptotic overshoot weight 2^a_over extrapolates beyond observable geometry. Within ±5° on both dimensions the four illustrated situations had 45, 9, 363 and 44 observed events, respectively. The 100° overshoot example draws on just five participants.

## Held-out tests of individual fits

Each participant’s coefficients were estimated only from their own 12 training blocks in each fold. The three remaining blocks were reserved for scoring. The original constant observation-noise SD and three-parameter response model were fixed at their training-fold estimates for all models. Each comparison uses the same 30 participants, 150 person-folds and 44,550 scored responses. Positive gain means higher log density under the first model. Intervals are paired t intervals across participants. The individual descriptive equations above use all blocks, pairing each block with sensory and motor nuisance estimates learned from the other blocks. Their predictive assessment comes from the five separate training-only fits.

| First model minus comparison model | Gain in nats/location | 95% paired interval | Better / worse |
|---|---:|---:|---:|
| **Separate over/under fraction vs the same fraction with one shared endpoint** | **−0.000301** | **[−0.000625, +0.000023]** | **12 / 18** |
| Separate fraction vs separate signed-category constants | +0.001351 | [+0.000130, +0.002572] | 19 / 11 |
| Separate fraction vs angular correction alone | +0.000295 | [−0.000276, +0.000866] | 18 / 12 |
| Separate fraction vs neutral | −0.000093 | [−0.001150, +0.000963] | 12 / 18 |
| Shared fraction vs neutral | +0.000207 | [−0.000718, +0.001133] | 15 / 15 |
| Separate signed-category constants vs neutral | −0.001444 | [−0.003361, +0.000472] | 7 / 23 |
| Separate fraction with fitted scale vs separate fraction with fixed scale | +0.000045 | [−0.000332, +0.000421] | 11 / 19 |
| Separate fraction with fitted scale vs shared fraction with fitted scale | −0.000134 | [−0.000821, +0.000554] | 13 / 17 |
| Separate fraction with fitted scale vs signed-category constants | +0.001396 | [+0.000188, +0.002603] | 19 / 11 |
| Separate fraction with fitted scale vs neutral | −0.000049 | [−0.001359, +0.001262] | 11 / 19 |

The shared fraction fits one coefficient per person and allows precisely the same magnitude information as the two-branch model. The categorical constants fit two coefficients per person, apply them on every event in the corresponding category, and revert to unit weight otherwise. The angular model replaces m/(m + D) with m/(m + 30°). Its comparison with the relative model leaves the importance of movement-size normalization uncertain. Near-edge errors automatically receive weights close to neutral in both continuous size models, which could explain their advantage over a constant directional correction. Average losses were 3.485477 for the two-branch fraction, 3.485176 for the shared fraction, 3.486828 for the category constants, 3.485772 for the angular correction, and 3.485384 for neutral.

The scale sensitivity replaced the size term with m/(m + sᵢD) and estimated sᵢ independently for each participant and fold in [0.25, 4]. It did not improve held-out prediction reliably. The median fold scale was 0.304, with 45 fits on its lower bound and 17 on its upper bound. In the fixed-scale model, 34 overshoot log endpoints and two undershoot log endpoints reached the [−3, 3] bounds. Across folds the training sets contained 0–80 overshoots versus 30–149 undershoots. Twenty-six folds had fewer than five overshoots and one had none. In that fold its otherwise unidentified coefficient was set to zero. Limited exposure and the geometric restriction on the overshoot branch weaken individual endpoint estimates.

## Secondary population model

The earlier population fit used a single pair of coefficients across all participants. Its descriptive equation gave a_over = 1.888 and a_under = 0.107, with s = 1. Its held-out gain over the pooled shared-fraction control was +0.000021 (95% CI −0.000173 to +0.000215). This is a separate analysis. Every fit in the preceding sections is participant-specific. [Pooled fits](results.json) · [Pooled trial scores](heldout.npz)

## Checks and files

Optimization used continuous bounded parameters, a smooth Gaussian search to propose starting points, and several exact circular-likelihood refinements. The optimizer also evaluated the nested simpler fits directly. The exact core’s 0.1° reward grid gives a locally stepped training objective. The returned coefficients are numerical fits; their last decimal places carry no substantive interpretation.

Run `python3 -B individual.py` and `python3 -B verify_individual.py` from this folder. The latter independently reconstructed all 900 model training scores and 311,850 held-out model predictions. The saved likelihoods, targets and exponents replayed exactly. The largest held-out density discrepancy against the original compiled response function was 1.2 × 10⁻¹² nats. Neutral reconstructed each archived fold loss within 1.6 × 10⁻¹⁴. To reproduce the earlier pooled fits and the synthetic timing, geometry, rotation and support checks, run `python3 -B evaluate.py` followed by `python3 -B verify.py`.

[Individual equations and examples](participant_equations.csv) · [Individual parameters, contrasts and fold counts](individual_results.json) · [Individual held-out predictions](individual_heldout.npz) · [Individual verification](individual_verification.json) · [Design and peer discussion](../../../../comms/update_size_free_fraction.md)
