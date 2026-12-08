# Participant-specific learning weights after a credible overshoot or undershoot

Each of the 30 people received their **own** two continuously fitted likelihood powers, A for an overshoot and B for an undershoot. No participant’s training included another person’s data, estimates, or fitted starting points. Giving each person two powers changed their held-out log score by **−0.000889 nats per next location** compared with fitting that same person one common power C at the same confidence level (95% participant-paired CI −0.002224 to +0.000445, p=.183). Ten people improved and 20 worsened. Ordinary Bayesian updating had the lowest mean loss.

The full 15-block descriptive fits had median A=1.399, B=1.283, C=1.273. Fifteen people had A>B. Eight had A>1>B, the specific pattern of stronger subsequent evidence after overshooting and weaker evidence after undershooting. Estimated A ranged from 0.065 to 16, and B from 0.354 to 16. The estimates at the upper end were limited by the search range. Wide variation in these estimates should be interpreted alongside the number of informative misses available for each person.

## Which observation changes weight?

After a person moves the paddle and the next beam misses, the diagnostic observer asks how likely it is that the *source location at the time of the preceding decision* supports the same over/under label as the realized beam. It estimates q from the paddles and beams the person has already seen, using the experiment's 15° drift and switching observation noise (10°/30°, switch probability 1/16). Hidden states and future beams are excluded. For q=.75, confidence c=max(0,2q−1)=.5, so the next beam receives the square root of A or B as its likelihood power. At full confidence it receives A or B; at q≤.5 or on an unclassified trial the power is 1. The powered likelihood is combined with the prior and normalized in the original circular filter and the following paddle location is scored with the original per-degree movement mixture.

The fold-specific paper sensory SD and move/stay/landing parameters were frozen at the estimates from that same person's training blocks. Each individual A, B, and matched C was estimated anew from 12 blocks, evaluated on the three held-out blocks, then re-estimated for the next fold. The descriptive 15-block values in the participant table use each block's out-of-fold nuisance setting to fit one pair to all the person's data. Held-out scoring used only the training-fold fits. The continuous bounded searches used log2 powers in [−4,4], asymmetric starts and two local refinements on exact training likelihood. The smaller second refinement improved the first by an average 0.008 total training nats and by at most 0.063. Every two-power fit met or exceeded its nested one-power training likelihood.

## Held-out comparisons

| Model fitted separately per participant | NLL per location | Gain of confidence-weighted A/B over model | Participant-paired 95% interval |
|---|---:|---:|---:|
| Ordinary observer | 3.485384 | −0.001400 | −0.003321 to +0.000521 |
| Single confidence-weighted C | 3.485895 | −0.000889 | −0.002224 to +0.000445 |
| Confidence-weighted A/B | 3.486784 | — | — |
| Raw A/B, independent of confidence | 3.486787 | +0.000003 | −0.000473 to +0.000478 |
| Raw shared C | 3.485755 | — | — |
| A/B weighted directly by q | 3.486861 | +0.000077 | −0.000198 to +0.000351 |
| Current-report A/B, independently fitted | 3.486270 | −0.000514 | −0.001237 to +0.000208 |
| Current-report A/B, same fitted A/B | 3.486518 | −0.000266 | −0.000547 to +0.000015 |

The raw two-power fit lost 0.001032 nats per report to raw shared C (−0.002468 to +0.000404). The fixed-parameter carryover comparison after an informative miss and then a currently untagged trial was −0.000800 (−0.006091 to +0.004492). Neither confidence weighting nor retaining a signed adjustment offered a detectable benefit. Separate population-shared fits are recorded only as a secondary analysis in the population files.

## Actual effective likelihood powers on held-out trials

These are geometric means over exposed trials, appropriate for multiplicative powers. Each trial uses its own subject's training-fold A or B. High-q and low-q trials can come from different individuals. The endpoint fits above describe full confidence, which many trials do not reach.

| Retrospective event | Credibility | Reports | Geometric mean power | Median power |
|---|---|---:|---:|---:|
| Overshot | q≥.75 | 678 | 1.453 | 1.379 |
| Overshot | q<.75 | 72 | 1.205 | 1.029 |
| Undershot | q≥.75 | 2,203 | 1.172 | 1.147 |
| Undershot | q<.75 | 654 | 1.037 | 1.000 |

There was one training fold with no overshoot above q=.5. Its A is unidentified and the model uses A=1 for prediction. Another 26 training folds had between one and four informative overshoots. A was near a search boundary on 15/150 folds and B on 2/150. On 144/150 folds, moving A by a factor of two in at least one feasible direction raised training NLL by less than 1.92 when B was held fixed. This also held for B on 66/150 folds. These one-coordinate checks flag weak identification; they do not provide parameter confidence intervals.

## Individual estimates

The fold-by-fold fitting records, per-person held-out gains, available credible event counts, and individual low/high effective weights are available in the [participant table](participants.csv) and [full results](results.json). The compact table below shows the separate all-block descriptive fits. Suffixes identify the full participant IDs in the CSV. Counts include q>.5, where the event can change the exponent. An asterisk flags an endpoint within 0.05 log2 units of a search boundary.

| Participant suffix | A | B | C | Informative over / under |
|---|---:|---:|---:|---:|
| 8d4b6a | 1.622 | 1.055 | 1.055 | 8 / 98 |
| 5be460 | 1.077 | 3.145 | 1.849 | 35 / 110 |
| 6e3d52 | 5.897 | 0.354 | 0.678 | 54 / 114 |
| d7a47c | 0.810 | 2.404 | 1.553 | 25 / 40 |
| 624ad9 | 1.032 | 1.304 | 1.303 | 15 / 150 |
| 367dd4 | 3.086 | 1.477 | 1.510 | 4 / 125 |
| d9c24a | 0.067 | 1.343 | 1.344 | 3 / 64 |
| a00fb4 | 0.065\* | 0.473 | 0.325 | 12 / 62 |
| 6ae106 | 1.815 | 0.739 | 1.295 | 48 / 64 |
| b4e79d | 15.835\* | 1.026 | 1.084 | 7 / 67 |
| be3ae1 | 16.000\* | 0.868 | 0.992 | 5 / 57 |
| 869426 | 1.288 | 1.224 | 1.254 | 16 / 114 |
| 4f5e24 | 0.789 | 1.773 | 1.776 | 3 / 75 |
| a4e76d | 1.509 | 3.191 | 2.356 | 28 / 104 |
| 4f9662 | 15.348 | 1.512 | 2.152 | 9 / 105 |
| 236164 | 1.258 | 0.654 | 0.712 | 20 / 125 |
| 42ca6b | 7.197 | 0.834 | 1.023 | 7 / 121 |
| 5ae671 | 2.021 | 1.258 | 1.266 | 6 / 83 |
| b1f81c | 0.471 | 1.378 | 1.378 | 10 / 92 |
| 8ef46e | 0.895 | 1.501 | 1.095 | 34 / 75 |
| 402ef8 | 16.000\* | 16.000\* | 16.000 | 40 / 46 |
| 4799cc | 0.867 | 0.362 | 0.570 | 19 / 53 |
| 990859 | 2.068 | 2.272 | 2.208 | 7 / 44 |
| 5e029e | 0.864 | 10.067 | 2.298 | 37 / 43 |
| f2ab2d | 9.940 | 0.895 | 0.979 | 16 / 114 |
| d2193f | 7.545 | 0.618 | 0.849 | 75 / 162 |
| de3af3 | 1.222 | 0.740 | 1.054 | 93 / 115 |
| 5c45d0 | 1.829 | 2.127 | 1.991 | 85 / 148 |
| c6dbf9 | 0.764 | 1.261 | 1.178 | 9 / 69 |
| 570bc1 | 0.884 | 1.340 | 1.280 | 2 / 58 |

Run `python3 -B individual.py` to regenerate the per-person fits. Run `python3 -B run.py` for the population sensitivity and `python3 -B verify.py` for both sets of independently reconstructed likelihoods. The verification reconstructed all 356,400 model-by-trial personal log densities using the core scorer with maximum difference 1.2 × 10⁻¹² nats. Numerical integration of 450 individual circular response densities, one for every subject and held-out block, agreed with unit mass within 3.8 × 10⁻¹⁴. Direct smoothing reproduces the diagnostic probabilities and the future-beam perturbation preserves every cue through the input it is set to weight. [Per-trial arrays](heldout.npz) · [Numerical verification by person](verification.json) · [Study design](DESIGN.md)
