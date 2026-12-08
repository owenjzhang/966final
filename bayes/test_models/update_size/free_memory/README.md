# Individually fitted memory for overshooting and undershooting

Each participant had their own overshoot multiplier **A**, undershoot multiplier **B**, and retention **ρ**, fitted from that participant's 12 training blocks in each fold. Across participants, the median A was **1.46**, B **0.99**, and ρ **0.76**. The median fitted half-life was **2.52 trials**. Twenty of 30 people had a median A/B ratio above one. Thirteen had both A above one and B below one.

Allowing these two changes to accumulate did little for held-out prediction. The dynamic model scored **3.48700** nats per next location and the same two individually fitted gains with no carryover scored **3.48684**. The paired gain from fitting memory was **−0.00016** (95% CI −0.00376 to +0.00345), with 13 participants improving and 17 worsening. All 30 people contributed 1,485 locations to every comparison.

| Model | Held-out loss | Gain for dynamic model, participant-paired 95% interval |
| --- | ---: | ---: |
| Separate A and B, estimated retention | 3.48700 | Reference |
| Separate A and B refitted, no carryover | 3.48684 | −0.00016 [−0.00376, +0.00345] |
| One multiplier shared by overshoots and undershoots, retention refitted | 3.48534 | −0.00166 [−0.00499, +0.00166] |
| Ordinary Bayesian updating, evidence exponent always one | 3.48538 | −0.00161 [−0.00548, +0.00225] |
| Dynamic-fit A and B held fixed, carryover switched off | 3.48644 | −0.00055 [−0.00412, +0.00301] |

## What A and B change

Each block starts with evidence exponent one. After a qualifying overshoot, add log A to the retained log exponent for the *following* beam. After a qualifying undershoot, add log B. Before adding either increment, multiply the preceding log exponent by ρ. Unclassified outcomes contribute no increment. Thus A and B are the evidence weights after an isolated cue starting from neutral. Further cues can compound or cancel the earlier change. With no further cues, the log change after h trials equals its initial value times ρ raised to h. A retention of zero gives one-trial adaptation and a retention of one preserves an increment indefinitely.

A movement qualifies after a miss when the previous paddle movement and the newly revealed beam displacement from the original paddle are nonzero and point in the same shortest-arc direction. An overshoot moved farther than the beam and an undershoot stopped short. Ties, antipodal ambiguities, wrong-way moves, stays and catches remain in the location score. Only the next beam after the qualified miss can receive a changed weight. The weighted spatial posterior is carried on in every dynamic arm.

The middle half of participants' fitted A values spanned **0.90 to 4.59**. For B the corresponding range was **0.86 to 1.30**, for the A/B ratio **0.69 to 6.07**, and for half-life **1.06 to 17.56 trials**. Some extreme estimates had little support. Overshoots numbered only two over all scored blocks for one participant. Of the 150 training folds, 26 had fewer than five overshoots and one had none. In that fold the separate overshoot increment was fixed at zero, so A was one. All training folds had undershoots. The overshoot gain hit a search bound in nine folds and the undershoot gain in none. The retention fit reached zero in 22 folds and one in 17. The corresponding half-lives are zero and infinite. The fit therefore separates a considerable range of parameter settings more readily than it demonstrates a predictive benefit.

## Estimates for all 30 participants

Each row summarizes that person's five training fits. A, B, their ratio and ρ are medians of their respective fold values. Half-life is calculated from the median ρ. The participant numbers correspond to the dataset IDs in the downloadable table. Fold estimates and their training and test cue counts are available separately. [Participant estimates and scores](participants.csv) · [All 150 participant-fold fits for each arm](individual_folds.csv)

| Participant | Overshoots | Undershoots | A | B | A/B | Retention | Half-life (trials) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 8 | 102 | 0.42 | 0.92 | 0.45 | 0.840 | 3.97 |
| 2 | 35 | 124 | 0.98 | 3.47 | 0.35 | 0.000 | 0.00 |
| 3 | 56 | 122 | 7.52 | 0.45 | 16.99 | 0.538 | 1.12 |
| 4 | 26 | 42 | 0.81 | 1.14 | 0.47 | 0.773 | 2.69 |
| 5 | 15 | 157 | 1.29 | 0.97 | 1.33 | 0.969 | 21.73 |
| 6 | 4 | 127 | 2.85 | 1.51 | 1.81 | 0.520 | 1.06 |
| 7 | 3 | 64 | 0.76 | 1.09 | 0.69 | 0.978 | 31.22 |
| 8 | 12 | 63 | 0.06 | 0.65 | 0.10 | 0.000 | 0.00 |
| 9 | 49 | 75 | 3.74 | 0.65 | 5.51 | 1.000 | ∞ |
| 10 | 7 | 68 | 3.52 | 1.21 | 4.12 | 0.573 | 1.25 |
| 11 | 6 | 60 | 4.87 | 0.83 | 6.26 | 0.901 | 6.66 |
| 12 | 16 | 117 | 0.73 | 1.05 | 0.70 | 0.997 | 203.47 |
| 13 | 3 | 77 | 0.65 | 1.38 | 0.47 | 0.539 | 1.12 |
| 14 | 28 | 115 | 1.47 | 2.23 | 0.61 | 0.000 | 0.00 |
| 15 | 9 | 113 | 15.98 | 0.86 | 18.70 | 0.520 | 1.06 |
| 16 | 20 | 130 | 8.69 | 0.93 | 10.79 | 0.439 | 0.84 |
| 17 | 7 | 127 | 8.81 | 0.84 | 10.31 | 0.744 | 2.34 |
| 18 | 6 | 91 | 1.64 | 0.98 | 1.68 | 1.000 | ∞ |
| 19 | 10 | 95 | 1.17 | 1.11 | 1.06 | 0.945 | 12.28 |
| 20 | 34 | 82 | 1.23 | 1.33 | 0.85 | 0.781 | 2.81 |
| 21 | 41 | 48 | 0.53 | 14.79 | 0.03 | 0.878 | 5.31 |
| 22 | 19 | 58 | 0.87 | 0.48 | 1.84 | 0.487 | 0.96 |
| 23 | 7 | 47 | 2.26 | 0.99 | 2.27 | 0.973 | 24.99 |
| 24 | 37 | 46 | 15.62 | 1.33 | 11.77 | 0.540 | 1.13 |
| 25 | 17 | 115 | 15.87 | 0.89 | 17.80 | 0.940 | 11.24 |
| 26 | 78 | 181 | 16.00 | 0.61 | 26.02 | 0.105 | 0.31 |
| 27 | 96 | 116 | 1.44 | 1.04 | 1.39 | 0.000 | 0.00 |
| 28 | 90 | 158 | 1.45 | 0.93 | 1.53 | 0.965 | 19.32 |
| 29 | 9 | 74 | 1.15 | 0.93 | 1.22 | 0.999 | 625.34 |
| 30 | 2 | 63 | 2.50 | 2.25 | 1.10 | 0.713 | 2.05 |

## Fitting and verification

The models use the original circular Bayesian observer's assumed sensory SD and the published one-width response rule with the fold's archived training parameters. Each participant's three held-out blocks remain unused throughout that fold's parameter search. Independently signed A and B range continuously from 1/16 to 16, and ρ from zero to one. The exponent applied to any beam is capped at 1/64 and 64 for numerical stability, while the underlying log state continues to decay normally. The dynamic arms reached these observation-level limits on 254 of 44,550 held-out reports. A multistart continuous Gaussian-filter optimization provides initial estimates. Continuous derivative-free optimization then refines the exact circular training likelihood. The dynamic model always includes the refitted one-trial and sign-blind solutions as starts. Quantizing each ideal aim to the authors' 0.1° grid makes the exact training objective locally flat, so fitted decimals need not be unique.

An independent convolution reconstructed the exponent history from each participant's fitted gains and decay. A separate von Mises likelihood recovered all 222,750 scored terms across five model variants to within 2.4×10⁻¹³ nats. All 150 unrestricted training fits did at least as well as both nested comparison fits. The ordinary model reproduced all archived participant-fold losses to within 1.4×10⁻¹⁴ nats. [Verification](checks.json) · [Fold records and all comparisons](results.json) · [Trial-level normalized log densities](heldout.npz)

Run `python3 -B evaluate.py` followed by `python3 -B verify.py` from this directory. The auxiliary analysis which instead shares A, B and retention across all participants is kept separately. None of its group fits supplies settings or seeds to the individual analysis. [Secondary pooled fits](pooled_results.json)
