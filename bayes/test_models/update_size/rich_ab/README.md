# Rich movement model with two population-wide evidence weights

**For the requested person-by-person estimates, use the [individual analysis](individual/README.md).** This separate conditional analysis describes what happens when a common pair of coefficients is imposed on everyone.

Fit positive likelihood exponents A after a prior overshoot and B after a prior undershoot on separate continuous log scales. All other exponents equal one. A and B can appear on either side of one and in either order. The shared model uses A = B = C. The neutral model uses A = B = 1. Each fit uses the archived person- and training-fold-specific rich decoder, recomputes the exact circular Bayesian targets and refilters the two movement states using only preceding observations in the current block.

| Held-out fold | A after over | B after under | Shared C |
|---|---:|---:|---:|
| 1 | 0.982 | 1.134 | 1.126 |
| 2 | 0.906 | 1.027 | 1.004 |
| 3 | 1.008 | 0.916 | 0.921 |
| 4 | 0.981 | 1.009 | 1.000 |
| 5 | 1.000 | 1.029 | 1.000 |

Each row pools the twelve training blocks across the 30 participants and forecasts their three held-out blocks. Across 44,550 held-out choices, free A/B scored 3.187983, shared C scored 3.187971, and no change scored 3.187947. Free over shared gained −0.0000124 nats [−0.0000535, +0.0000287], p = .542, 15 participants improving and 15 worsening. Free over neutral gained −0.0000363 [−0.0000937, +0.0000211].

A descriptive fit across all 44,550 responses with each block’s out-of-fold decoder gave A = 1.756 and B = 1.136, compared with shared C = 1.082. This fit used all response outcomes to choose the coefficients. Its likelihood exceeded the shared model by just 0.63 total nats. A cluster bootstrap using a fixed 697-point coefficient surface showed weak identification. The central 95% of A−B estimates reached from −0.84 to +7.08 and 8% of samples maximized on the surface boundary. Its upper extent depends on the grid range. The independently scored fold estimates in the table are the basis of the prediction comparison.

Run `python3 -B run.py`, `python3 -B verify.py` and `python3 -B uncertainty.py` in this directory. Independent SciPy emission and causal filtering calculations recovered every held-out log density within 1.8 × 10⁻¹³ nats, and the original core reproduced all 1,488 tested sign-triggered prefix targets exactly. [Folds and results](results.json) · [Held-out rows](heldout.npz) · [Checks](checks.json) · [Descriptive bootstrap](uncertainty.json).
