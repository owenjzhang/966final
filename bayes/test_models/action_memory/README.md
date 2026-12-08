# Action as memory

A visible paddle may substitute for part of a remembered location. Immediately **before** beam *t*, the learner rotates its prior through a fraction of the shortest signed angle from its circular mean to the paddle already on screen. Every support point rotates by that angle, preserving the prior’s shape and dispersion. The first beam in every block has a uniform prior. The subsequent observation update, 15° drift step and reward-maximizing location calculation use the original compiled single-level Bayesian learner.

After beam *t*, the response rule splits the estimate’s displacement from the paddle at the paddle’s edge. It uses the existing A2 inside and outside gains, recent-gain term, move gate, minimum movement size, and two-component landing scatter. The observed next paddle is the location being scored. It first becomes a memory cue on the following trial.

The mixing weight takes values of 0, .25, .5, .75 and 1. The matched control fixes it at zero. Both families fit the same nine sensory noise levels (2, 3, 5, 8, 12, 17, 25, 40 and 60°) and 13 response parameters. For each participant and outer fold, every candidate is fitted from all four standard starts and ranked by penalized training likelihood. The three held-out blocks contribute only to the final score. Lower held-out loss is better.

Run `python3 -B evaluate.py --threads 3` in this directory to recreate `results.json`. Run `python3 -B verify.py` to check synthetic data against direct Bayesian updating and reconstruct all 300 held-out fold scores from the saved parameters. The scripts put their build and data caches in `.work/` in this directory. The C++ wrapper uses Clang’s access-control flag to reuse the trial-level methods in the existing core header, whose public API accepts a complete block.

## Held-out results

Across 30 people and 44,550 next-paddle locations, the model scored **3.20602** nats per response against **3.20588** for the matched control. The paired mean difference was **+0.00013 ± 0.00055** (participant SEM). Eleven participants improved, twelve worsened, and seven tied. Training selected a positive weight on 75 of 150 folds, including full recentering on 20. That flexibility produced no detectable held-out gain. Both versions improved on the original tolerance-zone score of 3.21013. Their shared Bayesian aim accounts for that comparison.

The action-memory fits chose noise of 8° or less on 138 of 150 folds, compared with fixed 15° trial-to-trial drift. Such fits give the newest beam considerable weight, leaving less influence for displacement of the prior. The estimates therefore speak most directly to the predictive value of recentering within this particular learner and response model.

On a synthetic sequence that crosses 0°, the compiled filter agreed with direct probability calculations for every mixing weight to within 1.5 × 10⁻¹⁰ degrees. The zero-weight filter agreed with the original core to within 5.7 × 10⁻¹⁴ degrees across 270 observed participant-block and noise combinations. Reconstructing each held-out score from its saved parameters gave a maximum difference below 9 × 10⁻¹⁶ nats.
