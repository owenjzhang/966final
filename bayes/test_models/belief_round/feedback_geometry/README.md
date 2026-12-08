# Does the catch boundary change where people aim two reports later?

The next paddle choice immediately after a beam can reflect a desire to move after a miss. A later report offers another test. After observing both the first choice and the intervening beam, does the next paddle still show extra attraction toward the original beam if it was just missed? Of 44,550 held-out locations, 3,330 followed an original beam within 10% of the edge of its paddle. The signed boundary term **lost 0.00016 nats per response** overall (participant-paired 95% CI −0.00030 to −0.000007). It lost 0.00202 near the edge (−0.00427 to +0.00023).

| Original beam or intervening action | Later responses | Gain in nats per location [95% CI] |
|---|---:|---:|
| All | 44,550 | −0.00016 [−0.00030, −0.000007] |
| Within 10% of edge | 3,330 | −0.00202 [−0.00427, +0.00023] |
| Just caught | 1,744 | −0.00038 [−0.00297, +0.00221] |
| Just missed | 1,586 | −0.00387 [−0.00708, −0.00067] |
| Near narrow edge | 2,028 | −0.00222 [−0.00643, +0.00200] |
| Near wide edge | 1,302 | −0.00325 [−0.00605, −0.00045] |
| Near edge, first action stayed | 265 | −0.00471 [−0.01155, +0.00213] |
| Near edge, first action moved | 3,065 | −0.00172 [−0.00412, +0.00068] |

The primary estimate averages the two competing log densities within each person and then across people (8 of 30 improved, two-sided unadjusted p = .0403 in the direction favoring the smooth model). Each person supplied five test folds of three whole blocks. The primary subset depends only on the original beam and width. The two final rows describe conditional prediction after the first action was observed. The first action could mediate a genuine effect, so the test addresses incremental carryover. Every scored response, including each block’s opening transition where the delayed cue is unavailable, enters the primary comparison.

## How large was the fitted displacement?

At otherwise fixed inputs, crossing the original threshold shifted the ordinary movement target +0.62° in the direction of the original beam (descriptive participant interval +0.18° to +1.07°). Across the observed near-edge cases the fitted separation averaged +0.50° signed and 0.98° absolute. These describe training estimates. Their participant-specific variation predicted new reports slightly worse. To check whether a shared small shift transferred better, an exploratory fit estimated one coefficient using the other 29 participants’ training blocks, while holding each person’s smooth fit fixed. It transferred a +0.51° jump on average and gained +0.000014 [−0.000027, +0.000055] overall and +0.000023 [−0.000636, +0.000682] near the edge. That analysis was added after the primary sign and score were known. The participant interval treats the cross-fitted predictions as given, and the training pools for the shared term overlap.

| Location model | Mean held-out loss | Gain over smooth |
|---|---:|---:|
| Archived scaled latest-beam mixture | 3.191939 | −0.001047 |
| Smooth matched control | 3.190892 | 0 |
| Delayed catch/miss step | 3.191048 | −0.000156 |
| Placebo threshold at 0.55 half-widths | 3.191263 | −0.000371 |
| Placebo threshold at 1.45 half-widths | 3.190958 | −0.000067 |
| Jump proportional to points | 3.191014 | −0.000123 |
| Separate jumps with a shared mean across widths | 3.191134 | −0.000242 |

Both placebo thresholds also failed to improve prediction in their own ±10% bands (gains −0.00236 and −0.00054). The wide-minus-narrow jump estimate was +0.01° [−0.38°, +0.40°]. Crossing the narrow edge costs 20 points and crossing the wide edge costs 15 points. Scaling the jump by this ratio beat an equal-degree jump by 0.000033 nats per response, but both scored worse than allowing only a continuous transition. The points-scaled term also has smaller amplitude on wide trials for the same prior SD. Width choice, visual category and payoff prevent a causal separation of reward from visual feedback here.

## What the models predict

The archived, fold-trained model assigns probabilities to staying, moving partway toward the most recent beam, and moving toward an estimated source location. It uses the core Bayesian learner with a fold-specific observation SD. Its ordinary movement target accounts for error relative to width, the participant's recent realized adjustment, and a minimum movement distance. The gate accounts for the current catch, location on the paddle, the last move and recent stays. All arms retain the original mixture weights, angular scatter, and component-specific centers except for an additive angular correction to the ordinary move center. This correction leaves a continuous, normalized circular density per degree.

For original trial j define r = abs(beam − paddle) in half-width units using the shortest angle. Define W = max(1 − abs(r − c)/0.25, 0) at cutoff c. The extra lagged term for predicting paddle j+2 is the original direction times W times +½ for a miss and −½ for a catch, with an unrestricted coefficient in degrees. This uses the original direction even if paddle j+1 overshoots the beam. Both arms fit old signed error separately by width, old signed Bayesian innovation, signed first movement, and the original direction times local smooth terms at cutoffs .55, 1 and 1.45 separately by width. These terms permit a continuous slope through the threshold over ±.10 half-widths. Both arms include the current beam's signed taper, smooth slope and discrete step at the real cutoff. The comparison permits categorical feedback to change the current action immediately in both arms. A narrower smooth transition could still approximate a discrete one. The procedure tests one directional marker of a retained estimate, and a persistent motor policy can produce a similar marker.

Each added coefficient has a zero-mean normal penalty with SD 4°. All training uses the original 12 blocks. The remaining three blocks are scored on their own observed histories. Archived parent log scores reproduce to 5.4 × 10⁻¹⁴. The normalized-density integral was 1 to within 3 × 10⁻¹³, and a prefix perturbation confirmed that future actions and observations cannot change current covariates. In independent synthetic circular outcomes with a known 6° threshold jump, the fitting code estimated 5.79° and gained 0.01490 nats against the smooth fit. With zero injected jump it estimated 0.33° and gained −0.000006. This check establishes sensitivity in the synthetic design.

Run the three scripts with `python3 -B` in this directory, in the order `evaluate.py`, `shared.py`, `verify.py`. They use NumPy, SciPy, the original compiled core and the archived scaled latest-beam parameters. `results.json` contains fold membership, coefficients, per-person losses and paired comparisons. `heldout.npz` contains one per-degree log score per person, block and response per model, the near-edge mask and attribution features. The two files beginning with `shared_` describe the exploratory transfer. `checks.json` records validation. The original design and peer critique are in [the project thread](../../../../comms/feedback_geometry.md).
