# Does a participant forget where the source lay within the paddle?

The fitted observer predicted the next response just as well when it retained the exact location distribution inside the current paddle. Storing a coarsened distribution changed the held-out log score by **−0.000159 nats per location** relative to applying identical coarsening only to the immediate target (participant-paired 95% CI −0.000417 to +0.000099, p=.218). The fitted strength was zero on 133 of 150 folds, .01 on 14 and .05 on three. Nine of the 30 participants gained, 12 lost and nine tied.

A second observer assumed the experiment's documented 10° and 30° beam-noise regimes. This observer improved substantially when it coarsened its posterior after each observation. The improvement did not identify forgetting of *decision-relevant* detail. It also improved when its compression region ignored the chosen width or center, and improved even more under an assumed environment in which the source sometimes jumped to a random angle independently of the participant's paddle.

## What the model remembers

Suppose the participant covered the interval from 330° to 30°. After seeing a beam, the observer might assign 80% probability to the hidden source falling inside that interval, concentrated near 10°. Full compression still assigns 80% inside and 20% outside, but spreads the 80% evenly across the interval. Partial compression averages that distribution with the original. It preserves every point probability outside the interval. The calculation is performed separately in every latent noise and drift channel, so that coarsening preserves each channel's mass exactly at the moment of compression.

The durable version propagates the changed posterior through the ordinary drift transition and uses it as the basis for later evidence updates. The immediate version computes the same current target, then returns to the intact posterior before the next observation. At the same compression strength the models produce identical first targets in every block. Conditional on the actual paddles and beams so far, both predict the next recorded paddle. The primary readout uses circular mean direction; the second uses the core's reward-maximizing target. Each feeds the same A2 move gate, edge-dependent movement fractions, recent-movement term, execution law and landing scatter.

## Held-out location scores

Each column uses its own archived, training-fitted A2 response coefficients and noise assumptions. Within each column the decoder is shared, and compression strength alone is newly fitted in each training fold. The documented-environment coefficients were fitted to its original reward target and then also used for the mean-target check. This is a test of compression around each trained decoder. It does not jointly reoptimize all motor coefficients and compression. Lower negative log density is better.

| Model | Fitted noise, mean | Fitted noise, reward | Documented noise, mean | Documented noise, reward |
|---|---:|---:|---:|---:|
| No compression | 3.205193 | 3.205129 | 3.347522 | 3.359129 |
| Compress chosen arc and retain | 3.205389 | 3.205449 | 3.307889 | 3.328365 |
| Compress chosen arc only for current report | 3.205230 | 3.205216 | 3.347224 | 3.359438 |
| Retain compression centered on posterior, using chosen width | 3.204865 | 3.204724 | 3.309255 | 3.312594 |
| Retain compression centered on paddle, using fixed 90° width | 3.205255 | 3.205170 | 3.305857 | 3.328788 |
| Current-only, strength fixed to durable fit | 3.205218 | 3.205203 | 3.371464 | 3.376679 |
| Recompute one previous tagged interval, fixed durable strength | 3.205406 | 3.205456 | 3.329398 | 3.346266 |
| Recompute one previous tagged interval, refitted strength (exploratory) | 3.205404 | 3.205467 | 3.328265 | 3.344330 |
| Allow action-independent random jumps (exploratory) | 3.205178 | 3.205114 | 3.275744 | 3.278492 |

With the fitted observer and mean readout, durable compression lost 0.000196 relative to neutral (95% CI −0.000448 to +0.000056), 0.000524 relative to the posterior-centered arc (−0.001205 to +0.000157) and 0.000134 relative to fixed width (−0.000533 to +0.000265). After a previous paddle movement the durable-minus-immediate gain was −0.000317 (−0.000664 to +0.000030). After a stay it was −0.000338 (−0.000870 to +0.000194). Omitting all first responses gave −0.000172 (−0.000430 to +0.000086). With the original reward readout the complete-population gain was −0.000233 (−0.000673 to +0.000206).

With documented noise and the mean readout, durable compression gained 0.039336 over immediate (0.031638 to 0.047033), improving 29 of 30 people. Durable gain over the posterior-centered region was +0.001366 (−0.005440 to +0.008173) and over fixed width was −0.002032 (−0.006859 to +0.002795). The reward readout favored the posterior-centered arc over the chosen arc by 0.015771 (0.007876 to 0.023666). An alternative action-blind observer independently resets the source to a uniform angle with probability h before the next observation. It beat the chosen-interval model by 0.032145 (0.022921 to 0.041369) with the mean readout and 0.049873 (0.037566 to 0.062180) with the reward readout. Every documented-environment fold selected an interior reset probability between .05 and .60. It still predicted less well than the ordinary individually fitted observer.

## How much can the next report reveal?

At fitted strength, the durable and frozen immediate mean targets differed by **0.034°** on average after the first response, with 0.59% of the 44,100 targets at least 1° apart. To isolate a single previous treatment, start from the ordinary posterior after yesterday's evidence, compress it, process today's real beam, then apply the same current compression to both readouts. This isolated difference was 0.031° on average, reaching a degree on 0.50% of reports. Imposing a common .35 compression made it 0.900° on average, reaching one degree on 18.9% of reports. Model predictions can therefore separate when the mechanism is present at moderate strength. There was little separation at the strength participants' training behavior selected.

With documented noise and training-selected strength, durable and frozen immediate targets differed by 2.50° on average after the first response, reaching 1° on 50.5% of reports. The isolated one-step difference averaged 1.72°. The optional, independently fitted response policy that recomputes from just one previous tagged interval lost 0.020376 (0.015706 to 0.025047) to full recursion here. In the fitted environment the same comparison was 0.000015 (−0.000010 to +0.000041). Thus persistent changes are distinguishable in the high-noise observer, while the geometry results favor generic broadening. Recalculation from a longer policy history can still imitate a private belief.

The models' reward-maximizing binary width recommendations disagreed on **0 of 44,100** later responses at the fitted mean model's chosen strength. At fixed .35 the fraction was 0.46%. For documented noise and selected strength it was 3.72%. These are disagreements in predicted optimal widths; this study scored observed locations only.

## Verification and reproduction

The circular grid uses half-open intervals, so a 60° or 120° paddle covers exactly 60 or 120 of the 360 source states at integer and fractional centers. Direct summation checked single- and switching-noise Bayesian updates, including seam-crossing arcs, committed vs transient posteriors, frozen interval probabilities, channel masses, untouched outside states and conditional flattening. Thirty-four synthetic trajectories agreed to 3.2 × 10⁻¹³ degrees for the circular-mean target and exactly for the utility target. The archived ordinary reward-readout scores replayed exactly. All 1,247,400 primary and control trial scores replayed exactly. The circular-resultant fallback was unused in the planned model families. In the exploratory global-jump family, h=1 makes future location exactly uniform. The mean readout then uses the most recent beam as a tie rule. Nine fitted-noise folds selected this limiting case, and no documented-noise folds selected it.

Run these scripts in this directory with the original Clang/Accelerate core and the archived A2 fits available.

```sh
python3 -B evaluate.py
python3 -B environment.py
python3 -B recompute.py
python3 -B verify.py
```

[Prespecified design and peer critique](../../../../comms/decision_compression.md) · [Primary fold fits and participant contrasts](results.json) · [Primary trial densities and aims](heldout.npz) · [Environment challenge](environment.json) · [One-tag and width checks](recompute.json) · [Verification](verification.json)
