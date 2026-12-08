# Does the gain change persist after the current report?

Each of 30 random-walk participants received their own overshoot exponent A, undershoot exponent B, and sign-blind control exponent C. There are 150 independent participant-by-fold fits. A larger exponent gives the current incoming beam more weight. A and B were continuously optimized from 1/4096 to 4096 without an ordering constraint, matching the participant-specific durable comparator. The immediate model uses the fitted exponent for the paddle target after the incoming beam and stores the ordinary posterior. The durable model stores the weighted posterior. Each model keeps the same archived participant/fold sensory noise and original one-width response. All unclassified beams have exponent one. The immediate likelihood separates into two scalar profiles because A and B apply to disjoint responses and the retained memory is ordinary throughout.

| Held-out model, fit separately for each participant | Mean loss in nats per location |
| --- | ---: |
| Ordinary, A=B=1 | 3.485384 |
| One common exponent C, immediate | 3.485747 |
| Two exponents A and B, immediate | 3.486465 |
| One common exponent C, durable | 3.485721 |
| Two exponents A and B, durable | 3.486891 |

**Storing the modified posterior gained −0.000426 nats per response against the independently fitted immediate model** (participant-paired 95% CI −0.001057 to +0.000204, p=.177; 11 better, 19 worse). Assigning both models exactly the same durable-trained person-specific exponents gave −0.000246 [−0.000516,+0.000024]. Within the immediate model, A/B over the fitted common C gained −0.000717 [−0.001938,+0.000503], and A/B over unity gained −0.001081 [−0.002756,+0.000594]. There is no held-out gain attributable to storing separate over and under weights.

Across participants, the median of each person's five fold estimates was 1.89 for A (interquartile range .92–6.55), 1.05 for B (.91–1.35) and 1.15 for C (.94–1.33). Eighteen people's medians had A>B. Eight showed both A>1 and B<1. An additional fit of each participant's entire record, with cross-fitted nuisance parameters, yielded median A=2.15 (quartiles 1.08–5.83), B=1.16 (.91–1.38), C=1.16 (.97–1.32), with 17 A>B and seven A>1>B. A few individual fits lie on a flat upper tail. For all six descriptive A estimates above 16 and the one B above 16, moving the exponent to 256 changed the full-record conditional log likelihood by less than 0.13 total nats. The corresponding large estimates convey little about magnitude. [All 30 participant estimates](person_estimates.csv) · [All 150 fold fits and paired tests](person_results.json)

### When can memory affect a later paddle?

These rows show durable minus immediate log density after each arm selected its own parameters. They report participant-weighted conditional means, so their simple count-weighted average need not equal the all-response contrast. Target separation uses identical participant-specific durable-trained exponents.

| Timing within block | Locations | Gain, paired 95% interval | Mean target separation |
| --- | ---: | --- | ---: |
| Current update carries a tag | 3,607 | −.001169 [−.007746,+.005408] | .273° |
| First cue-free update after a tag | 2,887 | −.002367 [−.006852,+.002118] | .946° |
| Two to five updates later | 8,784 | −.000740 [−.001929,+.000448] | .212° |
| Six or more later | 22,438 | +.000012 [−.000012,+.000037] | .005° |
| No earlier or current tag | 6,834 | 0 [0,0] | 0° |

Across 34,109 cue-free locations with any earlier tag, the durable change scored −.000378 [−.000756,−.00000007] nats per location, an exploratory timing contrast. The immediate model's score on every cue-free update equals the ordinary score exactly. Under identical exponents, the durable-minus-immediate score on currently tagged updates is +.001056 [−.001796,+.003909], including any residual effects of prior tags. The target impulses can be small even with large ratios of exponents.

### Verification and secondary pooled calculation

Run `python3 -B person.py` then `python3 -B verify.py` in this directory. The cache of pre-observation priors enables exact scalar profiling. Whole-trajectory recomputation and the independent core likelihood replay agreed to 2.39×10⁻¹² total nats for the tagged training data and 1.16×10⁻¹² nats on individual held-out outcomes. Archived durable and ordinary held-out arrays reproduce exactly. [Held-out arrays](person_heldout.npz) · [Verification and plateau checks](checks.json)

A separate, superseded pooled diagnostic follows the earlier assignment and estimates one shared pair across people in the narrower population comparator range [1/16,16]. Its descriptive immediate A=1.47, B=1.06 and C=1.08. Its durable-minus-immediate held-out gain was +.000022 [−.000154,+.000197]. The participant-specific comparisons above answer the user's question. [Secondary pooled results](results.json)

## Original chronology of the specification

The immediate model applies A after a retrospective overshoot and B after an undershoot to the next observed beam only when computing that trial's report target. All other report likelihood exponents are one. The retained posterior always uses the unmodified beam likelihood. A shared-C control applies C on either sign, and the unity control is the archived original model. Bounds for each scalar are [1/16,16]. All participants share exponents; their own archived SD, gate, and one-width motor noise are fixed to each participant's training-fold fit. The fitted A and B are unconstrained relative to each other. With ordinary memory the likelihood factorizes across the disjoint sets of currently tagged trials, so the exact one-dimensional searches for A and B are independent.

In each of the five folds fit population A, B and C on the same 12 training blocks per person as the durable pooled_ab fit. Score all 30 × 3 × 99 held-out destinations. Fit separate all-choices descriptive parameters with cross-fitted nuisance only. Compare the independently fitted durable and immediate models by average log density difference per participant, its 95% paired interval, and counts. Also replay the durable model's training-selected exponents in the immediate model, holding parameters fixed across the comparison. Separate current tags from cue-free trials one, two-to-five, and six or more updates since the last tag, and from blocks with no preceding tag yet. These are identification diagnostics, not additional discoveries. Verify exact core replay and unity nesting. No held-out score enters a search.

The subsequent explicit instruction prioritizes person-specific estimates. The primary comparison now fits three continuously varying positive exponents (A/B as two separate categories, C as a common control) separately for each of 30 participants on each of five folds, using 12 blocks for training. The per-person bounds match the durable free_ab model, log2 range [−12,+12]. Within-person full-record estimates use the cross-fitted nuisance parameters for description, alongside median fold estimates. No participant contributes to another's exponent fits.
