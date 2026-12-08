# Where a persistent adjustment starts

A partial adjustment from the last paddle placement toward the current Bayesian target predicted the next location better than a partial adjustment from the previous Bayesian estimate toward that same target. With persistent response states, the paddle anchor gained **0.00723 nats per response** (participant-paired 95% CI 0.00222 to 0.01223, 18 of 30 participants). Where the two starting points were more than 15° apart, the gain was **0.01456** (0.00499 to 0.02414, 15,934 responses).

| Destination and starting point of the second movement | Static loss | Persistent loss | Gain from persistent split-gate model over static [95% CI] |
|---|---:|---:|---|
| Current Bayesian target, starting from paddle | 3.19181 | 3.18795 | .00386 [.00189, .00583] |
| Current Bayesian target, starting from previous estimate | 3.20052 | 3.19517 | .00534 [.00266, .00802] |
| Latest beam, starting from paddle | 3.19194 | 3.18768 | .00426 [.00209, .00642] |

Both paddle-anchored destinations predicted about equally well under the persistent model. The Bayesian target’s gain over the latest beam was −0.00026 nats (−0.00122 to 0.00070, 13 of 30 participants). The Bayesian-target, paddle-anchored model improved on A2 by 0.01794 nats (0.01141 to 0.02446, 27 of 30) and on the authors’ response model by 0.29744 (0.26163 to 0.33324, 30 of 30).

Each fold used its own training gains for the two anchors and its own estimate of stationary state share, persistence and movement log-odds contrast. All other emission parameters for the Bayesian-target family came from a paddle-anchored fit. This gives a conditional comparison in the lowest-loss model. The separately refitted direct author-model comparisons [test the starting-point mechanism symmetrically](../../anchor_test/README.md).

All 44,550 responses across 30 people were scored in five held-out whole-block folds. Trial-by-trial scores for both static anchors reproduced their archive within 3.6 × 10⁻¹⁵ nats. The filter starts each block at the stationary share and updates only after it scores the current response. Run `python3 -B evaluate_anchor.py` from this directory. [Design](DESIGN.md) · [Summary](results.json) · [Fold parameters](fits.json) · [Held-out scores](heldout.npz)
