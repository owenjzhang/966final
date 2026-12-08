# Separate evidence weights for each participant under the rich movement model

[All 30 participant estimates](participants.csv) · [All 150 training-fold fits](folds.csv) · [Per-trial held-out log densities](heldout.npz)

Each participant received their own independent A after overshooting and B after undershooting. All other beams have weight one. The evidence weights can fall on either side of one and A can be smaller or larger than B. The comparison model learns one weight C for both kinds of miss from that same person. No coefficients are pooled across participants, and there is no shrinkage penalty.

**Thirteen of 30 participants had median A greater than median B across folds.** Six had median A > 1 > B, and twelve had the opposite pattern, B > 1 > A. Across-person medians of the individual fold medians were **A = 0.790, B = 1.086 and C = 1.135**. The interquartile ranges across people were 0.296–1.221, 0.724–2.297 and 0.680–1.937 respectively.

| Model | Mean held-out loss | Gain over neutral [95% paired interval] |
|---|---:|---:|
| Ordinary beam weight one | 3.187947 | — |
| Individual shared C | 3.188509 | −0.000563 [−0.001092, −0.000033] |
| Individual free A and B | 3.188988 | −0.001042 [−0.002077, −0.000006] |

Free A/B over shared C gained **−0.000479 nats per response [−0.001382, +0.000424]**, p = .287. Eight participants improved and 22 worsened. Among responses immediately following the 750 overshoots, the participant-weighted gain was −0.133 [−0.285, +0.019]. Across 2,857 undershoots it was −0.00198 [−0.00508, +0.00112].

Every participant had five twelve-block training samples, each scored on three new whole blocks. We retained that participant/fold’s archived sensory SD and rich motor decoder parameters and causally refiltered the persistent response states for every candidate. A continuous multistart derivative-free search operated in log₂ weight coordinates from −12 to +12. This wide numerical limit permits likelihood powers between 1/4096 and 4096. The shared model includes the ordinary solution, and the free model includes the individually fitted shared solution.

The median training sample contained just 12 overshoots. Twenty-six training samples had fewer than five, one had zero and its A was left unidentified in the CSV. That fold used A = 1 only for forecasting. Eight of the 149 fits with identifiable categories reached the numerical search limit within 0.025 log₂ units. The two categories gave A > B in 61 of 149 identifiable fits; 26 fits showed A > 1 > B and 48 showed B > 1 > A. A point estimate in the thousands is a response near the latest-beam limit of this model; the data do not resolve the exact number.

The participant CSV also gives a separate direct A, B and C fitted to all 15 blocks of each person. The nuisance motor parameters and SD for each block were trained without that block. These all-block estimates are descriptive and never enter the held-out comparison. Their across-person medians were **A = 0.765, B = 0.974 and C = 1.079**. Thirteen of 30 had A > B, seven had A > 1 > B, and nine had B > 1 > A. Two fits reached the numerical limit. The CSV gives both the direct estimate and the fold quartiles so each person’s result can be inspected.

## Reproduction

Run from this folder.

```sh
python3 -B evaluate.py --workers 4
python3 -B evaluate.py --descriptive --workers 3
python3 -B verify.py
```

All original 44,550 neutral forecasts replayed under the rich action model. Independent circular emission and hidden-state filtering calculations recovered every person-specific held-out log density within 1.8 × 10⁻¹³ nats. The original conditional core matched all 744 checked sign-triggered prefix targets exactly. [Results and fitted coefficients](results.json) · [Numerical checks](checks.json).
