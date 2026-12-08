# Does a credible miss change the weight of the next beam?

**The model could identify which misses accurately diagnosed the previous paddle position, but that information did not improve predictions of learning.** Among 2,881 high-confidence misses, the recorded hidden source agreed with the observed over/undershoot label 91.6% of the time. Among 726 lower-confidence misses, it agreed 61.0% of the time. The directionally constrained model gained just **0.000139 nats per next location** over the sign-blind control (95% paired CI −0.000271 to +0.000548, p = .495). Seven participants improved, seven worsened and 16 tied.

## What an informative miss means

A move from 0° to 80° followed by a missed beam at 40° looks like an overshoot. The beam could have landed far from its source, or the source could have moved since the participant chose the correction. The model asks how likely the source was to lie between 0° and 80° **at the time of the beam that informed the move**, using just the information available when the 40° beam was revealed. A missed beam beyond 80° instead suggests an undershoot. In both cases the realized change in paddle center is observable. The participant’s belief update is latent.

The diagnostic observer starts with a uniform source and equal low/high noise probabilities. Its location follows a 15° circular random walk, and its beam SD switches between 10° and 30° with probability 1/16. If X[t] missed P[t] after a same-direction move d from P[t−1], the observer smooths the source at t−1 given beams through t. This calculation multiplies the posterior formed at t−1 by the likelihood of the newly revealed X[t] under each earlier source position and noise state, summing over one step of drift and a possible regime switch. The posterior probability q is the mass of angular positions that corroborate the retrospective label on the old paddle’s shortest signed arc. For an overshoot this is the interval from the old paddle to the new one. For an undershoot it extends beyond the new position to the antipode of the old one. Boundaries, ambiguous 180° movements, ties, opposite-direction moves, stays and catches contribute no directional cue. Classifying a hypothetical source uses its center position without imposing a second miss condition.

Set confidence c = max(0, 2q − 1). Let s equal +1 after a classified overshoot, −1 after an undershoot, and 0 otherwise. The candidate raises the likelihood of **the following beam X[t+1]** to an exponent with log base 2 equal to

```text
b_m × preceding miss + b_e × capped edge excess + b_c × confidence + k × s × confidence
```

The next scored response is P[t+2]. Edge excess is the eligible miss distance beyond the paddle, divided by 30° and capped at two. Exponents are clipped to [1/8, 8]. A catch or ineligible miss supplies zero confidence and zero edge excess. An ineligible miss still affects the unsigned miss term. Confidence measures agreement with the observed category and thus can correlate with its sign. Both arms have exactly the same confidence covariate. The rival omits the signed interaction.

## Fitting and held-out tests

For each of 30 people the same five folds hold out three whole blocks each. The source filter predicting the person’s chosen centers uses the original archived, training-fit constant-noise SD and three-parameter location response. The separate 10°/30° observer computes only diagnostic credibility. Within training blocks, fit the three shared coefficients in the displayed order with one pass over 0, ±0.5, ±1 for each, then freeze them. Select k from 0, 0.5, 1, 2 for the user-direction model, their negatives for the reverse, and both directions for the free model. The categorical candidate uses the same control terms and fits k × s. The transient model has the user-direction model’s fitted parameters, uses signed weights when producing the current response, and retains only unsigned weights for subsequent trials. Each fit and score uses the exact circular observer. The coordinate pass is a specified staged fit and does not optimize all coefficients jointly.

| Comparison | Mean held-out gain ± paired SEM | 95% paired CI | Better / worse / tied |
|---|---:|---:|---:|
| **User direction vs sign-blind, primary** | **+0.000139 ± 0.000200** | **[−0.000271, +0.000548]** | **7 / 7 / 16** |
| User direction vs neutral | −0.000886 ± 0.000580 | [−0.002071, +0.000300] | 8 / 22 / 0 |
| Sign-blind vs neutral | −0.001024 ± 0.000611 | [−0.002274, +0.000225] | 9 / 21 / 0 |
| Reverse vs sign-blind | −0.000158 ± 0.000134 | [−0.000433, +0.000118] | 4 / 9 / 17 |
| Free vs sign-blind | −0.000019 ± 0.000260 | [−0.000551, +0.000513] | 11 / 14 / 5 |
| User direction vs reverse | +0.000296 ± 0.000221 | [−0.000156, +0.000748] | 15 / 10 / 5 |
| User direction vs categorical | −0.000079 ± 0.000193 | [−0.000473, +0.000316] | 6 / 9 / 15 |
| Categorical vs sign-blind | +0.000217 ± 0.000112 | [−0.000012, +0.000446] | 6 / 4 / 20 |
| User direction vs transient | −0.000149 ± 0.000083 | [−0.000318, +0.000020] | 6 / 8 / 16 |

A positive gain is more predictive log density in nats per location. The ordinary observer’s mean loss was 3.485384, compared with 3.486408 for sign-blind and 3.486269 for the user-direction model. All 44,550 observed locations enter each row. There were 750 eligible overshoot cues, 2,857 undershoot cues and 40,943 remaining responses.

| Cue | Model’s mean q | Observed agreement with hidden source at t−1 | Candidate / sign-blind geometric mean exponent | Candidate gain vs sign-blind, nats ± SEM |
|---|---:|---:|---:|---:|
| Overshoot | 90.2% | 91.1% | 1.467 / 1.245 | −0.00628 ± 0.00525 |
| Undershoot | 83.2% | 84.0% | 1.052 / 1.170 | +0.00195 ± 0.00268 |
| High credibility, q ≥ .75 | 91.3% | 91.6% | 1.137 / 1.199 | +0.00464 ± 0.00526 |
| Lower credibility, q < .75 | 58.3% | 61.0% | 1.093 / 1.129 | −0.00429 ± 0.00343 |

The hidden source was used only for the agreement check after generating behavioral predictions. These are pooled, descriptive agreement rates and exponent summaries. Prediction gains and SEMs weight participants equally. The 40,943 untagged responses had mean gain −0.00010 ± 0.00008. The signed absolute exponents averaged above one for both labels, although the fitted directional component reduces the unsigned exponent after an undershoot. On 42.0% of eligible undershoot trials the absolute exponent fell below one. Positive k was selected in 48 of 150 constrained fits: 35 chose 0.5 and 13 chose 1. The other 102 chose zero. Free fits chose positive k 48 times, negative k 39 times, and zero 63 times. At q = 1 without clipping, k = 0.5 scales the unsigned exponent by √2 after an overshoot and 1/√2 after an undershoot.

After a tagged encoding followed by an untagged beam, retaining the signed update in memory lost 0.00161 ± 0.00128 relative to retaining only the unsigned update (2,887 responses). Among those responses, the difference was −0.00147 ± 0.00137 if the intervening action moved (2,067 responses, 30 people) and −0.00098 ± 0.00151 if it stayed (820 responses, 29 people). The diagnostic confidence distinguishes more and less informative geometric labels, yet the held-out tests did not favor committing that signed distinction to memory. The one-report comparison freezes the full-model parameters. The companion rich-motor study tests action-history explanations more directly.

## Reproduction and checks

Run `python3 -B evaluate.py` and `python3 -B verify.py` in this folder. The primary fit uses two single-threaded workers. The replay reproduced 311,850 saved log densities exactly. For 2,970 real diagnostic probabilities, the largest discrepancy with a dense positive transition-matrix calculation was 7 × 10⁻¹⁵. Numerical integration of the response distribution for all 150 fold fits had maximum error 2.1 × 10⁻¹⁴. The neutral response reproduced every archived fold mean within 1.6 × 10⁻¹⁴. Synthetic checks test wraparound, integer-angle rotations, causal alignment and block resets.

The NPZ arrays are log densities (larger is better), indexed by participant, block, and beam whose immediate response is scored. The `candidate`, `rival`, `reverse`, `free`, `neutral`, `categorical` and `transient` arrays all have shape (30, 15, 99). The same file contains aligned cue signs, confidence probabilities, hidden agreement flags, exponents and targets. [Preregistered local design and peer debate](../../../../comms/update_size_diagnostic.md) · [Participant and fold fits](results.json) · [Held-out arrays](heldout.npz) · [Replay checks](verification.json)
