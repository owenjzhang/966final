# Does feedback change uncertainty about how quickly the source is moving?

Storing the outcome-dependent volatility estimate gained **0.00021 nats per binary width choice** against refitting a policy that used the same signal only for the current choice. The 95% participant-paired interval was −0.00011 to +0.00053. The stored estimate also predicted that later beams would change the inferred source location. Applying those width-trained estimates to the direction of subsequent paddle movements slightly worsened prediction.

| Held-out comparison | Binary choices | Gain in log probability | Paired 95% CI | Participants better / worse / tied |
|---|---:|---:|---:|---:|
| Stored vs current-only, width (primary) | 44,550 | +0.000210 | [−0.000109, +0.000529] | 18 / 10 / 2 |
| Stored vs cue off, width | 44,550 | +0.000296 | [−0.000091, +0.000684] | 16 / 11 / 3 |
| Current-only vs cue off, width | 44,550 | +0.000087 | [−0.000097, +0.000270] | 13 / 12 / 5 |
| Stored vs current-only, width after a catch preceded by a miss | 6,763 | +0.000302 | [−0.000306, +0.000911] | 13 / 15 / 2 |
| Stored vs current-only, movement direction | 29,545 | −0.000082 | [−0.000144, −0.000020] | 6 / 18 / 6 |

**Width losses** were 0.197353 with ordinary beam updates, 0.197266 with current-only feedback and 0.197056 with stored feedback. There were 20,679 wide choices. Direction losses in the same order were 0.192207, 0.192171 and 0.192253. Direction scores condition on an absolute shortest-arc displacement greater than 2° and strictly less than 180°. They describe the sign of the movement only. The direction and width losses measure separate outcomes. All rows weight the 30 participants equally. The primary unadjusted two-sided paired t-test gave p = .189.

## What the filter predicts

The source occupies a 3° circular position grid and has two possible drift regimes (8° or 32° SD). The regimes switch with probability .05 or .20 per trial. Observations have wrapped Gaussian noise of 15° or 30° SD. Updating on each beam already favors the regimes under which its location was more probable. The added feedback signal multiplies the high-to-low regime odds by k raised to the power of the observed miss indicator minus its predicted probability. That probability uses the position and width the participant had actually chosen before seeing the beam. We allow k = 1, 2, or 4. A surprising miss increases the estimated volatility more than an expected miss. A surprising catch decreases it more than an expected catch. Both versions produce an immediately adjusted next-beam prediction. Only the stored version carries the new regime odds and the associated distribution over source location into processing of the following beam.

The width decoder predicts a wide paddle from the projected circular SD of the next beam, with a nonnegative coefficient. Both arms include observed current width, miss, their interaction, distance from the paddle center, error relative to the edge, and recent movement or width switching. They also include lag-one, lag-two and exponentially weighted histories of width, reward, their interaction, angular error, movement and width switching. Neutral-beam surprise and predicted miss probability enter separately with a lag and an exponential trace. First and square-root trial-time terms allow block adjustment. These controls allow people to retain width and repeat successful choices even in the current-only arm. Holding the current outcome fixed on catches following misses provides a temporal diagnostic.

Each participant has 15 blocks. Each of five folds reserves the three blocks with the same zero-based block index modulo five. The other 12 blocks select the filter setting and fit a logistic decoder with a fixed weak quadratic penalty (coefficient 1, intercept 0.1). Penalized training likelihood selects settings. Ordinary Bernoulli log probabilities score the held-out decisions. In 150 fits, the stored model chose k = 1, 2, 4 in 26, 18, 106 folds, respectively. The current-only model did so in 49, 15, 86. Training often selects an active feedback parameter even when the held-out differences are small.

The independent direction test keeps the width-selected model. Its signed ideal displacement from the current paddle enters a shared movement-direction decoder with a nonnegative slope. Signed displacement of the beam, its interactions with width and miss, beam side, last movement and signed beam-error histories account for direct response policies. The decoder is calibrated only to training movements using the neutral width-selected filter. Its coefficients are frozen when each alternative predicts held-out movement directions. The source-displacement coefficient was at zero in 36/150 folds, limiting the transfer test's sensitivity.

## What specifically depends on storage?

An exploratory ablation retained every coefficient and filter setting chosen by the stored model, then discarded the old outcome-dependent odds when processing the next beam. Storage gained +0.000525 on width (95% CI +0.000223 to +0.000827, 22/5/3 participants) and lost 0.000069 on direction (gain CI −0.000107 to −0.000031, 4/19/7). Storage matters to the fitted width prediction, but the primary comparison lets the competing policy refit. It recovers most of the apparent advantage. Transfer to directional movements goes against the predicted shared belief.

A second exploratory analysis exchanged high/low drift for high/low **observation noise** and let drift be constant, while keeping the same SDs, hazards and feedback grid. Erratic observations can arise in either environment, and the two interpretations imply different subsequent tracking gains. Width losses for cue off/current-only/stored were 0.196196 / 0.196247 / 0.196403; direction losses through the common original decoder were 0.191771 / 0.191800 / 0.191596.

| Exploratory comparison | Gain | Paired 95% CI | Participants better / worse / tied |
|---|---:|---:|---:|
| Variable beam noise vs variable drift, stored models, width | +0.000654 | [−0.000549, +0.001856] | 14 / 16 / 0 |
| Variable beam noise vs variable drift, stored models, direction | +0.000657 | [+0.000246, +0.001067] | 19 / 8 / 3 |
| Stored vs current-only in beam-noise family, width | −0.000155 | [−0.000687, +0.000377] | 13 / 16 / 1 |
| Stored vs current-only in beam-noise family, direction | +0.000204 | [−0.000197, +0.000606] | 12 / 14 / 4 |

The beam-noise model can account for widths at least as well numerically, even with its reward cue switched off. Distinguishing subjective process volatility from expected beam scatter is consequential here. A width policy that explicitly computes the same dispersion history would generate identical width probabilities. Reward was fixed by paddle geometry and the beam. A prospective test could randomize the payoff while holding both fixed, then measure a source estimate and a separate uncertainty report before the next paddle choice.

## Reproduction

From this folder run the four commands below. All use the local data, the shared core's trial loader and circular differences, and single-threaded numerical libraries. No existing model output is needed.

```sh
python3 -B evaluate.py
python3 -B verify.py
python3 -B noise.py
python3 -B verify_noise.py
```

[Five-fold width fits, readouts and subject effects](results.json) · [Held-out trial arrays](heldout.npz) · [Primary verification and frozen diagnostic](checks.json) · [Frozen diagnostic trial arrays](frozen_heldout.npz) · [Exploratory beam-noise fits](noise_results.json) · [Beam-noise trial arrays](noise_heldout.npz) · [Beam-noise checks](noise_checks.json) · [Frozen primary design](DESIGN.md)

Each trial array uses participant × block × preceding beam indexing (30 × 15 × 99). In the primary archive, `neutral`, `transient`, and `recurrent` are width log probabilities. Direction log probabilities use the corresponding `direction_` prefix and must be scored with `eligible`. Verification reconstructs every held-out width and direction score from the saved parameters. Synthetic single-feedback flips leave past predictions unchanged, vanish after the first choice in the transient model, and propagate into future means and dispersions in the stored model. Further checks cover rotation, identical arms with cue off, and 1° grid agreement on two sample sequences.
