# Does evidence build up while the paddle stays still?

Across 44,550 held-out next locations, adding signed evidence from earlier beams during a run of stays slightly worsened prediction. People were much easier to predict by allowing the current beam to have **less** influence on whether to move after consecutive stays. That pattern could reflect persistent attention, motor habits or the selection of unusually sticky trials into long runs.

| Model | Held-out log loss, nats per location | Gain over authors ± participant SE |
|---|---:|---:|
| Authors’ continuously fitted constant-noise model | 3.485384 | — |
| Signed historical error, primary | 3.485904 | −0.000520 ± 0.000197 |
| Current error scaled by the duration of the run | 3.471790 | +0.013594 ± 0.002630 |
| Historical error magnitude, direction removed | 3.485598 | −0.000215 ± 0.000131 |
| Signed fit with memory disabled and other parameters frozen | 3.485443 | −0.000059 |

Lower loss is better. On the participant-paired primary comparison with the authors, the mean gain had a 95% t interval of [−0.000923, −0.000117]. Three improved, eight worsened and 19 tied within 1e−10. The primary lost 0.014114 ± 0.002606 nats to the refitted duration rival and 0.000305 ± 0.000171 to the refitted sign-blind rival. The primary selected zero historical weight on 120 of 150 folds, and disabling its history without refitting improved the score by 0.000461 ± 0.000181. In the duration rival, 138 of 150 fits reduced the influence of a given beam after a run of stays, and 117 hit the lower bound. The optimal strength of that reduction is therefore unresolved.

## Two beams of similar size

Within each participant we matched 2,865 same-side pairs to 2,865 opposite-side pairs across the sample. A pair consisted of successive beams straddling an unchanged paddle choice. Matching held current width, current catch/miss and run-length category fixed, as well as both beam distances in 5° bins. The mean current distance was 17.91° for same-side and 17.89° for opposite-side beams. The participant moved on 36.37% versus 34.24% respectively. Equal weighting of the 28 participants with matches gave a 2.86-percentage-point difference (95% interval −1.82 to 7.55). Thus the descriptive contrast leaves room for some directional sensitivity, even though this particular signed sum did poorly as a predictive rule. The matched duration model assigned nearly identical latent move probabilities to the two groups (38.88% and 38.93%).

## What the fit changes

The model interprets the original gate as a noisy threshold on how far the beam landed from the chosen paddle. It changes the threshold input from the magnitude of the latest signed beam offset to the magnitude of that offset plus a weighted, discounted sum of offsets since the last move. Two consecutive offsets of +20° have an effective magnitude of 30° at full accumulation. A +20° offset followed by −20° has magnitude 10°. Earlier observations affect the gate only while the paddle remains in place. The Bayesian learner continues to use every beam at full strength, and the next response uses the authors’ stay spike and von Mises landing density. These location data cannot establish whether someone consciously accumulates evidence or adopts a different strategy on particular trials.

Five modulo-block folds train on 12 blocks and score the other three. For every participant and fold, all rivals retain the archived parameters as an exact candidate, consider five local learner-noise SD settings, and refit all three published response parameters for each candidate using training blocks alone. The fixed one-trial half-life, bounded history weights and limited local SD search restrict the conclusion to this family. The matched diagnostic uses an exact observed change for identifying a move. The fitted gate probabilities describe the latent move component of a continuous mixture.

## Reproduction

From this directory run the following commands on the original core's supported macOS environment with Python 3, NumPy, SciPy and Clang.

```sh
python3 -B evaluate.py
python3 -B verify.py
```

`DESIGN.md` gives the prespecified rules and peer critique. `results.json` contains the trial count, mean scores, paired contrasts, matching diagnostic, all participant/fold losses and fitted parameters. The per-person keys are `subjects[].loss.signed` and `subjects[].loss.ordinary`. `heldout.npz` has trialwise log densities, gate probabilities, observed movements and diagnostic membership in participant × block × response order. Matching codes 1 and 2 mean opposite side and same side, respectively.

The independent reconstruction uses an explicit sum across earlier trials and SciPy's Bessel functions for both densities. All 222,750 saved log densities agreed to within 2.0 × 10⁻¹² nats. All five models' 750 fold scores and the archived original score agreed to within 1.5 × 10⁻¹⁴ nats per response. Synthetic checks covered reinforcement, reversal, movement resets, block start, angular rotation, reflection and changes to later actions and observations. `checks.json` records these checks.
