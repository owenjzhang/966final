# Does a rewarded paddle location attract the next move?

Recent paddle locations predict where the next move lands. Weighting those locations by the points they earned reduced that predictive gain. Across 30 participants and 44,550 held-out next-paddle locations, pure attraction to recent paddle centers gained 0.01621 nats per response over the authors’ model. Signed credit gained 0.00231. The payoff-blind model beat signed credit for 26 people, lost for two and tied for two.

| Model | Mean held-out loss | Gain over authors, mean ± participant SE |
| --- | ---: | ---: |
| Archived constant-noise model | 3.485384 | — |
| Signed action credit (primary) | 3.483075 | 0.00231 ± 0.00093 |
| Payoff-blind action history | 3.469173 | 0.01621 ± 0.00282 |

The primary gain has a paired 95% t interval of [0.00040, 0.00422], with raw two-sided p = 0.0194, 15 participants improved, eight worsened and seven tied. It falls below the shared 0.02-nat benchmark. The payoff-blind advantage over signed credit was 0.01390 ± 0.00229, 95% CI [0.00922, 0.01859]. Comparing widths or proximity to the edge gives descriptive contrasts within these same exploratory participants.

## Model and controls

The authors' constant-noise Bayesian posterior and reward-maximizing next location remain intact. Starting from that location, each potential move makes one adjustment toward previously chosen centers that earned points and away from those that lost points. At signed angular displacement d degrees between an old paddle and the current Bayesian aim, that old center contributes d exp(−d²/1800), times a signed payoff (+1, +0.5 or −1). A weighted average across the current and earlier trials has a two-trial half-life. The fitted nonnegative gain controls the size of the adjustment. The payoff-blind rival substitutes +1 on each trial. Both models retain the original move probability as a function of beam error, the von Mises stay spike (concentration 3,283) and ordinary von Mises move noise. All densities are per degree. The report covers only random-walk location responses.

Each of the five folds held out three entire blocks and fitted separately on the other twelve. Both alternatives refit the learner's sensory SD and original three response parameters. The exact archived solution was a nested candidate. Candidate selection used training log likelihood, with zero and positive gains through 3 and two local refinement rounds; see DESIGN.md for the grid. The signed gain was positive in 97/150 folds and the blind gain in 136/150. The fixed 30° kernel and two-trial half-life test a specific local trace. The search approximates a continuous fit.

## Where the difference appears

| Factual beam | Held-out responses | Payoff-blind advantage over signed, nats/response ± SE |
| --- | ---: | ---: |
| Up to 5° inside the paddle | 2,422 | 0.01024 ± 0.00492 |
| Up to 5° outside the paddle | 2,129 | 0.06494 ± 0.01256 |
| Narrow paddle | 23,871 | 0.01089 ± 0.00442 |
| Wide paddle | 20,679 | −0.00355 ± 0.01295 |

Each cell averages participant means equally. The width-specific rows can give a different weighted average from the all-trial comparison, particularly for participants who rarely used one width. Near misses penalize the model that pushes an intended move away from a losing action. The inside/outside contrast compares prediction errors and does not estimate a causal discontinuity in belief.

Two diagnostic substitutions held the signed model's training-fitted parameters fixed. Giving every catch equal weight (+1) improved score by 0.00303 ± 0.00067 over actual points. Crediting instead the hypothetical payoffs of two equally distant neighboring centers (±30° from the chosen center, same paddle width, averaged) worsened score by 0.00295 ± 0.00117. Reassigning credit to neighbors changes both which centers enter the field and which catches are possible. This check alone cannot establish a distinct mechanism of credit assignment.

These results favor attraction toward recent actions over reinforcement proportional to the actual payout. They extend the prior scalar-payoff comparisons to a spatial adjustment of the moving component. Recorded actions follow earlier beams, motor adjustments and beliefs about the drifting source. Predictive attraction could therefore reflect partial adjustment, a motor habit or a feature of inference omitted from the constant-noise learner. This analysis does not identify a distinct action-value map or test all reinforcement learners.

## Verification and reproduction

Run from this folder using Python, NumPy, SciPy and the parent repository's macOS Clang/Accelerate toolchain.

```sh
python3 -B evaluate.py
python3 -B verify.py
```

The evaluator uses one process and single-thread BLAS, writes its temporary files under .work, and reproduces the archived grand mean 3.485383736993601. A second field implementation and an independent SciPy von Mises likelihood reconstructed all five sets of 44,550 held-out trial scores. The maximum discrepancy was 1.95 × 10⁻¹⁰ nats. All archived null fold losses matched within 1.2 × 10⁻¹⁴. In a one-trial synthetic example, holding the beam, paddle center and Bayesian aim fixed while changing width transformed a miss into a catch. At unit gain the signed displacement switched from +9.46° to −4.73°, while the blind displacement stayed at −9.46°. Future-input changes and restarting a subsequent block had zero effect on the relevant earlier forecasts.

[DESIGN.md](DESIGN.md) records the prespecified mechanism, diagnostic, matched rival and peer challenge. [results.json](results.json) holds the participant IDs, all fold fits and their held-out losses. The per-person fields are subjects[*].loss.null, .signed and .blind. [heldout.npz](heldout.npz) stores five model/diagnostic arrays of log densities indexed by participant, block and next response. [checks.json](checks.json) records the independent numerical tests.
