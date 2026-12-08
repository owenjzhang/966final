# Does failure switch people into a sustained tracking mode?

Allowing two possible responses to the same Bayesian estimate improved held-out prediction for all 30 participants. The active mode aims at the estimate. The maintenance mode moves less often and aims partway there. The median fitted maintenance gain was 0.52 of the intended adjustment, and its move probability was 0.87 times the active mode’s probability, across 150 folds. Most of the improvement survived removing the explicit loss indicator. Direct evidence that a loss continues to influence later responses was weak.

| Forecast | Held-out loss | Gain of full model over forecast ± participant SE | People improved |
| --- | ---: | ---: | ---: |
| Authors’ constant-noise model | 3.485384 | 0.115623 ± 0.009637 | 30/30 |
| Persistent modes, smooth surprise and relative position | 3.373016 | 0.003255 ± 0.001567 | 15/30 |
| Memoryless modes, surprise, position and explicitly coded loss | 3.377924 | 0.008163 ± 0.002783 | 21/30 |
| Persistent modes, surprise, position and explicitly coded loss | 3.369761 | — | — |

Scores are mean negative log predictive densities per degree across 44,550 next locations. All folds held out three entire blocks. The paired 95% interval for the full model’s gain over the authors’ model was [0.09591, 0.13533]. Adding the loss indicator to the persistent model gained [0.00005, 0.00646] nats per response. Persistence gained [0.00247, 0.01385] against the memoryless loss-aware model. The median fitted persistence was 0.324, and 88 of 150 full-model fits selected a positive loss coefficient.

## Timing and interpretation

After each beam the model either retains the preceding response state or draws one anew using the Bayesian predictive surprise of the beam and its distance from the current paddle center in half-widths. An extra positive term can boost the odds of drawing the tracking state after a miss. Each state uses the authors’ 1° stay spike and shared von Mises move precision. The next paddle location is scored before it updates the probabilities of the response states. A fresh block discards those probabilities.

Within 5° of the paddle edge (4,551 responses), the full model gained 0.01001 ± 0.00706 over the smooth loss-blind rival. On a catch immediately following a miss (6,763 responses), the gain was 0.00156 ± 0.00151. The fitted effect of the preceding miss on current tracking probability averaged +1.22 percentage points there, holding the sequence of observed actions fixed. As a post-fit check, we scored those same forecasts after replacing just the preceding loss tag with a catch. Preserving that tag scored **0.00099 nats worse** (full-minus-erased gain −0.00099 ± 0.00052, paired 95% interval [−0.00205, 0.00007]). This tests a one-step carryover with a frozen model. The improvement from retaining state can also reflect information conveyed by the preceding paddle movement.

The loss indicator is determined by the prior paddle, its chosen width and the beam. Its small incremental contribution tests a discontinuity at the edge beyond the gate’s smooth position and surprise terms. A jump can arise from seeing the beam cross that edge or from receiving a loss. Distinct aim points can also approximate the movement-dependent scatter that performed well in the earlier experiments. The fitted hidden states therefore describe available response patterns. These data do not uniquely establish discrete internal states, reward-induced belief changes, or a durable response to failure. The peer comparison in explore_after_loss found that a loss-dependent wide landing component also contributed little; its signed residuals near the edge varied mainly toward the old paddle.

## Reproduction

From this directory, on the macOS/Clang environment used by the existing Bayesian core, run:

```sh
python3 -B evaluate.py
python3 -B verify.py
python3 -B carryover.py
```

The fitter uses one worker. Each alternative profiles three sensory SD candidates centered on the archived training-fold optimum, refits response parameters, and preserves the archived null as a candidate. The two rivals start from a common interior setting. Their fitted solutions seed the full model. The restricted sensory grid, bounded gradient-based local searches and directional loss hypothesis limit interpretation. The original design is in [DESIGN.md](DESIGN.md). Formula coefficients are in the x_keys order in [results.json](results.json); the subjects array contains losses by arm and all five fold fits. [heldout.npz](heldout.npz) contains trialwise log predictive densities, state forecasts and diagnostic masks. [carryover.json](carryover.json) records the post-fit score check.

Independent Python scoring of all four arms differed by at most 4.51 × 10⁻¹³ nats per held-out response. The original archived loss was reproduced to within 7.6 × 10⁻¹⁵ on every fold. Synthetic tests verified state-path enumeration, gradients, normalized density, forward timing, the expected loss impulse and surprise against a dense Bayesian update. Results are in [checks.json](checks.json).
