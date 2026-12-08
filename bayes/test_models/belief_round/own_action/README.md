# Could the previous paddle be the participant’s posterior?

Yes. Participants’ next paddle locations were predicted almost equally well by two accounts with different private beliefs. In one, the previous paddle gives the center of the prior and movers aim all the way to the new posterior. In the other, the participant retains the beam history and movers travel only part of the way toward the posterior. Both used the same movement gate, execution scatter and sensory-noise candidates.

A model that combines both mechanisms gained 0.00579 nats per response over ordinary beam memory with partial movement. **97.7% of that advantage came from the first response of each block.** The prior on that trial is uniform, so recentering cannot change it. Allowing greater movement on the first beam accounted for the apparent gain. We found little evidence that an unexpected action changes the internal state carried into further trials after intervening actions and beams are held fixed.

## Model and timing

Paddle P_t is on screen before beam X_t. Given the previous predictive distribution, rotate every angular support point a fraction r of the signed distance from its circular mean to P_t. The rotation preserves the distribution’s shape. Apply the original 360-state Gaussian observation update, the 15° drift transition and expected-reward maximization to get target B_t. A move is centered at P_t + g wrap(B_t − P_t). The authors’ stay/move gate uses the current beam–paddle error and was previously fitted on that fold’s training blocks. The near-stay emission and two freely fitted move scatter scales and mixture weight are common to every comparison. The predicted outcome is P_{t+1}. Full reporting means g = 1 conditional on moving.

The primary comparison, specified before fitting, was **joint over action-only**. All six models profiled SD over eleven shared candidates from 2° to 90°, plus the archived training-fold SD, with r on the grid {0, .25, .5, .75, 1} when free. All fits used twelve training blocks. Each of five test folds contained three complete blocks. Every arm predicted 44,550 responses from 30 participants. Participant means receive equal weight in the reported two-sided paired t intervals. Full profiles, participant differences, raw p values, selected parameters, angular targets and block-aligned scores are saved locally.

## Held-out scores

| Model | Prior center | Move gain | Loss in nats |
|---|---|---|---:|
| Orthodox faithful | Beam history | 1 | 3.44061 |
| Action-only | Beam history | Free | 3.37459 |
| Faithful recenter | Partial to full paddle recentering | 1 | 3.37285 |
| Joint | Partial to full paddle recentering | Free | 3.36880 |
| Literal faithful | Previous paddle | 1 | 3.37368 |
| Literal free | Previous paddle | Free | 3.37040 |

| Comparison | Held-out log-density gain | Participant 95% interval | Better / tied / worse |
|---|---:|---:|---:|
| Joint over action-only, primary | +0.00579 | [+0.00134, +0.01024] | 16 / 1 / 13 |
| Faithful recenter over action-only | +0.00174 | [−0.00420, +0.00769] | 18 / 0 / 12 |
| Literal faithful over action-only | +0.00092 | [−0.00512, +0.00695] | 15 / 0 / 15 |
| Joint over faithful recenter | +0.00405 | [−0.00001, +0.00810] | 19 / 0 / 11 |
| Faithful recenter over orthodox faithful | +0.06776 | [+0.04631, +0.08922] | 28 / 0 / 2 |
| Action-only over orthodox faithful | +0.06602 | [+0.04307, +0.08896] | 27 / 0 / 3 |
| Literal free over literal faithful | +0.00328 | [−0.00061, +0.00716] | 18 / 0 / 12 |
| Joint over literal free | +0.00160 | [−0.00065, +0.00385] | 13 / 9 / 8 |
| Literal faithful over orthodox faithful | +0.06693 | [+0.04497, +0.08889] | 27 / 0 / 3 |

The primary unadjusted p value is .01260. The signed-rank p value is .0332. The medians of participant-specific median gains were .682 in action-only and .911 in joint. Median selected SDs were 5°, 12° and 17° for action-only, joint and literal faithful. Joint selected full recentering on 75 of 150 folds, intermediate recentering on 63 and zero on 12. Faithful recenter selected full recentering on 109 folds.

## What generated the primary advantage?

- **At the first beam**, the median beam–paddle distance was 86.45°, versus 21.41° thereafter. Joint gained +0.56009 [0.18528, 0.93490] nats per response on the 450 first responses, where the target comes solely from the beam. A higher fitted g lets a mover travel farther. On 44,100 later responses the gain was +0.00014 [−0.00160, +0.00187].
- **Refitting the block start**, we assigned movers unit gain at the first beam in both arms and fitted the usual free gain afterwards. Every other parameter was reprofiled. Joint scored 3.37050 versus 3.37023 for action-only, a gain of **−0.00027 [−0.00119, +0.00064]**, p = .548. This exploratory manipulation handles a specific difference in behavior between a new block and ordinary tracking.
- **An equally flexible current-report rival** formed the paddle-shifted target for the current report, then retained the ordinary beam-only distribution for the next trial. Joint gained **+0.00033 [−0.00047, +0.00112]**, p = .406, over that rival. Their move centers differed by 0.29° on average, 0.05° at the median. The transient rival scored 3.36913.
- **Previous execution discrepancy** provided little positive evidence. After an observed move of at most 2°, joint gained +0.00318 [−0.00006, +0.00643]. After a larger move, it gained −0.00084 [−0.00283, +0.00114]. After a landing over 20° from the preceding orthodox predicted move center, it gained +0.00027 [−0.00839, +0.00892]. At smaller residuals the gain was +0.00049 [−0.00110, +0.00207]. These group means weight participants equally within each subset. Measured residuals can reflect strategy, perception, gating and motor noise.
- **Finer SD profiling** added the geometric midpoint of every adjacent grid pair to all six original arms. Joint gained +0.00591 [+0.00145, +0.01038] over action-only overall and +0.00025 [−0.00125, +0.00176] after the first response. Literal faithful gained +0.00293 [−0.00316, +0.00902] over action-only. The full set of refined contrasts is in the results file.

## Can private beliefs differ while actions agree?

The literal faithful and action-only private targets differed by **8.09° on average** and by more than 5° on 52.5% of held-out trials. Once movement gain was applied, their expected move centers differed by only **1.60° on average** and 0.73° at the median. Faithful recenter and action-only move centers differed by more than 5° on just 1,013 trials. On those trials faithful recenter gained +0.117 [−0.243, +0.477] nats per response. The difference on the other 43,537 responses was −0.00067 [−0.00340, +0.00206].

For an intuitive limiting case, start a trial with a paddle at 0° and a beam at 30°. A participant who treats that paddle as a prior mean and weights the beam by 0.6 aims at 18°. A beam-dominated observer can privately aim near 30° and move 60% of the way there. The two move centers nearly coincide. With a fully paddle-centered Gaussian prior, effective correction toward a beam is the product of sensory gain and movement gain. Block starts, posterior shape, and residual dependence on older inputs provide the few ways to separate the models with the recorded behavior.

In a controlled perturbation, we shifted the displayed paddle by 30° on the 35th beam of every held-out block, held the entire beam sequence and all subsequent displayed paddles fixed, and recomputed the target. Mean absolute joint-target changes at that beam and the following two were 7.26°, 0.277° and 0.054°. For the transient rival with the same fitted parameters the corresponding changes were 7.25°, 0° and 0°. For literal faithful they were 11.64°, 0.036° and 0.036°. The finest utility location spacing is 0.1°, so differences of a few hundredths of a degree can reflect the rotated grid. This is a controlled prediction of the observer code. The experiment did not randomly displace paddles.

A conditional recovery exercise generated reports on each participant’s observed histories, with 20 independent replicates and five training/test block folds. It supplied move labels, independent 10° Gaussian scatter and unwrapped displacement on 44,339 eligible contexts. For pure-action truth (r = 0, SD = 5°, g = .68) the pure action family beat literal faithful in all 600 participant-replicates. For literal faithful truth (r = 1, SD = 17°, g = 1) literal faithful beat pure action in all 600. With mixed truth (r = .5, SD = 17°, g = .9), joint beat the better pure family in 596 of 600. Joint recovered the exact r and SD in 53%, 95% and 93% of folds respectively. These favorable simulations show that the families have distinguishable regions of parameter space. The observed execution mixture, parameter heterogeneity and endogenous histories make the actual inference harder.

An independent prediction of location elicited before movement, or a randomized paddle displacement followed by a belief-only report with the paddle restored, could test whether a change in the action survives in private memory. Here the equal-gain block-start and transient controls leave that distinction unresolved.

## Reproduction

From this folder run the following commands. All fits and compiled libraries stay local. The primary fit reuses verified training-only orthodox optimizers from author_gain.

```sh
python3 -B evaluate.py --workers 3
python3 -B transient.py
python3 -B block_start.py
python3 -B refine.py
python3 -B diagnose.py
python3 -B recover.py
python3 -B verify.py
```

The six original models are in [results.json](results.json) and [heldout.npz](heldout.npz). Keys with the ll prefix contain per-response log density. The belief and landing prefixes give the private target and the move component center, respectively. Their axes are participant, block and 99 next-paddle forecasts. The diagnostics, transient, block-start, refined-grid, recovery and sensitivity-check files preserve their corresponding analyses. The direct circular probability calculation agreed with both observer implementations within 1.9 × 10⁻¹⁰ degrees. Maximum primary per-row discrepancy against independent mixture-density evaluation was 1.5 × 10⁻¹⁴ nats. Zero recentering agreed with the original core within 5.7 × 10⁻¹⁴ degrees.
