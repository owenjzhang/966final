# Does a literal paddle-centered prior improve the successful action model?

**The belief change that helped the original one-width response model made the rich action model worse.** Replacing its ordinary Bayesian prior center with the previous paddle raised held-out loss from 3.18795 to 3.19327 nats per forecast. The log-density gain was **−0.005325 [−0.007816, −0.002834]**, p = .000145. Seven of 30 participants improved. When training could select the degree of recentering, it chose no recentering on 101 of 150 folds and gained +0.000067 [−0.000300, +0.000434].

## Matched test

The [one-width follow-up](../paper_one_width/README.md) changed only the prior center under the authors’ original movement rule. That zero-parameter change gained 0.04286 nats. Here we applied exactly the same circular prior rotation and Bayesian update under the trained persistent, two-state action decoder with tolerance-dependent movement, partial movement toward the updated target, multiple landing precisions, and state-specific movement gates. Its parameters were frozen at their original participant and training-fold values. Each candidate changed only the target supplied to the ordinary and secondary movements. We used the original prospective state probabilities given the actual earlier actions in every arm. This keeps responses caused by changing state occupancy out of the belief comparison and makes this a conditional extension of the trained decoder.

Full recentering places the circular mean of the prior at P_t before beam X_t is observed. The resulting action on P_{t+1} is what we score. The transient alternative does the same computation for that response, then saves an ordinary beam-only distribution. The selected versions choose a recentering fraction in {0, .25, .5, .75, 1}. All models share the archive’s uniform first-beam target. The primary uses the parent’s archived SD for every candidate. The secondary lets all arms select among the same nine SDs from 2° to 60° and the archived SD in twelve training blocks. Five complete-block folds in each of 30 participants yield 44,550 forecasts per model.

| Belief model | Archived SD loss | Gain over ordinary belief [95% interval] | Profiled SD loss | Gain over ordinary belief [95% interval] |
|---|---:|---:|---:|---:|
| Ordinary beam history | 3.187947 | — | 3.187947 | — |
| Literal paddle prior | 3.193272 | −0.005325 [−0.007816, −0.002834] | 3.192517 | −0.004570 [−0.006824, −0.002315] |
| Literal current report, ordinary memory | 3.193332 | −0.005385 [−0.007866, −0.002905] | 3.192518 | −0.004571 [−0.006827, −0.002316] |
| Selected fraction, durable | 3.187880 | +0.000067 [−0.000300, +0.000434] | 3.187955 | −0.000008 [−0.000699, +0.000683] |
| Selected fraction, current report only | 3.187915 | +0.000032 [−0.000344, +0.000408] | 3.188045 | −0.000098 [−0.000809, +0.000612] |

The literal model gained +0.000060 [−0.000018, +0.000139] over its transient counterpart at the archived SD and +0.000002 [−0.000173, +0.000177] when the SD was profiled. For selected fractions the corresponding gains were +0.000035 [−0.000132, +0.000202] and +0.000090 [−0.000157, +0.000338]. No comparison supported a benefit specifically from retaining the rotated state after the current response.

## How much did the predictions move?

Literal recentering under the archive SD moved the private target by a mean of 1.400° relative to the ordinary observer, with a median of 0.684°. The **mean prospective landing conditional on moving** changed by 0.951° on average and 0.347° at the median. This calculation includes both moving states and all three movement emissions, using each component’s fitted conditional weight and von Mises first moment. On 10,603 held-out responses the mean moving landing shifted by more than 1°. After training selected the fraction, its average private and moving-landing gaps fell to 0.149° and 0.105°. The selected durable fraction was 0 on 101 folds, .25 on 24, .5 on 6, .75 on 7 and 1 on 12.

When comparing literal durable and literal transient at the same archived SD, their private targets differed by only 0.035° on average and by more than 1° on ten responses. Their mean moving landings differed by 0.028° on average. The data distinguish imposing an additional action anchor on a model that already explains partial adjustment. They offer little leverage for identifying the residual propagation of a fully recentered belief.

## Reproduction

Run from this folder.

```sh
python3 -B run.py
python3 -B verify.py
```

[Recorded design](DESIGN.md) · [All parameters, paired differences and angular comparisons](results.json) · [Per-trial targets, moving-landing means and log densities](heldout.npz) · [Independent score and timing checks](checks.json)
