# What changes when a Bayesian estimate is expressed as an action?

## Results against the authors’ fitted model

All scores are mean held-out location log losses in nats per response. Lower is better. Each model scored the same 44,550 responses from 30 participants. Each primary change was fitted separately, and all three reproduced the same original benchmark of **3.48538**. The intervals below use paired participant differences. The p-values are two-sided and Holm-adjusted across these three comparisons.

| Change | Held-out loss | Change from authors’ model (95% CI) | Adjusted p |
| --- | ---: | ---: | ---: |
| Select the shape of observation noise on the training blocks | 3.47753 | −0.00785 [−0.01310, −0.00260] | .00476 |
| Charge for the distance moved when choosing a target | 3.46099 | −0.02440 [−0.03560, −0.01320] | .000230 |
| Allow lower precision for longer intended movements | 3.41631 | −0.06907 [−0.08609, −0.05206] | <.000001 |

**Observation noise.** With the authors’ original response rule, learning which error distribution suits each participant improved prediction. The alternative distribution gives moderate errors less influence and very large ones more. Sixteen participants selected it on all five training folds, seven selected Gaussian throughout, and seven varied. Requiring everyone to use the thinner tails scored 3.48079, with a paired bootstrap interval for the change from the authors’ model that includes zero. In a check holding noise SD and response parameters fixed, the thinner-tailed model shifted its ideal target about 0.8° less after moderate surprises and 4.1° more after large surprises. The behavioral score differences within those two groups were uncertain. [Learner and checks](error_tails/README.md)

**Cost of moving.** The payoff-minus-distance rule improved prediction for 28 of 30 participants. But a policy that simply moves a fitted fraction toward the Bayesian target scored **3.44323**, better than the cost calculation for 26 of 30. This supports partial movements toward the model’s target. It gives weaker grounds for attributing them to a calculation of subjective effort. [Movement-cost model and fixed-fraction control](cost_of_moving/README.md)

**Movement precision.** Holding the form of the Bayesian learner, intended target and stay rule fixed, one extra slope relating landing scatter to intended displacement improved prediction for 29 of 30 participants. Even after allowing a mixture of ordinary and unusually imprecise responses, amplitude-dependent scatter beat constant scatter for all 30 participants (**3.38008** versus **3.44052**). The model computes amplitude before seeing the next paddle location. This isolates a relationship already visible in the exploratory landing fits. It does not establish whether motor commands, aiming variability or another process produces the extra scatter. [Precision model and robustness tests](movement_precision/README.md)

## Interpreting the learning result

Prediction improved when the learner could fit the *shape* of observation noise as well as its scale. Two observers can expect the same overall beam variance but disagree about how often a very distant beam could occur by chance. For the observer who regards such a beam as rare, it provides stronger evidence that the hidden source has moved. As an illustration, after ten beams at the same location and with the same assumed 20° observation SD, a new beam 80° away shifted the Gaussian learner’s target by 41.6° and the thinner-tailed learner’s by 49.1°. These are model predictions.

A post-hoc check repeated the learning comparison with the successful single-component movement-precision rule. The matched Gaussian model scored **3.41627** and the selectable shape scored **3.41100**, an improvement of **0.00527** nats per response (participant-bootstrap 95% interval **0.00229 to 0.00881**). Training selected the thinner tails in 83 of 150 folds. This strengthens the learning interpretation by addressing one concrete alternative explanation. Other nonlinear updating rules could still give similar behavior. [Post-hoc design](error_tails/ROBUSTNESS_DESIGN.md) · [Detailed findings](error_tails/README.md)

The response-precision hypothesis has a precedent in motor-control research. Harris and Wolpert modeled variability in motor commands as scaling with the control signal. Here the observable predictor is the distance to the model’s intended target, so the result is a behavioral analogue of that idea. [Harris and Wolpert (1998)](https://pubmed.ncbi.nlm.nih.gov/9723616/)

## Design recorded before inspecting the new fits

The benchmark is the authors’ constant-noise Bayesian learner with their original response model, fitted to location. Each comparison changes one part of this model. The starting cues come from the exploratory tolerance-zone and landing fits on these participants.

| Hypothesis | Change to authors’ model | Discriminating comparison |
| --- | --- | --- |
| The learner treats ordinary observation errors as relatively bounded. | At equal noise variance, make the beam likelihood flatter in the middle and thinner in the tails; update the predicted rewards under the same assumption. | Test whether changing the assumed distribution of observational error predicts held-out responses with the original action model. |
| Repositioning must earn its cost. | Choose a location by maximizing expected points minus a cost per degree moved. | Compare with a fixed fractional movement toward the ideal. A payoff-dependent cost should explain more than general underreaching. |
| Precision depends on how far the estimate must be reported. | Let the standard deviation of a move grow with the distance from the current paddle to the learner’s intended target. | Compare with a mixture of precise and imprecise responses that also allows outliers. Distance is measured before seeing the response. |

The primary test for each hypothesis is its standalone modification against the authors’ continuously fitted constant-noise baseline. The original fitted setting is available at the null. Average each participant’s held-out loss across the standard five folds, then compare the 30 paired participant differences. Report two-sided paired t intervals and Holm-adjusted p-values across the three primary tests. Competing explanations and subgroup checks are secondary. Results from this data-informed search are exploratory.
