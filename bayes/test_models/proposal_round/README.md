# Reward, surprise, or the size of the correction?

Owen’s proposal asks whether two nearly identical observations produce different updates when one earns a catch and the other a loss. Ten investigators tested competing explanations against the authors’ constant-noise Bayesian learner. The clearest finding concerns how an estimate is turned into the next action. **Knowing how far the last action fell short of success helped predict the next movement, even after accounting for the Bayesian estimate of where to aim.** Evidence that the payoff changed the belief carried into subsequent trials was considerably weaker. [Original proposal](../../../proposal/proposal.tex) · [Round design](design.md)

## A hypothesis for the paper

When feedback reveals a direction and magnitude of failure, people combine two pieces of information in choosing their next action: where they currently expect success, and how far they would have had to move to succeed last time. A beam 2° beyond the edge and a beam 20° beyond it both cost 10 points. The latter identifies a much larger correction. Conversely, two beams just either side of the edge have very different payoffs but nearly the same required correction.

The model keeps the authors’ Bayesian learner and their probability of staying. Conditional on moving, it aims a fitted fraction of the way toward the Bayesian target, plus a fitted fraction of the signed distance the last beam landed beyond the edge. A caught beam contributes zero to this second term. The median training fit used 0.63 of the Bayesian displacement and 0.36 of the additional corrective distance. The near and far misses in the example therefore contribute about 0.7° and 7.2° through this term, before adding the movement toward the Bayesian target.

| Comparison of intended movements | Held-out loss | Gain from using the last beam’s distance beyond the chosen edge |
| --- | ---: | ---: |
| Authors’ original model | 3.48538 | 0.07237 [0.05121, 0.09353] |
| A fitted fraction of the way to the Bayesian target | 3.44345 | 0.03044 [0.01681, 0.04406] |
| Extra correction of constant size after a miss | 3.44000 | 0.02699 [0.01325, 0.04072] |
| Correction beyond a fixed edge estimated from training widths | 3.42762 | 0.01460 [0.00729, 0.02191] |
| Correction beyond the edge of the paddle actually chosen | **3.41302** | Reference |

Two post-hoc challenges sharpen that interpretation. A rival could weight both the beam and the Bayesian estimate differently for narrow and wide paddles, using four coefficients, but lacked a correction for *how far* the beam exceeded the current edge. It scored **3.43166**, a loss of **0.01864** (95% CI 0.00831 to 0.02897) relative to the proposed model. When movement scatter also increased with intended distance, the chosen-edge model scored **3.34378** against **3.35469** for a fixed edge. A smooth bend around the chosen edge scored **3.34388**. This evidence favors an adjustment graded by the task’s tolerance. The exact shape of the bend remains unresolved. Seeing the beam cross the edge and receiving a point loss occur together, so the model cannot identify a causal effect of money or subjective regret. [Detailed comparisons](regret_policy/README.md)

## Does the correction change learning?

A post-hoc test applied the tolerance rule to the observation entering the Bayesian computation. Both versions compressed the component of beam error inside the paddle and preserved the excess. One also saved the compressed observation in its belief. The other used it to choose the next action and saved the actual beam angle for future predictions. The models had the same number of fitted parameters, each fitted independently.

| What the model carries into the next trial | Held-out loss |
| --- | ---: |
| Actual beam angle, with compression only for the current aim | 3.42222 |
| Compressed observation | 3.41992 |

Durable encoding gained **0.00230** over the current-action version (95% CI −0.00279 to 0.00739). Both improved on the original by more than 0.06. The improvement specific to storing the altered observation was small and uncertain. A narrower diagnostic showed some carryover after catches followed by a stay; conditioning on a participant’s own choice can also select persistent action behavior. This follow-up was motivated by the repair model’s results, and is separate from the ten primary tests. [Temporal comparison](boundary_encoding/tolerance_followup/README.md)

The test closest to the proposal’s original example also changed the probability of moving smoothly as the beam approached the edge. Adding a discrete catch-versus-miss jump to the smooth model gained **0.00064** (95% CI −0.00032 to 0.00160). Within the prespecified band around the edge, the gain was **0.00426** across 3,376 responses (95% CI −0.00236 to 0.01087). The fitted discontinuity may be nonzero, but crossing the payoff boundary had little established *incremental predictive value* once geometry and recent movements were known. [Near-edge comparison](local_edge_policy/README.md)

## All ten models

Positive gains mean lower held-out loss. The published codebase’s continuously fitted constant-noise location benchmark is **3.48538**. Each model scored the same 44,550 responses from the same 30 participants. The final column reports improvement over the named rival, which addresses a different scientific question in each row.

| Proposed mechanism | Loss | Gain over authors | Rival | Gain over rival |
| --- | ---: | ---: | --- | ---: |
| [Switch between maintaining and actively tracking](policy_switch/README.md) | 3.36976 | 0.11562 | Persistent modes without the loss term | 0.00326 |
| [Explore more after a loss](explore_after_loss/README.md) | 3.38246 | 0.10292 | Same amplitude-dependent scatter without the loss term | −0.00238 |
| [Correct the shortfall in the last action](regret_policy/README.md) | 3.41302 | 0.07237 | Same correction beyond a fixed edge | 0.01460 |
| [Revise discretely after crossing the edge](local_edge_policy/README.md) | 3.42822 | 0.05716 | Continuous geometry and recent movement | 0.00064 |
| [Assign blame to width or location](credit_assignment/README.md) | 3.43547 | 0.04991 | Smooth approximation to the counterfactual boundary | 0.00000 |
| [Reset the source estimate after failure](failure_reset/README.md) | 3.48122 | 0.00416 | Reset based on angular error | 0.00054 |
| [Reinforce recently rewarding locations](reward_trace/README.md) | 3.48308 | 0.00231 | Attraction to past locations without reward | −0.01390 |
| [Discount evidence after withholding movement](stay_memory/README.md) | 3.48519 | 0.00019 | Action-independent retention | 0.00040 |
| [Distort near-edge evidence in memory](boundary_encoding/README.md) | 3.48534 | 0.00005 | Same distortion only for the immediate aim | 0.00006 |
| [Accumulate signed evidence until revision](evidence_threshold/README.md) | 3.48590 | −0.00052 | Latest beam and time since the last movement | −0.01411 |

Five models improved substantially against the original and survived correction for the ten baseline comparisons. Their matched rivals tell a different story. For example, making a loss trigger policy switching gained only 0.00326 beyond a model already allowed to persist in either policy; the individual 95% interval is 0.00005 to 0.00646, with 15 participants improving and 15 worsening. Omitting just the preceding loss tag at frozen parameters slightly improved prediction on catches after losses. Of the ten rival comparisons shown, the corrective-distance model was the only positive gain surviving a separate ten-comparison Holm adjustment (adjusted p = .00254). Two proposals, reward-weighted location traces and signed evidence accumulation, performed significantly worse than their rivals. This second family is a synthesis of the documented rival tests; individual reports also show other controls.

![Score gains against the authors’ model and each mechanism-specific rival](comparison.png)

## Scope and reproduction

All fits use the project’s five block folds, 12 training and three test blocks per participant per fold, and normalized next-location log density per degree. The original concentration for staying in place is retained. Alternative parameters and sensory-noise search grids vary by model and are documented in each report. The held-out blocks belong to participants whose behavior had already informed the hypothesis search. The group intervals and tests use participants as the independent unit; they do not establish generalization to a new experiment.

One Astra High agent owned each model. Investigators worked in five pairs and challenged the interpretation of their partner’s mechanism. The design files record the contrasts frozen before inspecting those model scores. The ten archived nulls reproduce the original loss participant by participant. To rebuild the summary, run `python3 -B compare.py` followed by `python3 -B plot_comparison.py` in this directory. The scripts use the saved per-trial predictions. Each model report gives its fitting and verification commands. [Paired effects, intervals and adjusted p-values](comparison.csv)
