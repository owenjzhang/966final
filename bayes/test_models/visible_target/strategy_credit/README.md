# Does a successful paddle movement reinforce the strategy that produced it?

After a better-than-expected catch, the model typically assigned a higher probability to aiming the next move at the most recently seen beam. Whether the participant had produced the successful paddle placement by copying or by making a graded adjustment added little predictive information. On 44,550 held-out responses, the general feedback term gained **0.00122 nats per response** (95% CI 0.00039 to 0.00204). The additional strategy-by-feedback interaction gained **0.00032** (−0.00019 to 0.00083). Persistence of the preceding strategy by itself also had an interval spanning zero. [Frozen design](DESIGN.md)

## How feedback reaches the next response

Suppose a participant has just seen beam 7 and placed paddle 8. The model infers which strategy produced paddle 8 from its distance to beam 7 and to the predicted analog landing, accounting for each component's scatter and the possibility that the participant stayed still. When beam 8 arrives, we know whether paddle 8 caught it. The model then predicts whether the participant will aim paddle 9 at beam 8 or make a graded adjustment.

The strategy score C is the posterior probability of copying minus the posterior probability of an analog adjustment under the training-fit independent mixture. Both analog widths count toward the second probability. A clear copy scores near +1, a clear analog adjustment near −1, and a clear stay near zero. The feedback E is the observed catch indicator minus the predicted chance of catching the beam at the chosen paddle center and width. A catch that was unlikely given previous beams yields a large positive E. The first paddle of each block has C = 0.

Within the move branch, the model adds *a + bC + cE + dCE* to the training-fit log odds of copying. A positive *b* favors repetition, a positive *c* favors copying after better-than-expected catches, and a positive *d* favors the particular strategy that received better-than-expected feedback. Each simpler model omits the coefficients to its right. The observer, probability of moving, component aims, and landing scatter come from the same participant's training-fold beam model. The gate coefficients have independent zero-centered normal priors with SD 1.5. Each participant contributed five test folds of three entire blocks, 99 responses per block. All 12 training blocks were reconstructed using that fold's fitted parameters. The parent fitted exactly zero copy probability in 12 of 150 folds, which leaves all gate variants identical in those folds. [Parent model](../DESIGN.md) · [Implementation](evaluate.py)

## What improved prediction?

Each gain is the participant-average increase in held-out log density in nats per response. The intervals use the 30 paired participant differences. “Better / tied / worse” counts participants in that order, with a tolerance of 10⁻¹⁰ nats per response for ties.

| Incremental comparison | Gain | Paired 95% CI | Better / tied / worse |
|---|---:|---:|---:|
| Intercept vs independent copy mixture | −0.000004 | −0.000013 to 0.000004 | 13 / 1 / 16 |
| Persistence vs intercept | 0.000307 | −0.000182 to 0.000797 | 13 / 1 / 16 |
| General payoff added to persistence | 0.001218 | 0.000393 to 0.002043 | 19 / 1 / 10 |
| Strategy-by-payoff interaction added to both main effects | 0.000319 | −0.000192 to 0.000830 | 14 / 1 / 15 |

| Full model compared with | Gain | Paired 95% CI | Better / tied / worse |
|---|---:|---:|---:|
| Authors’ constant-noise model | 0.289739 | 0.256694 to 0.322784 | 30 / 0 / 0 |
| Archived A2 | 0.010240 | 0.005313 to 0.015167 | 22 / 0 / 8 |
| Independent copy mixture | 0.001840 | 0.000764 to 0.002917 | 19 / 1 / 10 |
| Persistence and general payoff | 0.000319 | −0.000192 to 0.000830 | 14 / 1 / 15 |

Mean held-out losses were 3.485384 for the authors’ model, 3.205885 for A2, 3.197485 for independent copying, 3.197490 for the intercept, 3.197182 for persistence, 3.195964 for persistence plus general payoff, and 3.195645 for the full model. The model with both main effects recovered about 83% of the full model’s gain over independent copying. The comparison with the authors’ model includes the earlier improvements in the move and landing model. [All participant and fold fits, scores, and paired contrasts](results.json) · [Held-out trial log densities](heldout.npz)

The no-interaction payoff slope had a median of +0.669 across participant-specific median fold fits (22 positive, 6 negative, 2 zero). The median interaction slope was −0.023 (13 positive, 15 negative, 2 zero). Thus a participant's general response to catch feedback explains the most dependable additional gain. The interaction remains compatible with a small effect in either direction. Catch probability and beam–paddle geometry covary, so a feedback effect in this observational analysis cannot identify a causal response to reward. The assignment of a previous action to a strategy also becomes uncertain when both strategies predict similar endpoints.

## Reproduction

Run `python3 -B evaluate.py` and `python3 -B verify.py` from this directory after the parent model has produced its fit files. The verifier reconstructs all four models’ 178,200 held-out log densities from their four component weights with a maximum discrepancy of 7.2 × 10⁻¹⁵ nats. It checks training likelihoods, the zero-offset parent, block resets, predictive catch probabilities, density normalization, and the gradient. In a synthetic block, switching feedback from a half-unit loss prediction error to a half-unit win raised the next copy probability by 0.245 after an unambiguous copy and lowered it by 0.245 after an unambiguous analog adjustment, with the interaction coefficient set to +1. Changing the scored action affected strategy credit starting on the following response. [Checks](checks.json) · [Verification code](verify.py)
