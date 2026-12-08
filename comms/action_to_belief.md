# Which parts of the action model suggest a change in belief?

The follow-up keeps the trained movement model as a common way to read out a belief. Five investigators each turn one successful action feature into a specific rule for updating or retaining information. The main test is whether that rule improves held-out prediction over an equally well-informed action policy as well as over the unchanged learner. A gain against the original paper alone combines action and belief improvements and cannot answer this question.

| Action feature | Proposed change in what is stored | Investigator thread |
|---|---|---|
| Moving responses vary in precision | Use the last action as a memory cue, with greater weight when it was likely to be precise | [Precision-weighted reconstruction](precision_reconstruction.md) |
| Movement patterns persist over several trials | A response state inferred before the next beam determines how strongly the learner encodes that beam | [State-dependent evidence encoding](mode_encoding.md) |
| Two candidate endpoints help predict a movement | Commit to a possible aim and use that hypothesis as the prior for future evidence | [Commitment to a sampled aim](sampled_belief.md) |
| A miss can follow an imprecise landing | When updating, distinguish evidence of source change from probable movement error | [Attribution of a miss](error_attribution.md) |
| Corrections vary inside and beyond the chosen edge | Preserve the probability that the source lies in the covered region but lose some precision about its location within that region | [Decision-dependent compression](decision_compression.md) |

Each investigator records one primary comparison before scoring. The lead will report all five, with a separate Holm adjustment. Designs and nuisance fits use an already explored dataset. A positive claim specific to stored beliefs should survive the direct downstream-action rival, show an effect on later trials where the predictions actually separate, and retain lower loss than the unchanged belief with the same action decoder. The frozen timing of the predictors matters: the inferred precision of a prior landing must be available before the beam whose encoding it changes. Any matched motor model may itself persist across trials. Project figures and model scores stay local. Opus was consulted separately about generic model-identification questions.

Two follow-ups are reported separately. The first asks whether the two fitted movement rules read from different evidence histories and whether a temporarily inactive rule stops updating. The second returns to the authors’ original one-width response with all motor settings frozen to quantify the most direct belief-only modification: starting the Bayesian update at the preceding paddle. These comparisons were added after the initial round. [Competing memories](competing_memories.md) · [Paddle-recentered prior](own_action.md)
