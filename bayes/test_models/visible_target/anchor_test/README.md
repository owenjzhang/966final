# Where does a partial adjustment start?

When the paddle and the participant’s estimated source location are on opposite sides of the new Bayesian target, the two anchoring rules make different predictions. With a paddle at 40°, a prior estimate at 80°, a new estimate at 70°, and a correction gain of 0.8, a movement starting from the paddle aims at 64°. A revision starting from the prior estimate aims at 72°. Both policies use the same newest beam to compute the same new target.

**The previous paddle placement predicted the incomplete adjustment better than the previous estimate did.** In a direct alteration to the authors’ model, allowing both anchoring policies to fit sensory noise, movement gain and landing dispersion independently gave a held-out loss of **3.37459** from the paddle versus **3.43772** from the previous Bayesian estimate. The paddle-anchored model gained **0.06313 nats per response** (paired 95% CI 0.04162 to 0.08464) and improved prediction for 27 of 30 participants. This result favors an account in which the action starts from the existing placement and closes part of its distance to the target. Motor effort, execution error and an explicit decision to stop short are all compatible with that account. The participant could still use Bayesian updating to estimate the target. [Fixed-observer design](DESIGN.md) · [Observer-profile design](PROFILE_DESIGN.md)

## Direct changes to the authors’ response

Each policy predicts the same probability of staying and places staying responses at the actual current paddle. If the participant moves, its expected location lies a fraction *g* of the way along the shortest circular arc from the chosen anchor to the current Bayesian target. There are two fitted movement widths with one shared center, one width-mixture probability and one gain in [0,2]. Gain 1 makes the target and likelihood identical across all anchors. The gain, widths and mixture probability are refitted on each participant’s training blocks. On the first response of a block, all three policies use the current paddle as their anchor.

| Observer fit and movement anchor | Held-out loss | Gain from the paddle anchor [95% CI] | Participants favoring paddle |
| --- | ---: | ---: | ---: |
| Archived observer, current paddle | 3.40937 | Reference | — |
| Archived observer, previous Bayesian estimate | 3.43972 | 0.03036 [0.01612, 0.04459] | 26/30 |
| Archived observer, previous beam | 3.43866 | 0.02929 [0.01516, 0.04342] | 27/30 |
| Refitted observer, current paddle | **3.37459** | Reference | — |
| Refitted observer, previous Bayesian estimate | 3.43772 | 0.06313 [0.04162, 0.08464] | 27/30 |

With the archived authors’ noise SD, the median gain across the 150 fits was 0.888 from the paddle, 0.968 from the previous estimate and 0.965 from the previous beam. The largest differences arose in the 11,150 held-out responses where the old paddle and previous Bayesian estimate were more than 15° apart, a criterion chosen before scoring. Within this subset the paddle gained 0.11106 [0.07424, 0.14788] over the previous estimate, giving each participant equal weight. After fitting noise separately for both policies, the gain on those same trials was 0.19675 [0.13629, 0.25722]. Training selected median sensory SDs of 5.0° and 13.5° for the paddle and prior-estimate anchors, respectively. Freely refitting observation noise increased the action-anchor advantage. The location of the target implied by the data depends on the response model used to fit it. [Participant scores and gains](participants.csv) · [Fixed-observer fits](results.json) · [Profiled-observer fits](profile_results.json)

## Check in the lower-loss model

The richer A2 extension provides an ordinary analog movement and a second movement toward a fitted fraction of the posterior displacement. We changed just the anchor of the second movement and fitted its gain anew on training blocks for each anchor. All other parameters came from its original paddle-anchored fit. The original loss was 3.19176. After gain-only refitting, the paddle anchor scored **3.19181**, versus **3.20052** for the previous estimate, a gain of **0.00871** [0.00249, 0.01492] and improvement for 19 participants. On the 15,934 trials where this model’s observer placed the previous estimate more than 15° from the current paddle, the gain was 0.01945 [0.00601, 0.03289]. The different trial count follows from this model’s different fitted observer. This check is conditional on nuisance parameters trained with a paddle anchor. The direct comparison above fits the response parameters fairly for both anchors. [Conditional design](RICH_DESIGN.md) · [Results](rich_results.json)

## Verification and scope

All group losses include all 44,550 responses from the same 30 people, in five folds of three whole held-out blocks per person. The direct comparison fixes the three archived paper settings for the gate and initial movement dispersion as supplied by the authors’ constant-noise fit; the widths and mix subsequently refit in every alternative. The observer-profile follow-up searches the archived noise SD plus 2°, 3°, 5°, 8°, 12°, 17°, 25°, 40° and 60°, using training likelihood only. Intervals are paired two-sided 95% t intervals across participants, descriptive on this previously studied dataset.

Prefix replays recovered the Bayesian targets before and after the current observation. Numerical integration confirmed normalization within 1.5 × 10⁻¹³. The direct paddle-arm held-out log densities matched the archived parent exactly, including after profiling the observer. Independent SciPy mixtures recovered all alternative scores to within 2 × 10⁻¹³ nats per response. All arms kept the stay spike on the actual paddle and the one-degree precision convention.

Run `python3 -B evaluate.py`, `python3 -B profile.py` and `python3 -B rich.py` from this directory. The scripts read the archived author-gain and scaled-posterior fits and keep their compiled libraries and temporary files in this directory’s `.work/`. Trial-level scores are in [heldout.npz](heldout.npz), [profile_heldout.npz](profile_heldout.npz) and [rich_heldout.npz](rich_heldout.npz).
