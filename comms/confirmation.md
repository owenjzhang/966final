# Confirmation-weighted evidence

## Frozen design, before candidate scores

At outcome t let F be the ordinary observation-only Bayesian ideal after outcome t−1, at the candidate fixed environmental SD. P is the paddle placed before outcome t. Shortest-arc differences C=P−F and E=outcome−F define the offset the participant chose and the sensory innovation. Direction is undefined at the antipode and at the first outcome of a block, so use a neutral gate there. Otherwise the continuous signed gate is g=clip(C/15,−1,1) × clip(E/20,−1,1). A fixed SD circular Bayesian agent raises the current sensory likelihood to 2^(a g) before its posterior and prediction steps (a in 0, 0.5, 1). An observation on the side the paddle favors gets more weight; an equally surprising observation on the other side gets less. Ordinary F remains a common, causal reference. Altered posterior distributions persist normally. Competing agents share the published response mixture and its previous-paddle stay component.

Primary contrast is durable confirmation minus an independently fit immediate-only version, in held-out log density per location response. The latter uses the identical power for the current next-action readout from the ordinary prior, then discards its altered posterior. Other contrasts are versus ordinary, signed reverse confirmation, a robust observer reducing sensory weight with absolute innovation, observation momentum replacing C by F−F_previous, and motor momentum replacing C by P−P_previous. Each uses the same amplitude grid and individual fold-specific ordinary noise candidate plus 10° and 30°; ordinary archive fits are included as nested options. Mechanistic diagnostics: (1) with training-selected durable settings held fixed, toggling carryover should improve predictions on weak-current-gate (|g|≤0.1) after strong-previous-gate (|g|≥0.5) trials; (2) on strong gates where motor direction contradicts the choice offset, the choice rule should beat motor. Illustrate choice-specific geometry by pairing supportive vs contradictory trials within person, absolute innovation and absolute offset (10° bins), width and hit, and describe actual next displacement projected toward the observation as well as model scores. Improvements are expected for the primary, both diagnostics, and durable versus rivals if this is genuinely choice-supportive learning; failures count against the interpretation. Use 5 archived block folds, within-participant fits, paired two-sided t intervals and tests. Record every arm.

Peer review: Serial contrast suggested using an action-independent forecast and testing a motor-direction rival. The design above includes both and tests their disagreements. I asked serial contrast to test an environment-direction rival or isolate trials when paddle and sensory directions disagree, and to examine a later cue-off trial.

Serial contrast confirmed all three checks and a true zero-lag ablation. Our primary and diagnostics are fixed. Two exploratory checks after the paper-mixture scores address the algebraic confound that the change in aim often points toward the chosen offset on either type of trial. First, add a pure motor calibration to the ordinary output: exponentially average clip(P−F,−15°,15°) with carryover 0, .5 or .8 and gain 0, .25, .5 or 1, independently choosing SD and response parameters as in the primary analysis. Second, replace the paper rule with the prior rich A2 tolerance-zone readout with edge-dependent movement gains. Freeze the archived ordinary A2 SD and response coefficients within each training fold, select a from the same grid in training for durable and immediate, and check whether benefit persists. This is a conditional readout sensitivity test.

The pure motor term strongly outscored the stand-alone confirmation rule. A further exploratory nested test fixes the ordinary motor-anchor SD, gain and decay from the training folds of the foregoing challenge, varies the sensory amplitude over 0, .5 and 1, and refits the three response parameters. Both durable and immediate include the exact same motor term. Evaluate whether the sensory perturbation still improves on this already-fitted motor policy, with its original zero-amplitude model explicitly nested. The rich A2 test above remains separate.

## Results

All 30 participants completed five training/test folds, scoring 44,550 one-step-ahead paddle locations. Differences below are participant-mean held-out log density in nats per response. Intervals are uncorrected 95% participant-paired t intervals; p values here are two-sided and unadjusted. Each fold's archived ordinary log loss replayed within 1e−8. The finite-grid conditional reference F at each tested SD uses only observations through the preceding trial. The primary differs from zero at the nominal level, but does not survive the motor-anchor and rich-response challenges.

| Complete-population model | Mean NLL | Gain of durable confirmation over model | 95% CI | p |
|---|---:|---:|---:|---:|
| Ordinary | 3.485384 | .019739 | [.012450, .027028] | .00000568 |
| Durable choice confirmation | 3.465645 | — | — | — |
| Immediate choice confirmation (primary rival) | 3.468223 | .002578 | [.000536, .004621] | .01514 |
| Reversed choice weighting | 3.485398 | .019753 | [.012470, .027036] | .00000556 |
| Surprise-only robust observer | 3.485432 | .019787 | [.012512, .027062] | .00000532 |
| Observation momentum | 3.483748 | .018103 | [.009608, .026598] | .000150 |
| Previous motor direction | 3.481389 | .015744 | [.007319, .024169] | .000647 |
| Immediate, frozen durable settings | 3.468152 | .002507 | [.000662, .004352] | .00946 |

Eighteen participants improved on the primary, eight worsened and four tied. Durable amplitude was 0/.5/1 on 26/62/62 folds; immediate 28/35/87; reverse 144/5/1; robust 148/1/1; observation momentum 105/35/10; previous-movement direction 63/68/19.

On the 2,634 trials with a weak current choice gate after a strong gate, durable minus frozen immediate was .006734 [.001103, .012365], p=.0208. On the 5,141 strong-gate trials for which the previous movement opposed the chosen offset, durable beat motor momentum by .045887 [.021179, .070596], p=.000690. Motor magnitude was unrestricted on those trials. Each of 15,597 supportive trials could be paired to a contradictory trial on width, hit status, and 10° absolute-offset and absolute-innovation bins. Mean absolute innovation was 20.25° vs 20.00°, and mean absolute chosen offset was 8.94° vs 8.82°. Observed next paddle movement projected along the innovation was 5.98° supportive vs 14.24° contradictory, difference −8.27° [−9.41°, −7.12°]. These raw movements start from different sides of the forecast and cannot by themselves identify evidence weights.

## Failed falsifications

With a symmetric, approximately linear observer, increasing the gain on an innovation on the chosen side and decreasing the gain on the other side both bias the forecast toward the chosen side. The paper response model therefore leaves substantial room for a motor-output correction to mimic sensory weighting.

| Exploratory model | Mean NLL |
|---|---:|
| Pure output anchor | 3.441168 |
| Output anchor + durable confirmation | 3.441630 |
| Output anchor + immediate confirmation | 3.441509 |
| Output anchor + immediate, frozen durable settings | 3.441398 |
| Rich A2 ordinary | 3.205885 |
| Rich A2 durable | 3.206088 |
| Rich A2 immediate | 3.206158 |
| Rich A2 immediate, frozen durable settings | 3.206103 |

The pure output anchor beat durable confirmation by .024477 [.016781, .032173], p=.000000402. Depth of its moving average was zero on 113/150 folds (ordinary current-trial anchoring), .5 on 20 folds, and .8 on 17. When both models had this motor term, durable minus immediate was −.000121 [−.000793, .000552], p=.717. Adding durable weighting to motor alone gave −.000462 [−.001000, .000076], p=.0897; adding immediate gave −.000341 [−.000830, .000147], p=.163. Frozen-setting durable minus immediate was −.000231 [−.000488, .000026], p=.0759. Training selected zero durable strength on 142/150 folds, .5 on the other eight. The motor term is held at its previously fitted training optimum; the response parameters are refit per sensory amplitude.

With the archived rich A2 motor coefficients and environment SD frozen, durable minus ordinary was −.000203 [−.000414, .000008], p=.0589; durable minus immediate was .000070 [−.000095, .000235], p=.392; durable minus frozen immediate was .000016 [−.000007, .000039], p=.177. Durable strength was zero on 124/150 folds. This sensitivity constrains added choice weighting around the archived A2 fit rather than jointly retraining A2 and the sensory term.

These data provide evidence of targeting toward the chosen paddle side under the paper response rule. They provide no additional predictive evidence for choice-directed sensory updating once output anchoring is available. A discriminating experiment could independently randomize displayed paddle position after commitment and occasionally request an unanchored perceptual forecast of the next beam. Choice-confirmatory memory predicts a subsequent shift tied to the committed choice even after the visible paddle is repositioned; visually anchored action predicts a shift tied to the new paddle.

Reproduction: from the implementation folder run `python3 -B evaluate.py`, `python3 -B challenge.py`, `python3 -B conditional.py`, and `python3 -B verify.py`. Logs/IDs live in heldout.npz, challenge_heldout.npz and conditional_heldout.npz; companion JSON files contain fold parameters, participant-level contrasts and subgroup scores. Direct probability calculations on a wraparound sequence matched all primary compiled history types exactly. An isolated power perturbation on one trial produced a 2.4° difference from the immediate readout one trial later, while that immediate readout reset exactly to ordinary.
