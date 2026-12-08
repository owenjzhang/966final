# Reconstructing source location from the precision of one’s own movement

**An unexpectedly long or short movement could tell a participant that their private source estimate was farther from, or closer to, the old paddle than they remember.** We tested whether participants give more weight to that clue after a precisely executed movement. The primary comparison gave both models the same immediate correction and asked whether retaining that correction for later beams improved prediction. The gain was **0.000145 nats per response**, with a participant-paired 95% interval of **[−0.000117, +0.000407]**. A persistent motor bias reproduced the fitted belief correction to within 0.024° on average.

## Deriving the cue from the action model

The starting observer and decoder are the [persistent scaled-posterior action model](../../visible_target/persistent_gain/anchor/README.md). It predicts near-stays, narrow and wide landings around an ordinary movement target, and landings around a second response directed toward the Bayesian estimate. Its moving probability depends on its current state. Its ordinary movement already accounts for the paddle edge, recent adjustment size, minimum executed move and distance-dependent noise.

After a landing, the model assigns each component j a responsibility p_j given the observed displacement y and the prior probability of each action state on that trial. For a movement component centered on μ_j, the signed surprise is the shortest angle from μ_j to y. A participant who routinely moves 20° toward a target 30° away incurs zero residual when they make that expected 20° move. A 25° movement supplies a +5° clue in the same direction. The mixture handles ambiguity about which movement was planned.

The cue is the sum of these signed residuals, weighted by p_j and by κ_j/(κ_j + √(κ_narrow κ_wide)), where κ is the component’s fitted von Mises concentration. This gives a more precise component more influence. A probable stay contributes proportionally less, and the stay component contributes exactly zero. A narrow-component posterior is an inferred reliability proxy. The participant’s knowledge of their own intention or sensory uncertainty was never independently recorded.

Index the landing on P_t before beam X_t is observed. We rotate the entire prior by β times the available cue, then run the ordinary circular Bayesian beam update, 15° drift step and reward-maximizing target computation. The durable model carries this modified distribution into subsequent beams. The current-only model computes the same target from the unmodified beam-history prior for this report and retains the beam-only distribution for the next report. All models use the same causal state probabilities computed by the fitted parent action model. The original filtered state, cue and gate remain common even when candidate current aims diverge.

In every arm the current readout can shift by a separate signed coefficient m times the cue. This lets the action benefit from the cue without changing an underlying belief. The ordinary and secondary movements read the resulting target through their own trained movement functions. All arms use the exact parent’s first-response policy with a uniform prior and zero cue. Widths, state transitions, gate parameters, movement geometry and component gains came from earlier fits to this participant’s twelve training blocks. This is a conditional test of extending an already trained decoder.

## Scores

Five participant-specific folds each held out three of fifteen complete blocks. All 30 participants contributed 1,485 forecasts each. Both β and m were selected on training blocks. The same observation SD candidates were available to all fitted arms, namely the archived training-fold SD and 8°, 17° and 30°. Zero β, zero m and the archived SD reproduce the full parent. Lower loss and positive gains favor the named extension.

| Model | Held-out loss | Gain over exact parent | Paired 95% interval |
|---|---:|---:|---:|
| Exact parent | 3.187947 | — | — |
| Strong current action, direct residual permitted | 3.187925 | +0.000021 | [−0.001033, +0.001075] |
| Precision-weighted current target | 3.188010 | −0.000063 | [−0.001091, +0.000965] |
| Precision-weighted durable belief | 3.187865 | +0.000082 | [−0.001013, +0.001178] |
| Flat-weighted durable belief | 3.187902 | +0.000045 | [−0.000949, +0.001038] |
| Reverse-precision durable belief | 3.187797 | +0.000149 | [−0.001101, +0.001400] |
| Persistent motor bias, exploratory | 3.187723 | +0.000224 | See matched comparison below |

The primary durable-over-current gain was +0.000145 [−0.000117, +0.000407], p = .267, with a positive difference for 21 of 30 participants. Durable precision gained +0.000061 [−0.000434, +0.000556] over strong current action, +0.000038 [−0.000563, +0.000639] over uniform movement-component weights, and −0.000067 [−0.000674, +0.000539] over reversed precision weights. Precision-weighted current targeting gained −0.000084 [−0.000455, +0.000286] over direct current action. The directional prediction favoring precise movements received little support.

## How much signal survived?

The median absolute precision-weighted cue was 1.58°, with the 90th and 99th percentiles at 9.35° and 27.36°. The durable model selected positive β on 105 of 150 training folds, including its upper bound of 2 on 49 folds. Its direct-action coefficient was zero on 102 folds. All families retained their parent observer SD in all 150 folds, ranging from 2° to 12°, with a median of 5°. These observers give new beams considerable weight.

A controlled +10° pulse in the precision-weighted cue changed fitted durable targets by +0.805° on the first report, +0.105° one beam later and +0.018° two beams later, with all subsequent inputs fixed. A −10° pulse produced −0.805°, −0.104° and −0.017°. The matched current-only pulse produced +0.806°, 0° and 0°. These are model predictions under a perturbation of the inferred cue. The experiment did not impose that perturbation.

On the actual histories, durable and current-only targets computed at the same durable parameters differed by **0.046° on average**, 0.019° at the median, and more than 1° on only **133 of 44,550** responses. On those 133 responses from ten participants the fitted durable model lost 0.0316 nats [−0.0545, −0.0086]. This small disagreement subset was exploratory. Among likely moves with above-median inferred conditional precision the gain was −0.00018 [−0.00127, +0.00092], and below the median it was +0.00030 [−0.00065, +0.00125]. The preceding landing therefore supplies a computable signed cue, but these data place weak constraints on the magnitude of any private update.

## A lasting movement bias makes the same predictions

An equally parameterized alternative retains the ordinary beam-only belief. It allows an unexecuted movement bias h to persist, updating it as h_t = (1 − K_t)(h_{t−1} + β c_t) and adding h_t to the current response target. Here c_t is the identical precision-weighted signed residual and K_t is the Gaussian gain for the same drift and observation SD, starting with a diffuse prior. In a linear Gaussian filter, this formula follows exactly by subtracting the ordinary belief from the belief updated with a shifted prior. Thus a lasting motor offset can duplicate the prediction of a lasting belief update. The circular reward calculation allows empirical differences.

The durable model gained **−0.000142 [−0.000468, +0.000184]** over this motor model, p = .381. At the same parameters their target inputs differed by 0.024° on average and by more than 1° on one recorded response. A positive result on the simpler comparison with immediate-only use would therefore require additional evidence to locate the effect in belief.

Forcing wider sensory SDs raised the potential influence of old actions. We allowed a common new target scale to compensate for the altered observer in each model. At 17° and 30°, durable over current-only gained +0.00373 [0.00136, 0.00609] and +0.00560 [0.00114, 0.01006]. The matched targets then differed by 1.05° and 1.62° on average. Yet the absolute durable losses worsened to 3.24754 and 3.53438. The persistent motor model scored 3.24754 and 3.53409. Durable-over-motor gains were +0.000001 [−0.000462, +0.000464] and −0.000297 [−0.001262, +0.000668]. Widening the SD makes a previous signed correction easier to see in later reports while leaving an action explanation available.

An experiment could independently vary the reliability of the executed movement, hold the intervening beam constant and collect a fresh source-location report on a different response device. Measuring that report before another paddle movement would provide leverage on both the direction and persistence of a private update.

## Reproduction and checks

Run the following commands from this folder. Per-trial arrays use axes participant, original block and within-block forecast. Original trained state/decoder parameters, fold selections and interval estimates are available locally. The main results file contains the candidate settings selected on each fold, along with the twelve-block training log likelihood and three-block held-out mean.

```sh
python3 -B fit.py --workers 3
python3 -B motor.py
python3 -B wider.py
python3 -B verify.py
python3 -B check_rivals.py
```

[Primary fits and paired subject contrasts](results.json) · [Primary per-trial log densities, targets and cue strengths](heldout.npz) · [Timing, impulse and numerical checks](checks.json) · [Motor-bias results](motor_results.json) · [Wider-observer results](wider_results.json) · [Rival score verification](rival_checks.json)

The exact parent replay agreed within 4.9 × 10⁻¹⁴ nats per trial. A direct circular probability calculation agreed with both custom filters within 5.7 × 10⁻¹⁴ degrees. Independent von Mises calculations recovered the main per-trial log densities within 1.8 × 10⁻¹³ nats. Changing one completed landing altered its cue only at the next opportunity, leaving earlier weights, targets and other blocks untouched.
