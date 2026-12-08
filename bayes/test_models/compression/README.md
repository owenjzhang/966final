# Compressing a caught beam to the paddle interval

The learner represents the source mean at each whole degree on the circle. Its source drifts with SD 15° per trial, and its assumed beam noise SD is fitted on the same nine values as the existing A2 hidden-belief control. Each block starts with a uniform distribution. Each update predicts the next source distribution, then uses the core's reward-maximizing location at 0.1° resolution.

## Held-out result

Allowing catch compression changed mean held-out log loss from **3.205885** with exact encoding to **3.205831**. The difference was −0.000054 nats per response (paired SEM 0.000417) across 30 participants. Three participants improved, two worsened, and 25 tied. All 30 exact-control scores matched the existing A2 results.

The training fits selected exact retention in 132 of 150 folds and weight .75 in the other 18, spread across five people. No fold chose .50, .25, or zero. These data give little support for pooled catch compression on the fitted grid. The 0.004299 advantage over the existing tolerance-zone rule (paired SEM 0.001194) was already present to nearly the same degree in the exact-observation control.

## Memory update

The exact-memory branch retains the beam location. The coarse branch retains its signed distance past the nearest paddle edge. For a miss, the paddle center, its width, and the signed overshoot recover the beam exactly. For a catch, the second code is zero for every beam within the same paddle.

The exact branch multiplies the current prior over source means by the beam likelihood evaluated at the observed location. The coarse branch multiplies the same prior by the probability of a beam anywhere within the current paddle. That probability is the integral of the project's circular-distance Gaussian density over the paddle arc, including any portion across 0°.

On a catch, normalize the two posteriors independently. The distribution carried forward is the weighted sum of the exact posterior (weight *q*) and the interval posterior (weight *1 − q*). On a miss, both branches yield the exact posterior. We fit *q* on a grid of 1, .75, .50, .25, and 0. At 1 the model reduces to A2.

This is a single-belief model of uncertain encoding. The learner chooses an action from its pooled posterior on every trial. A person who samples one representation each trial and acts on that single realized memory history would generate a different response distribution. Compression applies to the learner. The response gate and the recent-update-fraction term can use the actual preceding beam, as they do in the original A2.

## Fits and outputs

Both models use the original five move-gate columns, the three A2 aim terms calculated from the learner's ideal location minus the current paddle center, minimum-move execution, and the distance-dependent two-width von Mises scatter. The 13 response parameters use `core.rule.fit` with its existing penalty, bounds, and four starts. Both models search beam noise SDs of 2, 3, 5, 8, 12, 17, 25, 40, and 60 degrees. Exact retention has 14 fitted quantities and free retention has 15. Every one of the nine exact-control candidates also competes for the full model with identical fitted nuisance parameters.

Per participant and fold, fit all 45 pairs of noise and retention on 12 training blocks and compare their penalized training log likelihood. Score the three test blocks at the winning pair and its training-fitted response parameters. All five folds hold out blocks *f*, *f* + 5, and *f* + 10 with zero-based indices. Only next paddle locations contribute to the score. Paired differences are per-participant differences in mean held-out negative log density, in nats per response. Each participant has 1,485 responses.

Run from this folder using `python3 -B evaluate.py --workers 3`. `results.json` gives participant and fold scores, selected settings, and fitted response parameters. `heldout.npz` saves log densities for each arm in participant, block, response order. The `subjects` array records IDs. The evaluator keeps data and compiler caches in the ignored `.work/` directory.

## Numerical checks

`python3 -B evaluate.py --check-only` checks the exact endpoint against the core at every candidate SD, invariance to the position of a caught beam under full compression, reconstruction on an all-miss sequence, and rotation around the circle. `python3 -B check.py` independently integrates the catch likelihood by 100-point quadrature, propagates a dense circular transition matrix, and evaluates rewards exhaustively at every location and width. It checks 1,050 predictions from two observed blocks at SDs 8°, 17°, and 60° and five retention weights, with a 0.1° tolerance.
