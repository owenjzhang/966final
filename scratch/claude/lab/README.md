# lab: a harness for testing modelling ideas outside the engine

This folder scores exploratory ideas the same way `bayes/results.md` scores models, without touching `bayes/core/`. It is for testing only: plain Python, slower than the engine, and nothing in `bayes/` depends on it.

Everything here lives in `966/final/scratch/claude/lab/`. The other folders in `scratch/claude/` belong to a separate piece of work (a data overview) and are not used.

## What is here

| File | What it gives you |
| :-- | :-- |
| `protocol.py` | The data, the folds, the saved baselines, and the one way of reporting a result (`row`, `compare`, `save_result`). |
| `fit.py` | The response-likelihood fitter. You describe the chance of moving, where a move is aimed, and optionally a learner; it fits per participant and fold and scores the held-out blocks. |
| `exact.py` | Exact per-trial quantities from the engine's learner (surprise, expected points, reward prediction error, ideal location), cached for the fixed `constant_noise` learner. |
| `gauss.py` | A fast bell-curve version of the constant-noise learner, for rules the engine cannot express (evidence or confidence that depends on the learner's own surprise or expected reward). |
| `baselines.py` | Builds the saved baselines (`python3 -m lab.baselines`). |
| `verify.py` | Checks the harness against numbers we already have (`python3 -m lab.verify`); its last output is in `cache/verify_output.txt`. |
| `ideas/example.py` | Four worked examples to copy from. |
| `cache/` | Saved arrays. `results/` is where `protocol.save_result` writes. |

Run things from `scratch/claude`, for example `python3 -m lab.ideas.example --quick`. In a script:

```python
import sys; sys.path.insert(0, "/Users/owenjz/Workspace/Docs/966/final/scratch/claude")
import numpy as np
from lab import protocol, fit, gauss, exact
```

## The protocol

Identical to `bayes/results.md`: 30 participants, 15 blocks of 100 trials, 5 folds over blocks (fold *f* holds out blocks *f*, *f*+5, *f*+10). Parameters are fitted per participant by maximum likelihood on the 12 training blocks. The score is the mean negative log density of the participant's next paddle location on the 3 held-out blocks, in nats per degree: 99 responses per block, 1,485 per participant.

## Baselines to compare with

`protocol.baselines()` returns per-participant held-out losses by name.

| Name | What it is | Loss |
| :-- | :-- | :-: |
| `paper` | The paper's move formula (this is `constant_noise`), refitted here | 3.4854 |
| `outcome` | `response_by_outcome`'s formula, refitted here | 3.4678 |
| `position` | The current best formula (`response_by_position`), refitted here | 3.4295 |
| `paper_refit` | `paper` with the noise SD fitted too, through the bell-curve learner | 3.4853 |
| `position_refit` | `position` with the noise SD fitted too | 3.4294 |
| `engine:<model>` | The engine's own result for every model folder | |

The first three keep the learner at `constant_noise`'s fitted noise SD. Compare an idea with these, not with the engine's numbers, so both sides are fitted the same way. (They agree with the engine to within 0.001 per participant; see "How well it is verified".) A model that has its own learner refits the noise SD, so compare it with a `_refit` baseline.

The current best formula for the chance of moving, `position`, is: after a caught beam, log odds = floor + slope × *r* + (a weight if the paddle moved on the previous response), with *r* the error as a fraction of half the paddle's width; after a missed beam, one constant.

`protocol.row(name, losses, n_params)` prints a result against `paper` and `position` in one fixed format. `protocol.save_result(label, losses, n_params, description)` stores it in `results/<label>.json` so a results file can be assembled later.

## How a model is described

After each trial the participant either moves the paddle, which then lands around a target with scatter `move_sd_deg`, or leaves it within about a degree of where it was. A model chooses up to three things, and `fit.compose` puts them together:

| Part | What it decides | Ready-made |
| :-- | :-- | :-- |
| `move` | the chance of moving | `fit.paper_move()`, `fit.outcome_move()`, `fit.position_move(extra_columns, extra_names)`, `fit.columns_move(columns, names)` |
| `target` | where a move is aimed (default: the learner's ideal location) | write a `fit.Part` |
| `learner` | replaces the fixed learner with one whose parameters are fitted | `fit.gauss_learner(names, bounds, starts, rule)` |

`move_sd_deg` is always fitted as well. Anything that does not fit this shape (for example predicting the next paddle *width*) can be written directly as a `fit.Model` with its own `loglik(theta, feat)`; the fitting and scoring still apply.

Each function receives `feat`, a dict of arrays for one participant under one fold's learner. Every array is `[block, 99]`, one entry per scored response (the response made after trial *t*), except keys ending in `_T`, which are `[block, 100]`, one entry per trial. `fit.features.__doc__` lists them: `beam`, `prev`, `nxt`, `e`, `r`, `caught`, `received`, `moved_last_time`, `width`, `next_width`, `ideal`, `surprise`, `expected_points`, `rpe`, `z`, and so on.

## How to test an idea: four patterns

These are the four functions in `ideas/example.py`. Each builds on the current best move formula and starts from its saved fit.

**1. A new column for the chance of moving, from the data alone.**

```python
BASE = fit.baseline_result("position")
move = fit.position_move(lambda ft: [ft["received"] / 10], ["points"])
model = fit.compose(move)
res = fit.fit(model, warm=fit.warm_from(BASE, model))
protocol.row("+ points received", res.loss, model.n_params)
```

**2. A column that comes from the learner** (the fixed `constant_noise` learner, exact):

```python
move = fit.position_move(lambda ft: [ft["surprise"] - 5.0], ["surprise"])
```

**3. A different landing point.** A move aimed between the ideal location and the beam, with a weight that depends on surprise:

```python
def aim(th, ft):
    w = 1 / (1 + np.exp(-(th[0] + th[1] * (ft["surprise"] - 5.0))))
    return ft["ideal"] + w * protocol.circ_diff(ft["beam"], ft["ideal"])
target = fit.Part(["mix_const", "mix_surprise"], [(-12, 12), (-5, 5)], [[-6.0, 0.0]], aim)
model = fit.compose(fit.position_move(), target=target)
res = fit.fit(model, warm=fit.warm_from(BASE, model))
```

**4. A rule inside the learner.** Evidence scaled by the reward prediction error, with the noise SD refitted. Start from, and compare with, the base whose noise SD is also refitted:

```python
BASE_REFIT = fit.baseline_result("position_refit")
learner = fit.gauss_learner(
    ["log_noise_sd", "k_rpe"], [fit.LOG_NOISE_SD_BOUNDS, (-3.0, 3.0)], [[np.log(17.0), 0.0]],
    lambda th, ft: dict(noise_sd=np.exp(th[0]), evidence_terms={"rpe10": th[1]}))
model = fit.compose(fit.position_move(), learner=learner)
res = fit.fit(model, warm=fit.warm_from(BASE_REFIT, model), only_warm=True)
protocol.row("evidence scaled by reward surprise", res.loss, model.n_params, against=("paper", "position_refit"))
```

In a learner rule, the log of the evidence multiplier (or of the confidence power) is a data-only array (`log_evidence`, `log_power`, shape `[block, 100]`, for example `np.where(ft["caught_T"] > 0, 0.0, th[1])`) plus a weighted sum of the learner's own quantities on that trial (`evidence_terms`, `power_terms`). `gauss.TERMS` lists those quantities and their units: reward prediction error in tens of points, its positive and negative parts, surprise, and so on. A rule of any other shape can use the slower `gauss.run` with Python functions (`fit.gauss_learner(..., fast=False)`).

## Three ways to get a learner, and when to use each

| Need | Use | Exact? |
| :-- | :-- | :-- |
| The plain `constant_noise` learner's quantities as columns | `feat` as given (from `exact.cached()`) | Yes |
| Evidence multipliers or confidence powers that differ between at most 8 kinds of trial known without the learner (outcome, width, a binned overshoot) | `exact.engine_ideal(obs, noise_sd, cond, mults, powers)`, then `fit.features_with(s, {"ideal": ...})` | Yes, and fast |
| A rule that depends on the learner's own surprise or expected reward, or learner parameters fitted smoothly | `fit.gauss_learner` | An approximation that has matched the engine exactly wherever tested (below) |

A learner-dependent quantity can also be made into kinds for the engine by binning the cached values, but that ties the kinds to the plain learner's beliefs, not to the modified learner's.

## How well it is verified

`python3 -m lab.verify` prints all of this; the last output is in `cache/verify_output.txt`.

**The fitter, against the engine** (learner fixed at `constant_noise`'s fit):

| Formula | Harness | Engine | Largest gap for any participant |
| :-- | :-: | :-: | :-: |
| `paper` (`constant_noise`) | 3.48538 | 3.48538 | 0.0000002 |
| `outcome` (`response_by_outcome`) | 3.46777 | 3.46776 | 0.0005 |
| `position` (`response_by_position`) | 3.42951 | 3.42950 | 0.0008 |

The engine also refits the noise SD for the last two; the harness holds it fixed, which accounts for the small gaps.

**The exact learner quantities.** The ideal locations derived from the plain definition's beliefs equal the engine's on all 225,000 trials (30 participants × 5 folds × 15 blocks × 100 trials).

**The bell-curve learner, against the engine's grid learner:**

| Case (learner settings fixed at the engine's fitted values) | Ideal locations that differ | Held-out loss, grid learner | Bell-curve | Difference |
| :-- | :-: | :-: | :-: | :-: |
| `constant_noise`, all 225,000 trials | none | 3.48538 | 3.48538 | 0.00000 |
| `constant_noise` with the `position` formula | none | 3.42951 | 3.42951 | 0.00000 |
| `evidence_mult` (multiplier on missed beams) | none over 0.1° in the sample | 3.48151 | 3.48151 | 0.00000 |
| `confidence_by_outcome` (confidence powers) | 4.3% by more than 0.5°, 0.8% by more than 2°, up to 25° | 3.48438 | 3.48535 | +0.0010 ± 0.0004 (0.008 for one participant) |

Its surprise, expected points and reward prediction error equal the exact values to three decimals on every trial.

So for plain learners and for evidence multipliers of any kind the bell-curve learner is, for practical purposes, exact, including at noise SDs below 5 and at the start of a block. It is not exact once the belief gets very wide, which only happens when a confidence power well below 1 flattens it:

| Belief's SD before the beam | Share of `confidence_by_outcome` trials | Ideal locations off by more than 0.5° |
| :-- | :-: | :-: |
| under 30° | 38% | 0.00% |
| 30 to 45° | 9% | 0.2% |
| 45 to 60° | 12% | 2.5% |
| 60 to 80° | 19% | 7.7% |
| over 80° | 21% | 13% |

`gauss.wide_share(q, noise_sd)` reports the share of trials above 45° for any run. For a rule that flattens the belief, report it; above a few percent, do not trust differences smaller than about 0.003 in log loss.

**Fitting the learner's parameters inside the harness** (noise SD, and for `evidence_mult` its multiplier, fitted smoothly with the bell-curve learner):

| Model | Harness | Engine | Difference | Largest for any participant |
| :-- | :-: | :-: | :-: | :-: |
| `constant_noise` | 3.48530 | 3.48538 | −0.0001 | 0.0007 |
| `response_by_position` | 3.42943 | 3.42950 | −0.0001 | 0.0007 |
| `evidence_mult` | 3.48175 | 3.48151 | +0.0002 | 0.0013 |

**Speed** (all 30 participants, 4 processes): `paper` 2 s, `position` 5 s, `outcome` 10 s, `position` plus one column 8 s, plus a two-parameter landing rule 14 s, a learner rule with its noise SD refitted 3 to 5 s. One bell-curve learner pass over a participant's 15 blocks takes about 0.2 ms compiled (`gauss.run_fast`) and 3 ms in plain Python (`gauss.run`); the two agree to rounding.

## Limits to respect

- **Starts matter.** These likelihoods have more than one peak. With all-zero starts the `position` formula ended on a lower peak for 2 of 30 participants (3.4313 instead of 3.4295). Always start an extended model from the fitted base with `warm_from` or `learner_warm`, and give more than one start for anything new.
- **Compare like with like.** A model with its own learner refits the noise SD; compare it with `paper_refit` or `position_refit`, not with the fixed-learner baseline, or part of the difference is just the noise SD (about 0.0001, so small, but free to avoid).
- **Rules that flatten the belief.** Confidence powers well below 1 take the bell-curve learner outside the range where it matches the engine. Report `gauss.wide_share` for any such fit. A finding that depends on strong flattening should be confirmed with the engine, which is exact for powers that differ between up to 8 kinds of trial.
- **What counts as an effect.** The harness reproduces known results to about 0.001 per participant and 0.0001 on average, and paired standard errors between models are typically 0.001 to 0.003. Differences below about 0.003 are not findings.
- **A block's first trial.** The belief is flat there: `pred_mean` is a placeholder (the participant's paddle location), `pred_sd` is 103.9, and `surprise` and `expected_points` are exact for a flat belief. Centre or clip columns built from them if the first trial should not dominate.
- **Bounds.** Column weights are fitted in ±12 and the chance of moving is kept between 0.0001 and 0.9999, as in the engine. A weight at ±12 means "always" or "never", not a size.
- **Cores.** `fit.fit` uses 4 processes by default. If several people run at once, pass `threads=2`.
- **Nothing here is the engine.** A result worth keeping should be rebuilt as a model in `bayes/models/` and rerun there.
