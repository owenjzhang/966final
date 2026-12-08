# bayes

Models that predict where a participant puts the paddle next, scored by held-out log loss. Results are in [results.md](results.md).

## Layout

| Folder | What is in it |
| :-- | :-- |
| `core/` | The fast engine every model shares. Change it rarely, and run the checks when you do. |
| `models/` | One small folder per model we run, each with a row in the results table. (The table's other rows are read from the authors' result files.) |

Inside `core/`:

| File | Role |
| :-- | :-- |
| `engine.py` | Loads the data, compiles and calls the C++, and runs a model (`run_model`). |
| `continuous.py` | Fits the learner parameters as real numbers within bounds, per participant and fold. This is what the models use. |
| `params.py` | The kinds of parameter the continuous search can fit, with their bounds. |
| `search.py` | Chooses the learner setting from a grid instead: the full grid, or a much cheaper hill-climbing search that matched the full grid in 344 of the 345 participant-folds where both were run. |
| `reference.py` | The learner and the response likelihoods (the paper's formula with groups, the column model, and the landing model) written plainly in Python. Slow; it is the definition the C++ must match. It also holds the plain definition of a rule model's density, which `rule.py` must match. |
| `check.py` | Correctness checks: C++ against `reference.py`, against `baseline_paper`, and against the authors' own fits; and `rule.py` against `reference.py`. Seventeen in all. |
| `rule.py` | Rule models: models with no Bayesian learner, where the paddle is shifted by a rule computed from the trial. Plain vectorised Python, no C++. `models/tolerance_zone/` is the one model that uses it. |
| `bench.py` | Speed benchmark. |
| `core.cpp`, `learner.hpp`, `response.hpp`, `columns.hpp`, `landing.hpp`, `fft360.hpp` | The C++: learner, response fits (`response.hpp` for the paper's formula, `columns.hpp` for the column model, `landing.hpp` for the landing model), and the threaded cross-validation. |

`models/baseline_paper/` is different from the others: it is a self-contained Python reimplementation of the authors' main model, kept simple on purpose, and the checks compare the engine against it.

`models/response_by_position/` also holds `OBSERVATIONS.md`, a note on what the data show about when people move the paddle, which is the reasoning behind that model and `response_by_position_width`. `models/response_landing/` holds the matching note on where the paddle lands when it moves, with two figures.

`models/tolerance_zone/` is the current best row and the one model with no Bayesian learner. It runs on `core/rule.py`, not on the engine. Its `OBSERVATIONS.md` states its claim about learning (the paddle is the belief, and its width is a tolerance zone), the evidence for each part, and what goes against it, with two figures. Its `variants.py` runs the controls that test the claim.

## Running things

```bash
python3 models/evidence_mult/evaluate.py
```

Runs one model and writes its `results.json`. Add `--subjects 3` for a quick partial run that only prints.

```bash
python3 models/tolerance_zone/evaluate.py
```

Runs the rule model (under 10 seconds) and writes its `results.json`.

```bash
python3 models/tolerance_zone/variants.py
```

Runs its twelve controls (about 2 minutes) and writes `variants.json` next to it. The hidden-belief controls (A, A2) call the engine for the Bayesian learner's ideal locations.

```bash
python3 core/check.py
```

Run after any change to `core/`. It must print `PASS`. It takes about 40 seconds; `--threads N` uses fewer cores.

```bash
python3 core/bench.py
```

Prints timings; run before and after an optimization. `--quick` skips the whole-model runs.

## Adding a model

Copy `models/evidence_mult/` to a new folder and edit its `evaluate.py`. A model says five things:

- `PARAMS`: the learner parameters to fit and the kind of each: `engine.NOISE_SD` (2 to 60), `engine.MULT` (an evidence multiplier, 1/64 to 64), `engine.POWER` (a confidence power, 1/8 to 8), or `engine.choice(values)` for one of a short list of values.
- `make_point(...)`: the learner setting for one value of each parameter, built with `engine.constant_noise(...)`, `engine.main_model(...)` or `engine.point(...)`.
- `conditions(data)`: a code from 0 to 7 for every trial, if the learner treats different kinds of trial differently. The multipliers and powers passed to `make_point` are indexed by this code.
- `parent`: the simpler model this one contains, which must have been run first.
- `seeds(parent)`: given the parent's fitted values for a participant and fold, the settings to start the search from. List first the setting at which this model *is* the parent (for example, the parent's noise SD with the new multiplier at 1).

How the fitting works (`core/continuous.py`):

- Each parameter is searched on a lattice with steps of about 1%, which is finer than the training likelihood's own jitter, so it is continuous for practical purposes.
- The search climbs from each seed, per participant and fold, by training likelihood only. Because the parent's own setting is a seed, a model never fits its training blocks worse than its parent.
- A parameter that cannot affect a fold's training blocks (say, a multiplier for a kind of trial those blocks do not contain) is left at its value in the first seed. `results.json` counts these under `folds_held_at_seed`.
- Models with four or more continuous parameters also start from a quick grid search by default, because their likelihoods can have several separate optima. Their fitted values are then one good solution among several; the held-out score has not depended on which. `coarse_seed=False` turns that start off; `models/confidence_by_outcome_width/` does so because its own seeds already cover its good regions.
- If a model's likelihood has more than one good region, list seeds in each. `models/confidence_by_outcome/` shows how: a climb from its parent's fit alone often ends in the wrong one.
- A model without a parent (`constant_noise`) passes `seeds` as a plain list of settings.

What a learner setting can vary, per condition code:

- **Evidence multipliers** (`mults=`): the likelihood of that trial's beam is raised to the multiplier before the belief is updated. This changes how far the learner corrects on that beam.
- **Confidence powers** (`powers=`): after the update, the whole belief is raised to the power and renormalized. Above 1 sharpens it and below 1 flattens it, which changes how strongly the learner reacts to later beams. A setting with any power below 1 costs about twice as much to run (the learner alone about three times), because the belief's far tails then have to be computed exactly.

A model can also change the response side: whether the paddle moves, in one of two ways, and where it lands when it does (the landing model, further down). In all of them the values of trial t govern the response made after trial t. Unless the model has a landing model, a move is aimed at the learner's ideal location and scatters around it with one shared width, `move_sd_deg`.

- `response_groups(data)`: a group code from 0 to 3 for every trial, plus the groups' names, if the chance of moving the paddle should have its own `sigma_resp` and `p_stay_lapse` for different kinds of trial (see `models/response_by_outcome/`).
- `response_columns(data)`: columns of numbers, `[subject, block, trial, column]`, plus the columns' names, if the chance of moving should follow a formula of the model's own. The log odds of moving are the sum of the columns times one fitted weight each. Nothing is added to that sum, so a constant term is a column of ones, and a term that applies only after a caught beam is a column that is zero after a miss. The fitted response parameters are then the weights and `move_sd_deg`. `models/response_by_position/` is the example, and `models/response_by_position_width/` shows a model that starts from its parent's fitted weights.

More on response columns:

- **What a column can be.** Anything computed from the data, not from fitted values. `data.hit` (1 if the beam was caught), `engine.relative_error(data)` (the beam's distance from the paddle's centre in half paddle widths) and `engine.moved_last_time(data)` (1 if the previous response was a move) are ready-made. At most 16 columns.
- **Bounds.** Each weight is fitted between -12 and 12, and the chance of moving is kept between 0.0001 and 0.9999. A weight at ±12 (counted per column in `results.json` under `folds_with_weight_at_bound`) means that in those training blocks the participant always, or never, moved on the trials where the column is on; the data would push the weight further, so read it as "always" or "never", not as a size. Two weights that are both far from zero can also be cancelling each other on trials where their columns are on together, in which case only their sum means something.
- **Starting weights** (`column_starts`): nothing (all weights start at 0), a dict `{column name: start}` for everybody, or a function that is given the parent's fitted response parameters for a participant and fold and returns such a dict; either dict may also give a starting `move_sd_deg`. The fit itself hardly depends on the start (see the limits below). The start matters in two cases. A weight whose column is zero on all of a fold's training responses cannot be fitted and stays exactly at its start; `results.json` lists these per fold as `held_weights`. And when the start gives a `move_sd_deg`, a fold's fit never has a lower training likelihood than the start has, so a model that starts at its parent's fitted weights (and lists the parent's learner setting first in `seeds`) never fits worse than its parent.

A model with response columns can also say where a move lands, with `landing(data)`, which returns `engine.Landing(terms, scatter, aim_starts)`. `models/response_landing/` is the example, and the numbers below are from it: pulls toward the beam and toward the paddle's old location, each with a constant part and a part that follows the size of the error (four aim terms), and two widths that grow with distance.

- **The aim.** `terms` is a list of `(name, anchor, column, (lowest, highest))`. An anchor is a location for every trial, such as the beam (`data.obs`) or the paddle's old location (`data.paddle`); a column is a number for every trial. A move is aimed at

      ideal + sum over terms of weight × column × (anchor − ideal)

  with one fitted weight per term, kept between `lowest` and `highest`. A weight of 0 is no pull; a weight of 1 on a column of ones puts the aim on the anchor. Anchors and columns come from the data, not from fitted values. At most 8 terms.
- **The scatter** around the aim is one of four families. Its numbers replace `move_sd_deg`:

  | `scatter` | Fitted numbers | Meaning |
  | :-- | :-- | :-- |
  | `one_width` | `move_sd_deg` | As without a landing model. |
  | `two_widths` | `move_sd_deg`, `wide_share`, `wide_sd_deg` | A share of the landings comes from a second, wider scatter around the same aim. |
  | `by_distance` | `move_sd_deg`, `distance_power` | The scatter grows with the distance from the paddle's old location to the aim: its SD is about `move_sd_deg × (1 + distance / 15°) ^ distance_power`. |
  | `two_widths_by_distance` | all four | Both widths grow that way; the two SDs are those of a move with nowhere to go. |

- **Limits.** `results.json` counts the folds at each limit under `folds_with_landing_number_at_bound`, as [lowest, highest].
  - Either width: 1.0° to 223°. At 1.0° a landing is as exact as a paddle that was not moved. Nothing tighter is allowed, because a fit could otherwise call every stay a very exact move to the old location and gain likelihood from the narrower peak alone. At 223° the landing could be anywhere on the circle.
  - `wide_share`: 0.0003 to 0.95. At the low end `wide_sd_deg` means nothing. Near the high end the roles are swapped: the narrow landings are a small, very exact minority.
  - `wide_sd_deg`: from barely wider than `move_sd_deg` (then `wide_share` means nothing) to flat.
  - `distance_power`: -0.5 to 2.5. 0 is no growth; 1 is growth in proportion to distance.
  - Nothing is put under a landing's density, as nothing is under the paper's. In `response_landing` the worst held-out response costs 68 nats and the 20 worst together are 0.010 of the score, less than in its parent.
- **Starts and the parent.** `column_starts` works as above and may also name aim weights and scatter numbers. Give it the parent's fitted weights and `move_sd_deg` (`column_starts=lambda parent: parent` when the parent is a column model with the same columns). With no pull and one width that point is the parent itself, and a fold's fit never ends below it. Each fold is fitted from several starts and the best is kept, because the likelihood has more than one peak: that point with each of one to three ready-made scatters (`engine.SCATTER_STARTS`), and the same again for each entry of `aim_starts`, which lists other aim weights to start from as dicts `{name: start}`. Time grows in proportion to the number of starts. See the limits below for how reliable this is.
- **A pull toward the beam makes the fitted noise SD meaningless.** The learner's ideal location already moves toward each beam, by an amount the noise SD sets, and a fitted pull toward the beam can do the same job. In `response_landing` the training likelihood changes by a median of 9 nats per fold across the whole range of noise SDs from 2 to 60 (383 nats for its parent), and the held-out score is 3.252 to 3.255 whatever single noise SD everybody is given. The fitted noise SDs scatter over the whole range (15 folds end at 60) and are not estimates of anything. The score does not suffer.
- **What it cannot express.** A column or anchor that depends on the learner (its surprise, say). Weights tied to each other, such as a rule with no learner at all, where the aim is a fraction of the way from the old location to the beam (the two pulls would have to sum to 1). A different scatter for different kinds of trial.

To search a grid instead, give grids of values in place of kinds: `run_model` then tries every combination, or with `method="coordinate"` and a list of starting settings uses the hill-climbing search in `search.py`. `models/constant_noise_authors_grid/` is the baseline fitted that way, on the authors' own 18 noise SDs.

Then add a row to `results.md`.

## Rule models (no learner)

A rule model does not use the engine. It has no Bayesian learner and so no search over learner settings: every number is fitted at once, per participant and fold, with the same folds and scored responses as the engine's models, and `results.json` has the same layout. `models/tolerance_zone/evaluate.py` is the example; copy it to start another.

- **What a model supplies.** A `build(data)` function that returns a `rule.Rule`, made from two sets of columns computed from the data: one whose weighted sum is the log odds of moving, and one whose weighted sum is the intended shift of the paddle in degrees, toward the beam when positive. `rule.Trials(data)` has ready-made columns: whether the beam was caught, the error in half paddle widths, whether the previous response was a move, the error split at any edge (`split_at`), the recent share of stays (`stay_rate`) and the person's recent update fraction (`recent_fraction`).
- **What is fixed.** A stay is a spike at the old location. A move scatters around the aim with two widths that grow with the length of the move, as in `response_landing`. `execution="minimum"` adds one number, `min_move_deg`, that makes very small moves rare.
- **Fitting.** Penalised maximum likelihood with exact gradients, from several starts, best kept. The penalty (0.1 × half the sum of squared move-decision and aim weights) is fixed and the same for everyone; the engine's models have none.
- **Design choices.** `rule.py` can score an option by cross-validation inside each fold's training blocks, so that choices between forms of a model need not be made on held-out blocks. `tolerance_zone`'s were made that way.
- **Checks and speed.** Check 17 in `core/check.py` compares the fast density and its gradients with the plain definition in `reference.py`. `core/bench.py` does not cover rule models.
- **Widths are on a slightly different scale** from the engine's landing model: a width here has 1° added in quadrature, where the landing model stops a width at 1°.

## Conventions

- Every model uses the same protocol (5 folds over blocks, location only), so rows are comparable. It is described at the top of `core/engine.py`.
- Runs use 8 cores by default (`N_THREADS` in `core/engine.py`); rule models take `--threads` too.
- Compiled files and other intermediates go to `codex/966-final-bayes/` at the top of the workspace, not here.
- The parsed data is cached in that build folder (`data_cache.npz`) and reused only while every block file's name, size and modification time are unchanged.
- Each `results.json` also records where the run's time went: `tasks_run` (participant-setting pairs actually computed; settings that give the identical learner are computed once), `core_seconds`, `ms_per_task`, and `threads_busy` (the share of the search during which the worker threads were working).

## Known limits of the engine

- Learners with a single drift SD of about 10 or less can differ from `reference.py` on a few trials in ten thousand. Every current model uses drift SD 15 or the main model's two levels, where no difference has been found. Check against `reference.py` before building a model with a small fixed drift SD.
- A model can use at most 8 trial conditions, 4 response groups or 16 response columns, and 8 aim terms.
- The column model's likelihood can have a second, lower peak, on which a few stays are explained as moves that happened to end where the paddle already was. The fit looks for the signs of it and refits when it finds them. In tests with 4 and with 8 columns it matched the best of 10 to 40 random starts within 0.000001 nats in all 1,800 fold fits tried. Starting the 8-column model from the 4-column model's weights instead of from zero changed the training likelihood by at most 0.0001 nats in 2,700 fold fits. Other column sets have not been tested this way; `check.py`'s checks 12 and 13 show how.
- With 3 or 4 response groups the fit lands 1 to 2 nats short of the best achievable training likelihood in about 1 fold in 100 to 200. With 1 or 2 groups it has matched the best of many random starts in all but 1 of about 7,000 test fits.
- The landing model's likelihood has several peaks, and no fixed set of starts finds the highest every time. The starts were chosen and then tested against the best of 100 to 150 random starts per fold, with the noise SD held at constant_noise's fitted value and at fixed values from 3 to 40. With `response_landing`'s four aim terms and two `aim_starts` (9 starts per fold) the fit matched that best within 0.01 nats in 1,048 of 1,050 fold fits and was 0.12 nats short at worst. With no aim terms it matched in all but 2 of 600 (0.17 nats at worst). With fewer `aim_starts` it is less reliable: with only the first one, about 1 fold in 50 ended 1 to 8 nats short. A new set of aim terms needs its own `aim_starts` and its own test.
- Before the limit of 1.0° on the widths, 1 random start in 250 found, in 1 fold of 150, a fit 184 nats above every other, in which every response was a move aimed at the old location with a 0.33° scatter. That is the relabelling the limit rules out. With the limit no such fit turned up.
- When a fold's training blocks contain no trials of some condition, that condition's parameters cannot be told apart by training likelihood. Both searches then leave them at their starting value (for a model with a parent, the parent's value), and the held-out blocks are scored there.
- Each distinct noise SD costs the learner about 270 KB of tables that are kept for the rest of the run. The lattice has 337 noise SD values, so that is at most about 90 MB. A model that varies two noise or drift levels independently would need a cap on that cache first.
- To develop the C++ without touching the live files, copy the six source files to a scratch folder and set `BAYES_CORE_SRC` to it; `check.py` and `bench.py` then use that copy.
