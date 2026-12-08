"""Data, folds, baselines and the one way of reporting a result.

Everything follows the protocol of bayes/results.md: 30 participants, 15 blocks
of 100 trials, 5 folds over blocks (fold f holds out blocks f, f + 5, f + 10),
parameters fitted per participant on the 12 training blocks, and the mean
negative log density of the participant's next paddle location on the 3
held-out blocks (99 scored responses per block, 1,485 per participant).

Nothing here writes outside scratch/claude/lab.
"""

import functools
import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats

LAB = Path(__file__).resolve().parent          # .../966/final/scratch/claude/lab
BAYES = LAB.parents[2] / "bayes"
CACHE = LAB / "cache"
RESULTS = LAB / "results"
sys.path.insert(0, str(BAYES))
from core import engine  # noqa: E402

N_FOLDS = 5
N_BLOCKS = 15
N_TRIALS = 100
N_RESP = N_TRIALS - 1                           # scored responses per block
CATCH_POINTS = {False: 10.0, True: 5.0}         # keyed by "paddle is wide"
MISS_POINTS = -10.0

circ_diff = engine.circ_diff


@functools.lru_cache(maxsize=1)
def data():
    """engine.Data: ids, and [subject, block, trial] arrays obs, paddle, width, hit."""
    return engine.load_data()


def test_blocks(fold):
    """Boolean mask over the 15 blocks: True for the fold's held-out blocks."""
    return np.arange(N_BLOCKS) % N_FOLDS == fold


def points_received(d=None):
    """Points on each trial: +10 narrow catch, +5 wide catch, -10 miss. [subject, block, trial]."""
    d = d or data()
    return np.where(d.hit == 1, np.where(d.width > 90, 5.0, 10.0), MISS_POINTS)


# ---------------------------------------------------------------------------
# Results already on disk (the engine's models)
# ---------------------------------------------------------------------------

def _model(name):
    res = json.loads((BAYES / "models" / name / "results.json").read_text())
    assert [s["subject"] for s in res["subjects"]] == data().ids
    return res


def model_losses(name):
    """Per-participant held-out log loss of an engine model, from its results.json."""
    return np.array([s["heldout_log_loss"] for s in _model(name)["subjects"]])


def fold_values(name, key):
    """A fitted value per participant and fold, [subject, fold], from an engine model's results.json.

    key is a learner parameter (for example "noise_sd") or a response parameter
    inside "params" (for example "move_sd_deg").
    """
    folds = [s["folds"] for s in _model(name)["subjects"]]
    get = lambda f: f[key] if key in f else f["params"][key]
    return np.array([[get(f) for f in sub] for sub in folds])


@functools.lru_cache(maxsize=1)
def baselines():
    """Per-participant held-out losses of the reference models, by name.

    "engine:<model>": the engine's own result for every model folder that has one.
    "paper", "outcome", "position": the same three formulas refitted in this
    harness with the learner held at constant_noise's fit (see baselines.py).
    "paper_refit", "position_refit": with the noise SD fitted too; compare
    models that have their own learner with these.
    Compare an idea tested in the harness with the harness versions, so that
    both sides are fitted in the same way.
    """
    z = np.load(CACHE / "baselines.npz")
    return {k: z[k] for k in z.files}


# ---------------------------------------------------------------------------
# Comparing and reporting
# ---------------------------------------------------------------------------

def compare(losses, baseline):
    """Paired comparison of two per-participant loss vectors (negative mean = first is better)."""
    diff = np.asarray(losses) - np.asarray(baseline)
    moved = diff[np.abs(diff) > 1e-12]
    return {
        "mean": diff.mean(),
        "se": diff.std(ddof=1) / np.sqrt(diff.size),
        "better": int((diff < -1e-12).sum()),
        "worse": int((diff > 1e-12).sum()),
        "t_p": stats.ttest_1samp(diff, 0).pvalue if moved.size else 1.0,
        "wilcoxon_p": stats.wilcoxon(moved).pvalue if moved.size else 1.0,
    }


def row(name, losses, n_params=None, against=("paper", "position")):
    """One line in the format every idea is reported in. Returns the text and prints it."""
    base = baselines()
    losses = np.asarray(losses)
    text = f"{name:<46s} {'' if n_params is None else n_params:>3} {losses.mean():7.4f} ± {losses.std(ddof=1) / np.sqrt(losses.size):.4f}"
    for key in against:
        c = compare(losses, base[key])
        text += f" | vs {key}: {c['mean']:+.4f} ± {c['se']:.4f} ({c['better']}/{c['worse']}, p={c['wilcoxon_p']:.3f})"
    print(text)
    return text


def save_result(label, losses, n_params, description, **extra):
    """Keep an idea's per-participant losses so the results file can be assembled later.

    Writes results/<label>.json. extra: any small JSON-serializable facts worth
    keeping (fitted-value summaries, run time).
    """
    RESULTS.mkdir(exist_ok=True)
    losses = np.asarray(losses, float)
    base = baselines()
    record = {"label": label, "description": description, "n_params": n_params,
              "loss_mean": losses.mean(), "loss_sem": losses.std(ddof=1) / np.sqrt(losses.size),
              "vs": {k: compare(losses, base[k]) for k in ("paper", "outcome", "position", "position_refit")},
              "losses": losses.tolist(), **extra}
    (RESULTS / f"{label}.json").write_text(json.dumps(record, indent=1, default=float))
    return record
