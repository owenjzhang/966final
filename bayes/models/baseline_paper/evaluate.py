"""Held-out log loss of the baseline_paper model on the random-walk data.

Run: python3 evaluate.py
Writes results.json next to this file.

Protocol (same folds as the paper): per participant, 5-fold cross-validation
over the 15 blocks, holding out blocks f, f+5, f+10 in fold f. The three
response parameters are fitted by maximum likelihood on the 12 training blocks
and scored on the 3 held-out blocks. Each block contributes 99 scored
responses (the paddle location on trials 2 to 100).

Log loss is the mean negative log density of the participant's next paddle
location, in nats, with the density taken per degree.
"""

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit

import model

HERE = Path(__file__).resolve().parent
DATA_DIR = HERE.parents[2] / "data" / "random-walk-env"
N_FOLDS = 5
N_STARTS = 5
N_WORKERS = 8  # cap on cores used, to go easy on the laptop

# name: (lower bound, upper bound, starting value, to optimizer scale, back)
PARAMETERS = {
    "sigma_resp": (1.0, 60.0, 8.0, np.log, np.exp),
    "p_stay_lapse": (0.0001, 0.59, 0.05, logit, expit),
    "move_sd_deg": (0.5, 40.0, 8.0, np.log, np.exp),
}


def load_blocks(subject_dir):
    """A participant's blocks in order, each as (obs, paddle location)."""
    blocks = [json.loads(p.read_text()) for p in subject_dir.glob("*_block-*.json")]
    blocks.sort(key=lambda b: b["blockIdx"])
    return [(np.array(b["obs"], float), np.array(b["betloc"], float)) for b in blocks]


def log_likelihoods(blocks, ideals, params):
    """Per-response log densities, concatenated over the given blocks."""
    return np.concatenate([
        model.location_log_likelihood(obs, paddle, ideal, **params)
        for (obs, paddle), ideal in zip(blocks, ideals)])


def fit(blocks, ideals, seed=0):
    """Maximum-likelihood response parameters, by bounded Powell from several starts."""
    names = list(PARAMETERS)
    to_scale = [PARAMETERS[n][3] for n in names]
    from_scale = [PARAMETERS[n][4] for n in names]
    bounds = [(f(PARAMETERS[n][0]), f(PARAMETERS[n][1])) for n, f in zip(names, to_scale)]
    unpack = lambda x: {n: float(g(v)) for n, g, v in zip(names, from_scale, x)}
    objective = lambda x: -log_likelihoods(blocks, ideals, unpack(x)).sum()

    rng = np.random.default_rng(seed)
    starts = [np.array([f(PARAMETERS[n][2]) for n, f in zip(names, to_scale)])]
    starts += [np.array([rng.uniform(lo, hi) for lo, hi in bounds]) for _ in range(N_STARTS - 1)]
    best = min((minimize(objective, x0, method="Powell", bounds=bounds) for x0 in starts),
               key=lambda r: r.fun)
    return unpack(best.x)


def evaluate_subject(subject_dir):
    blocks = load_blocks(subject_dir)
    ideals = [model.ideal_paddle(obs)[0] for obs, _ in blocks]
    heldout, folds = [], []
    for f in range(N_FOLDS):
        test = list(range(f, len(blocks), N_FOLDS))
        train = [i for i in range(len(blocks)) if i not in test]
        params = fit([blocks[i] for i in train], [ideals[i] for i in train])
        ll = log_likelihoods([blocks[i] for i in test], [ideals[i] for i in test], params)
        heldout.append(ll)
        folds.append({"test_blocks": test, "params": params, "heldout_log_loss": -ll.mean()})
    heldout = np.concatenate(heldout)
    return {
        "subject": subject_dir.name.removeprefix("sub-"),
        "heldout_log_loss": -heldout.mean(),
        "n_responses": heldout.size,
        "folds": folds,
    }


def main():
    subject_dirs = sorted(DATA_DIR.glob("sub-*"))
    with ProcessPoolExecutor(max_workers=N_WORKERS) as pool:
        subjects = list(pool.map(evaluate_subject, subject_dirs))
    losses = np.array([s["heldout_log_loss"] for s in subjects])
    summary = {
        "model": "baseline_paper",
        "dataset": "random-walk-env",
        "heldout_log_loss_mean": losses.mean(),
        "heldout_log_loss_sem": losses.std(ddof=1) / np.sqrt(losses.size),
        "n_subjects": losses.size,
        "n_responses": int(sum(s["n_responses"] for s in subjects)),
    }
    (HERE / "results.json").write_text(json.dumps({**summary, "subjects": subjects}, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
