"""Fit the paddle-centered prior and its ordinary Bayesian control on identical folds."""
import argparse
import ctypes
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
BAYES = HERE.parents[1]
WORK = HERE / ".work"
WORK.mkdir(exist_ok=True)
sys.dont_write_bytecode = True
os.environ.update({key: "1" for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS",
                                       "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS")})
os.environ.update(TMPDIR=str(WORK), PYTHONDONTWRITEBYTECODE="1", JOBLIB_TEMP_FOLDER=str(WORK),
                  CLANG_MODULE_CACHE_PATH=str(WORK / "clang"))
import numpy as np
from numpy.ctypeslib import ndpointer

sys.path.insert(0, str(BAYES))
from core import engine, rule
from models.tolerance_zone import evaluate as tz

engine.BUILD_DIR = WORK
NOISE = (2, 3, 5, 8, 12, 17, 25, 40, 60)
WEIGHTS = (0, .25, .5, .75, 1)


def open_learner():
    lib = WORK / "action_memory.dylib"
    sources = [HERE / "learner.cpp", BAYES / "core/learner.hpp", BAYES / "core/fft360.hpp"]
    if not lib.exists() or any(p.stat().st_mtime > lib.stat().st_mtime for p in sources):
        subprocess.run([*engine.COMPILE, "-fno-access-control", "-I", str(BAYES / "core"),
                        "-o", str(lib), str(sources[0])], check=True)
    fn = ctypes.CDLL(str(lib)).action_memory
    ar = ndpointer(np.float64, flags="C_CONTIGUOUS")
    fn.argtypes = [ar, ar, ctypes.c_int, ctypes.c_int, ctypes.c_double, ctypes.c_double, ctypes.c_double, ar]
    fn.restype = ctypes.c_int
    return fn


def locations(fn, obs, paddle, sd, weight):
    result = np.empty(obs.shape, dtype=float)
    failed = fn(np.ascontiguousarray(obs), np.ascontiguousarray(paddle), obs.size // obs.shape[-1],
                obs.shape[-1], sd, engine.DRIFT_SD, weight, result)
    if failed:
        raise ValueError(f"Undefined update at input row {failed - 1}")
    return result


def candidate(fn, data, trials, sd, weight):
    ideal = locations(fn, data.obs, data.paddle, sd, weight)
    shift = engine.circ_diff(ideal[..., :-1], data.paddle[..., :-1])
    inside = np.sign(shift) * np.minimum(np.abs(shift), trials.half)
    outside = np.sign(shift) * np.maximum(np.abs(shift) - trials.half, 0)
    return rule.Rule(*tz.gate(trials), *tz.aim(trials, inside, outside), tz.AIM_STARTS, execution="minimum")


def fit_person(person):
    data = engine.load_data()
    data = engine.Data([data.ids[person]], *(arr[person:person+1] for arr in (data.obs, data.paddle, data.width, data.hit)))
    trials = rule.Trials(data)
    fn = open_learner()
    blocks = np.arange(data.obs.shape[1])
    selections = {"control": [None] * 5, "action_memory": [None] * 5}
    for weight in WEIGHTS:
        for sd in NOISE:
            model = candidate(fn, data, trials, sd, weight)
            for f in range(engine.N_FOLDS):
                train, test = blocks[blocks % 5 != f], blocks[blocks % 5 == f]
                theta, ll = rule.fit(model, model.rows(0, train, trials))
                n = len(model.gate_names) + len(model.aim_names)
                score = ll - 0.5 * model.penalty * np.square(theta[:n]).sum()
                targets = ["action_memory"] if weight else ["control", "action_memory"]
                for name in targets:
                    best = selections[name][f]
                    if best is None or score > best["penalized_train_log_likelihood"]:
                        heldout = rule.log_density(model, theta, model.rows(0, test, trials))
                        selections[name][f] = dict(fold=f, test_blocks=test.tolist(),
                            heldout_log_loss=float(-heldout.mean()), train_log_likelihood=ll,
                            penalized_train_log_likelihood=float(score), noise_sd=sd, weight=weight,
                            params=dict(zip(model.names, rule.report(model, theta).tolist())))
    return dict(subject=data.ids[0], **selections)


def paired(a, b):
    delta = a - b
    return dict(mean=float(delta.mean()), sem=float(delta.std(ddof=1)/np.sqrt(len(delta))),
                better=int((delta < -1e-10).sum()), tied=int((np.abs(delta) <= 1e-10).sum()),
                worse=int((delta > 1e-10).sum()))


def summarize(subjects):
    def losses(name):
        return np.array([np.mean([f["heldout_log_loss"] for f in s[name]]) for s in subjects])
    losses_action, losses_control = losses("action_memory"), losses("control")
    models = BAYES / "models"
    benchmarks = {}
    ids = [s["subject"] for s in subjects]
    for name in ("tolerance_zone", "constant_noise", "baseline_paper", "response_landing"):
        saved = json.loads((models / name / "results.json").read_text())
        by_id = {p["subject"]: p["heldout_log_loss"] for p in saved["subjects"]}
        benchmark = np.array([by_id[i] for i in ids])
        benchmarks[name] = dict(mean=float(benchmark.mean()), action_minus_baseline=paired(losses_action, benchmark))
    stored = json.loads((models / "tolerance_zone/variants.json").read_text())
    a2 = np.array(stored["variants"]["A2_hidden_belief_with_edge"]["losses"])
    assert stored["subjects"] == ids
    return dict(action_mean=float(losses_action.mean()), action_sem=float(losses_action.std(ddof=1)/np.sqrt(len(ids))),
                control_mean=float(losses_control.mean()), control_sem=float(losses_control.std(ddof=1)/np.sqrt(len(ids))),
                action_minus_control=paired(losses_action, losses_control), baselines=benchmarks,
                control_minus_archived_A2=paired(losses_control, a2),
                weight_fold_counts={str(w):sum(f["weight"] == w for s in subjects for f in s["action_memory"])
                                    for w in WEIGHTS})


def check(fn, data):
    # All noise levels, one entire observed block per person in distinct blocks.
    max_error = 0
    for s in range(len(data.ids)):
        b = s % data.obs.shape[1]
        obs, paddle = data.obs[s,b], data.paddle[s,b]
        for sd in NOISE:
            baseline = engine.ideal_locations(obs, data.hit[s,b], engine.constant_noise(sd))
            our = locations(fn, obs, paddle, sd, 0)
            max_error = max(max_error, np.abs(engine.circ_diff(our, baseline)).max())
    assert max_error < 1e-8, max_error
    obs, paddle = data.obs[0,0], data.paddle[0,0].copy()
    orig = locations(fn, obs, paddle, 17, .5)
    paddle[40] += 60
    changed = locations(fn, obs, paddle, 17, .5)
    assert np.array_equal(orig[:40], changed[:40])
    current_change = abs(engine.circ_diff(orig[40], changed[40]))
    assert current_change > 1
    return dict(max_degrees_vs_core_at_zero=float(max_error), checked_blocks=len(data.ids)*len(NOISE),
                current_trial_change_degrees_after_paddle_perturbation=float(current_change),
                earlier_estimates_exactly_unchanged=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--threads", default=3, type=int)
    args = parser.parse_args()
    started = time.monotonic()
    fn = open_learner()
    data = engine.load_data()
    checks = check(fn, data)
    print("Checks passed", checks, flush=True)
    with ProcessPoolExecutor(max_workers=args.threads) as pool:
        subjects = []
        for s in pool.map(fit_person, range(len(data.ids))):
            subjects.append(s)
            print("Finished", len(subjects), s["subject"], flush=True)
    report = dict(model="action_memory", noise_grid=NOISE, weight_grid=WEIGHTS, checks=checks,
                  n_subjects=len(subjects), n_folds=engine.N_FOLDS, n_responses=len(subjects)*data.n_responses,
                  summary=summarize(subjects), subjects=subjects, seconds=time.monotonic()-started)
    (HERE / "results.json").write_text(json.dumps(report, indent=1, allow_nan=False) + "\n")
    print(json.dumps(report["summary"], indent=1))


if __name__ == "__main__":
    main()
