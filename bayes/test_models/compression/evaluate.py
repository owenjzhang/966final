"""Five-fold test of exact versus interval-coded catch memory.

Run from any directory with python3 -B evaluate.py --workers 3.
"""
import argparse
import ctypes
import importlib.util
import json
import multiprocessing
import os
from pathlib import Path
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
BAYES = HERE.parents[1]
WORK = HERE / ".work"
WORK.mkdir(exist_ok=True)
sys.dont_write_bytecode = True
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[key] = "1"
for key in ("TMPDIR", "JOBLIB_TEMP_FOLDER", "XDG_CACHE_HOME", "CLANG_MODULE_CACHE_PATH"):
    os.environ[key] = str(WORK)
import numpy as np
sys.path.insert(0, str(BAYES))
from core import engine, rule
engine.BUILD_DIR = WORK
spec = importlib.util.spec_from_file_location("tolerance", BAYES / "models/tolerance_zone/evaluate.py")
tolerance = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tolerance)
NOISE = (2., 3., 5., 8., 12., 17., 25., 40., 60.)
RETAIN = (1., .75, .50, .25, 0.)
ARMS = ("exact", "compression")


def build_library():
    output = WORK / "learner.dylib"
    deps = [HERE / "learner.cpp", BAYES / "core/learner.hpp", BAYES / "core/fft360.hpp"]
    if not output.exists() or max(p.stat().st_mtime for p in deps) > output.stat().st_mtime:
        subprocess.run([*engine.COMPILE, "-fno-access-control", "-o", str(output), str(deps[0])], check=True)


def native():
    func = ctypes.CDLL(str(WORK / "learner.dylib")).compressed_ideals
    vec = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
    func.argtypes = [vec, vec, vec, ctypes.c_int, ctypes.c_double, vec, ctypes.c_int, vec]
    func.restype = ctypes.c_int
    return func


def learner(func, obs, paddle, width, sd, retain=RETAIN):
    obs, paddle, width, retain = [np.ascontiguousarray(x, np.float64) for x in (obs, paddle, width, retain)]
    out = np.empty((len(retain), len(obs)))
    if func(obs, paddle, width, len(obs), sd, retain, len(retain), out):
        raise ArithmeticError("Learner posterior has zero mass")
    return out


def check_learner():
    func = native()
    obs = np.asarray([355.1, 358., 100., 55., 50., 105., 45.])
    width = np.asarray([60., 120., 60., 60., 120., 120., 60.])
    paddle = np.asarray([359., 2., 180., 0., 0., 180., 0.])
    for sd in NOISE:
        ideals = learner(func, obs, paddle, width, sd)
        exact = engine.ideal_locations(obs, np.zeros(len(obs), np.uint8), engine.constant_noise(sd))
        np.testing.assert_allclose(ideals[0], exact, atol=1e-10)
        different = obs.copy()
        different[0] = 12.
        altered = learner(func, different, paddle, width, sd)
        np.testing.assert_allclose(ideals[-1], altered[-1], atol=1e-10)
        assert abs(engine.circ_diff(ideals[0, 0], altered[0, 0])) > 10
        # With only misses, signed overshoot and side reconstruct the beam exactly.
        misses = learner(func, obs, (obs + 165) % 360, width, sd)
        np.testing.assert_allclose(misses, np.broadcast_to(exact, misses.shape), atol=1e-10)
        # Shifting the circular origin by an integer commutes with the filter.
        rotated = learner(func, (obs + 101) % 360, (paddle + 101) % 360, width, sd)
        np.testing.assert_allclose(engine.circ_diff(rotated - 101, ideals), 0, atol=.10000001)


def candidates(trials, s, obs, paddle, width):
    func = native()
    half = trials.half[s:s+1]
    recent = trials.recent_fraction(tolerance.MEMORY)[s:s+1] - rule.NEUTRAL_FRACTION
    gate, gate_names = tolerance.gate(trials)
    controls = []
    for sd in NOISE:
        ideals = np.stack([learner(func, o[:-1], p[:-1], w[:-1], sd) for o, p, w in zip(obs, paddle, width)], axis=1)
        for q, history in zip(RETAIN, ideals):
            delta = engine.circ_diff(history[None], paddle[None, :, :-1])
            inside = np.sign(delta) * np.minimum(np.abs(delta), half)
            outside = np.sign(delta) * np.maximum(np.abs(delta) - half, 0)
            aim = np.stack((inside, outside, recent * inside), axis=-1)
            model = rule.Rule(gate[s:s+1], gate_names, aim, ("share_inside", "share_outside", "recent_gain"),
                              tolerance.AIM_STARTS, execution="minimum")
            controls.append((sd, q, model))
    return controls


def subject(job):
    s, subject_id, obs, paddle, width = job
    # Construct a one-subject Data so the standard Trials and Rule APIs index s=0.
    d = engine.Data([subject_id], obs[None], paddle[None], width[None],
                    (np.abs(engine.circ_diff(obs, paddle)) < width / 2)[None].astype(np.uint8))
    trials = rule.Trials(d)
    grid = candidates(trials, 0, obs, paddle, width)
    result = {"subject": subject_id}
    folds = {name: [] for name in ARMS}
    heldout = {name: np.zeros_like(trials.move[0]) for name in ARMS}
    blocks = np.arange(len(obs))
    for f in range(engine.N_FOLDS):
        train, test = blocks[blocks % engine.N_FOLDS != f], blocks[blocks % engine.N_FOLDS == f]
        best = {name: None for name in ARMS}
        for sd, q, model in grid:
            theta, ll = rule.fit(model, model.rows(0, train, trials))
            na = len(model.gate_names) + len(model.aim_names)
            score = ll - .5 * model.penalty * (theta[:na] @ theta[:na])
            arms = ARMS if q == 1 else ("compression",)
            for name in arms:
                if best[name] is None or score > best[name][0]:
                    best[name] = (score, sd, q, model, theta, ll)
        assert best["compression"][0] >= best["exact"][0]
        for name, (score, sd, q, model, theta, ll) in best.items():
            lp = rule.log_density(model, theta, model.rows(0, test, trials)).reshape(len(test), -1)
            assert np.isfinite(lp).all()
            heldout[name][test] = lp
            folds[name].append(dict(test_blocks=test.tolist(), noise_sd=sd, retain_exact=q,
                                    train_penalized_log_likelihood=score, train_log_likelihood=ll,
                                    heldout_log_loss=float(-lp.mean()),
                                    params=dict(zip(model.names, rule.report(model, theta).tolist()))))
    for name in ARMS:
        result[name] = {"heldout_log_loss": float(-heldout[name].mean()), "folds": folds[name]}
    diff = heldout["exact"] - heldout["compression"]
    caught = trials.caught[0].astype(bool)
    result["compression_minus_exact_after_catch"] = float(diff[caught].mean())
    result["compression_minus_exact_after_miss"] = float(diff[~caught].mean())
    np.savez_compressed(WORK / f"heldout_{s:02d}.npz", **heldout)
    (WORK / f"subject_{s:02d}.json").write_text(json.dumps(result))
    return s, result


def paired(x):
    x = np.asarray(x)
    return {"mean": float(x.mean()), "sem": float(x.std(ddof=1)/np.sqrt(len(x))),
            "better": int((x < -1e-10).sum()), "worse": int((x > 1e-10).sum()),
            "tied": int((np.abs(x) <= 1e-10).sum())}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    build_library()
    check_learner()
    if args.check_only:
        print("Learner checks passed.")
        return
    start = time.monotonic()
    data = engine.load_data()
    jobs = [(s, name, data.obs[s], data.paddle[s], data.width[s]) for s, name in enumerate(data.ids)]
    subjects = [None] * len(jobs)
    with multiprocessing.get_context("spawn").Pool(args.workers) as pool:
        for s, rec in pool.imap_unordered(subject, jobs):
            subjects[s] = rec
            print(f"{s+1:02} {rec['subject']} exact={rec['exact']['heldout_log_loss']:.5f} compression={rec['compression']['heldout_log_loss']:.5f}", flush=True)
    losses = {arm: np.array([item[arm]["heldout_log_loss"] for item in subjects]) for arm in ARMS}
    scores = {name: {"mean": float(v.mean()), "sem": float(v.std(ddof=1)/np.sqrt(len(v)))} for name, v in losses.items()}
    comparisons = {"exact": paired(losses["compression"]-losses["exact"])}
    for name in ("baseline_paper", "constant_noise", "response_landing", "tolerance_zone"):
        model = json.loads((BAYES / "models" / name / "results.json").read_text())
        assert [p["subject"] for p in model["subjects"]] == data.ids
        ref = np.array([p["heldout_log_loss"] for p in model["subjects"]])
        comparisons[name] = paired(losses["compression"] - ref)
    a2 = json.loads((BAYES / "models/tolerance_zone/variants.json").read_text())
    assert a2["subjects"] == data.ids
    prior = np.array(a2["variants"]["A2_hidden_belief_with_edge"]["losses"])
    discrepancy = float(max(abs(losses["exact"] - prior)))
    q = [f["retain_exact"] for s in subjects for f in s["compression"]["folds"]]
    summary = dict(n_subjects=len(subjects), n_responses=len(subjects)*data.n_responses,
                   folds=engine.N_FOLDS, noise_sd_grid=NOISE, retention_grid=RETAIN,
                   score_unit="nats per next paddle location, density per degree",
                   scores=scores, compression_minus=comparisons, q_counts={str(r): q.count(r) for r in RETAIN},
                   max_subject_exact_discrepancy_from_published_A2=discrepancy,
                   seconds=time.monotonic()-start)
    print(json.dumps(summary, indent=2))
    (HERE / "results.json").write_text(json.dumps({**summary, "subjects": subjects}, indent=2)+"\n")
    with np.load(WORK / "heldout_00.npz") as check:
        assert check["exact"].shape == (15, 99)
    by_arm = {arm: [] for arm in ARMS}
    for s in range(len(subjects)):
        with np.load(WORK / f"heldout_{s:02d}.npz") as row:
            for arm in ARMS:
                by_arm[arm].append(row[arm])
    np.savez_compressed(HERE / "heldout.npz", subjects=data.ids, **by_arm)


if __name__ == "__main__":
    main()
