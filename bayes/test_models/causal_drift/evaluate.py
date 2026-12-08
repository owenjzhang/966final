"""Source-jump test. Run with python3 -B evaluate.py [--threads 2]."""

import argparse
import ctypes
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
BAYES = HERE.parents[1]
sys.dont_write_bytecode = True
for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"
sys.path.insert(0, str(BAYES))

import numpy as np
from joblib import Parallel, delayed
from core import engine, rule

# Import the original response columns and starting values verbatim.
spec = importlib.util.spec_from_file_location("tolerance_response", BAYES / "models/tolerance_zone/evaluate.py")
response = importlib.util.module_from_spec(spec)
spec.loader.exec_module(response)

NOISE = (2, 3, 5, 8, 12, 17, 25, 40, 60)
HAZARDS = (0.0, 1 / 32, 1 / 8)
ORDINARY_SD, JUMP_SD = 15.0, 60.0


def library(build):
    target = build / "drift.dylib"
    subprocess.run([*engine.COMPILE, "-I", str(BAYES / "core"), str(HERE / "learner.cpp"),
                    "-o", str(target)], check=True)
    lib = ctypes.CDLL(str(target))
    array = np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS")
    lib.drift_filter.argtypes = [array, ctypes.c_int, ctypes.c_int, *([ctypes.c_double] * 4), array, array]
    lib.drift_filter.restype = None
    return lib


def filter_beams(lib, obs, sd, hazard):
    obs = np.ascontiguousarray(obs, dtype=float)
    ideal, prob = np.empty_like(obs), np.empty_like(obs)
    lib.drift_filter(obs, obs.size // obs.shape[-1], obs.shape[-1], sd, ORDINARY_SD, JUMP_SD,
                     hazard, ideal, prob)
    return ideal, prob


def check(lib, data):
    # Compare the new transition and optimizer against the published learner
    # at the nested boundary for one block per participant at every noise SD.
    max_diff = 0.0
    for sd in NOISE:
        sample = data.obs[:, 0]
        estimated, prob = filter_beams(lib, sample, sd, 0)
        original = np.array([engine.ideal_locations(x, np.zeros(x.size, np.uint8), engine.constant_noise(sd))
                             for x in sample])
        max_diff = max(max_diff, float(np.max(np.abs(engine.circ_diff(estimated, original)))))
        assert np.all(prob == 0)
    assert max_diff < 0.000001, max_diff
    # Direct positive matrix multiplications and exhaustive utilities provide
    # an independent oracle for jump probabilities and predictions.
    from core import reference
    seq = np.array([359, 2, 0.3, 97, 99.5, 100, 356.5])
    sd, h = 17, 1 / 8
    ideals, probs = filter_beams(lib, seq, sd, h)
    grid = np.arange(360.0)
    delta = engine.circ_diff(grid[:, None], grid[None, :])
    def kernel(scale):
        weights = np.exp(-0.5 * (delta / scale) ** 2)
        return weights / weights.sum(axis=0)
    small, large = kernel(ORDINARY_SD), kernel(JUMP_SD)
    prior_a = prior_b = np.full(grid.size, 1 / grid.size)
    reward = reference._expected_reward_table((sd,))
    for t, x in enumerate(seq):
        like = np.exp(-0.5 * (engine.circ_diff(x, grid) / sd) ** 2)
        a, b = (1 - h) * prior_a * like, h * prior_b * like
        post = (a + b) / (a + b).sum()
        assert abs(probs[t] - b.sum() / (a + b).sum()) < 1e-12
        # Accelerate's matmul can set spurious floating-point flags on macOS.
        # Check the returned arrays explicitly before taking the argmax.
        with np.errstate(all="ignore"):
            prior_a, prior_b = small @ post, large @ post
            utility = ((1 - h) * prior_a + h * prior_b) @ reward
        assert np.isfinite(utility).all()
        action = utility.argmax() // 2
        assert abs(ideals[t] - 0.1 * action) < 1e-8
    assert probs[3] > 0.9 and probs[2] < h
    prefix, _ = filter_beams(lib, seq[:4], sd, h)
    assert np.array_equal(prefix, ideals[:4])
    return {"ordinary_core_check_trials": int(len(data.ids) * data.obs.shape[-1] * len(NOISE)),
            "max_difference_deg": max_diff, "synthetic_beams_deg": seq.tolist(),
            "synthetic_p_jump": probs.tolist(), "synthetic_next_ideal_deg": ideals.tolist(),
            "synthetic_sd": sd, "synthetic_hazard": h}


def metric(values):
    return {"mean": float(values.mean()), "sem": float(values.std(ddof=1) / np.sqrt(len(values)))}


def paired(loss, base):
    d = loss - base
    return {**metric(d), "better": int((d < -1e-9).sum()), "worse": int((d > 1e-9).sum()),
            "tied": int((np.abs(d) <= 1e-9).sum())}


def score_subject(s, candidates, trials, ids, settings, blocks):
    # The core fits and scores one candidate over the ordinary five folds.
    # Retain both nested winners without refitting identical candidates twice.
    records = {"ordinary": [None] * 5, "source_jump": [None] * 5}
    for candidate, (sd, h) in zip(candidates, settings):
        params, _, heldout, train = rule._subject([candidate], trials, s, blocks)
        for f, numbers in enumerate(params):
            penalty_count = len(candidate.gate_names) + len(candidate.aim_names)
            score = float(train[f] - candidate.penalty / 2 * (numbers[:penalty_count] ** 2).sum())
            test = list(range(f, blocks, engine.N_FOLDS))
            for model in (("ordinary", "source_jump") if h == 0 else ("source_jump",)):
                previous = records[model][f]
                if previous is None or score > previous["penalized_train_log_likelihood"]:
                    records[model][f] = {
                        "test_blocks": test, "noise_sd": sd, "jump_probability": h,
                        "penalized_train_log_likelihood": score, "train_log_likelihood": float(train[f]),
                        "heldout_log_loss": float(-heldout[test].mean()),
                        "params": dict(zip(candidate.names, numbers.tolist()))}
    print(f"Finished {ids[s]}", flush=True)
    return {"subject": ids[s], **records}


def mechanism_summary(lib, data, subjects):
    """Posterior responsibility on held-out blocks whose training fit chose h>0."""
    bins = ((0, 30), (30, 60), (60, 181))
    counts = np.zeros(len(bins), dtype=int)
    sums = np.zeros(len(bins))
    for s, subject in enumerate(subjects):
        for fold in subject["source_jump"]:
            h = fold["jump_probability"]
            if h == 0:
                continue
            beams = data.obs[s, fold["test_blocks"], :-1]
            _, posterior = filter_beams(lib, beams, fold["noise_sd"], h)
            # Exclude the first beam: uniform initialization gives no evidence
            # about the occurrence of a preceding jump.
            change = np.abs(engine.circ_diff(beams[:, 1:], beams[:, :-1]))
            for i, (low, high) in enumerate(bins):
                mask = (change >= low) & (change < high)
                counts[i] += mask.sum()
                sums[i] += posterior[:, 1:][mask].sum()
    return [{"minimum_abs_beam_change_deg": low, "maximum_exclusive_deg": high,
             "trials": int(n), "mean_posterior_jump_probability": float(total / n) if n else None}
            for (low, high), n, total in zip(bins, counts, sums)]


def run(threads, build):
    engine.BUILD_DIR = build
    data = engine.load_data()
    assert data.obs.shape == (30, 15, 100)
    lib = library(build)
    checks = check(lib, data)
    print("Verified nested reduction and independent mixed-filter oracle.", flush=True)
    trials = rule.Trials(data)
    gate = response.gate(trials)
    settings = [(sd, h) for h in HAZARDS for sd in NOISE]
    candidates = []
    for sd, h in settings:
        if h == 0:
            # Exact ordinary-drift control includes the original tie handling.
            ideal = np.array([[engine.ideal_locations(x, cond, engine.constant_noise(sd))
                               for x, cond in zip(subject, hits)] for subject, hits in zip(data.obs, data.hit)])
        else:
            ideal, _ = filter_beams(lib, data.obs, sd, h)
        diff = engine.circ_diff(ideal[:, :, :-1], data.paddle[:, :, :-1])
        inside = np.sign(diff) * np.minimum(np.abs(diff), trials.half)
        outside = np.sign(diff) * np.maximum(np.abs(diff) - trials.half, 0)
        candidates.append(rule.Rule(*gate, *response.aim(trials, inside, outside),
                                    response.AIM_STARTS, execution="minimum"))
    print(f"Prepared {len(candidates)} learner settings.", flush=True)
    subjects = Parallel(n_jobs=threads, temp_folder=str(build))(
        delayed(score_subject)(s, candidates, trials, data.ids, settings, data.obs.shape[1])
        for s in range(len(data.ids)))
    losses = {k: np.array([np.mean([f["heldout_log_loss"] for f in s[k]]) for s in subjects])
              for k in ("ordinary", "source_jump")}
    for name, loss in losses.items():
        for s, value in zip(subjects, loss):
            s[name + "_heldout_log_loss"] = float(value)
    old = json.loads((BAYES / "models/tolerance_zone/variants.json").read_text())
    assert old["subjects"] == data.ids
    old_loss = old["variants"]["A2_hidden_belief_with_edge"]["losses"]
    checks["maximum_subject_loss_difference_from_archived_A2"] = float(np.max(np.abs(losses["ordinary"] - old_loss)))
    refs = {}
    for name in ("tolerance_zone", "constant_noise", "response_landing", "baseline_paper"):
        values = json.loads((BAYES / "models" / name / "results.json").read_text())["subjects"]
        assert [s["subject"] for s in values] == data.ids
        refs[name] = np.array([s["heldout_log_loss"] for s in values])
    counts = {str(h): sum(f["jump_probability"] == h for s in subjects for f in s["source_jump"]) for h in HAZARDS}
    summary = {"model": "causal_drift", "dataset": "random-walk-env", "subjects_count": len(data.ids),
               "heldout_location_responses": int(trials.move.size), "ordinary_sd": ORDINARY_SD,
               "jump_sd": JUMP_SD, "noise_sd_grid": NOISE, "jump_probability_grid": HAZARDS,
               "mean_loss": {k: metric(v) for k, v in losses.items()},
               "paired_source_jump_minus": {k: paired(losses["source_jump"], v)
                                             for k, v in {"ordinary": losses["ordinary"], **refs}.items()},
               "selected_hazard_fold_counts": counts, "checks": checks,
               "nonzero_hazard_heldout_trials": mechanism_summary(lib, data, subjects)}
    print(json.dumps(summary, indent=2), flush=True)
    (HERE / "results.json").write_text(json.dumps({**summary, "subjects": subjects}, indent=1, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(dir=HERE, prefix=".run-") as temp:
        for key in ("TMPDIR", "TMP", "TEMP", "JOBLIB_TEMP_FOLDER", "CLANG_MODULE_CACHE_PATH", "XDG_CACHE_HOME"):
            os.environ[key] = temp
        os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
        tempfile.tempdir = temp
        run(args.threads, Path(temp))
