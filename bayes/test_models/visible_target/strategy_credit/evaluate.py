"""Participant-specific, fold-trained strategy credit gates on fixed latest-beam emissions."""
import ctypes
from functools import lru_cache
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
PARENT = HERE.parent
WORK = HERE / ".work"
BAYES = HERE.parents[2]
WORK.mkdir(exist_ok=True)
sys.dont_write_bytecode = True
for key in ("TMPDIR", "TEMP", "TMP", "CLANG_MODULE_CACHE_PATH", "XDG_CACHE_HOME"):
    os.environ[key] = str(WORK)
for key in ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"
tempfile.tempdir = str(WORK)
sys.path.insert(0, str(BAYES))
import numpy as np
from scipy.optimize import minimize
from scipy.special import erf, ndtr
from scipy.stats import t as student
from core import engine

engine.BUILD_DIR = WORK
ARMS = ("intercept", "persistence", "persistence_payoff", "strategy_credit")
SLOPES = ("intercept", "strategy", "payoff", "interaction")
PRIOR_SD = 1.5
MEANS = np.arange(360.)
STEP = np.exp(-.5 * (engine.circ_diff(MEANS[:,None], MEANS) / 15.)**2)
STEP /= STEP.sum(axis=1, keepdims=True)

def caught_probability(offset, half, sd):
    """Integrate the circular, truncated Gaussian over the actual paddle's arc."""
    low, high = offset - half, offset + half
    cdf = lambda x: ndtr(x / sd)
    mass = np.where(low < -180.,
                    cdf(high) - cdf(-180.) + cdf(180.) - cdf(low + 360.),
                    np.where(high > 180., cdf(180.) - cdf(low) + cdf(high - 360.) - cdf(-180.),
                             cdf(high) - cdf(low)))
    return np.clip(mass / erf(180. / (np.sqrt(2.) * sd)), 0., 1.)

def expectation(obs, paddle, width, sd):
    """Predict at t, then use beam t to update the source for t+1."""
    offset = engine.circ_diff(paddle[...,None], MEANS)
    arc = caught_probability(offset, width[...,None]/2, sd)
    prior = np.full((len(obs), len(MEANS)), 1./len(MEANS))
    pred = np.empty(obs.shape)
    for t in range(obs.shape[1]):
        pred[:,t] = np.sum(prior * arc[:,t], axis=1)
        likelihood = np.exp(-.5 * (engine.circ_diff(obs[:,t,None], MEANS)/sd)**2)
        joint = likelihood * prior
        prior = (joint / joint.sum(axis=1, keepdims=True)) @ STEP
    assert np.isfinite(pred).all() and np.all((pred >= 0.) & (pred <= 1.))
    return pred

@lru_cache(None)
def parent():
    spec = importlib.util.spec_from_file_location("latest_beam", PARENT / "evaluate.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.WORK = engine.BUILD_DIR = WORK
    for key in ("TMPDIR", "XDG_CACHE_HOME", "CLANG_MODULE_CACHE_PATH", "JOBLIB_TEMP_FOLDER", "MPLCONFIGDIR"):
        os.environ[key] = str(WORK)
    return module

def emissions(rows, x):
    """Use the parent routine to extract unweighted copy and analog move densities."""
    half_copy = x.copy()
    half_copy[13] = 0.
    components = parent().distribution(rows, half_copy, 1)
    log_terms = [np.log(weight) + parent().vm_log(rows[...,0], center, kappa)
                 for weight, center, kappa in components]
    stay, narrow, wide, copy = log_terms
    # The temporary gate split is 1/2. Removing it yields each branch's move density.
    return stay, np.logaddexp(narrow, wide) + np.log(2.), copy + np.log(2.)

def gate_rows(rows, x, rpe):
    stay, analog, copy = emissions(rows, x)
    base_logit = x[13] if x[13] > -25 else -np.inf
    copy_log_weight = -np.logaddexp(0., -base_logit)
    analog_log_weight = -np.logaddexp(0., base_logit)
    copy_joint = copy + copy_log_weight
    analog_joint = analog + analog_log_weight
    base_score = np.logaddexp(stay, np.logaddexp(copy_joint, analog_joint))
    credit = np.zeros_like(base_score)
    responsibility = np.exp(copy_joint - base_score) - np.exp(analog_joint - base_score)
    credit[:,1:] = responsibility[:,:-1]
    base_a, base_b = np.logaddexp(stay, analog), np.logaddexp(stay, copy)
    # At the parent's structural zero, drop the unused emission before rescaling.
    if np.isneginf(base_logit):
        base_b = base_a
    top = np.maximum(base_a, base_b)
    packed = np.stack([top, np.exp(base_a-top), np.exp(base_b-top), np.ones_like(top),
                       credit, rpe, credit*rpe], axis=-1)
    return packed, base_logit, base_score

@lru_cache(None)
def native():
    dest = WORK / "gate.dylib"
    source = HERE / "gate.cpp"
    if not dest.exists() or source.stat().st_mtime > dest.stat().st_mtime:
        subprocess.run([*engine.COMPILE, str(source), "-o", str(dest)], check=True)
    handle = ctypes.CDLL(str(dest))
    func = handle.evaluate_gate
    arr = np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS")
    func.argtypes = [arr, ctypes.c_int, ctypes.c_int, ctypes.c_double, arr, arr, arr]
    func.restype = ctypes.c_double
    return func

def gate_score(rows, x, base_logit):
    rows = np.ascontiguousarray(rows.reshape(-1, 7))
    x = np.ascontiguousarray(x, dtype=float)
    gradient = np.empty_like(x)
    scores = np.empty(len(rows))
    total = native()(rows, len(rows), len(x), base_logit, x, gradient, scores)
    return total, gradient, scores

def fit(rows, prev, base_logit):
    seed = np.r_[prev, 0.]
    def objective(x):
        ll, gradient, _ = gate_score(rows, x, base_logit)
        return -ll + .5*np.dot(x,x)/PRIOR_SD**2, -gradient + x/PRIOR_SD**2
    best = (objective(seed)[0], seed)
    if np.isfinite(base_logit):
        for value in [seed, np.zeros_like(seed), seed + np.r_[np.zeros(len(prev)), 1.],
                      seed - np.r_[np.zeros(len(prev)), 1.]]:
            result = minimize(objective, value, jac=True, method="L-BFGS-B",
                              bounds=[(-8.,8.)]*len(seed),
                              options={"maxiter":180, "ftol":1e-14, "gtol":1e-7})
            if result.fun < best[0]:
                best = result.fun, result.x
    return best[1], -best[0]

def paired(delta):
    values = np.asarray(delta)
    mean = float(values.mean())
    width = float(student.ppf(.975, len(values)-1) * values.std(ddof=1)/np.sqrt(len(values)))
    return {"gain":mean, "ci95":[mean-width, mean+width],
            "better":int(np.sum(values>1e-10)), "tied":int(np.sum(abs(values)<=1e-10)),
            "worse":int(np.sum(values < -1e-10)), "n":len(values)}

def save_json(path, obj):
    path.write_text(json.dumps(obj, indent=1, allow_nan=False) + "\n")

def fit_subject(s, record, references):
    data = parent().inputs()[0]
    assert data.ids[s] == record["subject"]
    obs, paddle, width = (a[s,:,:-1] for a in (data.obs, data.paddle, data.width))
    hit = data.hit[s,:,:-1].astype(float)
    np.testing.assert_array_equal(hit, np.abs(engine.circ_diff(obs,paddle)) < width/2)
    cache = {}
    result = {a:np.empty(obs.shape) for a in ARMS}
    details = []
    max_parent_error = 0.
    for f, previous in enumerate(record["folds"]):
        test = parent().BLOCK == f
        train = ~test
        assert previous["test_blocks"] == np.flatnonzero(test).tolist()
        sd = previous["noise_sd"]
        if sd not in cache:
            cache[sd] = (parent().features(s, sd)[0], hit - expectation(obs, paddle, width, sd))
        input_rows, rpe = cache[sd]
        theta = np.array(previous["models"]["beam"]["theta"])
        rows, base_logit, fixed = gate_rows(input_rows, theta, rpe)
        max_parent_error = max(max_parent_error, float(np.max(abs(fixed[test] - references["beam"][s,test]))))
        assert max_parent_error < 1e-7
        penalty = .5 * parent().rule.PENALTY*np.sum(theta[:8]**2)
        matched_train = (-fixed[train].sum()+penalty)/fixed[train].size
        np.testing.assert_allclose(matched_train, previous["models"]["beam"]["train_penalized_nll"], atol=1e-9,rtol=0)
        _, _, zero = gate_score(rows, np.zeros(4), base_logit)
        np.testing.assert_allclose(zero.reshape(fixed.shape), fixed, rtol=0., atol=1e-9)
        coef = np.empty(0)
        fold = {"fold":f, "test_blocks":previous["test_blocks"], "noise_sd":sd,
                "base_logit":float(base_logit) if np.isfinite(base_logit) else None,
                "parent_heldout_loss":float(-fixed[test].mean())}
        for arm in ARMS:
            coef, posterior = fit(rows[train], coef, base_logit)
            total, _, held = gate_score(rows[test], coef, base_logit)
            train_ll = gate_score(rows[train], coef, base_logit)[0]
            np.testing.assert_allclose(posterior, train_ll-.5*np.dot(coef,coef)/PRIOR_SD**2, atol=1e-9)
            result[arm][test] = held.reshape(3,99)
            fold[arm] = {"coefficients":dict(zip(SLOPES, coef)), "train_log_likelihood":train_ll,
                         "train_penalized_log_likelihood":posterior, "heldout_loss":-total/held.size}
        details.append(fold)
    return {"subject":data.ids[s], "folds":details, "losses":{a:float(-v.mean()) for a,v in result.items()},
            "max_parent_abs_error":max_parent_error}, result

def main():
    data = parent().inputs()[0]
    fitted = json.loads((PARENT / "results.json").read_text())["subjects"]
    with np.load(PARENT / "heldout.npz") as archive:
        np.testing.assert_array_equal(data.ids, archive["subjects"])
        refs = {k:archive[k] for k in ("paper","a2","beam")}
    records, scores = [], {}
    for s, record in enumerate(fitted):
        detail, held = fit_subject(s,record,refs)
        records.append(detail)
        for arm, arr in held.items():
            scores.setdefault(arm,[]).append(arr)
        print(f"Completed {s+1}/{len(fitted)}", flush=True)
    scores = {**refs, **{a:np.stack(v) for a,v in scores.items()}}
    assert all(a.shape==(30,15,99) and np.isfinite(a).all() for a in scores.values())
    pairs = [(arm,ref) for arm in ARMS for ref in refs]
    pairs.extend(zip(ARMS[1:],ARMS[:-1]))
    pairs.append(("strategy_credit","persistence"))
    contrasts = {f"{a}_over_{b}":paired((scores[a]-scores[b]).mean(axis=(1,2))) for a,b in pairs}
    out = {"responses":scores["beam"].size, "subjects":records,
           "mean_loss":{k:float(-v.mean()) for k,v in scores.items()}, "contrasts":contrasts}
    save_json(HERE/"results.json",out)
    np.savez_compressed(HERE/"heldout.npz", subjects=data.ids, **scores)
    print(json.dumps(out["contrasts"], indent=1))

if __name__ == "__main__":
    main()
