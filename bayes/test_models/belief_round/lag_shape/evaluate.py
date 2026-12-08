"""Cross-validated test of a rising beam impulse response."""
import os
for setting in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[setting] = "1"
from pathlib import Path
import argparse
import ctypes
import importlib.util
import json
import subprocess
import sys
from functools import lru_cache

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, i0e, logsumexp
from scipy.stats import t as student_t, ttest_1samp

HERE = Path(__file__).resolve().parent
BAYES = HERE.parents[2]
BUILD = HERE / ".build"
BUILD.mkdir(exist_ok=True)
os.environ["CLANG_MODULE_CACHE_PATH"] = str(BUILD)
os.environ["TMPDIR"] = str(BUILD)
sys.path.insert(0, str(BAYES))
from core import engine, rule
engine.BUILD_DIR = BUILD
spec = importlib.util.spec_from_file_location("tolerance_zone", BAYES / "models/tolerance_zone/evaluate.py")
tolerance = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tolerance)
ARCHIVE = BAYES / "test_models/visible_target"
KALMAN = (.2, .4, .6, .8, .95, 1.)
DELAYS = (0., .15, .3, .45, .6, .75, 1.)
NAMES = ("archive", "ordinary", "monotone", "free", "readout")
CIRCLE = engine.circ_diff


def previous(x):
    return np.concatenate((x[..., :1], x[..., :-1]), axis=-1)


def immediate(x, k):
    b = x.copy()
    for t in range(1, x.shape[-1]):
        b[..., t] = (1-k)*b[..., t-1] + k*x[..., t]
    return b


def unwrap(angles):
    return np.concatenate((angles[..., :1], angles[..., :1] + np.cumsum(CIRCLE(angles[..., 1:], angles[..., :-1]), axis=-1)), axis=-1)


def kernels(k, delay):
    first = k*(1-delay)
    return first, (1-k)*first+k*delay


def check_filters():
    background = np.array([[358., 359., 1., 2., 1., 1., 2.]])
    outputs = {}
    for direction in (-1, 1):
        pulse = background.copy()
        pulse[:, 3] += direction*10
        for k in KALMAN:
            for d in (*DELAYS, k/(1+k)):
                def apply(a):
                    u = unwrap(a)
                    return immediate((1-d)*u+d*previous(u), k)
                expected = direction*10*np.array(kernels(k, d))
                np.testing.assert_allclose((apply(pulse)-apply(background))[0, 3:5], expected, atol=2e-12)
                np.testing.assert_allclose(apply(pulse[:, :5]), apply(pulse)[:, :5], atol=1e-12)
                b = immediate(unwrap(pulse), k)
                np.testing.assert_allclose(apply(pulse), (1-d)*b+d*previous(b), atol=1e-12)
                np.testing.assert_allclose(CIRCLE(apply((pulse+67)%360), apply(pulse)), 67, atol=1e-12)
        first, second = kernels(.8, .6)
        outputs[str(direction)] = (direction*10*first, direction*10*second)
    return outputs


def build():
    lib = BUILD/"score.dylib"
    if not lib.exists() or lib.stat().st_mtime < (HERE/"score.cpp").stat().st_mtime:
        subprocess.run(["clang++", "-std=c++17", "-O3", "-shared", "-fPIC", str(HERE/"score.cpp"), "-o", str(lib)], check=True)
    fn = ctypes.CDLL(str(lib)).evaluate
    array = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
    fn.argtypes = [array, ctypes.c_int, ctypes.c_double, ctypes.c_double, array, array]
    fn.restype = ctypes.c_double
    return fn


def make_rows(target, theta, gate, state, half, velocity, y):
    """Target and movement are signed displacements relative to the current paddle."""
    inside = np.clip(target, -half, half)
    planned = (theta[5] + theta[7]*state)*inside + theta[6]*(target-inside)
    analog = np.sign(planned)*np.hypot(planned, np.exp(theta[8]))
    var = np.exp(2*(theta[9]+theta[12]*np.log1p(abs(analog)/15)))
    wide = expit(theta[11])
    extra = expit(theta[13]) if theta[13] > -25 else 0.
    p = expit(np.clip(gate@theta[:5], -rule.LOGIT_CLIP, rule.LOGIT_CLIP))
    r = np.zeros(y.shape+(12,))
    r[..., 0], r[..., 1], r[..., 2], r[..., 3] = y, velocity, analog, theta[15]*target
    r[..., 4] = np.log1p(-p) + 3283*(np.cos(np.deg2rad(y))-1)-np.log(360*i0e(3283.))
    with np.errstate(divide="ignore"):
        for j, (weight, v) in enumerate((((1-extra)*(1-wide), var), ((1-extra)*wide, var*np.exp(2*theta[10])), (extra, np.exp(2*theta[14])))):
            kappa = 3283/(1+v)
            r[..., 5+j] = np.log(p*weight)-np.log(360*i0e(kappa))
            r[..., 8+j] = kappa
    return r


def python_scores(rows, pars):
    y, v, center, branch = (rows[..., i] for i in range(4))
    pieces = [rows[..., 4]]
    for j, mu in enumerate((center, center, branch)):
        angle = y-pars[0]*mu-pars[1]*v
        pieces.append(rows[..., 5+j] + rows[..., 8+j]*(np.cos(np.deg2rad(angle))-1))
    return logsumexp(pieces, axis=0)


def calc(fn, rows, pars):
    r = np.ascontiguousarray(rows.reshape(-1, 12))
    g, ll = np.empty(2), np.empty(len(r))
    total = fn(r, len(r), pars[0], pars[1], g, ll)
    return total, g, ll.reshape(rows.shape[:-1])


def fit(fn, rows):
    r = rows.reshape(-1, 12)
    def objective(x):
        total, g, _ = calc(fn, r, x)
        return -total/len(r), -g/len(r)
    seed = np.array([1., 0.])
    value = objective(seed)[0]
    opt = minimize(objective, seed, jac=True, method="L-BFGS-B", bounds=((0., 2.), (-.75, .75)), options=dict(gtol=2e-7, ftol=1e-11))
    if opt.fun < value:
        return float(opt.fun), opt.x
    return value, seed


def estimate(fn, data, trials, gate, states, subject, archived, expected):
    obs = data.obs[subject, :, :-1]
    paddle = data.paddle[subject, :, :-1]
    x = unwrap(obs)
    v = np.zeros_like(x)
    v[:, 1:] = CIRCLE(paddle[:, 1:], paddle[:, :-1])
    half, state = trials.half[subject], states[subject]
    y = trials.move[subject]
    gcols = gate[subject]
    controls = {}
    for k in KALMAN:
        b = immediate(x, k)
        for d in sorted(set((*DELAYS, k/(1+k)))):
            update = immediate((1-d)*x+d*previous(x), k)
            motor = (1-d)*b+d*previous(b)
            np.testing.assert_allclose(motor, update, atol=1e-11, rtol=0.)
            controls[(k,d)] = CIRCLE(update, paddle)
    @lru_cache(None)
    def baseline(sd):
        estimate = np.array([engine.ideal_locations(o, h, engine.constant_noise(sd)) for o, h in zip(data.obs[subject], data.hit[subject])])
        return CIRCLE(estimate[:, :-1], paddle)
    scores = {key: np.empty_like(x) for key in NAMES}
    targets = {key: np.empty_like(x) for key in ("free", "monotone")}
    folds = []
    max_err = 0.
    for f, rec in enumerate(archived["folds"]):
        test = np.arange(15)%5 == f
        assert rec["test_blocks"] == np.flatnonzero(test).tolist()
        theta = np.array(rec["theta"])
        entries = {(None,0.): baseline(rec["noise_sd"]), **controls}
        best = {}
        for (k,d), target in entries.items():
            rows = make_rows(target, theta, gcols, state, half, v, y)
            if k is None:
                score = calc(fn, rows[test], (1.,0.))[2]
                np.testing.assert_allclose(score, expected[test], atol=1e-8, rtol=0.)
                scores["archive"][test] = score
            nll, pars = fit(fn, rows[~test])
            possible = ["free"]
            if k is None or d <= k/(1+k)+1e-12:
                possible.append("monotone")
            if d == 0.:
                possible.append("ordinary")
            for arm in possible:
                if arm in best and nll >= best[arm][0]-1e-11:
                    continue
                best[arm] = (nll, k, d, pars.copy())
        fold = {}
        for arm, (nll,k,d,pars) in best.items():
            target = entries[(k,d)]
            rows = make_rows(target, theta, gcols, state, half, v, y)
            held = calc(fn, rows[test], pars)[2]
            max_err = max(max_err, float(np.max(np.abs(held-python_scores(rows[test], pars)))))
            scores[arm][test] = held
            if arm in targets:
                targets[arm][test] = target[test]
            if arm == "free":
                readout = target if k is None else CIRCLE((1-d)*immediate(x,k)+d*previous(immediate(x,k)),paddle)
                r = make_rows(readout, theta, gcols, state, half, v, y)
                scores["readout"][test] = calc(fn, r[test], pars)[2]
            fold[arm] = dict(k=k, delay=d, gain=pars[0], momentum=pars[1], weights=None if k is None else kernels(k,d), train_nll=nll, heldout_nll=-held.mean())
        assert best["free"][0]<=best["monotone"][0]+1e-10
        folds.append(dict(heldout_blocks=np.flatnonzero(test).tolist(),models=fold))
    return scores, targets, folds, max_err


def paired(values):
    values = np.array(values)
    se = values.std(ddof=1)/np.sqrt(len(values))
    mean = values.mean()
    limit = student_t.ppf(.975, len(values)-1)*se
    return dict(mean=float(mean), ci95=[float(mean-limit),float(mean+limit)], wins=int((values>1e-10).sum()), ties=int((abs(values)<=1e-10).sum()), n=int(len(values)), p_two_sided=float(ttest_1samp(values,0).pvalue) if se>0 else 1.)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--subjects", type=int, default=30)
    args = parser.parse_args()
    pulse = check_filters()
    fn = build()
    data = engine.load_data(args.subjects)
    trials = rule.Trials(data)
    gate = tolerance.gate(trials)[0]
    states = trials.recent_fraction(tolerance.MEMORY)-rule.NEUTRAL_FRACTION
    archive = json.loads((ARCHIVE/"followup_results.json").read_text())["subjects"]
    with np.load(ARCHIVE/"followup_heldout.npz") as a:
        expected = a["scaled_ideal"]
        assert list(a["subjects"])[:args.subjects] == data.ids
    arrays, people, errors = {}, [], []
    for s, pid in enumerate(data.ids):
        assert archive[s]["subject"] == pid
        scores, targets, folds, err = estimate(fn, data, trials, gate, states, s, archive[s], expected[s])
        for k,val in {**scores, **{"target_"+k:v for k,v in targets.items()}}.items():
            arrays.setdefault(k,[]).append(val)
        people.append(dict(subject=pid, folds=folds))
        errors.append(err)
        print(f"Finished {s+1}/{len(data.ids)}", flush=True)
    arrays = {k:np.array(v) for k,v in arrays.items()}
    assert max(errors)<1e-8
    equivalence = np.amax(abs(arrays['free']-arrays['readout']))
    assert equivalence<1e-7, equivalence
    full = args.subjects==30
    if full:
        delta = arrays["free"]-arrays["monotone"]
        prior_move = trials.moved_last.astype(bool)
        has_history = np.broadcast_to(np.arange(99)>0,delta.shape)
        unique = {k:paired((arrays["free"]-arrays[k]).mean(axis=(1,2))) for k in ("archive","ordinary","monotone")}
        sub = {}
        for label, mask in (("previous_stay",has_history&~prior_move),("previous_move",has_history&prior_move)):
            n = mask.sum(axis=(1,2))
            sub[label] = {**paired((delta*mask).sum(axis=(1,2))[n>0]/n[n>0]),"observations":int(n.sum())}
        theta = [f["models"]["free"] for person in people for f in person["folds"]]
        with_k = [v for v in theta if v["k"] is not None]
        wt = np.array([v["weights"] for v in with_k])
        sep = abs(CIRCLE(arrays["target_free"],arrays["target_monotone"]))
        summary = dict(loss={k:float(-arrays[k].mean()) for k in NAMES},gain_free_over=unique,activity=sub,
            learned_filter_folds=len(with_k),rising_folds=int(np.sum(wt[:,1]>wt[:,0]+1e-10)),
            median_weights_given_linear_fit=np.median(wt,axis=0).tolist(),
            target_disagreement=dict(mean_deg=sep.mean(),gt5=int((sep>5).sum())),
            pulse_check=pulse,max_readout_disagreement_nats=equivalence,max_python_check=max(errors))
        (HERE/"results.json").write_text(json.dumps(dict(summary=summary,people=people),indent=1,allow_nan=False)+"\n")
        np.savez_compressed(HERE/"heldout.npz",subjects=data.ids, **arrays)
        print(json.dumps(summary, indent=2))
    else:
        print("Single-subject mode completed.", pulse, max(errors), equivalence)

if __name__ == "__main__":
    main()
