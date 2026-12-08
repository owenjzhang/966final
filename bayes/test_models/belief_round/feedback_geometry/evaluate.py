"""Out-of-block signed carryover of the just-catch/just-miss boundary."""
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
BAYES = HERE.parents[2]
WORK = BAYES.parents[2] / "codex/966-final-bayes/belief_round/feedback_geometry"
WORK.mkdir(parents=True, exist_ok=True)
for key in ("TMPDIR", "XDG_CACHE_HOME", "CLANG_MODULE_CACHE_PATH"):
    os.environ[key] = str(WORK)
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"
sys.path.insert(0, str(BAYES))
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, i0e
from scipy.stats import t
from core import engine, rule
from models.tolerance_zone import evaluate as tolerance

engine.BUILD_DIR = WORK
ARCHIVE = BAYES / "test_models/visible_target"
FOLD = np.arange(15) % 5
CUTS = (.55, 1., 1.45)
PRIOR_SD = 4.
ARMS = ("smooth", "step", "inner_placebo", "outer_placebo", "points", "width_interaction")


def lag(x):
    prev = np.zeros_like(x)
    prev[:, 1:] = x[:, :-1]
    return prev


def local(error, half, c):
    diff = abs(error) / half - c
    taper = np.sign(error) * np.maximum(0, 1 - abs(diff) / .25)
    ramp = taper * np.clip(diff / .20, -.5, .5)
    step = taper * ((diff >= 0).astype(float) - .5)
    return taper, ramp, step


def features(error, half, move, innovation):
    narrow = (half < 45).astype(float)
    wide = 1 - narrow
    # Circular innovations have no direction before a block's first beam.
    old_e = np.clip(error / 30, -3, 3)
    old_z = np.clip(innovation / 30, -3, 3)
    base = [lag(np.clip(move / 30, -3, 3)), lag(old_z), lag(old_e * narrow), lag(old_e * wide)]
    names = ["signed_previous_move", "old_signed_innovation", "old_error_narrow", "old_error_wide"]
    curr = local(error, half, 1.)
    for label, feat in zip(("taper", "ramp", "step"), curr):
        base.append(feat)
        names.append("current_" + label)
    for c in CUTS:
        taper, ramp, step = local(error, half, c)
        for width_label, width in (("narrow", narrow), ("wide", wide)):
            for label, feat in (("taper", taper), ("ramp", ramp)):
                base.append(lag(feat * width))
                names.append(f"old_{c}_{width_label}_{label}")
    jump = {c: lag(local(error, half, c)[2]) for c in CUTS}
    step = jump[1.]
    # A unit coefficient corresponds to a narrow jump of one degree.
    extras = dict(smooth=[], step=[step], inner_placebo=[jump[.55]], outer_placebo=[jump[1.45]],
                  points=[step * lag(narrow + .75 * wide)],
                  width_interaction=[step, step * lag(wide - .5)])
    return {arm: np.stack(base + extra, axis=-1) for arm, extra in extras.items()}, names


def log_vm(angle, k):
    return k * (np.cos(np.deg2rad(angle)) - 1) - np.log(360 * i0e(k))


def ordinary(params, observed, cols, gate, error):
    x = np.asarray(params)
    p_move = expit(np.clip(rule._dot(gate, x[:5]), -rule.LOGIT_CLIP, rule.LOGIT_CLIP))
    intended = rule._dot(cols, x[5:8])
    mu = np.sign(intended) * np.hypot(intended, np.exp(x[8]))
    var = np.exp(2 * (x[9] + x[12] * np.log1p(abs(mu) / 15)))
    k1 = 3283 / (1 + var)
    k2 = 3283 / (1 + var * np.exp(2 * x[10]))
    k_copy = 3283 / (1 + np.exp(2 * x[14]))
    wide = expit(x[11])
    copy = expit(x[13]) if x[13] > -25 else 0.
    fixed = np.log1p(-p_move) + log_vm(observed, 3283.)
    if copy > 0:
        fixed = np.logaddexp(fixed, np.log(p_move * copy) + log_vm(observed - x[15] * error, k_copy))
    wn = p_move * (1-copy) * (1-wide)
    ww = p_move * (1-copy) * wide
    ln1 = np.log(wn) - np.log(360 * i0e(k1))
    ln2 = np.log(ww) - np.log(360 * i0e(k2))
    return np.stack([observed-mu, k1, k2, fixed, ln1, ln2], axis=-1), mu


def evaluate(theta, features, components, gradient=False):
    gap, k1, k2, fixed, ln1, ln2 = components.T
    d = np.deg2rad(gap - rule._dot(features, theta))
    c = np.cos(d) - 1
    a, b = ln1 + k1*c, ln2 + k2*c
    ll = np.logaddexp(fixed, np.logaddexp(a, b))
    if not gradient:
        return ll
    derivative = (np.exp(a-ll)*k1 + np.exp(b-ll)*k2) * np.sin(d) * np.pi/180
    return -ll.sum() + .5 * (theta @ theta)/PRIOR_SD**2, -rule._dot(features.T, derivative) + theta/PRIOR_SD**2


def fit(design, components, init):
    result = minimize(evaluate, init, args=(design, components, True), method="L-BFGS-B", jac=True,
                      options=dict(maxiter=400, ftol=2e-12, gtol=2e-5))
    if not result.success:
        raise RuntimeError(result.message)
    return result.x, float(result.fun)


def paired(x):
    x = np.asarray(x)
    mean = x.mean()
    se = x.std(ddof=1) / np.sqrt(len(x))
    half = se * t.ppf(.975, len(x)-1)
    return dict(mean=mean, se=se, ci95=[mean-half, mean+half], n=len(x), better=int((x>0).sum()),
                p=float(2*t.sf(abs(mean/se), len(x)-1)) if se else 1.)


def selected(values, mask):
    v = [a[m].mean() for a, m in zip(values, mask) if m.any()]
    return dict(responses=int(mask.sum()), **paired(v))


def main():
    data = engine.load_data()
    trials = rule.Trials(data)
    archive = json.loads((ARCHIVE/"results.json").read_text())["subjects"]
    reference = np.load(ARCHIVE/"heldout.npz")["scaled_beam"]
    state = trials.recent_fraction(5) - rule.NEUTRAL_FRACTION
    gate = tolerance.gate(trials)[0]
    shape = trials.error.shape
    scores = {arm: np.empty(shape) for arm in ("archived", *ARMS)}
    near = np.zeros(shape, bool)
    prior_r, prior_w = np.zeros(shape), np.zeros(shape)
    first_move = np.zeros(shape)
    separation = np.zeros(shape)
    shifts = np.zeros(shape)
    records = []
    max_diff = 0.
    max_grad_error = 0.
    for s, row in enumerate(archive):
        assert row["subject"] == data.ids[s]
        obs, paddle, error, half, move = data.obs[s], data.paddle[s], trials.error[s], trials.half[s], trials.move[s]
        prior_r[s], prior_w[s], first_move[s] = lag(abs(error)/half), lag(2*half), lag(move)
        near[s] = abs(prior_r[s]-1) <= .1+1e-12
        record = dict(subject=data.ids[s], folds=[])
        ideal_cache = {}
        for f, fold in enumerate(row["folds"]):
            test = FOLD==f
            train = ~test
            assert np.flatnonzero(test).tolist() == fold["test_blocks"]
            sd = fold["noise_sd"]
            if sd not in ideal_cache:
                settings = engine.constant_noise(sd)
                ideal_cache[sd] = np.array([engine.ideal_locations(b, np.zeros(len(b), np.uint8), settings)
                                            for b in obs])
            ideal = ideal_cache[sd]
            delta = engine.circ_diff(ideal[:, :-1], paddle[:, :-1])
            innovation = np.zeros_like(delta)
            innovation[:, 1:] = engine.circ_diff(obs[:, 1:-1], ideal[:, :-2])
            inside = np.clip(delta, -half, half)
            cols = np.stack([inside, delta-inside, state[s]*inside], axis=-1)
            density, mu = ordinary(fold["models"]["scaled_beam"]["theta"], move, cols, gate[s], error)
            design, labels = features(error, half, move, innovation)
            flat = lambda a, mask: np.ascontiguousarray(a[mask].reshape(-1, a.shape[-1]))
            fit_density, test_density = flat(density, train), flat(density, test)
            start = np.zeros(len(labels))
            scores["archived"][s,test] = evaluate(start, flat(design["smooth"],test), test_density).reshape(3,99)
            diff = abs(scores["archived"][s,test] - reference[s,test]).max()
            max_diff = max(max_diff, diff)
            assert diff < 1e-6, diff
            detail = dict(test_blocks=fold["test_blocks"], noise_sd=sd, fits={})
            for arm in ARMS:
                x = design[arm]
                x_fit, x_test = flat(x, train), flat(x, test)
                if arm != "smooth":
                    start = np.r_[null, np.zeros(x.shape[-1]-len(null))]
                if arm == "width_interaction":
                    start = np.r_[shared_step, 0.]
                th, obj = fit(x_fit, fit_density, start)
                if arm == "smooth":
                    null = th
                if arm == "step":
                    shared_step = th
                    shifts[s,test] = x[test, :, -1]*th[-1]
                    separation[s,test] = th[-1]*np.maximum(0, 1-abs(prior_r[s,test]-1)/.25)
                scores[arm][s,test] = evaluate(th, x_test, test_density).reshape(3,99)
                detail["fits"][arm] = dict(coefs=th.tolist(), train_objective=obj,
                                           heldout_nll=-scores[arm][s,test].mean())
                assert obj <= evaluate(start, x_fit, fit_density, True)[0] + 1e-6
                if s==0 and f==0 and arm=="step":
                    direction = np.cos(np.arange(len(th)))
                    grad = evaluate(th, x_fit, fit_density, True)[1] @ direction
                    eps = .0001
                    diff = (evaluate(th+eps*direction, x_fit, fit_density, True)[0] -
                            evaluate(th-eps*direction, x_fit, fit_density, True)[0])/(2*eps)
                    max_grad_error = abs(diff-grad)
                    assert max_grad_error < 1e-5
            record["folds"].append(detail)
        record["loss"] = {k: -v[s].mean() for k,v in scores.items()}
        record["near_gain"] = (scores["step"][s] - scores["smooth"][s])[near[s]].mean()
        records.append(record)
        print(f"Finished {s+1}/{len(archive)}", flush=True)
    summary = dict(loss={k:-v.mean() for k,v in scores.items()}, gains={})
    masks = dict(all=np.ones(shape,bool), near=near, just_catch=near & (prior_r<1),
                 just_miss=near & (prior_r>=1), near_narrow=near & (prior_w<90),
                 near_wide=near & (prior_w>90), near_first_stay=near & (abs(first_move)<=1e-9),
                 near_first_move=near & (abs(first_move)>1e-9))
    for a in ARMS[1:]:
        gain = scores[a] - scores["smooth"]
        summary["gains"][a+"_over_smooth"] = {k:selected(gain,m) for k,m in masks.items()}
    for a,c in zip(("inner_placebo","outer_placebo"), (.55,1.45)):
        mask = (abs(prior_r-c)<=.10+1e-12) & (prior_w>0)
        summary["gains"][a+"_over_smooth"]["near_placebo"] = selected(scores[a]-scores["smooth"], mask)
    summary["gains"]["step_over_points"] = {k:selected(scores["step"]-scores["points"],m)
                                            for k,m in masks.items()}
    summary["gains"]["interaction_over_step"] = {k:selected(scores["width_interaction"]-scores["step"],m)
                                                 for k,m in masks.items()}
    summary["degrees"] = {"signed_jump_at_edge": paired([np.mean([f["fits"]["step"]["coefs"][-1]
                                                            for f in r["folds"]]) for r in records]),
                          "signed_gap_at_near_edge": selected(separation,near),
                          "abs_gap_at_near_edge": selected(abs(separation),near)}
    for width, sign in [("narrow",-.5), ("wide",.5)]:
        summary["degrees"]["interaction_"+width] = paired([np.mean([
            f["fits"]["width_interaction"]["coefs"][-2]+sign*f["fits"]["width_interaction"]["coefs"][-1]
            for f in r["folds"]]) for r in records])
    summary["degrees"]["wide_minus_narrow"] = paired([np.mean([f["fits"]["width_interaction"]["coefs"][-1]
                                                              for f in r["folds"]]) for r in records])
    summary["checks"] = dict(max_abs_parent_logscore_error=max_diff, gradient_error=max_grad_error)
    np.savez_compressed(HERE/"heldout.npz", subjects=data.ids, original_relative_error=prior_r,
                        original_width=prior_w, first_displacement=first_move, near_edge=near,
                        step_displacement=shifts, controlled_gap_degrees=separation, **scores)
    (HERE/"results.json").write_text(json.dumps(dict(summary=summary,
        shared_coefficient_names=labels, subjects=records), allow_nan=False, indent=1)+"\n")

if __name__=="__main__":
    main()
