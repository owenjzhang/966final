"""Idea 6: does the size of the surprise change the belief? Confidence and evidence rules, scored like the table.

Run from scratch/claude:  python3 -m lab.ideas.confidence_models [position|paper] [names ...]

The hypothesis: a very improbable beam flattens the learner's belief (it will
react more to the next beams), an expected one sharpens it. The rule tested:

    log(confidence power after a beam) = level + slope * (|z| - 0.8)

where |z| is how far the beam landed from where the learner expected it, in
units of the spread it predicted (0.8 is the average for a well-calibrated
learner). slope < 0 is the hypothesis. The noise SD is refitted with it,
because a power applied after every beam does much the same job as the noise
SD; the level is free for the same reason, and the slope is what is tested.

The same hypothesis stated differently, also tested: the surprising beam itself
gets more weight (a bigger correction now) instead of a flatter belief afterwards:

    log(evidence multiplier of a beam) = slope * (|z| - 0.8)

Both go through the harness's bell-curve learner, which is exact for evidence
rules and approximate once a belief gets wider than about 45 degrees; the share
of such trials is reported for every fit.

Primary variant (chosen before fitting): P1, the confidence rule above on |z|,
with the current best move formula. Results go to lab/results/confidence_<base>_<name>.json.
"""

import sys
import time

import numpy as np

from lab import fit, gauss, protocol
from lab.ideas.landing_models import warm

THREADS = 2
Z_TYPICAL = 0.8
S_TYPICAL = -1.3          # typical value of the surprise term (minus log density, minus log 360)
LEVEL = (np.log(1 / 8), np.log(8.0))
SLOPE = (-1.5, 1.5)
NOISE = fit.LOG_NOISE_SD_BOUNDS


def learner(names, bounds, rule):
    return fit.gauss_learner(["log_noise_sd", *names], [NOISE, *bounds], [[np.log(17.0)] + [0.0] * len(names)], rule)


RULES = {
    # name: (description, new parameter names, bounds, rule(theta) -> run_fast arguments)
    "P1_power_by_z": (
        "Confidence power after each beam depends on its surprise |z| (level and slope fitted; primary)",
        ["power_level", "power_slope"], [LEVEL, SLOPE],
        lambda th: dict(noise_sd=np.exp(th[0]), log_power=th[1] - Z_TYPICAL * th[2], power_terms={"abs_z": th[2]})),
    "P2_power_slope_only": (
        "The same with the level fixed at 1: typical beams leave the belief alone",
        ["power_slope"], [SLOPE],
        lambda th: dict(noise_sd=np.exp(th[0]), log_power=-Z_TYPICAL * th[1], power_terms={"abs_z": th[1]})),
    "P3_power_by_log_density": (
        "Confidence power depends on the beam's minus log density under the prediction, instead of |z|",
        ["power_level", "power_slope"], [LEVEL, SLOPE],
        lambda th: dict(noise_sd=np.exp(th[0]), log_power=th[1] - S_TYPICAL * th[2], power_terms={"surprise": th[2]})),
    "E1_evidence_by_z": (
        "Evidence multiplier of each beam depends on its surprise |z| (a bigger or smaller correction now)",
        ["evidence_slope"], [SLOPE],
        lambda th: dict(noise_sd=np.exp(th[0]), log_evidence=-Z_TYPICAL * th[1], evidence_terms={"abs_z": th[1]})),
    "E2_evidence_by_log_density": (
        "Evidence multiplier depends on the beam's minus log density, instead of |z|",
        ["evidence_slope"], [SLOPE],
        lambda th: dict(noise_sd=np.exp(th[0]), log_evidence=-S_TYPICAL * th[1], evidence_terms={"surprise": th[1]})),
    "PE_both": (
        "Both rules at once: confidence power (level, slope) and evidence multiplier (slope) on |z|",
        ["power_level", "power_slope", "evidence_slope"], [LEVEL, SLOPE, SLOPE],
        lambda th: dict(noise_sd=np.exp(th[0]), log_power=th[1] - Z_TYPICAL * th[2], power_terms={"abs_z": th[2]},
                        log_evidence=-Z_TYPICAL * th[3], evidence_terms={"abs_z": th[3]})),
}

VARIATIONS = {
    "power_level": [0.0, -0.7], "power_slope": [0.0, -0.3, 0.3], "evidence_slope": [0.0, -0.3, 0.3],
    "log_noise_sd": [("plus", 0.0), ("plus", 0.6)],
}
MOVES = {"position": fit.position_move, "paper": fit.paper_move}


def wide_shares(res, rule):
    """Share of trials with a belief wider than 45 degrees, for each participant-fold's fitted learner."""
    d = protocol.data()
    out = np.empty(res.theta.shape[:2])
    for i, s in enumerate(res.subjects):
        for f in range(protocol.N_FOLDS):
            args = rule(res.theta[i, f])
            out[i, f] = gauss.wide_share(gauss.run_fast(d.obs[s], d.paddle[s], d.width[s], **args), args["noise_sd"])
    return out


def run(base_key, name):
    description, names, bounds, rule = RULES[name]
    base = fit.baseline_result(f"{base_key}_refit")
    model = fit.compose(MOVES[base_key](), learner=learner(names, bounds, lambda th, ft: rule(th)))
    variations = {n: VARIATIONS[n] for n in names}
    variations["log_noise_sd"] = VARIATIONS["log_noise_sd"]
    if len(names) == 3:   # three new numbers: fewer starts per number, to keep the run short
        variations.update(power_slope=[0.0, -0.3], evidence_slope=[0.0, 0.3])
    start = time.time()
    res = fit.fit(model, threads=THREADS, warm=warm(model, base, variations), only_warm=True)
    seconds = time.time() - start
    label = f"confidence_{base_key}_{name}"
    protocol.row(f"{name} [{base_key}]", res.loss, len(model.names), against=("paper", f"{base_key}_refit"))
    wide = wide_shares(res, rule)
    fitted = {}
    for k, n in enumerate(model.names):
        if n in names or n == "log_noise_sd":
            v = res.theta[:, :, k]
            per = np.median(v, axis=1)
            fitted[n] = {"median": float(np.median(v)), "q25": float(np.quantile(v, 0.25)), "q75": float(np.quantile(v, 0.75)),
                         "participants_below_0": int((per < 0).sum()), "participants_above_0": int((per > 0).sum()),
                         "fold_sd": float(v.std(axis=1, ddof=1).mean()), "between_sd": float(v.mean(axis=1).std(ddof=1)),
                         "folds_at_lower": int((v <= model.bounds[k][0] + 1e-6).sum()),
                         "folds_at_upper": int((v >= model.bounds[k][1] - 1e-6).sum())}
    gain = base.train_ll - res.train_ll   # negative: the new model fits training better
    print(f"    {seconds:.0f} s; training gain per fold {-gain.mean():.2f} nats; wide-belief share mean {wide.mean():.3f}, "
          f"max {wide.max():.3f}, folds over 5%: {(wide > 0.05).sum()}")
    for n, v in fitted.items():
        print(f"    {n:<16s} median {v['median']:+.3f} ({v['q25']:+.3f} to {v['q75']:+.3f}); participants below/above 0: "
              f"{v['participants_below_0']}/{v['participants_above_0']}; SD across a participant's folds {v['fold_sd']:.3f}, "
              f"between participants {v['between_sd']:.3f}; folds at bounds {v['folds_at_lower']}/{v['folds_at_upper']}")
    protocol.save_result(label, res.loss, len(model.names), description, fitted=fitted, seconds=seconds,
                         wide_share_mean=float(wide.mean()), wide_share_max=float(wide.max()),
                         folds_wide_over_5pct=int((wide > 0.05).sum()), train_gain_per_fold=float(-gain.mean()),
                         compared_with=f"{base_key}_refit",
                         vs_base=protocol.compare(res.loss, protocol.baselines()[f"{base_key}_refit"]))
    np.savez_compressed(protocol.CACHE / f"{label}.npz", theta=res.theta, heldout_ll=res.heldout_ll,
                        train_ll=res.train_ll, names=np.array(model.names), wide=wide)
    return res


if __name__ == "__main__":
    args = sys.argv[1:]
    bases = [a for a in args if a in MOVES] or ["position", "paper"]
    names = [a for a in args if a in RULES] or list(RULES)
    for base_key in bases:
        for name in names:
            run(base_key, name)
            sys.stdout.flush()
