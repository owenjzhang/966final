"""Idea 8: where the paddle lands when it moves. Landing rules and scatter shapes, scored like the table.

Run from scratch/claude:  python3 -m lab.ideas.landing_models [names ...]     (no names: every variant)

Every variant keeps the chance of moving at the current best formula
(response_by_position) and the learner fixed at constant_noise's fit, starts
from that formula's saved fit, and changes only what happens when the paddle
does move:

  where the move is aimed   default: the learner's ideal location
  how it scatters           default: one bell curve (von Mises) of width move_sd_deg

The primary test (chosen before any fitting) is L2: the aim is a mix of the
ideal location and the beam, with a weight that depends on the learner's
surprise. The rival explanation for the same misfit is the scatter's shape
(S1 to S3). Combinations show whether the two are separate improvements.

Results go to lab/results/landing_<name>.json.
"""

import itertools
import sys
import time

import numpy as np

from lab import fit, gauss, protocol

cd = protocol.circ_diff
BASE = fit.baseline_result("position")
MOVE = fit.position_move()
THREADS = 2
Z_TYPICAL = 0.8      # the mean of |z| for a well-calibrated bell curve
LOG_KAPPA_RANGE = (np.log(1e-3), np.log(3e4))


def clipped_abs_z(ft):
    return np.minimum(np.abs(ft["z"]), 4.0)


# --- where a move is aimed ---------------------------------------------------------------

def aim_beam():
    """L1: a fixed mix of the ideal location and the beam."""
    return fit.Part(["mix_beam"], [(-1.0, 2.0)], [[0.0]],
                    lambda th, ft: ft["ideal"] + th[0] * cd(ft["beam"], ft["ideal"]))


def aim_beam_surprise():
    """L2 (primary): the weight on the beam depends on the learner's surprise, |z|."""
    def fn(th, ft):
        w = th[0] + th[1] * (clipped_abs_z(ft) - Z_TYPICAL)
        return ft["ideal"] + w * cd(ft["beam"], ft["ideal"])
    return fit.Part(["mix_beam", "mix_beam_surprise"], [(-1.0, 2.0), (-1.0, 1.0)], [[0.0, 0.0]], fn)


def aim_beam_outcome():
    """L3: separate weights on the beam after a caught and after a missed beam."""
    def fn(th, ft):
        w = np.where(ft["caught"] > 0.5, th[0], th[1])
        return ft["ideal"] + w * cd(ft["beam"], ft["ideal"])
    return fit.Part(["mix_beam_caught", "mix_beam_missed"], [(-1.0, 2.0)] * 2, [[0.0, 0.0]], fn)


def aim_beam_error():
    """L4: the weight on the beam depends on the error relative to the paddle (r, capped at 2)."""
    def fn(th, ft):
        w = th[0] + th[1] * (np.minimum(ft["r"], 2.0) - 0.7)
        return ft["ideal"] + w * cd(ft["beam"], ft["ideal"])
    return fit.Part(["mix_beam", "mix_beam_error"], [(-1.0, 2.0), (-2.0, 2.0)], [[0.0, 0.0]], fn)


def aim_three():
    """L5: a mix of three points: the ideal location, the beam, and the old paddle location."""
    def fn(th, ft):
        return ft["ideal"] + th[0] * cd(ft["beam"], ft["ideal"]) + th[1] * cd(ft["prev"], ft["ideal"])
    return fit.Part(["mix_beam", "mix_old"], [(-1.0, 2.0), (-1.0, 1.5)], [[0.0, 0.0]], fn)


def aim_three_error():
    """L6: the three-point mix, with both weights depending on the relative error."""
    def fn(th, ft):
        x = np.minimum(ft["r"], 2.0) - 0.7
        return (ft["ideal"] + (th[0] + th[2] * x) * cd(ft["beam"], ft["ideal"])
                + (th[1] + th[3] * x) * cd(ft["prev"], ft["ideal"]))
    return fit.Part(["mix_beam", "mix_old", "mix_beam_error", "mix_old_error"],
                    [(-1.0, 2.0), (-1.0, 1.5), (-2.0, 2.0), (-2.0, 2.0)], [[0.0] * 4], fn)


def aim_three_surprise():
    """L7 (added after seeing L5): the three-point mix, with the weight on the beam depending on surprise."""
    def fn(th, ft):
        w = th[0] + th[2] * (clipped_abs_z(ft) - Z_TYPICAL)
        return ft["ideal"] + w * cd(ft["beam"], ft["ideal"]) + th[1] * cd(ft["prev"], ft["ideal"])
    return fit.Part(["mix_beam", "mix_old", "mix_beam_surprise"], [(-1.0, 2.0), (-1.0, 1.5), (-1.0, 1.0)],
                    [[0.0] * 3], fn)


def aim_three_error_surprise():
    """L8 (added after seeing L6): L6 plus a surprise term on the beam's weight."""
    def fn(th, ft):
        x = np.minimum(ft["r"], 2.0) - 0.7
        w = th[0] + th[2] * x + th[4] * (clipped_abs_z(ft) - Z_TYPICAL)
        return ft["ideal"] + w * cd(ft["beam"], ft["ideal"]) + (th[1] + th[3] * x) * cd(ft["prev"], ft["ideal"])
    return fit.Part(["mix_beam", "mix_old", "mix_beam_error", "mix_old_error", "mix_beam_surprise"],
                    [(-1.0, 2.0), (-1.0, 1.5), (-2.0, 2.0), (-2.0, 2.0), (-1.0, 1.0)], [[0.0] * 5], fn)


def aim_old():
    """L9 (added after seeing L5): a mix of the ideal location and the old paddle location only."""
    return fit.Part(["mix_old"], [(-1.0, 1.5)], [[0.0]],
                    lambda th, ft: ft["ideal"] + th[0] * cd(ft["prev"], ft["ideal"]))


def aim_no_learner():
    """L10 (added after seeing L5): no learner at all. The aim is a fixed fraction of the way from the old paddle location to the beam."""
    return fit.Part(["rate"], [(-0.5, 1.5)], [[0.6]], lambda th, ft: ft["prev"] + th[0] * cd(ft["beam"], ft["prev"]))


def aim_no_learner_error():
    """L11 (added after seeing L6): no learner; the fraction depends on the relative error."""
    def fn(th, ft):
        return ft["prev"] + (th[0] + th[1] * (np.minimum(ft["r"], 2.0) - 0.7)) * cd(ft["beam"], ft["prev"])
    return fit.Part(["rate", "rate_error"], [(-0.5, 1.5), (-2.0, 2.0)], [[0.6, 0.0]], fn)


# --- how a move scatters around its aim ------------------------------------------------------
# fn(theta, feat, delta, log_kappa, aim) -> log density per degree of landing delta degrees from the aim.

def _two_widths(delta, log_kappa, share_logit, log_ratio):
    narrow = fit.von_mises_logpdf(delta, np.exp(np.clip(log_kappa, *LOG_KAPPA_RANGE)))
    wide = fit.von_mises_logpdf(delta, np.exp(np.clip(log_kappa - log_ratio, *LOG_KAPPA_RANGE)))
    q = 1 / (1 + np.exp(-share_logit))
    return np.logaddexp(np.log1p(-q) + narrow, np.log(q) + wide)


def _distance_kappa(log_kappa, slope, ft, aim):
    distance = np.abs(cd(aim, ft["prev"]))                  # how far the move has to go
    return log_kappa - 2 * slope * np.log1p(distance / 15.0)   # scatter SD grows as (1 + distance / 15) ** slope


def scatter_two():
    """S1: two widths. Most moves land with a narrow scatter; a share lands with a much wider one."""
    return fit.Part(["wide_share_logit", "wide_log_ratio"], [(-8.0, 3.0), (0.2, 9.0)], [[-2.5, 2.5]],
                    lambda th, ft, delta, lk, aim: _two_widths(delta, lk, th[0], th[1]))


def scatter_distance():
    """S2: one width, growing with the distance from the old paddle location to the aim."""
    def fn(th, ft, delta, lk, aim):
        return fit.von_mises_logpdf(delta, np.exp(np.clip(_distance_kappa(lk, th[0], ft, aim), *LOG_KAPPA_RANGE)))
    return fit.Part(["scatter_distance"], [(-0.5, 2.5)], [[0.0]], fn)


def scatter_two_distance():
    """S3: two widths, both growing with the distance the move has to go."""
    def fn(th, ft, delta, lk, aim):
        return _two_widths(delta, _distance_kappa(lk, th[2], ft, aim), th[0], th[1])
    return fit.Part(["wide_share_logit", "wide_log_ratio", "scatter_distance"],
                    [(-8.0, 3.0), (0.2, 9.0), (-0.5, 2.5)], [[-2.5, 2.5, 0.0]], fn)


# --- putting a variant together ------------------------------------------------------------

def build(aim=None, scatter=None, learner=None):
    """A model: position formula for moving, plus an aim and a scatter. Optional refitted noise SD."""
    parts_before = ([learner] if learner else []) + [MOVE] + ([aim] if aim else [])
    names = [n for p in parts_before for n in p.names] + ["log_kappa"] + (scatter.names if scatter else [])
    bounds = [b for p in parts_before for b in p.bounds] + [LOG_KAPPA_RANGE] + (scatter.bounds if scatter else [])
    n_l = len(learner.names) if learner else 0
    n_m = n_l + len(MOVE.names)
    n_a = n_m + (len(aim.names) if aim else 0)

    def loglik(theta, ft):
        theta = np.asarray(theta, float)
        if learner is not None:
            ft = {**ft, **learner.fn(theta[:n_l], ft)}
        p = np.clip(MOVE.fn(theta[n_l:n_m], ft), 1e-12, 1 - 1e-12)
        target = ft["ideal"] if aim is None else aim.fn(theta[n_m:n_a], ft)
        delta = cd(ft["nxt"], target)
        if scatter is None:
            landing = fit.von_mises_logpdf(delta, np.exp(np.clip(theta[n_a], *LOG_KAPPA_RANGE)))
        else:
            landing = scatter.fn(theta[n_a + 1:], ft, delta, theta[n_a], target)
        return np.logaddexp(np.log(p) + landing, np.log1p(-p) + ft["log_stay"])

    start = ([learner.starts[0]] if learner else [[]])[0] + list(MOVE.starts[1]) + (aim.starts[0] if aim else []) \
        + [fit.LOG_KAPPA_STARTS[0]] + (scatter.starts[0] if scatter else [])
    return fit.Model(names, bounds, [start], loglik)


def warm(model, base, variations):
    """Starts for `model`: `base`'s fit, with each combination of `variations` ({name: [values]}) for the others.

    A value given as ("plus", d) is added to the base's fitted value of that name.
    """
    old = {n: k for k, n in enumerate(base.names)}
    keys = list(variations)
    default = dict(zip(model.names, model.starts[0]))

    def fn(s, f):
        theta = base.theta[s, f]
        out = []
        for combo in itertools.product(*(variations[k] for k in keys)):
            vals = {n: (theta[old[n]] if n in old else default[n]) for n in model.names}
            for k, v in zip(keys, combo):
                vals[k] = vals[k] + v[1] if isinstance(v, tuple) else v
            lo, hi = np.array(model.bounds, float).T
            out.append(list(np.clip([vals[n] for n in model.names], lo, hi)))
        return out
    return fn


VARIATIONS = {
    "mix_beam": [0.0, 0.25], "mix_beam_surprise": [0.0, 0.15, -0.15], "mix_beam_caught": [0.0, 0.25],
    "mix_beam_missed": [0.0, 0.25], "mix_beam_error": [0.0, -0.4], "mix_old": [0.0, 0.2],
    "mix_old_error": [0.0], "wide_share_logit": [-2.5, -1.0], "wide_log_ratio": [2.5],
    "rate": [0.6, 0.9], "rate_error": [0.0, 0.3],
    "scatter_distance": [0.0, 0.6], "log_kappa": [("plus", 0.0), ("plus", 0.8)],
}

VARIANTS = {
    # name: (description, aim, scatter)
    "L1_fixed_mix": ("Aim is a fixed mix of the ideal location and the beam", aim_beam, None),
    "L2_mix_by_surprise": ("Aim is a mix of ideal and beam; the weight on the beam depends on surprise (primary)",
                           aim_beam_surprise, None),
    "L3_mix_by_outcome": ("Aim is a mix of ideal and beam; separate weights after a catch and after a miss",
                          aim_beam_outcome, None),
    "L4_mix_by_error": ("Aim is a mix of ideal and beam; the weight depends on the error relative to the paddle",
                        aim_beam_error, None),
    "L5_three_point": ("Aim is a mix of the ideal location, the beam and the old paddle location", aim_three, None),
    "L6_three_point_by_error": ("Three-point mix with both weights depending on the relative error",
                                aim_three_error, None),
    "L7_three_point_by_surprise": ("Three-point mix with the weight on the beam depending on surprise (added later)",
                                   aim_three_surprise, None),
    "L8_three_point_error_surprise": ("Three-point mix by error (L6) plus a surprise term on the beam's weight (added later)",
                                      aim_three_error_surprise, None),
    "L9_old_only": ("Aim is a mix of the ideal location and the old paddle location (added later)", aim_old, None),
    "L10_no_learner": ("No learner: aim is a fixed fraction of the way from the old paddle location to the beam (added later)",
                       aim_no_learner, None),
    "L11_no_learner_by_error": ("No learner: that fraction depends on the relative error (added later)",
                                aim_no_learner_error, None),
    "S1_two_widths": ("Scatter has two widths: a narrow one and a share of much wider landings", None, scatter_two),
    "S2_scatter_by_distance": ("Scatter grows with the distance the move has to go", None, scatter_distance),
    "S3_two_widths_by_distance": ("Two widths, both growing with the distance the move has to go",
                                  None, scatter_two_distance),
    "C1_L2_plus_S3": ("Mix by surprise (L2) with the two-width, distance-dependent scatter (S3)",
                      aim_beam_surprise, scatter_two_distance),
    "C2_L5_plus_S3": ("Three-point mix (L5) with the two-width, distance-dependent scatter (S3)",
                      aim_three, scatter_two_distance),
    "C3_L6_plus_S3": ("Three-point mix by error (L6) with the two-width, distance-dependent scatter (S3)",
                      aim_three_error, scatter_two_distance),
}


def split_loss(heldout_ll):
    """Held-out loss on moved responses and on stays, pooled over responses."""
    d = protocol.data()
    moved = np.abs(cd(d.paddle[:, :, 1:], d.paddle[:, :, :-1])) > 1e-9
    return float(-heldout_ll[moved].mean()), float(-heldout_ll[~moved].mean())


def run(name, base=BASE, against="position", learner=None, label=None):
    description, aim, scatter = VARIANTS[name]
    model = build(aim() if aim else None, scatter() if scatter else None, learner)
    new = [n for n in model.names if n not in base.names]
    variations = {n: VARIATIONS[n] for n in new}
    if scatter is not None:
        variations["log_kappa"] = VARIATIONS["log_kappa"]
    start = time.time()
    res = fit.fit(model, threads=THREADS, warm=warm(model, base, variations), only_warm=True)
    seconds = time.time() - start
    label = label or f"landing_{name}"
    n_params = len(model.names) + (0 if learner is None else 0)
    protocol.row(name if label.startswith("landing_" + name) else label, res.loss, n_params, against=("paper", against))
    moved, stayed = split_loss(res.heldout_ll)
    fitted = {n: {"median": float(np.median(res.theta[:, :, k])),
                  "q25": float(np.quantile(res.theta[:, :, k], 0.25)), "q75": float(np.quantile(res.theta[:, :, k], 0.75)),
                  "participants_above_0": int((np.median(res.theta[:, :, k], axis=1) > 0).sum()),
                  "fold_sd": float(res.theta[:, :, k].std(axis=1, ddof=1).mean()),
                  "between_sd": float(res.theta[:, :, k].mean(axis=1).std(ddof=1))}
              for k, n in enumerate(model.names) if n in new or n == "log_kappa"}
    print(f"    moved responses {moved:.4f}, stays {stayed:.4f}; {seconds:.0f} s; "
          + "; ".join(f"{n} {v['median']:+.2f} ({v['q25']:+.2f} to {v['q75']:+.2f})" for n, v in fitted.items()))
    protocol.save_result(label, res.loss, n_params, description, loss_moved=moved, loss_stayed=stayed,
                         fitted=fitted, seconds=seconds, compared_with=against,
                         vs_base=protocol.compare(res.loss, protocol.baselines()[against]))
    np.savez_compressed(protocol.CACHE / f"{label}.npz", theta=res.theta, heldout_ll=res.heldout_ll,
                        train_ll=res.train_ll, names=np.array(model.names))
    return res


def run_refit(name):
    """The same variant with the learner's noise SD refitted too (bell-curve learner), against position_refit.

    Shows how much of a landing rule's gain is just a different learning rate.
    """
    return run(name, base=fit.baseline_result("position_refit"), against="position_refit",
               learner=fit.noise_learner(), label=f"landing_{name}_noise_refit")


if __name__ == "__main__":
    args = sys.argv[1:]
    refit = "--refit" in args
    names = [a for a in args if a != "--refit"] or list(VARIANTS)
    if not refit:
        moved, stayed = split_loss(BASE.heldout_ll)
        protocol.row("position (base)", BASE.loss, len(BASE.names))
        print(f"    moved responses {moved:.4f}, stays {stayed:.4f}", flush=True)
    for name in names:
        (run_refit if refit else run)(name)
        sys.stdout.flush()
