"""Idea 5: reward history. Do people move more, or learn faster, when they have been doing badly lately?

Run from scratch/claude:  python3 -m lab.ideas.history_tests            (about 15 minutes, 2 processes)
                          python3 -m lab.ideas.history_tests --quick    (6 participants)

Two running averages, both looking only at what came BEFORE the current trial
(the current trial's outcome is already in the formula), restarted each block
and corrected so that early in a block they are a true average of what there is:

  R_h   recent points, in tens (+1 narrow catch, +0.5 wide catch, -1 miss), half-life h trials
  M_h   recent movement (1 = the paddle moved on that response), half-life h responses

The current best formula ("position") already has the single previous response
(moved_last_time). A longer movement memory is the fair comparison for a
reward memory of the same length, because misses cause moves, so the two
histories are correlated.

All history terms act on caught beams only, like the baseline's own
previous-response term, except in the two "every response" variants.

Decided before looking at results:
  primary (move probability)  position + R_4                      idea5_reward_h4
  primary (beyond movement)   position + M_4 + R_4 against position + M_4
  primary (learner)           evidence multiplied by exp(-k * R_4), noise SD refitted   idea5_evidence_reward_h4
"""

import sys

import numpy as np

from lab import fit, protocol

QUICK = "--quick" in sys.argv
SUBJECTS = list(range(0, 30, 5)) if QUICK else None
THREADS = 2
HALF_LIVES = (2, 4, 8, 16)
BASE = fit.baseline_result("position")


def average_before(x, half_life):
    """Running average of x over the entries before each position, [block, n] -> [block, n].

    Weights halve every `half_life` steps back; the result is a true weighted
    average of what is available, and 0 at a block's first position.
    """
    lam = 0.5 ** (1.0 / half_life)
    out = np.zeros(x.shape)
    total = np.zeros(x.shape[0])
    weight = 0.0
    for t in range(1, x.shape[1]):
        total = lam * total + x[:, t - 1]
        weight = lam * weight + 1.0
        out[:, t] = total / weight
    return out


def features(s, f):
    """fit.features plus the history columns for every half-life."""
    ft = fit.features(s, f)
    received_T = np.where(ft["caught_T"] > 0, np.where(ft["wide_T"] > 0, 0.5, 1.0), -1.0)
    ft["received10"] = ft["received"] / 10.0
    for h in HALF_LIVES:
        ft[f"R_{h}"] = average_before(ft["received10"], h)
        ft[f"M_{h}"] = average_before(ft["moved"], h)
        ft[f"R_{h}_T"] = average_before(received_T, h)       # [block, 100], for learner rules
    return ft


def logistic_move(log_odds):
    return fit.MOVE_FLOOR + (1 - 2 * fit.MOVE_FLOOR) * 0.5 * (1 + np.tanh(0.5 * log_odds))


def with_columns(keys, scope="caught", drop_moved_last=False):
    """The baseline formula plus one weight per history column named in keys."""
    def columns(ft):
        c = ft["caught"]
        gate = c if scope == "caught" else 1.0
        base = [c, c * ft["r"]] + ([] if drop_moved_last else [c * ft["moved_last_time"]]) + [1 - c]
        return base + [gate * ft[k] for k in keys]
    names = ["floor", "slope"] + ([] if drop_moved_last else ["moved_last_time"]) + ["after_miss"] + [f"w_{k}" for k in keys]
    rows = [[0, 0, 0, 0], [-3, 5, 2, 3], [-1, 2, 1, 2], [-5, 8, 2, 6], [2, 2, 0, 4], [-3, 5, 2, -2], [-8, 3, 3, 3]]
    if drop_moved_last:
        rows = [[r[0], r[1], r[3]] for r in rows]
    return fit.compose(fit.columns_move(columns, names, [r + [0.0] * len(keys) for r in rows]))


def fitted_decay(kinds):
    """The baseline plus, for each kind in kinds ("R", "M"), a weight and a fitted half-life."""
    source = {"R": "received10", "M": "moved"}
    names = ["floor", "slope", "moved_last_time", "after_miss"]
    for k in kinds:
        names += [f"w_{k}", f"log_half_life_{k}"]
    bounds = [(-12, 12)] * 4 + [(-12, 12), (np.log(0.5), np.log(60.0))] * len(kinds)

    def fn(th, ft):
        c = ft["caught"]
        log_odds = th[0] * c + th[1] * c * ft["r"] + th[2] * c * ft["moved_last_time"] + th[3] * (1 - c)
        for i, k in enumerate(kinds):
            log_odds = log_odds + th[4 + 2 * i] * c * average_before(ft[source[k]], np.exp(th[5 + 2 * i]))
        return logistic_move(log_odds)
    return fit.compose(fit.Part(names, bounds, [[0, 0, 0, 0] + [0, np.log(4.0)] * len(kinds)], fn))


def warm_fitted(model, fixed_fits, kinds):
    """Starts for a fitted-decay model: the fixed half-life fits of the same kinds, one per half-life."""
    def warm(s, f):
        i = fixed_fits[HALF_LIVES[0]].subjects.index(s)
        starts = []
        for h, res in fixed_fits.items():
            got = dict(zip(res.names, res.theta[i, f]))
            start = [got["floor"], got["slope"], got["moved_last_time"], got["after_miss"]]
            for k in kinds:
                start += [got[f"w_{k}_{h}"], np.log(h)]
            starts.append(start + [got["log_kappa"]])
        return starts
    return warm


def report(label, text, model, res, extra=None):
    names = model.names
    theta = res.theta.reshape(-1, len(names))
    if QUICK:
        c = protocol.compare(res.loss, protocol.baselines()["position"][SUBJECTS])
        print(f"{label:<34s} {model.n_params} {res.loss.mean():.4f}  vs position on the same 6: {c['mean']:+.4f} ± {c['se']:.4f}")
        return
    protocol.row(label, res.loss, model.n_params)
    per_subject = np.median(res.theta, axis=1)
    signs = {n: [int((per_subject[:, j] > 0).sum()), int((per_subject[:, j] < 0).sum())]
             for j, n in enumerate(names) if n.startswith("w_")}
    protocol.save_result(label, res.loss, model.n_params, text,
                         median_theta=dict(zip(names, np.median(theta, axis=0))),
                         participants_positive_negative=signs, **(extra or {}))


def run(label, text, model, warm_base=BASE, **kw):
    warm = None if warm_base is None else fit.warm_from(warm_base, model)
    res = fit.fit(model, features_fn=features, subjects=SUBJECTS, threads=THREADS, warm=warm, **kw)
    report(label, text, model, res)
    return res


def learner_run(label, text, h, move, base_name, refit_name):
    learner = fit.gauss_learner(
        ["log_noise_sd", "k_reward"], [fit.LOG_NOISE_SD_BOUNDS, (-3.0, 3.0)], [[np.log(17.0), 0.0]],
        lambda th, ft: dict(noise_sd=np.exp(th[0]), log_evidence=-th[1] * ft[f"R_{h}_T"]))
    model = fit.compose(move, learner=learner)
    res = fit.fit(model, features_fn=features, subjects=SUBJECTS, threads=THREADS,
                  warm=fit.learner_warm(fit.baseline_result(base_name), extra=[0.0]), only_warm=True)
    k = res.theta[:, :, 1]
    per_subject = np.median(k, axis=1)
    if QUICK:
        c = protocol.compare(res.loss, protocol.baselines()[refit_name][SUBJECTS])
        print(f"{label:<34s} {model.n_params} {res.loss.mean():.4f}  vs {refit_name} on the same 6: {c['mean']:+.4f} ± {c['se']:.4f}  median k {np.median(k):+.3f}")
    else:
        protocol.row(label, res.loss, model.n_params, against=("paper_refit", "position_refit"))
        print(f"    k: median {np.median(k):+.3f}, quartiles {np.quantile(k, .25):+.3f} to {np.quantile(k, .75):+.3f}; "
              f"participants with k > 0.02: {(per_subject > 0.02).sum()}, < -0.02: {(per_subject < -0.02).sum()}; "
              f"folds at a bound: {(np.abs(k) > 2.999).sum()}")
        protocol.save_result(label, res.loss, model.n_params, text, refit_baseline=refit_name,
                             vs_refit=protocol.compare(res.loss, protocol.baselines()[refit_name]),
                             k_median=float(np.median(k)), k_quartiles=np.quantile(k, [0.25, 0.75]).tolist(),
                             k_positive_participants=int((per_subject > 0.02).sum()),
                             k_negative_participants=int((per_subject < -0.02).sum()),
                             k_at_bound_folds=int((np.abs(k) > 2.999).sum()))
    return res


if __name__ == "__main__":
    out = {}
    # (a) reward history added to the baseline, and (c) movement memory, alone and with reward history.
    fixed = {"R": {}, "M": {}, "MR": {}}
    for h in HALF_LIVES:
        tag = "PRIMARY. " if h == 4 else ""
        fixed["R"][h] = out[f"R_{h}"] = run(f"idea5_reward_h{h}", f"{tag}Baseline plus recent points (half-life {h} trials), on caught beams.",
                                            with_columns([f"R_{h}"]))
        fixed["M"][h] = out[f"M_{h}"] = run(f"idea5_movement_h{h}", f"Baseline plus recent movement (half-life {h} responses), on caught beams.",
                                            with_columns([f"M_{h}"]))
        fixed["MR"][h] = out[f"MR_{h}"] = run(f"idea5_movement_reward_h{h}", f"{tag}Baseline plus recent movement and recent points (both half-life {h}), on caught beams.",
                                              with_columns([f"M_{h}", f"R_{h}"]), warm_base=fixed["M"][h])
    # (b) in place of the previous-response term.
    out["R_for_moved"] = run("idea5_reward_h4_for_moved_last", "Recent points (half-life 4) in place of the previous-response term.",
                             with_columns(["R_4"], drop_moved_last=True), warm_base=None)
    out["M_for_moved"] = run("idea5_movement_h4_for_moved_last", "Recent movement (half-life 4) in place of the previous-response term.",
                             with_columns(["M_4"], drop_moved_last=True), warm_base=None)
    out["no_history"] = run("idea5_no_history", "The baseline without its previous-response term (no history at all).",
                            with_columns([], drop_moved_last=True), warm_base=None)
    # History acting on every response, not only after caught beams.
    out["R_all"] = run("idea5_reward_h4_every_response", "Baseline plus recent points (half-life 4) acting on every response, missed beams included.",
                       with_columns(["R_4"], scope="all"))
    out["MR_all"] = run("idea5_movement_reward_h4_every_response", "Baseline plus recent movement and recent points (half-life 4) acting on every response.",
                        with_columns(["M_4", "R_4"], scope="all"))
    out["M_all"] = run("idea5_movement_h4_every_response", "Baseline plus recent movement (half-life 4) acting on every response.",
                       with_columns(["M_4"], scope="all"))
    # Fitted half-lives.
    for kinds, key in ((("R",), "R"), (("M",), "M"), (("M", "R"), "MR")):
        model = fitted_decay(kinds)
        res = fit.fit(model, features_fn=features, subjects=SUBJECTS, threads=THREADS,
                      warm=warm_fitted(model, fixed[key], kinds), only_warm=True)
        label = {"R": "idea5_reward_fitted_half_life", "M": "idea5_movement_fitted_half_life",
                 "MR": "idea5_movement_reward_fitted_half_lives"}[key]
        text = {"R": "Baseline plus recent points with a fitted half-life.",
                "M": "Baseline plus recent movement with a fitted half-life.",
                "MR": "Baseline plus recent movement and recent points, each with its own fitted half-life."}[key]
        out[f"fit_{key}"] = res
        if QUICK:
            report(label, text, model, res)
        else:
            protocol.row(label, res.loss, model.n_params)
            half = {k: np.exp(res.theta[:, :, model.names.index(f"log_half_life_{k}")]) for k in kinds}
            protocol.save_result(label, res.loss, model.n_params, text,
                                 half_life_median={k: float(np.median(v)) for k, v in half.items()},
                                 half_life_quartiles={k: np.quantile(v, [0.25, 0.75]).tolist() for k, v in half.items()},
                                 median_theta=dict(zip(model.names, np.median(res.theta.reshape(-1, len(model.names)), axis=0))))
            for k, v in half.items():
                print(f"    fitted half-life of {k}: median {np.median(v):.1f}, quartiles {np.quantile(v, .25):.1f} to {np.quantile(v, .75):.1f}")
    # (d) learner side: recent losses raise the weight on new evidence.
    for h in HALF_LIVES:
        tag = "PRIMARY (learner side). " if h == 4 else ""
        out[f"L_{h}"] = learner_run(f"idea5_evidence_reward_h{h}", f"{tag}Evidence multiplied by exp(-k * recent points, half-life {h}); current best move formula; noise SD refitted.",
                                    h, fit.position_move(), "position", "position_refit")
    out["L_4_paper"] = learner_run("idea5_evidence_reward_h4_paper", "Evidence multiplied by exp(-k * recent points, half-life 4); the paper's move formula; noise SD refitted.",
                                   4, fit.paper_move(), "paper", "paper_refit")

    if not QUICK:
        np.savez(protocol.RESULTS / "idea5_losses.npz", **{k: v.loss for k, v in out.items()})
