"""Checks of the harness against numbers we already have. Run: python3 -m lab.verify

1. The three reference formulas refitted here against the engine's results.
2. The bell-curve learner (gauss.py) against the engine's grid learner:
   ideal locations, per-trial quantities, and held-out log loss, for
   constant_noise, evidence_mult and confidence_by_outcome at the engine's
   fitted settings; then with the learner's own parameters fitted inside the
   harness.
"""

import time

import numpy as np

from . import exact, fit, gauss, protocol
from .protocol import circ_diff

d = protocol.data()
S = len(d.ids)
BASE = protocol.baselines()


def spread(diff, label):
    a = np.abs(diff).ravel()
    print(f"   {label:<34s} mean {a.mean():.3f}  median {np.median(a):.3f}  95th pct {np.quantile(a, .95):.2f}  "
          f"99th {np.quantile(a, .99):.2f}  max {a.max():.1f}  over 0.5: {np.mean(a > 0.5):.2%}  over 2: {np.mean(a > 2):.2%}")


def losses_with(ideal_fn, move):
    """Held-out loss per participant when the learner's ideal locations come from ideal_fn(s, f)."""
    res = fit.fit(fit.compose(move), features_fn=lambda s, f: fit.features_with(s, {"ideal": ideal_fn(s, f)}))
    return res.loss


def main():
    print("1. Reference formulas refitted in the harness (learner fixed at constant_noise's fit)")
    for key, name in (("paper", "constant_noise"), ("outcome", "response_by_outcome"), ("position", "response_by_position")):
        gap = BASE[key] - BASE[f"engine:{name}"]
        print(f"   {key:<9s} harness {BASE[key].mean():.5f}   engine's {name} {BASE['engine:' + name].mean():.5f}   "
              f"largest per-participant gap {np.abs(gap).max():.1e}")
    q = exact.cached()
    print(f"   exact learner quantities: ideal locations from the reference's beliefs differ from the engine's by at most "
          f"{float(q['ideal_vs_engine_max_diff']):.1e} degrees over {q['ideal'].size} trials")

    print("\n2a. Bell-curve learner against the grid learner, constant_noise's fitted noise SD (all folds, all trials)")
    noise = protocol.fold_values("constant_noise", "noise_sd")
    g = {k: np.empty(q["ideal"].shape) for k in ("ideal", "surprise", "expected_points", "rpe", "pred_sd")}
    start = time.time()
    for s in range(S):
        for f in range(protocol.N_FOLDS):
            out = gauss.run_fast(d.obs[s], d.paddle[s], d.width[s], noise[s, f], round_ideal=True)
            for k in g:
                g[k][s, f] = out[k]
    per_run = (time.time() - start) / (S * protocol.N_FOLDS)
    slow = gauss.run(d.obs[3], d.paddle[3], d.width[3], noise[3, 0], round_ideal=True)
    fast = gauss.run_fast(d.obs[3], d.paddle[3], d.width[3], noise[3, 0], round_ideal=True)
    print(f"   one participant, 15 blocks: {per_run * 1e3:.2f} ms compiled (run_fast); the plain Python version (run) "
          f"agrees to {max(float(np.abs(fast[k] - slow[k]).max()) for k in fast):.0e}")
    spread(circ_diff(g["ideal"], q["ideal"]), "ideal location (deg)")
    spread(circ_diff(g["ideal"], q["ideal"])[:, :, :, 5:], "  same, after a block's first 5 trials")
    for lo, hi in ((0, 5), (5, 10), (10, 20), (20, 61)):
        sel = (noise >= lo) & (noise < hi)
        if sel.any():
            spread(circ_diff(g["ideal"], q["ideal"])[sel], f"  noise SD {lo} to {hi} ({sel.sum()} folds)")
    spread(g["surprise"] - q["surprise"], "surprise (nats)")
    spread(g["expected_points"] - q["expected_points"], "expected points")
    spread(g["pred_sd"] - q["pred_sd"], "predictive SD (deg)")
    print(f"   correlation with the exact values: surprise {np.corrcoef(g['surprise'].ravel(), q['surprise'].ravel())[0, 1]:.5f}, "
          f"rpe {np.corrcoef(g['rpe'].ravel(), (q['received'] - q['expected_points']).ravel())[0, 1]:.5f}")

    print("\n2b. Held-out log loss with the bell-curve learner's ideal locations in place of the grid learner's")
    print("    (learner settings fixed at the engine's fitted values; response parameters refitted here both ways)")
    hit = d.hit
    cases = [
        ("constant_noise", {}, fit.paper_move()),
        ("constant_noise + position formula", {}, fit.position_move()),
        ("evidence_mult", {"mult": "miss_evidence_mult"}, fit.paper_move()),
        ("confidence_by_outcome", {"powers": ("miss_power", "catch_power")}, fit.paper_move()),
    ]
    for label, spec, move in cases:
        model = label.split(" +")[0]
        sd = protocol.fold_values(model, "noise_sd")
        mult = protocol.fold_values(model, spec["mult"]) if "mult" in spec else None
        powers = [protocol.fold_values(model, k) for k in spec["powers"]] if "powers" in spec else None

        def gauss_ideal(s, f):
            evidence = None if mult is None else np.log(np.where(hit[s] == 1, 1.0, mult[s, f]))
            power = None if powers is None else np.log(np.where(hit[s] == 1, powers[1][s, f], powers[0][s, f]))
            return gauss.run_fast(d.obs[s], d.paddle[s], d.width[s], sd[s, f], log_evidence=evidence, log_power=power,
                                  round_ideal=True)["ideal"]

        def grid_ideal(s, f):
            mults = () if mult is None else (mult[s, f], 1.0)
            pw = () if powers is None else (powers[0][s, f], powers[1][s, f])
            return exact.engine_ideal(d.obs[s], sd[s, f], hit[s], mults, pw)

        a, b = losses_with(gauss_ideal, move), losses_with(grid_ideal, move)
        diffs = np.concatenate([circ_diff(gauss_ideal(s, f), grid_ideal(s, f)).ravel() for s in range(0, S, 3) for f in (0, 3)])
        print(f"   {label:<36s} grid learner {b.mean():.5f}   bell-curve {a.mean():.5f}   difference {np.mean(a - b):+.5f} "
              f"± {np.std(a - b, ddof=1) / np.sqrt(S):.5f}   largest per-participant {np.abs(a - b).max():.4f}"
              + (f"   engine's own {BASE['engine:' + model].mean():.5f}" if "+" not in label else ""))
        spread(diffs, "  ideal location (deg), sample")

    print("\n2c. Learner parameters fitted inside the harness with the bell-curve learner (smooth, not on a lattice)")
    log_sd = fit.LOG_NOISE_SD_BOUNDS
    sd_starts = [[np.log(6.0)], [np.log(17.0)], [np.log(35.0)]]
    noise_only = lambda: fit.gauss_learner(["log_noise_sd"], [log_sd], sd_starts, lambda th, ft: dict(noise_sd=np.exp(th[0])))
    with_mult = fit.gauss_learner(
        ["log_noise_sd", "log_miss_mult"], [log_sd, (np.log(1 / 64), np.log(64.0))], [s + [0.0] for s in sd_starts],
        lambda th, ft: dict(noise_sd=np.exp(th[0]), log_evidence=np.where(ft["caught_T"] > 0, 0.0, th[1])))
    cn_noise = np.log(protocol.fold_values("constant_noise", "noise_sd"))

    def warm_for(base_key, extra):
        """Start from the fixed-learner fit of the response formula, at three noise SDs."""
        base = fit.baseline_result(base_key)
        return lambda s, f: [[sd] + extra + list(base.theta[s, f])
                             for sd in (cn_noise[s, f], np.log(6.0), np.log(35.0))]

    runs = (("constant_noise, every start", noise_only(), fit.paper_move(), "constant_noise", None),
            ("constant_noise, three warm starts", noise_only(), fit.paper_move(), "constant_noise", warm_for("paper", [])),
            ("response_by_position, three warm starts", noise_only(), fit.position_move(), "response_by_position",
             warm_for("position", [])),
            ("evidence_mult, three warm starts", with_mult, fit.paper_move(), "evidence_mult", warm_for("paper", [0.0])))
    for label, learner, move, engine_name, warm in runs:
        start = time.time()
        res = fit.fit(fit.compose(move, learner=learner), warm=warm, only_warm=warm is not None)
        e = BASE[f"engine:{engine_name}"]
        print(f"   {label:<40s} harness {res.loss.mean():.5f}   engine {e.mean():.5f}   difference {np.mean(res.loss - e):+.5f} "
              f"± {np.std(res.loss - e, ddof=1) / np.sqrt(S):.5f}   largest per-participant {np.abs(res.loss - e).max():.4f}   "
              f"({time.time() - start:.0f} s, 4 processes)", flush=True)


if __name__ == "__main__":
    main()
