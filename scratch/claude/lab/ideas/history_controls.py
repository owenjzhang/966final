"""Idea 5, controls: is the reward-history effect really about reward?

Run from scratch/claude:  python3 -m lab.ideas.history_controls      (about 3 minutes, 2 processes)

history_tests.py found that, once recent movement is in the formula, recent
points add a little, with a POSITIVE weight: people move more after doing
well, not after doing badly. Recent points could stand in for other things:

  - the paddle: a narrow-paddle catch pays 10 and a wide one 5, so recent
    points are higher in stretches where the narrow paddle is in use;
  - the noise level: when the beam's noise is low (SD 10, hidden from the
    participant) catches are frequent, so recent points are high.

Each control is added to the same base, the current best formula plus recent
movement (half-life 4), on caught beams:

  catch rate   recent catches as +1 / -1, ignoring how many points they paid
  wide         whether the current paddle is the wide one
  low noise    whether the current trial's true noise SD is the low one
"""

import json

import numpy as np

from lab import fit, protocol
from lab.ideas import history_tests as H

THREADS = 2


def true_noise_sd():
    """[subject, block, trial] generating noise SD of every trial, read from the raw block files."""
    out = []
    for d in sorted(protocol.engine.DATA_DIR.glob("sub-*")):
        blocks = [json.loads(p.read_text()) for p in d.glob("*_block-*.json")]
        blocks.sort(key=lambda b: b["blockIdx"])
        out.append([b["hsd"] for b in blocks])
    return np.array(out, float)


HSD = true_noise_sd()


def features(s, f):
    ft = H.features(s, f)
    ft["catch_4"] = H.average_before(np.where(ft["caught"] > 0, 1.0, -1.0), 4)
    ft["low_noise"] = (HSD[s][:, :protocol.N_RESP] < 20).astype(float)
    ft["wide_now"] = ft["wide"]
    return ft


def run(label, text, keys, warm_base):
    model = H.with_columns(keys)
    res = fit.fit(model, features_fn=features, threads=THREADS, warm=fit.warm_from(warm_base, model))
    protocol.row(label, res.loss, model.n_params)
    names = model.names
    per_subject = np.median(res.theta, axis=1)
    protocol.save_result(label, res.loss, model.n_params, text,
                         median_theta=dict(zip(names, np.median(res.theta.reshape(-1, len(names)), axis=0))),
                         participants_positive_negative={n: [int((per_subject[:, j] > 0).sum()), int((per_subject[:, j] < 0).sum())]
                                                         for j, n in enumerate(names) if n.startswith("w_")})
    return res


if __name__ == "__main__":
    base = fit.fit(H.with_columns(["M_4"]), features_fn=features, threads=THREADS,
                   warm=fit.warm_from(H.BASE, H.with_columns(["M_4"])))
    out = {"M": base}
    out["M+R"] = run("idea5_control_points", "Check: base (best formula + recent movement) plus recent points; should equal idea5_movement_reward_h4.",
                     ["M_4", "R_4"], base)
    out["M+catch"] = run("idea5_control_catch_rate", "Base plus the recent catch rate (+1 catch, -1 miss), ignoring points.",
                         ["M_4", "catch_4"], base)
    out["M+wide"] = run("idea5_control_wide", "Base plus whether the current paddle is the wide one.", ["M_4", "wide_now"], base)
    out["M+low"] = run("idea5_control_low_noise", "Base plus whether the current trial's true noise SD is low.", ["M_4", "low_noise"], base)
    out["M+wide+R"] = run("idea5_control_wide_points", "Base plus the wide-paddle indicator and recent points.",
                          ["M_4", "wide_now", "R_4"], out["M+wide"])
    out["M+low+R"] = run("idea5_control_low_noise_points", "Base plus the low-noise indicator and recent points.",
                         ["M_4", "low_noise", "R_4"], out["M+low"])
    out["M+wide+low+R"] = run("idea5_control_wide_low_noise_points", "Base plus the wide-paddle and low-noise indicators and recent points.",
                              ["M_4", "wide_now", "low_noise", "R_4"], out["M+wide"])
    out["M+wide+low"] = run("idea5_control_wide_low_noise", "Base plus the wide-paddle and low-noise indicators.",
                            ["M_4", "wide_now", "low_noise"], out["M+wide"])
    np.savez(protocol.RESULTS / "idea5_control_losses.npz", **{k: v.loss for k, v in out.items()})

    def cmp(a, b):
        c = protocol.compare(out[a].loss, out[b].loss)
        return f"{c['mean']:+.4f} ± {c['se']:.4f} ({c['better']}/{c['worse']}, p={c['wilcoxon_p']:.3f})"
    print("\nWhat recent points add, in each setting:")
    print("  on top of recent movement:                          ", cmp("M+R", "M"))
    print("  recent catch rate instead of points:                ", cmp("M+catch", "M"))
    print("  on top of movement and the wide-paddle indicator:   ", cmp("M+wide+R", "M+wide"))
    print("  on top of movement and the low-noise indicator:     ", cmp("M+low+R", "M+low"))
    print("  on top of movement and both indicators:             ", cmp("M+wide+low+R", "M+wide+low"))
    print("What the indicators add on top of recent movement:")
    print("  wide paddle:", cmp("M+wide", "M"), "| low noise:", cmp("M+low", "M"), "| both:", cmp("M+wide+low", "M"))
