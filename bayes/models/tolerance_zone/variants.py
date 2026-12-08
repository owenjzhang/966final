"""Controls for tolerance_zone: the same model with one piece changed at a time.

Run: python3 variants.py        (after evaluate.py; about 2 minutes; --threads N)

Every variant is fitted and scored exactly as tolerance_zone is, and compared
with it participant by participant. Positive differences mean the variant is
worse. Writes variants.json into this folder.

A   hidden Bayesian belief. The aim is a share of (the constant-noise
    learner's ideal location - the paddle) instead of a share of the last
    error; the learner's noise SD is chosen per fold from NOISE_SDS by the
    training fit. This is the model with a belief kept apart from the paddle.
A2  the same, with the paddle's edge applied to (ideal - paddle).
B   one share for the whole error (no edge).
C30, C60  the edge at a fixed 30 or 60 degrees for both paddle widths.
D   Bayesian-confidence control: one share per paddle width, no edge.
E   share_inside does not drift (no recent_gain).
F   no execution term (no min_move_deg).
G   the move decision without the recent share of stays.

Added after seeing A2's result, so not pre-declared:
A17, A2_17  A and A2 with the learner's noise SD fixed at 17, about what the
    constant_noise model fits (a learner that keeps a real memory of older beams).
H   tolerance_zone plus one more aim term: a share of (the previous beam - the paddle).
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from core import engine, rule  # noqa: E402

sys.path.insert(0, str(HERE))
import evaluate as final  # noqa: E402

NOISE_SDS = (2.0, 3.0, 5.0, 8.0, 12.0, 17.0, 25.0, 40.0, 60.0)


def split(signal, edge):
    """signal cut at `edge` degrees: the part inside, the part beyond."""
    size = np.abs(signal)
    return np.sign(signal) * np.minimum(size, edge), np.sign(signal) * np.maximum(size - edge, 0.0)


def ideal_shift(data, noise_sd):
    """The constant-noise learner's ideal location minus the paddle, [subject, block, response]."""
    shift = np.empty((*data.obs.shape[:2], data.obs.shape[2] - 1))
    setting = engine.constant_noise(noise_sd)
    for s in range(shift.shape[0]):
        for b in range(shift.shape[1]):
            ideal = engine.ideal_locations(data.obs[s, b], data.hit[s, b], setting)
            shift[s, b] = engine.circ_diff(ideal[:-1], data.paddle[s, b, :-1])
    return shift


def variants(data):
    """{name: (description, a Rule or a list of candidate Rules)}."""
    trials = rule.Trials(data)
    inside, outside = trials.split_at(trials.half)
    state = trials.recent_fraction(final.MEMORY) - rule.NEUTRAL_FRACTION
    gate = final.gate(trials)
    one_start = ({"share": 0.6}, {"share": 0.9})

    def make(aim_columns, aim_names, starts=final.AIM_STARTS, gate=gate, execution="minimum", label=""):
        return rule.Rule(*gate, np.stack(aim_columns, axis=-1), tuple(aim_names), starts, execution=execution, label=label)

    out = {}
    hidden, hidden_edge = [], []
    for sd in NOISE_SDS:
        d = ideal_shift(data, sd)
        hidden.append(make([d, state * d], ["share", "recent_gain"], one_start, label=f"noise_sd {sd:g}"))
        d_in, d_out = split(d, trials.half)
        hidden_edge.append(make([d_in, d_out, state * d_in], ["share_inside", "share_outside", "recent_gain"],
                                label=f"noise_sd {sd:g}"))
    out["A_hidden_belief"] = ("aim = share of (Bayesian ideal - paddle); noise SD chosen per fold", hidden)
    out["A2_hidden_belief_with_edge"] = ("as A, with the paddle's edge applied to (ideal - paddle)", hidden_edge)
    out["B_one_share"] = ("one share for the whole error", make([trials.error, state * trials.error],
                                                               ["share", "recent_gain"], one_start))
    for edge in (30.0, 60.0):
        fixed_in, fixed_out = trials.split_at(edge)
        out[f"C{edge:.0f}_edge_at_{edge:.0f}"] = (f"the edge at {edge:.0f} degrees for both widths",
                                                 make([fixed_in, fixed_out, state * fixed_in],
                                                      ["share_inside", "share_outside", "recent_gain"]))
    narrow, wide = trials.error * (1 - trials.wide), trials.error * trials.wide
    out["D_share_per_width"] = ("one share per paddle width, no edge",
                                make([narrow, wide, state * trials.error], ["share_narrow", "share_wide", "recent_gain"],
                                     ({"share_narrow": 0.6, "share_wide": 0.6}, {"share_narrow": 0.9, "share_wide": 0.9})))
    out["E_no_drift"] = ("share_inside does not drift", make([inside, outside], ["share_inside", "share_outside"]))
    out["F_no_execution_term"] = ("no min_move_deg", make([inside, outside, state * inside],
                                                          ["share_inside", "share_outside", "recent_gain"], execution=None))
    out["G_no_stay_history"] = ("move decision without the recent share of stays",
                                make([inside, outside, state * inside], ["share_inside", "share_outside", "recent_gain"],
                                     gate=final.gate(trials, history=False)))
    # Added after seeing A2's result.
    i17 = NOISE_SDS.index(17.0)
    out["A17_hidden_belief_sd17"] = ("as A, noise SD fixed at 17 (added later)", hidden[i17])
    out["A2_17_hidden_belief_with_edge_sd17"] = ("as A2, noise SD fixed at 17 (added later)", hidden_edge[i17])
    previous_beam = np.zeros(trials.error.shape)
    previous_beam[:, :, 1:] = engine.circ_diff(data.obs[:, :, :-2], data.paddle[:, :, 1:-1])
    out["H_previous_beam"] = ("tolerance_zone plus a share of (previous beam - paddle) (added later)",
                              make([inside, outside, state * inside, previous_beam],
                                   ["share_inside", "share_outside", "recent_gain", "share_previous_beam"]))
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--threads", type=int, default=engine.N_THREADS)
    parser.add_argument("--only", nargs="*", default=None)
    args = parser.parse_args()
    data = engine.load_data()
    keyboard = rule.keyboard_users(data)
    reference = json.loads((HERE / "results.json").read_text())
    assert [s["subject"] for s in reference["subjects"]] == data.ids
    base = np.array([s["heldout_log_loss"] for s in reference["subjects"]])
    path = HERE / "variants.json"
    results = json.loads(path.read_text())["variants"] if path.exists() and args.only else {}

    def paired(diff):
        return {"mean": float(diff.mean()), "sem": float(diff.std(ddof=1) / np.sqrt(len(diff))),
                "worse": int((diff > 0).sum()), "better": int((diff < 0).sum())}

    for name, (description, rules) in variants(data).items():
        if args.only and name not in args.only:
            continue
        rules = [rules] if isinstance(rules, rule.Rule) else rules
        fitted = rule.cross_validate(data, rules, args.threads)
        losses = fitted.losses
        diff = losses - base
        record = {
            "description": description,
            "fitted_parameters": len(rules[0].names) + (1 if len(rules) > 1 else 0),
            "heldout_log_loss_mean": float(losses.mean()),
            "heldout_log_loss_sem": float(losses.std(ddof=1) / np.sqrt(len(losses))),
            "minus_tolerance_zone": paired(diff),
            "minus_tolerance_zone_keyboard_users": paired(diff[keyboard]),
            "minus_tolerance_zone_other_users": paired(diff[~keyboard]),
            "seconds": fitted.seconds,
            "losses": losses.tolist(),
            "param_names": list(rules[0].names),
            "params": fitted.params.tolist(),   # [subject, fold, number]
        }
        if len(rules) > 1:
            record["chosen"] = [[rules[i].label for i in row] for row in fitted.chosen]
        results[name] = record
        d = record["minus_tolerance_zone"]
        print(f"{name:<28s} {losses.mean():.4f}   {d['mean']:+.4f} +- {d['sem']:.4f}   worse for {d['worse']}, better for {d['better']}"
              f"   ({fitted.seconds:.0f} s)", flush=True)
    results = {name: results[name] for name in variants(data) if name in results}  # in the order declared above
    path.write_text(json.dumps({"keyboard_users": keyboard.tolist(), "subjects": data.ids, "variants": results}, indent=1))


if __name__ == "__main__":
    main()
