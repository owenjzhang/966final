"""Print the paired comparisons and fitted values from a results file.

Run:  uv run --with numpy python bayes/width_choice/summarise.py [results.json]
"""

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PAIRS = [  # (model, the model it is compared with)
    ("bayes", "stick"), ("bayes", "last_error"), ("bayes", "ideal_observer_stick"),
    ("bayes", "own_errors_calibrated"), ("bayes", "q_chosen"), ("bayes", "q_fictive"),
    ("bayes_miss_step", "bayes"), ("bayes_miss_mult", "bayes"), ("bayes_miss_response", "bayes"),
    ("free_shape", "bayes"), ("free_shape_miss_step", "free_shape"), ("free_shape_other_edge", "free_shape"),
    ("free_shape_by_width", "free_shape"),
    ("ideal_observer_miss_step", "ideal_observer_stick"), ("ideal_observer_other_edge", "ideal_observer_stick"),
    ("ideal_observer_own_error", "ideal_observer_stick"),
    ("ideal_observer_own_error_miss_step", "ideal_observer_own_error"),
]
SHOW = {"bayes": ["e_const", "e_sq", "hazard_logit", "beta", "stick"], "bayes_miss_step": ["e_sq", "e_miss"],
        "bayes_miss_mult": ["log_mult"], "bayes_miss_response": ["resp_miss"],
        "free_shape_miss_step": ["e_miss"], "free_shape_other_edge": ["e_other_edge"],
        "ideal_observer_miss_step": ["io_miss"], "ideal_observer_own_error_miss_step": ["io_abs_error", "io_miss"],
        "q_chosen": ["rate_logit", "beta"], "q_fictive": ["rate_logit", "beta"]}


def main():
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "results.json"
    R = json.loads(path.read_text())
    M, reg = R["models"], np.array(R["regular_switcher"])
    loss = lambda k: np.array(M[k]["per_participant"])
    print(f"{path.name}: penalty {R['penalty']}, {len(reg)} participants, {reg.sum()} regular switchers\n")
    print(f"{'model':36s} {'all 30':>16s} {'regular 18':>12s} {'rare 12':>9s}")
    for k in M:
        x = loss(k)
        print(f"{k:36s} {x.mean():.4f} ± {x.std(ddof=1) / np.sqrt(x.size):.4f} {x[reg].mean():12.4f} {x[~reg].mean():9.4f}")
    print("\ngain in held-out log loss (positive = first model better), mean ± s.e.m., participants better")

    def gain(a, b, mask):
        d = (loss(b) - loss(a))[mask]
        return f"{d.mean():+.4f} ± {d.std(ddof=1) / np.sqrt(d.size):.4f} ({(d > 0).sum()}/{d.size})"
    for a, b in PAIRS:
        print(f"{a:36s} vs {b:26s} regular {gain(a, b, reg):26s} all {gain(a, b, np.ones_like(reg))}")
    print("\nfitted values, regular switchers (each participant's median over folds; then median and quartiles over participants)")
    for k, names in SHOW.items():
        P = np.median(np.array(M[k]["params"]), axis=1)[reg]
        for n in names:
            x = P[:, M[k]["param_names"].index(n)]
            print(f"  {k:36s} {n:13s} {np.median(x):+.2f} ({np.percentile(x, 25):+.2f} to {np.percentile(x, 75):+.2f}), above zero for {(x > 0).sum()}/{x.size}")


if __name__ == "__main__":
    main()
