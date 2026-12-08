"""Rebuild the ten-model comparison from per-trial held-out log densities."""

import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import ttest_1samp


HERE = Path(__file__).resolve().parent
# Directory, proposed model, original baseline, mechanism comparison, rival label.
MODELS = [
    ("boundary_encoding", "encoding", "archived", "transient", "Immediate bias only"),
    ("credit_assignment", "primary", "null", "rival", "Smooth geometry at the alternative width"),
    ("evidence_threshold", "signed", "ordinary", "duration", "Latest beam and time since last move"),
    ("explore_after_loss", "miss", "null", "amplitude", "Same movement scatter without loss gating"),
    ("failure_reset", "loss", "null", "angular", "Reset triggered by angular surprise"),
    ("local_edge_policy", "jump_ll", "original_ll", "continuous_ll", "Continuous position and move history"),
    ("policy_switch", "full", "authors", "blind", "Persistent policies without a loss term"),
    ("regret_policy", "repair", "null", "fixed", "Same correction with fixed tolerance"),
    ("reward_trace", "signed", "null", "blind", "Unsigned attraction to previous locations"),
    ("stay_memory", "stay", "null", "general", "Action-independent retention"),
]


def contrast(gains):
    test = ttest_1samp(gains, 0.0)
    interval = test.confidence_interval()
    return {
        "gain": gains.mean(),
        "ci_low": interval.low,
        "ci_high": interval.high,
        "p": test.pvalue,
        "better": int((gains > 1e-9).sum()),
        "tied": int((np.abs(gains) <= 1e-9).sum()),
        "worse": int((gains < -1e-9).sum()),
    }


def holm(rows, prefix):
    indices = sorted(range(len(rows)), key=lambda i: rows[i][prefix + "_p"])
    previous = 0.0
    for rank, i in enumerate(indices):
        corrected = min(1.0, (len(rows) - rank) * rows[i][prefix + "_p"])
        previous = max(previous, corrected)
        rows[i][prefix + "_holm_p"] = previous


def main():
    source = HERE.parents[1] / "models/constant_noise/results.json"
    archive = json.loads(source.read_text())["subjects"]
    ids = [person["subject"] for person in archive]
    reference = np.array([person["heldout_log_loss"] for person in archive])
    rows = []
    for name, model, original, rival, label in MODELS:
        with np.load(HERE / name / "heldout.npz") as trial:
            assert trial["subjects"].tolist() == ids
            losses = {}
            for key in (model, original, rival):
                scores = trial[key]
                assert scores.shape == (30, 15, 99) and np.isfinite(scores).all()
                losses[key] = -scores.mean(axis=(1, 2))
        np.testing.assert_allclose(losses[original], reference, atol=1e-7, rtol=0)
        row = {"model": name, "loss": losses[model].mean(), "rival": label,
               "rival_loss": losses[rival].mean()}
        for prefix, other in (("baseline", original), ("rival", rival)):
            comparison = contrast(losses[other] - losses[model])
            row.update({f"{prefix}_{k}": value for k, value in comparison.items()})
        rows.append(row)
    for prefix in ("baseline", "rival"):
        holm(rows, prefix)
    rows.sort(key=lambda row: row["loss"])
    with (HERE / "comparison.csv").open("w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
