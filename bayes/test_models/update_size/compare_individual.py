"""Rebuild the participant-level comparison from out-of-fold, trial-level log densities."""

import csv
from pathlib import Path

import numpy as np

from compare import paired

HERE = Path(__file__).resolve().parent
# Each tuple names the archive, signed model, matched unsigned model and ordinary model.
MODELS = {
    "Constant weights": ("free_ab/heldout", "free", "blind", "neutral"),
    "Distance beyond paddle edge": ("free_ab_size/individual/heldout", "size", "blind_size", "neutral"),
    "Miss relative to paddle movement": ("free_fraction/individual_heldout", "fraction", "shared", "neutral"),
    "Relative miss with fitted scale": ("free_fraction/individual_heldout", "tuned_fraction", "tuned_shared", "neutral"),
    "Memory for earlier errors": ("free_memory/heldout", "dynamic", "blind", "unity"),
    "Confidence in error attribution": ("free_credit/heldout", "credit", "pooled", "neutral"),
    "Counterfactual previous update": ("free_policy_gradient/heldout", "free", "unsigned", "neutral"),
    "Regularized constant weights": ("free_ab/regularized/heldout", "free_one", "blind_one", "neutral"),
    "Immediate report only": ("free_readout/person_heldout", "ab", "shared", "unity"),
    "Richer action model": ("rich_ab/individual/heldout", "free", "shared", "neutral"),
    "Change-point replication": ("transfer_ab/individual/heldout", "free", "equal", "unity"),
}


def write_csv(name, rows):
    with (HERE / name).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def main():
    rows, person_rows = [], []
    with np.load(HERE / "free_ab/heldout.npz") as base:
        reference = base["neutral"]
        reference_ids = base["subjects"].tolist()
    for model, (path, signed_key, unsigned_key, baseline_key) in MODELS.items():
        with np.load(HERE / (path + ".npz")) as saved:
            ids = saved["subjects" if "subjects" in saved else "ids"].tolist()
            signed, unsigned, baseline = (saved[key] for key in (signed_key, unsigned_key, baseline_key))
        assert len(set(ids)) == 30
        for arr in (signed, unsigned, baseline):
            assert arr.shape == (30, 15, 99) and np.isfinite(arr).all()
        if model != "Change-point replication":
            assert ids == reference_ids
            if model != "Richer action model":
                np.testing.assert_allclose(baseline, reference, atol=2e-10, rtol=0)
        delta = signed - unsigned
        rows.append(dict(model=model, signed_loss=-signed.mean(), unsigned_loss=-unsigned.mean(),
                         baseline_loss=-baseline.mean(), **paired(delta),
                         gain_over_baseline=(signed - baseline).mean()))
        person_rows.extend(dict(model=model, participant=pid, signed_loss=-s.mean(),
                                unsigned_loss=-u.mean(), baseline_loss=-b.mean(), gain=(s-u).mean())
                           for pid, s, u, b in zip(ids, signed, unsigned, baseline, strict=True))
    write_csv("individual_model_comparison.csv", rows)
    write_csv("individual_model_losses.csv", person_rows)
    for r in rows:
        print(f"{r['model']:34s} {r['signed_loss']:.6f} vs {r['unsigned_loss']:.6f}"
              f"  gain {r['gain']:+.6f} [{r['low']:+.6f}, {r['high']:+.6f}]")


if __name__ == "__main__":
    main()
