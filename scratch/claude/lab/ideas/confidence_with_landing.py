"""Ideas 6 and 8 together: does surprise-weighted evidence survive once the landing point is modelled?

Run from scratch/claude:  python3 -m lab.ideas.confidence_with_landing            (the comparison)
                          python3 -m lab.ideas.confidence_with_landing --check    (exact spot check of E1)

confidence_models.py found that weighting each beam's evidence by its surprise
(E1) improves the fit by about 0.009, and landing_models.py found a gain of the
same size from letting surprise shift where a move is aimed (L2), which
disappeared once the aim also depended on the old paddle location and the size
of the error (L6, L8). This asks the same of E1: with the L6 landing rule in
place, does the evidence rule still add anything?

  A   L6 landing rule, noise SD refitted                    (the comparison)
  B   L6 landing rule, noise SD refitted, plus the evidence rule of E1

--check compares the bell-curve learner's ideal locations under fitted E1 rules
with the exact grid learner given the same per-trial evidence multipliers.
"""

import sys
import time
from types import SimpleNamespace

import numpy as np

from lab import exact, fit, gauss, protocol
from lab.ideas.confidence_models import RULES, learner
from lab.ideas.landing_models import aim_three_error, build, split_loss, warm

THREADS = 2


def l6_base():
    """The saved L6 fit with constant_noise's noise SD in front, as something to start from."""
    z = np.load(protocol.CACHE / "landing_L6_three_point_by_error.npz", allow_pickle=True)
    noise = np.log(protocol.fold_values("constant_noise", "noise_sd"))[:, :, None]
    return SimpleNamespace(names=["log_noise_sd", *z["names"]], theta=np.concatenate([noise, z["theta"]], axis=2),
                           subjects=list(range(30)))


def compare():
    base = l6_base()
    out = {}
    for label, part, variations in (
            ("A_L6_noise_refit", fit.noise_learner(), {"log_noise_sd": [("plus", 0.0), ("plus", -0.5)]}),
            ("B_L6_evidence_by_z", learner(*RULES["E1_evidence_by_z"][1:3], lambda th, ft: RULES["E1_evidence_by_z"][3](th)),
             {"log_noise_sd": [("plus", 0.0), ("plus", -0.5)], "evidence_slope": [0.0, 0.2]})):
        model = build(aim_three_error(), None, part)
        start = time.time()
        res = fit.fit(model, threads=THREADS, warm=warm(model, base, variations), only_warm=True)
        out[label] = res
        protocol.row(label, res.loss, len(model.names), against=("paper", "position_refit"))
        moved, stayed = split_loss(res.heldout_ll)
        print(f"    moved responses {moved:.4f}, stays {stayed:.4f}; {time.time() - start:.0f} s")
        np.savez_compressed(protocol.CACHE / f"confidence_landing_{label}.npz", theta=res.theta,
                            heldout_ll=res.heldout_ll, train_ll=res.train_ll, names=np.array(model.names))
        sys.stdout.flush()
    a, b = out["A_L6_noise_refit"], out["B_L6_evidence_by_z"]
    c = protocol.compare(b.loss, a.loss)
    slope = b.theta[:, :, b.names.index("evidence_slope")]
    per = np.median(slope, axis=1)
    print(f"evidence rule on top of the L6 landing rule: {c['mean']:+.4f} ± {c['se']:.4f} ({c['better']}/{c['worse']}, "
          f"p={c['wilcoxon_p']:.3f}); slope median {np.median(slope):+.3f}, participants below/above 0: "
          f"{(per < 0).sum()}/{(per > 0).sum()}")
    protocol.save_result("confidence_landing_B_L6_evidence_by_z", b.loss, len(b.names),
                         "L6 landing rule with noise SD refitted, plus evidence weighted by surprise (E1)",
                         vs_L6_noise_refit=c, loss_L6_noise_refit=float(a.loss.mean()),
                         slope_median=float(np.median(slope)))
    protocol.save_result("confidence_landing_A_L6_noise_refit", a.loss, len(a.names),
                         "L6 landing rule (three-point mix by error) with the noise SD refitted")


def check():
    """Bell-curve learner against the exact grid learner under fitted per-trial evidence multipliers."""
    z = np.load(protocol.CACHE / "confidence_position_E1_evidence_by_z.npz", allow_pickle=True)
    names = list(z["names"])
    d = protocol.data()
    rule = RULES["E1_evidence_by_z"][3]
    slopes = z["theta"][:, :, names.index("evidence_slope")]
    # The six participant-folds with the steepest fitted slopes (either sign), plus two typical ones.
    order = np.argsort(-np.abs(slopes[:, 0]))
    diffs = []
    for s in list(order[:4]) + list(order[14:16]):
        th = z["theta"][s, 0]
        args = rule(th[:2])
        q = gauss.run_fast(d.obs[s], d.paddle[s], d.width[s], **args)
        codes = np.arange(d.obs[s].size).reshape(d.obs[s].shape)
        ex = exact.quantities(d.obs[s][:5], d.paddle[s][:5], d.width[s][:5], args["noise_sd"], cond=codes[:5],
                              mults=q["evidence"].ravel())
        diff = np.abs(protocol.circ_diff(q["ideal"][:5], ex["ideal"]))
        diffs.append(diff)
        print(f"participant {s:2d}: noise SD {args['noise_sd']:5.1f}, slope {th[1]:+.2f}, evidence multipliers "
              f"{q['evidence'].min():.2f} to {q['evidence'].max():.2f}; ideal locations differ by more than 0.1 deg on "
              f"{(diff > 0.1).mean():.2%} of {diff.size} trials, largest {diff.max():.2f} deg")
    diffs = np.concatenate([x.ravel() for x in diffs])
    print(f"all: more than 0.1 deg on {(diffs > 0.1).mean():.2%}, more than 0.5 deg on {(diffs > 0.5).mean():.2%}, "
          f"largest {diffs.max():.2f} deg over {diffs.size} trials")


if __name__ == "__main__":
    check() if "--check" in sys.argv else compare()
