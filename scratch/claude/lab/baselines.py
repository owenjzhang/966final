"""Build cache/baselines.npz: the reference losses every idea is compared with.

Run: python3 -m lab.baselines        (about a minute on 4 processes)

"paper", "outcome", "position": the paper's move formula, response_by_outcome's,
and response_by_position's, each refitted in this harness with the learner held
at constant_noise's fit. "paper_refit", "position_refit": the same with the
noise SD fitted as well, through the bell-curve learner; these are what a model
with its own learner should be compared with. "engine:<model>": the engine's
own per-participant losses for every model folder with a results.json.
"""

import time

import numpy as np

from . import fit, protocol


def main():
    out, fits = {}, {}
    for key, move in (("paper", fit.paper_move()), ("outcome", fit.outcome_move()), ("position", fit.position_move())):
        start = time.time()
        res = fit.fit(fit.compose(move))
        out[key], fits[key] = res.loss, res
        print(f"{key:<10s} {res.loss.mean():.5f}   ({time.time() - start:.1f} s, 4 processes)")
    for key, move in (("paper", fit.paper_move()), ("position", fit.position_move())):
        start = time.time()
        res = fit.fit(fit.compose(move, learner=fit.noise_learner()), warm=fit.learner_warm(fits[key]), only_warm=True)
        out[f"{key}_refit"], fits[f"{key}_refit"] = res.loss, res
        print(f"{key + '_refit':<15s} {res.loss.mean():.5f}   ({time.time() - start:.1f} s, 4 processes)")
    for folder in sorted((protocol.BAYES / "models").iterdir()):
        if (folder / "results.json").exists():
            out[f"engine:{folder.name}"] = protocol.model_losses(folder.name)
    np.savez(protocol.CACHE / "baselines.npz", **out)
    np.savez(protocol.CACHE / "baseline_fits.npz",
             **{f"{k}_theta": r.theta for k, r in fits.items()},
             **{f"{k}_heldout_ll": r.heldout_ll for k, r in fits.items()},
             **{f"{k}_train_ll": r.train_ll for k, r in fits.items()})
    for key, engine_name in (("paper", "constant_noise"), ("outcome", "response_by_outcome"),
                             ("position", "response_by_position")):
        gap = out[key] - out[f"engine:{engine_name}"]
        print(f"{key:<10s} harness {out[key].mean():.5f}  engine {out['engine:' + engine_name].mean():.5f}  "
              f"largest per-participant gap {np.abs(gap).max():.1e}")


if __name__ == "__main__":
    main()
