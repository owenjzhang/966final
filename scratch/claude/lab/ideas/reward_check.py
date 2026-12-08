"""Rescore one kind-of-trial evidence model with the engine's exact learner.

Run from scratch/claude:  python3 -m lab.ideas.reward_check

The evidence models were fitted with the bell-curve learner. For rules that
depend only on the kind of trial (missed, narrow catch, wide catch) the engine
can run the same rule exactly through condition codes. This takes the fitted
values of e1_free_position and e1_points_position, recomputes the ideal
locations with the engine, and rescores the held-out blocks with the response
numbers unchanged. The two scores should agree to about 0.001.
"""

import numpy as np
from joblib import Parallel, delayed

from lab import exact, fit, protocol
from lab.ideas.reward_lib import FITS

MODEL = fit.compose(fit.position_move())       # the response formula alone; the learner comes from the engine


def one(label, s):
    z = np.load(FITS / f"{label}.npz")
    theta, names = z["theta"][s], list(z["names"])
    d = protocol.data()
    wide = d.width[s] > 90
    cond = np.where(d.hit[s] == 0, 0, np.where(wide, 2, 1)).astype(np.uint8)   # 0 missed, 1 narrow catch, 2 wide catch
    total = 0.0
    for f in range(protocol.N_FOLDS):
        th = dict(zip(names, theta[f]))
        if "k_points" in th:
            mults = (np.exp(th["k_points"]), 1.0, np.exp(0.25 * th["k_points"]))
        else:
            mults = (np.exp(th["k_miss"]), 1.0, np.exp(th["k_wide_catch"]))
        ideal = exact.engine_ideal(d.obs[s], np.exp(th["log_noise_sd"]), cond, mults)
        feat = fit.take(fit.features_with(s, {"ideal": ideal}), protocol.test_blocks(f))
        response = [th[n] for n in MODEL.names]
        total += MODEL.loglik(response, feat).sum()
    return -total / (protocol.N_BLOCKS * protocol.N_RESP)


if __name__ == "__main__":
    for label in ("e1_free_position", "e1_points_position"):
        bell = np.load(FITS / f"{label}.npz")["loss"]
        engine_loss = np.array(Parallel(n_jobs=2)(delayed(one)(label, s) for s in range(30)))
        gap = engine_loss - bell
        print(f"{label}: bell-curve learner {bell.mean():.5f}, engine's learner {engine_loss.mean():.5f}; "
              f"difference {gap.mean():+.5f}, largest for any participant {np.abs(gap).max():.5f}")
        np.save(FITS / f"{label}_engine_loss.npy", engine_loss)
