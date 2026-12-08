"""Idea 7 (paddle width as a readout of confidence): the extra per-trial quantities it needs.

Run from scratch/claude:  python3 -m lab.ideas.width_features     (about a minute, 2 processes)

Builds lab/results/width_cache.npz, [subject, block, trial] arrays:

  From the authors' MAIN random-walk learner (bayes/models/baseline_paper/model.py, which tracks
  whether the noise is low (SD 10) or high (SD 30) and so has a confidence that changes from trial
  to trial; it has no fitted learner numbers, so it is the same for every fold). Entry t is what
  the learner believes about trial t + 1 after seeing beams 0..t, which is what a participant
  choosing the width for trial t + 1 could know:
    main_ideal_wide   1 if the reward-maximizing paddle for trial t + 1 is the wide one
    main_gain_wide    expected points of the best wide paddle minus the best narrow paddle
    main_p_high       the learner's probability that the noise SD is 30 on trial t + 1
    main_pred_sd      the spread (SD) of its prediction for the next beam
  From the data files:
    true_high         1 if the hidden noise SD on trial t was 30 (the participant never sees this)

The constant_noise learner (the baseline everywhere else in lab/) cannot be used for this idea:
its noise SD and drift SD are fixed, so the spread of its prediction is the same on every trial
after the first few and it never changes its mind about which paddle is better.
"""

import json
import sys

import numpy as np

from lab import protocol

sys.path.insert(0, str(protocol.BAYES / "models" / "baseline_paper"))
import model as main_model  # noqa: E402

OUT = protocol.RESULTS / "width_cache.npz"


def main_learner_block(obs):
    """The four main-learner quantities for one block, each [trial]."""
    if main_model._REWARD_TABLE is None:
        main_model._REWARD_TABLE = main_model._expected_reward_table()
    belief = main_model.predictive_beliefs(obs).sum(axis=3)            # [trial, mean, noise level]
    with np.errstate(all="ignore"):                                    # macOS Accelerate's spurious warnings
        expected = belief.reshape(len(belief), -1) @ main_model._REWARD_TABLE
    best = expected.reshape(len(belief), main_model.LOC_GRID.size, 2).max(axis=1)   # best location per width
    p_level = belief.sum(axis=1)                                       # [trial, noise level]
    over_mean = belief.sum(axis=2)
    angle = np.deg2rad(main_model.MEAN_GRID)
    with np.errstate(all="ignore"):
        centre = np.rad2deg(np.arctan2(over_mean @ np.sin(angle), over_mean @ np.cos(angle)))
    spread = (over_mean * main_model.circ_diff(main_model.MEAN_GRID[None, :], centre[:, None]) ** 2).sum(axis=1)
    noise_var = p_level @ main_model.SD_LEVELS ** 2
    return dict(main_ideal_wide=(best[:, 1] > best[:, 0]).astype(float), main_gain_wide=best[:, 1] - best[:, 0],
                main_p_high=p_level[:, 1], main_pred_sd=np.sqrt(spread + noise_var))


def _subject(s):
    d = protocol.data()
    blocks = [main_learner_block(d.obs[s, b]) for b in range(d.obs.shape[1])]
    return {k: np.array([blk[k] for blk in blocks]) for k in blocks[0]}


def true_noise():
    """The hidden noise SD on each trial, [subject, block, trial], read from the data files."""
    d = protocol.data()
    out = []
    for sid in d.ids:
        folder = protocol.engine.DATA_DIR / f"sub-{sid}"
        blocks = sorted((json.loads(p.read_text()) for p in folder.glob("*_block-*.json")), key=lambda b: b["blockIdx"])
        assert all(np.allclose(b["obs"], d.obs[len(out), i]) for i, b in enumerate(blocks))
        out.append([b["hsd"] for b in blocks])
    return np.array(out, float)


def build(threads=2):
    from joblib import Parallel, delayed
    d = protocol.data()
    done = Parallel(n_jobs=threads)(delayed(_subject)(s) for s in range(len(d.ids)))
    arrays = {k: np.array([r[k] for r in done]) for k in done[0]}
    arrays["true_high"] = (true_noise() > 20).astype(float)
    np.savez_compressed(OUT, **arrays)
    return arrays


_cache = None


def cached():
    global _cache
    if _cache is None:
        z = np.load(OUT)
        _cache = {k: z[k] for k in z.files}
    return _cache


if __name__ == "__main__":
    import time
    start = time.time()
    a = build()
    d = protocol.data()
    print(f"built {OUT.name} in {time.time() - start:.0f} s")
    print(f"main learner: ideal paddle is wide on {a['main_ideal_wide'].mean():.1%} of trials; "
          f"hidden noise is high on {a['true_high'].mean():.1%}; participants use wide on {(d.width > 90).mean():.1%}")
    # Sanity: the ideal width here equals baseline_paper's own ideal_paddle on one block.
    _, w = main_model.ideal_paddle(d.obs[0, 0])
    print("ideal width equals model.ideal_paddle on a test block:", bool(np.array_equal(w > 90, a["main_ideal_wide"][0, 0] > 0.5)))
    # The constant_noise learner's prediction spread, for the note in the docstring.
    from lab import exact
    sd = exact.cached()["pred_sd"]
    late = sd[:, :, :, 10:]
    print(f"constant_noise learner: spread of its prediction after trial 10 varies within a participant-fold by "
          f"at most {np.ptp(late, axis=(2, 3)).max():.3f} degrees (it is constant)")
