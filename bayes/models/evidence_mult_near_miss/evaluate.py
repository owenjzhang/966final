"""evidence_mult_near_miss: evidence_mult with separate multipliers for near and far misses.

Run: python3 evaluate.py        (after evidence_mult; add --subjects 3 for a quick partial run)

The constant-noise model, with the evidence from each missed beam weighted by
how far outside the paddle it landed. A miss is "near" if the beam landed
less than near_miss_margin degrees beyond the paddle's edge, and "far"
otherwise. Near misses get near_miss_mult, far misses get far_miss_mult, and
caught beams keep multiplier 1. With the two multipliers equal this is
evidence_mult, whatever the margin.

The margin is one of MARGINS, fitted per participant like the other learner
parameters. Those six values cut all participants' misses into seven roughly
equal groups, so the near category runs from about an eighth of the misses
(margin 3) to about six sevenths (margin 42).

The noise SD and the two multipliers are fitted continuously. The search
starts from evidence_mult's fit once for each margin, because the margin does
nothing until the two multipliers differ.
"""

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from core import engine  # noqa: E402

# Degrees beyond the paddle's edge. Also the edges of the bins that give missed
# beams their condition codes, which is what lets the margin be searched.
MARGINS = np.array([3.0, 7.0, 12.0, 18.0, 27.0, 42.0])

PARAMS = {
    "noise_sd": engine.NOISE_SD,
    "near_miss_mult": engine.MULT,
    "far_miss_mult": engine.MULT,
    "near_miss_margin": engine.choice(MARGINS),
}


def conditions(data):
    """0 = caught; 1 to 7 = missed, by how far beyond the paddle's edge (1 = nearest).

    Code k covers overshoots from MARGINS[k - 2] to MARGINS[k - 1]; code 1
    starts at 0 and code 7 has no upper limit.
    """
    overshoot = np.abs(engine.circ_diff(data.obs, data.paddle)) - data.width / 2
    code = 1 + np.searchsorted(MARGINS, overshoot, side="right")
    return np.where(data.hit == 1, 0, code).astype(np.uint8)


def make_point(noise_sd, near_miss_mult, far_miss_mult, near_miss_margin):
    n_near = 1 + int(np.searchsorted(MARGINS, near_miss_margin))  # miss codes 1..n_near are near
    n_far = len(MARGINS) + 1 - n_near
    return engine.constant_noise(noise_sd, mults=(1.0, *[near_miss_mult] * n_near, *[far_miss_mult] * n_far))


def seeds(parent):
    """Start from evidence_mult's fit (both multipliers at its miss multiplier), once per margin."""
    mult = parent["miss_evidence_mult"]
    return [{"noise_sd": parent["noise_sd"], "near_miss_mult": mult, "far_miss_mult": mult, "near_miss_margin": margin}
            for margin in MARGINS]


if __name__ == "__main__":
    engine.run_model(HERE, PARAMS, make_point, conditions, parent="evidence_mult", seeds=seeds)
