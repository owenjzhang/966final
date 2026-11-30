"""evidence_mult_width: evidence weighted by outcome and paddle width.

Run: python3 evaluate.py        (after evidence_mult; add --subjects 3 for a quick partial run)

The constant-noise model, with the evidence from each beam weighted according
to two things about that trial: whether the participant's paddle caught the
beam, and whether the paddle was narrow (60) or wide (120). That is four
trial types. Beams caught with the narrow paddle keep multiplier 1, and the
other three types each get a multiplier relative to them: miss_narrow_mult,
hit_wide_mult and miss_wide_mult. (A fourth free multiplier would only rescale
the noise SD.) With hit_wide_mult at 1 and the two miss multipliers equal this
is evidence_mult.

The four parameters are fitted continuously. This model's training likelihood
has several separate optima for many participants, so the search starts from
two places, evidence_mult's fit and the result of a quick search on a coarse
grid, and keeps the better end point. The fitted multipliers are therefore one
good solution among several; the held-out score does not depend on which.
"""

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from core import engine  # noqa: E402

PARAMS = {
    "noise_sd": engine.NOISE_SD,
    "miss_narrow_mult": engine.MULT,
    "hit_wide_mult": engine.MULT,
    "miss_wide_mult": engine.MULT,
}


def conditions(data):
    """0 = narrow paddle missed, 1 = narrow caught, 2 = wide missed, 3 = wide caught."""
    return (data.hit + 2 * (data.width > 90)).astype(np.uint8)


def make_point(noise_sd, miss_narrow_mult, hit_wide_mult, miss_wide_mult):
    return engine.constant_noise(noise_sd, mults=(miss_narrow_mult, 1.0, miss_wide_mult, hit_wide_mult))


def seeds(parent):
    """Start from evidence_mult's fit: both miss multipliers at its miss multiplier, caught-wide at 1."""
    mult = parent["miss_evidence_mult"]
    return [{"noise_sd": parent["noise_sd"], "miss_narrow_mult": mult, "hit_wide_mult": 1.0, "miss_wide_mult": mult}]


if __name__ == "__main__":
    engine.run_model(HERE, PARAMS, make_point, conditions, parent="evidence_mult", seeds=seeds)
