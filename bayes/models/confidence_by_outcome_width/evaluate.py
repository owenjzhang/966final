"""confidence_by_outcome_width: confidence powers by outcome and paddle width.

Run: python3 evaluate.py        (after confidence_by_outcome; add --subjects 3 for a quick partial run)

The constant-noise model, plus four confidence powers. After the learner has
updated its belief on a beam, the whole belief is raised to a power and
renormalized (above 1 sharpens it, below 1 flattens it; see
confidence_by_outcome). Here the power depends on two things about that
trial: whether the participant's paddle caught the beam, and whether the
paddle was narrow (60) or wide (120). All four at 1 is constant_noise, and
equal powers for the two widths is confidence_by_outcome.

The five parameters are fitted continuously, each power between 1/8 and 8. The
search starts from confidence_by_outcome's fit, from that fit tilted towards
larger powers for one paddle width or the other, and from the same spread of
settings confidence_by_outcome starts from, because a power applied after
every beam does much the same job as the noise SD and the training likelihood
has more than one good region.

Some participants almost never use the wide paddle. Where a fold's training
blocks contain no wide-paddle trial at all, the wide-paddle powers make no
difference to the fit, and the search leaves them at confidence_by_outcome's
values.
"""

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from core import engine  # noqa: E402

TRIAL_TYPES = ("miss_narrow", "catch_narrow", "miss_wide", "catch_wide")  # condition codes 0..3
PARAMS = {"noise_sd": engine.NOISE_SD, **{f"{t}_power": engine.POWER for t in TRIAL_TYPES}}

# (noise SD, common power) pairs to start from, as in confidence_by_outcome.
REGIONS = [(60, 0.25), (60, 0.5), (45, 0.35), (32, 0.5), (24, 0.71), (14, 2), (14, 4)]


def conditions(data):
    """0 = narrow paddle missed, 1 = narrow caught, 2 = wide missed, 3 = wide caught."""
    return (data.hit + 2 * (data.width > 90)).astype(np.uint8)


def make_point(noise_sd, **powers):
    return engine.constant_noise(noise_sd, powers=tuple(powers[f"{t}_power"] for t in TRIAL_TYPES))


def seeds(parent):
    """confidence_by_outcome's fit first, then that fit tilted by paddle width, then both regions."""
    def start(noise_sd, miss, catch, wide_over_narrow=1.0):
        tilt = wide_over_narrow ** 0.5
        powers = {"miss_narrow": miss / tilt, "catch_narrow": catch / tilt, "miss_wide": miss * tilt, "catch_wide": catch * tilt}
        return {"noise_sd": noise_sd, **{f"{t}_power": float(np.clip(p, 1 / 8, 8)) for t, p in powers.items()}}

    sd, miss, catch = parent["noise_sd"], parent["miss_power"], parent["catch_power"]
    return ([start(sd, miss, catch), start(sd, miss, catch, 2.0), start(sd, miss, catch, 0.5)]
            + [start(noise_sd, power, power) for noise_sd, power in REGIONS])


if __name__ == "__main__":
    # coarse_seed=False: with these seeds, the extra start from a quick search over a
    # coarse grid costs 40% more settings and does not change the held-out score.
    engine.run_model(HERE, PARAMS, make_point, conditions, parent="confidence_by_outcome", seeds=seeds,
                     coarse_seed=False)
