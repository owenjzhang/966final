"""response_by_position: the chance of moving depends on where the beam landed on the paddle.

Run: python3 evaluate.py        (after constant_noise; add --subjects 3 for a quick partial run)

The learner is constant_noise's, unchanged: one fitted noise SD per person,
drift SD 15, no evidence multipliers. The change is in the response model's
chance of moving the paddle. The paper's formula sees only the size of the
last error. Here:

- after a caught beam, the log odds of moving are
      floor + slope * r + moved_last_time * (the paddle moved on the previous response)
  where r is the error as a fraction of half the paddle's width, so r is 0 at
  the paddle's centre and 1 at its edge;
- after a missed beam, the log odds of moving are one constant, after_miss.

The same four numbers are used for the narrow and the wide paddle. The scatter
around the ideal location when the paddle does move (move_sd_deg) is as before.

Why: OBSERVATIONS.md, in this folder, lists what the movement data show, most
important first. In short: whether people move follows where the beam landed
relative to the paddle's edge, not the size of the error; people who just
moved are more likely to move again; and after a miss people almost always
move, however badly the beam missed.

The noise SD is fitted continuously. The search starts from constant_noise's
fit and from the authors' 18 grid values, because with a different response
model the best noise SD need not be near constant_noise's.
"""

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from core import engine  # noqa: E402

PARAMS = {"noise_sd": engine.NOISE_SD}
NAMES = ("floor", "slope", "moved_last_time", "after_miss")


def make_point(noise_sd):
    return engine.constant_noise(noise_sd)


def response_columns(data):
    """One column per fitted number; the log odds of moving are their weighted sum.

    The first three are switched on only after a caught beam, the last only
    after a missed one.
    """
    caught = data.hit.astype(float)
    r = engine.relative_error(data)  # error / half the paddle's width
    columns = [caught, caught * r, caught * engine.moved_last_time(data), 1 - caught]
    return np.stack(columns, axis=-1), NAMES


def seeds(parent):
    """constant_noise's noise SD first, then the authors' grid values."""
    return [{"noise_sd": parent["noise_sd"]}] + [{"noise_sd": sd} for sd in engine.NOISE_SDS]


if __name__ == "__main__":
    engine.run_model(HERE, PARAMS, make_point, response_columns=response_columns,
                     parent="constant_noise", seeds=seeds)
