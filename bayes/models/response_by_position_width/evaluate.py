"""response_by_position_width: response_by_position with its four numbers fitted per paddle.

Run: python3 evaluate.py        (after response_by_position; add --subjects 3 for a quick partial run)

The same formula as response_by_position (see that script, and OBSERVATIONS.md
in its folder for the observations behind it):

- after a caught beam, log odds of moving =
      floor + slope * r + moved_last_time * (the paddle moved on the previous response),
  with r the error as a fraction of half the paddle's width;
- after a missed beam, log odds of moving = after_miss.

Here the four numbers are fitted separately for responses that follow a trial
with the narrow paddle and responses that follow a trial with the wide one:
eight numbers in all. The learner and move_sd_deg are shared, as before.

The fit starts from response_by_position's fitted values, used for both
paddles, so on the training blocks it can never fit worse than that model. A
paddle that a participant did not use at all in a fold's training blocks keeps
response_by_position's four numbers, since nothing in those blocks can
determine them.
"""

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from core import engine  # noqa: E402

PARAMS = {"noise_sd": engine.NOISE_SD}
NAMES = ("floor", "slope", "moved_last_time", "after_miss")
WIDTHS = ("narrow", "wide")


def make_point(noise_sd):
    return engine.constant_noise(noise_sd)


def response_columns(data):
    """response_by_position's four columns, once for each paddle width."""
    caught = data.hit.astype(float)
    r = engine.relative_error(data)  # error / half the paddle's width
    four = np.stack([caught, caught * r, caught * engine.moved_last_time(data), 1 - caught], axis=-1)
    wide = (data.width > 90)[..., None]
    return (np.concatenate([four * ~wide, four * wide], axis=-1),
            tuple(f"{name}_{width}" for width in WIDTHS for name in NAMES))


def column_starts(parent):
    """response_by_position's fitted numbers for both paddles, and its move_sd_deg."""
    starts = {f"{name}_{width}": parent[name] for width in WIDTHS for name in NAMES}
    starts["move_sd_deg"] = parent["move_sd_deg"]
    return starts


def seeds(parent):
    """response_by_position's noise SD first, then the authors' grid values."""
    return [{"noise_sd": parent["noise_sd"]}] + [{"noise_sd": sd} for sd in engine.NOISE_SDS]


if __name__ == "__main__":
    engine.run_model(HERE, PARAMS, make_point, response_columns=response_columns,
                     column_starts=column_starts, parent="response_by_position", seeds=seeds)
