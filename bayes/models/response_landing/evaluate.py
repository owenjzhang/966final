"""response_landing: where a move is aimed and how it scatters, on top of response_by_position.

Run: python3 evaluate.py        (after response_by_position; about 45 seconds;
                                 add --subjects 3 for a quick partial run)

The learner is constant_noise's (one fitted noise SD per person, drift SD 15),
and whether the paddle moves follows response_by_position's formula, unchanged.
What is new is what happens when the paddle does move. Every earlier model
assumed a move is aimed exactly at the learner's ideal location and scatters
around it with one fixed width. Here:

- The aim is the learner's ideal location, shifted part of the way toward the
  beam that just landed and part of the way toward the paddle's old location:
      aim = ideal + (mix_beam + mix_beam_error * x) * (beam - ideal)
                  + (mix_old  + mix_old_error  * x) * (old  - ideal)
  where x is the size of the last error in half paddle widths, capped at 2,
  minus 0.7. So mix_beam and mix_old are the two pulls after a typical error
  (0.7 of the way from the paddle's centre to its edge), and the _error
  numbers say how each pull changes as the error grows.
- Landings scatter around the aim with two widths, a narrow one (move_sd_deg)
  and a wide one (wide_sd_deg) that holds a share of the landings
  (wide_share). Both widths grow with the distance the move has to go, from
  the old location to the aim, as (1 + distance / 15) ** distance_power.

With every pull at 0 and a single fixed width this is response_by_position
exactly, which is where each fit starts, so no participant-fold can fit its
training blocks worse than that model does.

Why: OBSERVATIONS.md, in this folder, lists what the landing data show, most
important first. In short: on average people land on the ideal location, but
they are held back toward where the paddle already was, most after small
errors; short moves land tightly and long ones loosely; and a minority of
landings are far wider than the rest.

Read the fitted noise SD and the two mix_beam numbers together, never alone:
a pull toward the beam does nearly the same job as a learner that updates
faster, so the data cannot say how much of each a person has.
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
    """response_by_position's four columns: the log odds of moving are their weighted sum."""
    caught = data.hit.astype(float)
    r = engine.relative_error(data)  # error / half the paddle's width
    columns = [caught, caught * r, caught * engine.moved_last_time(data), 1 - caught]
    return np.stack(columns, axis=-1), NAMES


def landing(data):
    """The aim's four pulls and the scatter's shape.

    Each term is (name, the location pulled toward, the column its weight
    multiplies, the weight's allowed range).
    """
    one = np.ones(data.obs.shape)
    x = np.minimum(engine.relative_error(data), 2.0) - 0.7
    terms = [("mix_beam", data.obs, one, (-1.0, 2.0)),
             ("mix_old", data.paddle, one, (-1.0, 1.5)),
             ("mix_beam_error", data.obs, x, (-2.0, 2.0)),
             ("mix_old_error", data.paddle, x, (-2.0, 2.0))]
    # Each fold is fitted from no pull at all and from these two sets of pulls,
    # each with several starting scatters; the best training fit is kept.
    aim_starts = [{"mix_beam": 0.4, "mix_old": 0.4},
                  {"mix_beam": 1.2, "mix_old": 0.5, "mix_beam_error": -1.5, "mix_old_error": -0.5}]
    return engine.Landing(terms, "two_widths_by_distance", aim_starts)


def seeds(parent):
    """response_by_position's noise SD first, then the authors' grid values."""
    return [{"noise_sd": parent["noise_sd"]}] + [{"noise_sd": sd} for sd in engine.NOISE_SDS]


if __name__ == "__main__":
    engine.run_model(HERE, PARAMS, make_point, response_columns=response_columns, landing=landing,
                     column_starts=lambda parent: parent,  # the parent's weights and move_sd_deg
                     parent="response_by_position", seeds=seeds)
