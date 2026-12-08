"""tolerance_zone: the paddle is the belief, and its width is a tolerance zone. No Bayesian learner.

Run: python3 evaluate.py        (about 5 seconds; add --subjects 3 for a quick partial run)

The hypothesis. People keep no estimate of the beam's source apart from the
paddle itself. After each beam they shift the paddle by a share of the error
(beam minus paddle), and the paddle's own edge splits that error in two:

    intended shift = share_inside  * (the part of the error inside the paddle)
                   + share_outside * (the part of the error beyond the paddle's edge)

With a 60-degree paddle and an error of 50 degrees, 30 degrees are inside and
20 beyond. The claim is that share_outside is much the larger: an error the
paddle tolerates is corrected modestly, the excess beyond the edge is
corrected almost in full. So with the wide paddle the same error produces less
learning. A Bayesian learner that takes the wide paddle because it believes
the beams are widely scattered also learns less with it, but by one share for
every size of error, with no edge.

The 13 fitted numbers per participant:

Learning (3)
- share_inside, share_outside: as above.
- recent_gain: share_inside is not fixed. It moves with the person's own
  recent update fraction (move / error over about their last MEMORY moves in
  the block, starting at 0.6): share_inside + recent_gain * (recent - 0.6).

Whether to move at all (5): the log odds of moving are
- after a caught beam: floor + slope * (error in half paddle widths)
  + moved_last_time if the previous response was a move;
- after a missed beam: after_miss;
- plus stay_rate * (the share of about the last 10 responses that were stays).
The first four are response_by_position's formula.

Carrying out the move (1)
- min_move_deg: the executed distance is sqrt(intended**2 + min_move_deg**2).
  Half the participants used the arrow keys, where a single tap already moves
  the paddle several degrees, so very small moves are rare. This is about the
  hand and the input device, not about learning; it is near 0 for people who
  make small moves freely.

Scatter of the landing around its aim (4), as in response_landing
- move_sd_deg, wide_sd_deg, wide_share: a narrow and a wide width and the
  share of landings that are wide.
- distance_power: both widths grow with the length of the move as
  (1 + distance / 15) ** distance_power.

Design choices between equally plain options (which stay-history column, the
memory lengths, the form of the execution term, the penalty) were made by
cross-validation inside each fold's training blocks, never on held-out blocks.
variants.py runs the controls that test the learning claim.
"""

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from core import rule  # noqa: E402

MEMORY = 5          # moves over which the recent update fraction is averaged
STAY_MEMORY = 10    # responses over which the recent share of stays is averaged
AIM_STARTS = ({"share_inside": 0.5, "share_outside": 0.9}, {"share_inside": 0.9, "share_outside": 0.9})


def gate(trials, history=True):
    """Columns whose weighted sum is the log odds of moving, and their names."""
    caught = trials.caught
    columns = [caught, caught * trials.relative, caught * trials.moved_last, 1 - caught]
    names = ["floor", "slope", "moved_last_time", "after_miss"]
    if history:
        columns.append(trials.stay_rate(STAY_MEMORY))
        names.append("stay_rate")
    return np.stack(columns, axis=-1), tuple(names)


def aim(trials, inside, outside, state=True):
    """Columns whose weighted sum is the intended shift: the two parts of the error and the drifting share."""
    columns, names = [inside, outside], ["share_inside", "share_outside"]
    if state:
        columns.append((trials.recent_fraction(MEMORY) - rule.NEUTRAL_FRACTION) * inside)
        names.append("recent_gain")
    return np.stack(columns, axis=-1), tuple(names)


def build(data):
    trials = rule.Trials(data)
    inside, outside = trials.split_at(trials.half)  # cut at the paddle's own edge
    return rule.Rule(*gate(trials), *aim(trials, inside, outside), AIM_STARTS, execution="minimum")


if __name__ == "__main__":
    rule.run_model(HERE, build, extra={"memory": MEMORY, "stay_memory": STAY_MEMORY})
