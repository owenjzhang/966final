"""response_by_outcome: the constant-noise model with a move probability that depends on the outcome.

Run: python3 evaluate.py        (after constant_noise; add --subjects 3 for a quick partial run)

The learner is constant_noise's, unchanged: one fitted noise SD per person,
drift SD 15, no evidence multipliers. The change is in the response model. In
the paper's model the chance of moving the paddle depends only on how far the
last beam landed from it, through sigma_resp and p_stay_lapse. Here those two
numbers are fitted separately for responses that follow a missed beam and
responses that follow a caught one. The scatter around the ideal location when
the paddle does move (move_sd_deg) is shared.

Why: people move the paddle about 95% of the time after any miss, however
narrow, and the paper's model, which sees only the size of the error, predicts
82 to 87%.

The noise SD is fitted continuously. The search starts from constant_noise's
fit and from the authors' 18 grid values, because with a different response
model the best noise SD need not be near constant_noise's.
"""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from core import engine  # noqa: E402

PARAMS = {"noise_sd": engine.NOISE_SD}


def make_point(noise_sd):
    return engine.constant_noise(noise_sd)


def response_groups(data):
    """Group 0: the response follows a missed beam. Group 1: it follows a caught one."""
    return data.hit, ("after_miss", "after_hit")


def seeds(parent):
    """constant_noise's noise SD first, then the authors' grid values."""
    return [{"noise_sd": parent["noise_sd"]}] + [{"noise_sd": sd} for sd in engine.NOISE_SDS]


if __name__ == "__main__":
    engine.run_model(HERE, PARAMS, make_point, response_groups=response_groups,
                     parent="constant_noise", seeds=seeds)
