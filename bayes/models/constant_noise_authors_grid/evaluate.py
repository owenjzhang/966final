"""The authors' constant-noise model with the noise SD chosen from the authors' grid.

Run: python3 evaluate.py        (add --subjects 3 for a quick partial run)

The same model as constant_noise, fitted as the authors fitted it: the noise SD
is one of their 18 values (17 log-spaced from 2 to 60, plus 20) instead of any
value in that range. It is kept as its own row so that the baseline everything
else is compared with, constant_noise, is fitted the same way as the models
built on it. Fitted to paddle location only.
"""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from core import engine  # noqa: E402

AXES = {"noise_sd": engine.NOISE_SDS}


def make_point(noise_sd):
    return engine.constant_noise(noise_sd)


if __name__ == "__main__":
    engine.run_model(HERE, AXES, make_point)
