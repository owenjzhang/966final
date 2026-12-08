"""Summarize two saved models' paired held-out log densities and device sensitivity."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import binomtest, sem, t


MODEL = Path(__file__).resolve().parents[1]
BAYES = MODEL.parents[1]


def describe(gain):
    mean = float(gain.mean())
    radius = float(t.ppf(0.975, len(gain) - 1) * sem(gain))
    won = int((gain > 1e-10).sum())
    lost = int((gain < -1e-10).sum())
    return dict(n=len(gain), gain=mean, ci95=[mean - radius, mean + radius],
                won=won, tied=len(gain) - won - lost, lost=lost,
                sign_test_p=binomtest(won, won + lost).pvalue if won + lost else 1.)


def analyze(left_file, left_key, right_file, right_key):
    reference = json.loads((BAYES / 'models/tolerance_zone/variants.json').read_text())
    keyboard = np.asarray(reference['keyboard_users'], dtype=bool)
    with np.load(MODEL / left_file) as left, np.load(MODEL / right_file) as right:
        for source in [left, right]:
            assert list(source['subjects']) == reference['subjects']
        new, old = left[left_key], right[right_key]
    assert new.shape == old.shape == (30, 15, 99)
    assert np.isfinite(new).all() and np.isfinite(old).all()
    by_person = (new - old).mean(axis=(1, 2))
    return dict(loss=float(-new.mean()), baseline_loss=float(-old.mean()),
                all=describe(by_person), inferred_keyboard=describe(by_person[keyboard]),
                other_participants=describe(by_person[~keyboard]))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ['left_file', 'left_key', 'right_file', 'right_key']:
        parser.add_argument(field)
    print(json.dumps(analyze(**vars(parser.parse_args())), indent=2))
