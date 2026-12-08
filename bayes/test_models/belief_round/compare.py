"""Recompute the nine within-person primary contrasts from saved held-out predictions."""

import csv
from pathlib import Path

import numpy as np
from scipy.stats import sem, t, ttest_1samp


ROOT = Path(__file__).resolve().parent
COMPARISONS = (
    ('reward_memory', 'location', 'durable', 'immediate'),
    ('confirmation', 'location', 'confirmation', 'immediate'),
    ('own_action', 'location', 'll_joint', 'll_action_only'),
    ('feedback_geometry', 'location', 'step', 'smooth'),
    ('serial_contrast', 'location', 'signed', 'positive'),
    ('lag_shape', 'location', 'free', 'monotone'),
    ('calibration', 'early location', 'no_cue_sharp_lp', 'no_cue_action_lp'),
    ('confidence', 'width', 'recurrent', 'transient'),
    ('transfer', 'width', 'persistent', 'immediate'),
)

ACTION_INSPIRED = (
    ('precision_reconstruction', 'location', 'll_precise_durable', 'll_precise_current'),
    ('mode_encoding', 'location', 'durable', 'transient'),
    ('sampled_belief', 'location', 'belief', 'motor'),
    ('error_attribution', 'location', 'stored', 'immediate'),
    ('decision_compression', 'location', 'fitted_mean_durable_lp', 'fitted_mean_immediate_lp'),
)


def compare(comparisons, output_file):
    rows = []
    reference_ids = None
    for model, outcome, candidate, rival in comparisons:
        with np.load(ROOT / model / 'heldout.npz') as data:
            ids = list(data['subjects'])
            if reference_ids is None:
                reference_ids = ids
            assert reference_ids == ids and len(set(ids)) == 30
            if model == 'transfer':
                names = list(data['names'])
                left, right = (-data['loss'][..., names.index(k)] for k in [candidate, rival])
            else:
                left, right = data[candidate], data[rival]
            assert left.shape == right.shape == (30, 15, 99)
            if model == 'calibration':
                left, right = left[:, :, 2:6], right[:, :, 2:6]
            assert np.isfinite(left).all() and np.isfinite(right).all()
            gain = (left - right).mean(axis=(1, 2))
            mean = gain.mean()
            radius = t.ppf(.975, 29) * sem(gain)
            p = 1. if (gain == 0).all() else ttest_1samp(gain, 0.).pvalue
            rows.append(dict(model=model, outcome=outcome, responses=left.size,
                             candidate_loss=-left.mean(), rival_loss=-right.mean(),
                             gain=mean, lower=mean-radius, upper=mean+radius,
                             p=p, better=int(sum(gain > 1e-10)), worse=int(sum(gain < -1e-10))))

    order = sorted(rows, key=lambda row: row['p'])
    adjusted = 0.
    for index, row in enumerate(order):
        adjusted = max(adjusted, min(1., row['p'] * (len(rows) - index)))
        row['p_holm'] = adjusted
    with (ROOT / output_file).open('w', newline='') as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for row in order:
        print(f"{row['model']:20s} {row['gain']:+.7f}  {row['p']:.5f}  {row['p_holm']:.5f}")


if __name__ == '__main__':
    compare(COMPARISONS, 'comparisons.csv')
    compare(ACTION_INSPIRED, 'action_to_belief.csv')
