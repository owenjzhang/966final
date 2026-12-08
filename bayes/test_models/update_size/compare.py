"""Recompute the registered family of paired comparisons from held-out log densities."""

import csv
from pathlib import Path

import numpy as np
from scipy.stats import sem, t, ttest_1samp


HERE = Path(__file__).resolve().parent
PRIMARY = ('fixed', 'magnitude', 'accumulating', 'counterfactual', 'diagnostic')


def paired(delta):
    by_person = delta.mean(axis=(1, 2))
    estimate = by_person.mean()
    half_width = t.ppf(.975, len(by_person) - 1) * sem(by_person)
    p = 1. if np.all(by_person == 0) else ttest_1samp(by_person, 0.).pvalue
    return dict(gain=estimate, low=estimate - half_width, high=estimate + half_width,
                p=p, better=int((by_person > 1e-10).sum()), worse=int((by_person < -1e-10).sum()))


def main():
    rows = []
    reference_ids = None
    for name in PRIMARY:
        with np.load(HERE / name / 'heldout.npz') as x:
            ids = x['subjects'].tolist()
            if reference_ids is None:
                reference_ids = ids
            assert ids == reference_ids and len(set(ids)) == 30
            positive, blind, negative, free, neutral = (
                x[k] for k in ('candidate', 'rival', 'reverse', 'free', 'neutral')
            )
            for array in (positive, blind, negative, free, neutral):
                assert array.shape == (30, 15, 99) and np.isfinite(array).all()
            rows.append(dict(model=name, responses=positive.size, user_loss=-positive.mean(),
                             blind_loss=-blind.mean(), reversed_loss=-negative.mean(),
                             free_loss=-free.mean(), neutral_loss=-neutral.mean(),
                             **paired(positive - blind)))
            for label, diff in [('user_minus_reverse', positive - negative),
                                ('reverse_minus_blind', negative - blind),
                                ('free_minus_blind', free - blind)]:
                stats = paired(diff)
                for metric in ('gain', 'low', 'high'):
                    rows[-1][f'{label}_{metric}'] = stats[metric]

    last = 0.
    for k, row in enumerate(sorted(rows, key=lambda z: z['p'])):
        last = max(last, min(1., row['p'] * (len(rows) - k)))
        row['p_holm'] = last
    with (HERE / 'comparisons.csv').open('w', newline='') as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        print(f"{row['model']:16} {row['user_loss']:.6f} {row['gain']:+.6f} "
              f"[{row['low']:+.6f}, {row['high']:+.6f}]  Holm p={row['p_holm']:.5f}")


if __name__ == '__main__':
    main()
