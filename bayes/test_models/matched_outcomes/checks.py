"""Independent matching audit and negative controls for an edge-triggered update."""

import json
import sys
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
BAYES = HERE.parents[1]
sys.path.insert(0, str(BAYES))
from core.engine import circ_diff


def read_cohort(env):
    groups = defaultdict(list)
    rosters = {}
    files = sorted((BAYES.parent / 'data' / env).glob('sub-*/*block-*.json'))
    assert len(files) == 450
    for file in files:
        d = json.loads(file.read_text())
        person = rosters.setdefault(d['subjectId'], len(rosters))
        beam = np.asarray(d['obs'])
        paddle = np.asarray(d['betloc'])
        width = np.rint(d['betwid']).astype(int)
        assert np.allclose(width, d['betwid']) and set(width) <= {60, 120}
        assert len(beam) == len(paddle) == len(width) == 100
        hit = abs(circ_diff(beam, paddle)) <= width / 2
        points = np.where(hit, np.where(width == 60, 10, 5), -10)
        assert 110 + points.sum() == d['score']
        groups[tuple(beam)].append((person, paddle, width))
    assert len(groups) == 100 and len(rosters) == 30
    return groups, set(rosters)


def matched_pairs(groups, use_inactive_edge):
    rows = []
    for seq, (beam, blocks) in enumerate(sorted(groups.items())):
        angles = np.asarray(beam)[:-2]
        for (p, pos, width), (q, other, w2) in combinations(blocks, 2):
            if p == q:
                continue
            e = circ_diff(angles, pos[:-2])
            f = circ_diff(angles, other[:-2])
            edge = (180 - width[:-2] if use_inactive_edge else width[:-2]) / 2
            r, s = abs(e) - edge, abs(f) - edge
            mask = ((width[:-2] == w2[:-2]) & (e * f > 0) & (r * s < 0)
                    & (abs(r) <= 5) & (abs(s) <= 5))
            for t in np.flatnonzero(mask):
                if use_inactive_edge:
                    assert (abs(e[t]) <= width[t] / 2) == (abs(f[t]) <= width[t] / 2)
                else:
                    assert (abs(e[t]) <= width[t] / 2) != (abs(f[t]) <= width[t] / 2)
                direction = np.sign(e[t])
                if r[t] > 0:
                    a, b, outside, inside, pa, pb = pos, other, r[t], s[t], p, q
                else:
                    a, b, outside, inside, pa, pb = other, pos, s[t], r[t], q, p
                def moving(i, j):
                    return direction * (circ_diff(a[i], a[j]) - circ_diff(b[i], b[j]))
                rows.append((seq, t, pa, pb, outside, inside, width[t], direction,
                             moving(t, t - 1) if t else np.nan,
                             moving(t + 1, t), moving(t + 2, t)))
    return np.array(rows)


def estimate(rows, columns, group_cols, rng):
    rows = rows[np.isfinite(rows[:, columns]).all(axis=1)]
    keys = [tuple(row) for row in rows[:, group_cols]]
    counts = Counter(keys)
    weight = np.array([1 / counts[k] for k in keys])
    x = np.column_stack((np.ones(len(rows)), rows[:, 4:6]))
    y = rows[:, columns]
    # Each row stores the contributions to X'WX and X'WY for all outcomes.
    moments = (x[:, :, None] * np.concatenate((x, y), axis=1)[:, None, :])
    def coefficients(w):
        sums = np.einsum('bn,nij->bij', np.atleast_2d(w), moments, optimize=False)
        result = np.linalg.solve(sums[:, :, :3], sums[:, :, 3:])[:, 0]
        assert np.isfinite(result).all()
        return result
    observed = coefficients(weight)[0]
    si, pa, pb = rows[:, [0, 2, 3]].astype(int).T
    boot = []
    for start in range(0, 1999, 100):
        n = min(100, 1999 - start)
        subject = rng.exponential(size=(n, 30))
        trajectory = rng.exponential(size=(n, 100))
        boot.append(coefficients(weight * subject[:, pa] * subject[:, pb] * trajectory[:, si]))
    ci = np.quantile(np.vstack(boot), [0.025, 0.975], axis=0).T
    return dict(pairs=len(rows), sequence_trials=len(set(map(tuple, rows[:, :2]))),
                weighted_strata=len(counts), trajectories=len(set(si)),
                people=len(set(pa) | set(pb)), jump=observed.tolist(), ci95=ci.tolist())


def main():
    rng = np.random.default_rng(962102)
    out, ids = {}, []
    for name, expected in [('random-walk-env', (664, 432)), ('change-point-env', (623, 322))]:
        groups, roster = read_cohort(name)
        ids.append(roster)
        real = matched_pairs(groups, False)
        assert (len(real), len(set(map(tuple, real[:, :2])))) == expected
        inactive = matched_pairs(groups, True)
        # Recompute the empirical primary point estimate with the primary stratum weights.
        cross = estimate(real, [9, 10], [0, 1, 6, 7], rng)
        out[name] = dict(real_edge_audit=cross,
                         pre_feedback=estimate(real, [8], [0, 1], rng),
                         inactive_edge=estimate(inactive, [9, 10], [0, 1], rng))
    assert not (ids[0] & ids[1])
    (HERE / 'checks.json').write_text(json.dumps(out, indent=2) + '\n')
    print(json.dumps(out, indent=2))


if __name__ == '__main__':
    main()
