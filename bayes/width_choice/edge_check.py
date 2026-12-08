"""Model-free check of the reward hypothesis for width: is the next width
different after a beam just outside the paddle than after one just inside,
beyond what the size of the error alone explains?

The edge is at 30 degrees of error with the small paddle and at 60 with the
large one. So crossing 30 changes the outcome only with the small paddle, and
crossing 60 only with the large one; the other paddle gives the effect of error
size alone at the same place.

Run:  uv run --with numpy --with scipy python bayes/width_choice/edge_check.py
"""

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from evaluate import load_data

BAND = 10.0     # degrees on each side of an edge


def table(data, who):
    large, a = data["large"], np.abs(data["pe"])
    nxt, cur, err = large[:, :, 1:], large[:, :, :-1], a[:, :, :-1]
    print(f"P(large next), mean ± s.e.m. over participants with at least 10 such trials ({who.sum()} participants)")
    print(f"{'error':>10s}   {'small paddle in use':>26s}   {'large paddle in use':>26s}")
    for lo in (20, 30, 50, 60):
        cells = []
        for w in (0, 1):
            vals = []
            for s in np.flatnonzero(who):
                m = (cur[s] == w) & (err[s] >= lo) & (err[s] < lo + BAND)
                if m.sum() >= 10:
                    vals.append(nxt[s][m].mean())
            vals = np.array(vals)
            edge = 30 if w == 0 else 60
            outcome = "miss" if lo >= edge else "catch"
            cells.append(f"{vals.mean():.3f} ± {vals.std(ddof=1) / np.sqrt(vals.size):.3f} ({outcome}, n={vals.size})")
        print(f"{lo:>4d}-{lo + int(BAND):<4d}    {cells[0]:>26s}   {cells[1]:>26s}")


def local_fit(data, who, edge, rng, n_boot=2000):
    """Pooled logistic regression in the band around one edge, with each
    participant's own intercept and stickiness:

        log odds(large next) = intercept_s + stick_s * large + slope * (error - edge) / 10
                               + above * (jump + extra * [this edge belongs to the paddle in use])

    `jump` is what crossing this error size does with either paddle; `extra` is
    what it adds when crossing it turns a catch into a miss. Intervals: bootstrap
    over participants.
    """
    large, a = data["large"], np.abs(data["pe"])
    own = 0 if edge == 30 else 1
    rows = []
    for k, s in enumerate(np.flatnonzero(who)):
        nxt, cur, err = large[s][:, 1:].ravel(), large[s][:, :-1].ravel(), a[s][:, :-1].ravel()
        m = np.abs(err - edge) < BAND
        above = (err[m] >= edge).astype(float)
        rows.append((k, nxt[m], cur[m], (err[m] - edge) / 10, above, above * (cur[m] == own)))

    def fit(sample):
        n = len(sample)
        y = np.concatenate([rows[k][1] for k in sample])
        X = np.zeros((y.size, 2 * n + 3))
        i = 0
        for j, k in enumerate(sample):
            _, yy, cur, x, above, own_above = rows[k]
            sl = slice(i, i + yy.size)
            X[sl, j], X[sl, n + j] = 1, 2 * cur - 1
            X[sl, 2 * n], X[sl, 2 * n + 1], X[sl, 2 * n + 2] = x, above, own_above
            i += yy.size

        def f(b):
            z = X @ b
            p = expit(z)
            return np.logaddexp(0, z).sum() - y @ z + 0.005 * b @ b, X.T @ (p - y) + 0.01 * b
        return minimize(f, np.zeros(X.shape[1]), jac=True, method="L-BFGS-B").x[-3:]

    est = fit(list(range(len(rows))))
    boot = np.array([fit(list(rng.integers(0, len(rows), len(rows)))) for _ in range(n_boot)])
    lo, hi = np.percentile(boot, [2.5, 97.5], axis=0)
    n_trials = sum(r[1].size for r in rows)
    print(f"\nedge at {edge} degrees (the {'small' if own == 0 else 'large'} paddle's), errors within {BAND:g} degrees of it, {n_trials} trials")
    for name, e, l, h in zip(("slope per 10 degrees", "jump at this error size, either paddle", "extra jump when it is a real miss"), est, lo, hi):
        print(f"  {name:40s} {e:+.2f} log odds  (95% interval {l:+.2f} to {h:+.2f})")


def main():
    data = load_data()
    switch_rate = (data["large"][:, :, 1:] != data["large"][:, :, :-1]).mean(axis=(1, 2))
    regular = switch_rate > 0.05
    table(data, regular)
    rng = np.random.default_rng(0)
    for edge in (30, 60):
        local_fit(data, regular, edge, rng)


if __name__ == "__main__":
    main()
