"""Shared helpers for section 03 (stimulus statistics): the 100 distinct sequences, a simulator of the
nominal / constrained generative process, run extraction, Gaussian window LLR, known-regime Kalman oracle."""
import sys
sys.path.insert(0, '/Users/owenjz/Workspace/Docs/966/final/scratch/claude/shared')
from common import *  # noqa
from scipy import stats

SEC = f'{WORK}/sec03_stimulus'
Q, RLO, RHI = 15.0, 10.0, 30.0
NT = 100


def seqs():
    """Return (S, T, B). S: one row per (seq, trial), 10,000 rows, sorted. Adds unwrapped mean U."""
    T, B = load()
    S = T.drop_duplicates(['seq', 'trial']).sort_values(['seq', 'trial']).reset_index(drop=True)
    S = S[['seq', 'trial', 'obs', 'hmean', 'hsd', 'hi', 'noise', 'd_hmean', 'hsd_switch']].copy()
    S['d0'] = S['d_hmean'].fillna(0.0)
    S['U'] = S.groupby('seq')['hmean'].transform('first') + S.groupby('seq')['d0'].cumsum()
    return S, T, B


def arrays(S):
    """(100, 100) arrays: hmean, U (unwrapped), hsd, obs."""
    g = lambda c: S[c].values.reshape(-1, NT)
    return g('hmean'), g('U'), g('hsd'), g('obs')


def runs_of(h):
    """List of (state, length, is_first, is_last) for one regime vector."""
    ch = np.r_[0, np.flatnonzero(np.diff(h)) + 1, len(h)]
    n = len(ch) - 1
    return [(h[ch[i]], ch[i + 1] - ch[i], i == 0, i == n - 1) for i in range(n)]


def run_table(H):
    rows = []
    for k, h in enumerate(H):
        for (s, L, f, l) in runs_of(h):
            rows.append((k, s, L, f, l))
    return pd.DataFrame(rows, columns=['seq', 'hsd', 'len', 'first', 'last'])


# ---------- simulator ----------
def sim_regimes(n, rng, lmin=5, lmax=40, p=1 / 16, nt=NT):
    """Constrained process: no switch before age lmin, hazard p for ages lmin..lmax-1, forced switch at lmax.
    lmin=1, lmax=inf gives the textbook geometric(1/16) Markov chain."""
    H = np.empty((n, nt))
    for i in range(n):
        s = rng.random() < 0.5
        out = []
        while len(out) < nt:
            L = (lmin - 1) + rng.geometric(p)
            if lmax is not None:
                L = min(L, lmax)
            out.extend([RHI if s else RLO] * L)
            s = not s
        H[i] = out[:nt]
    return H


def sim_walk(n, rng, nt=NT):
    """hmean stored as integers: continuous wrapped walk rounded to integer degrees (one of several
    indistinguishable implementations)."""
    m0 = rng.uniform(0, 360, n)
    Uc = m0[:, None] + np.c_[np.zeros(n), np.cumsum(rng.normal(0, Q, (n, nt - 1)), 1)]
    Ur = np.round(Uc)
    return Ur  # unwrapped, rounded; hmean = Ur % 360


def sim_set(n, rng, **kw):
    H = sim_regimes(n, rng, **kw)
    U = sim_walk(n, rng)
    O = (U + rng.normal(0, 1, U.shape) * H) % 360
    return U, H, O


# ---------- window discriminability ----------
def inc_cov(k, r):
    """Covariance of k consecutive obs increments under RW(q=15^2) + noise r^2 (MA(1) structure)."""
    S = np.diag(np.full(k, Q ** 2 + 2 * r ** 2))
    if k > 1:
        S += np.diag(np.full(k - 1, -r ** 2), 1) + np.diag(np.full(k - 1, -r ** 2), -1)
    return S


def llr_windows(D, k):
    """D: (n, k) increments. Returns log p(D|hi) - log p(D|lo)."""
    out = []
    for r in (RHI, RLO):
        Sg = inc_cov(k, r)
        Si = np.linalg.inv(Sg)
        _, ld = np.linalg.slogdet(Sg)
        out.append(-0.5 * np.einsum('ij,jk,ik->i', D, Si, D) - 0.5 * ld)
    return out[0] - out[1]


def auc(pos, neg):
    """P(score_pos > score_neg) + 0.5 ties, via ranks."""
    x = np.r_[pos, neg]
    rk = stats.rankdata(x)
    n1, n0 = len(pos), len(neg)
    return (rk[:n1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


# ---------- known-regime oracle ----------
def ev_points(s):
    """Expected points of small and large paddle centred on a Gaussian predictive with SD s."""
    ps = 2 * stats.norm.cdf(30 / s) - 1
    pl = 2 * stats.norm.cdf(60 / s) - 1
    return 10 * ps - 10 * (1 - ps), 5 * pl - 10 * (1 - pl)


def kalman_oracle(obs, hsd, q=Q):
    """Known-regime, known-q Kalman filter on the circle. Paddle centred on predictive mean; width chosen to
    maximise expected points. Trial 0: no information (uniform) -> large paddle at 0 deg.
    Returns (realised points per trial, expected points per trial, large-chosen indicator)."""
    n = len(obs)
    pts = np.zeros(n); evs = np.zeros(n); lg = np.zeros(n, bool)
    # trial 0
    lg[0] = True; evs[0] = 5 * 120 / 360 - 10 * 240 / 360
    pts[0] = 5 if abs(cdiff(obs[0], 0.0)) <= 60 else -10
    m, P = obs[0], hsd[0] ** 2  # posterior after obs 0
    for t in range(1, n):
        Pp = P + q ** 2
        s = np.sqrt(Pp + hsd[t] ** 2)
        es, el = ev_points(s)
        lg[t] = el > es
        evs[t] = max(es, el)
        w = 60 if lg[t] else 30
        pe = cdiff(obs[t], m)
        hit = abs(pe) <= w
        pts[t] = (5 if lg[t] else 10) if hit else -10
        K = Pp / (Pp + hsd[t] ** 2)
        m = (m + K * pe) % 360
        P = (1 - K) * Pp
    return pts, evs, lg
