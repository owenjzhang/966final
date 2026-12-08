"""Core machinery for section 04 (yardsticks): sequence arrays, scoring, reference agents.
Everything here is built from scratch from the task definition in shared/BRIEF.md.

Conventions
- Arrays are (n_seq=100, n_trial=100). On trial t an agent may use only obs[0..t-1].
- Trial 0 (no information): every heuristic agent puts the paddle at 0 deg; the ideal observer faces a
  uniform predictive and picks the large paddle (EV -5 vs -6.67). Location learners are initialised
  with loc[1] = obs[0] (the first beam), then apply their update rule.
- Points: +10 small hit, +5 large hit, -10 miss; hit iff |cdiff(obs, loc)| <= width/2.
"""
import sys
sys.path.insert(0, '/Users/owenjz/Workspace/Docs/966/final/scratch/claude/shared')
from common import *
import numpy as np
from scipy.stats import norm

SEC = f'{WORK}/sec04_benchmarks'
SD_LO, SD_HI, Q_SD, HAZ = 10.0, 30.0, 15.0, 1 / 16


# ---------------------------------------------------------------- data
def seq_arrays(T):
    U = T.drop_duplicates(['seq', 'trial']).sort_values(['seq', 'trial'])
    f = lambda c: U[c].to_numpy(float).reshape(100, 100)
    return f('obs'), f('hmean'), f('hsd')


def human_arrays(T):
    """Human paddle per (sub, block): loc, large, seq index. Shapes (30,15,100), (30,15,100), (30,15)."""
    S = T.sort_values(['sub', 'block', 'trial'])
    loc = S.betloc.to_numpy(float).reshape(30, 15, 100)
    lg = S.large.to_numpy(bool).reshape(30, 15, 100)
    sq = S.groupby(['sub', 'block']).seq.first().to_numpy().reshape(30, 15)
    return loc, lg, sq


# ---------------------------------------------------------------- scoring
def points(loc, large, obs):
    pe = np.abs(cdiff(obs, loc))
    large = np.asarray(large, bool)
    hit = pe <= np.where(large, 60.0, 30.0)
    return np.where(hit, np.where(large, 5, 10), -10).astype(float)


def p_capture_true(loc, halfw, hmean, sd):
    """P(|obs - loc| <= halfw) for obs ~ wrapped N(hmean, sd^2) (3 wraps)."""
    e = cdiff(loc, hmean)
    p = 0.0
    for k in (-360, 0, 360):
        p = p + norm.cdf((e + halfw + k) / sd) - norm.cdf((e - halfw + k) / sd)
    return p


def expected_points_true(loc, large, hmean, hsd):
    """Expected points under the true generative distribution of this trial's beam (removes beam noise)."""
    large = np.asarray(large, bool)
    ps = p_capture_true(loc, 30.0, hmean, hsd)
    pl = p_capture_true(loc, 60.0, hmean, hsd)
    return np.where(large, 15 * pl - 10, 20 * ps - 10)


# ---------------------------------------------------------------- simple location rules
def delta_rule(obs, alpha):
    """alpha may be a scalar or an array of per-trial gains (n_seq, n_trial) applied after obs[t]."""
    n, m = obs.shape
    a = np.broadcast_to(np.asarray(alpha, float), obs.shape)
    loc = np.zeros_like(obs)
    loc[:, 1] = obs[:, 0]
    for t in range(1, m - 1):
        loc[:, t + 1] = (loc[:, t] + a[:, t] * cdiff(obs[:, t], loc[:, t])) % 360
    return loc


def last_obs(obs):
    loc = np.zeros_like(obs)
    loc[:, 1:] = obs[:, :-1]
    return loc


def never_move(obs):
    """Paddle stays at 0 deg on every trial (never moves)."""
    return np.zeros_like(obs)


def kalman_ss(q, r):
    """Steady-state prior variance P of the mean, gain K, posterior var, predictive var of next obs."""
    P = (q + np.sqrt(q * q + 4 * q * r)) / 2
    K = P / (P + r)
    return dict(P=P, K=K, post=P * r / (P + r), pred_obs=P + r)


# ---------------------------------------------------------------- ideal Bayesian observer
N = 720                      # 0.5 deg grid
DX = 360 / N
X = np.arange(N) * DX


def wn_kernel(sd):
    d = cdiff(X, 0.0)
    k = sum(np.exp(-0.5 * ((d + 360 * j) / sd) ** 2) for j in (-2, -1, 0, 1, 2))
    return k / k.sum()


def box_kernel(halfw):
    d = np.abs(cdiff(X, 0.0))
    k = (d < halfw - 1e-9).astype(float)
    k[np.isclose(d, halfw)] = 0.5      # trapezoid rule at the edges
    return k


F = np.fft.rfft
IF = lambda z: np.fft.irfft(z, N, axis=-1)
FK_LO, FK_HI, FK_Q = F(wn_kernel(SD_LO)), F(wn_kernel(SD_HI)), F(wn_kernel(Q_SD))
FB30, FB60 = F(box_kernel(30)), F(box_kernel(60))


def wn_lik(o, sd):
    d = cdiff(X, o)
    return sum(np.exp(-0.5 * ((d + 360 * j) / sd) ** 2) for j in (-1, 0, 1)) / sd


def circ_mean_sd(p):
    ang = np.deg2rad(X)
    mu = np.rad2deg(np.angle(np.sum(p * np.exp(1j * ang)))) % 360
    sd = np.sqrt(np.sum(p * cdiff(X, mu) ** 2))
    return mu, sd


def decide(pred):
    """Given the predictive pmf of the next beam on the grid, return best (loc, large, EV) and EV curves."""
    ps = np.clip(IF(F(pred) * FB30), 0, 1)
    pl = np.clip(IF(F(pred) * FB60), 0, 1)
    evs, evl = 20 * ps - 10, 15 * pl - 10
    i_s, i_l = np.argmax(evs), np.argmax(evl)
    if evl[i_l] > evs[i_s]:
        return X[i_l], True, evl[i_l], evs, evl
    return X[i_s], False, evs[i_s], evs, evl


def ideal_observer(obs, constrained=False, hazard=HAZ, rmin=5, rmax=40, keep_curves=False):
    """Exact grid filter. State = (variance state s in {lo,hi}[, run length r]) x mean on 0.5-deg grid.
    nominal: switch prob `hazard` every trial. constrained: hazard 0 for r<rmin, `hazard` for rmin<=r<rmax,
    1 at r=rmax (matches the 5-40 run-length constraint).
    keep_curves: also return float32 arrays ps_curve/pl_curve (n_seq, n_trial, N): predictive capture
    probability of the small/large paddle at every grid location (for 'IO-optimal width given a location').
    Returns dict of (n_seq, n_trial) arrays."""
    ns, nt = obs.shape
    out = {k: np.zeros((ns, nt)) for k in
           ['loc', 'large', 'p_high', 'pred_sd', 'pred_mu', 'ev', 'pit', 'p_high_post']}
    if keep_curves:
        out['ps_curve'] = np.zeros((ns, nt, N), np.float32); out['pl_curve'] = np.zeros((ns, nt, N), np.float32)
    R = rmax if constrained else 1
    lik_sd = np.array([SD_LO, SD_HI])
    for s_ in range(ns):
        p = np.zeros((2, R, N))
        p[:, 0, :] = 0.5 / N
        for t in range(nt):
            ms = p.sum(axis=1)                                   # (2, N) marginal over run length
            pred = IF(F(ms[0]) * FK_LO) + IF(F(ms[1]) * FK_HI)
            pred = np.clip(pred, 0, None); pred /= pred.sum()
            loc, lg, ev, evs, evl = decide(pred)
            mu, sd = circ_mean_sd(pred)
            o = obs[s_, t]
            # PIT on the circle, cut at mu-180 (cut independent of obs)
            order = cdiff(X, mu)
            pit = pred[order < cdiff(o, mu)].sum()
            if keep_curves:
                out['ps_curve'][s_, t] = (evs + 10) / 20; out['pl_curve'][s_, t] = (evl + 10) / 15
            for k, v in zip(['loc', 'large', 'p_high', 'pred_sd', 'pred_mu', 'ev', 'pit'],
                            [loc, lg, ms[1].sum(), sd, mu, ev, pit]):
                out[k][s_, t] = v
            # update with obs[t]
            lik = np.stack([wn_lik(o, lik_sd[0]), wn_lik(o, lik_sd[1])])     # (2, N)
            post = p * lik[:, None, :]
            post /= post.sum()
            out['p_high_post'][s_, t] = post[1].sum()
            # variance-state transition
            if constrained:
                r = np.arange(1, R + 1)
                h = np.where(r < rmin, 0.0, np.where(r >= rmax, 1.0, hazard))
                new = np.zeros_like(post)
                stay = post * (1 - h)[None, :, None]
                new[:, 1:, :] += stay[:, :-1, :]
                sw = (post * h[None, :, None]).sum(axis=1)               # (2, N)
                new[0, 0, :] += sw[1]; new[1, 0, :] += sw[0]
            else:
                new = np.empty_like(post)
                new[0] = (1 - hazard) * post[0] + hazard * post[1]
                new[1] = (1 - hazard) * post[1] + hazard * post[0]
            # mean diffusion
            p = np.clip(IF(F(new) * FK_Q), 0, None)
            p /= p.sum()
    out['large'] = out['large'].astype(bool)
    return out
