"""Shared helpers for section 08 (sequential structure): data prep, null-model simulations, per-subject stats."""
import sys
sys.path.insert(0, '/Users/owenjz/Workspace/Docs/966/final/scratch/claude/shared')
from common import *
from scipy import stats

SEC = '/Users/owenjz/Workspace/Docs/966/final/scratch/claude/sec08_sequential'
MOVE_EPS = 0.01          # |upd_c| < 0.01 deg  -> "no move"
Q, R_LO, R_HI = 15.0**2, 10.0**2, 30.0**2


def prep(T):
    """Add within-block lagged / run-length variables. T must hold one agent's (or all agents') trials."""
    T = T.sort_values(['sub', 'gtrial']).reset_index(drop=True).copy()
    g = T.groupby(['sub', 'block'], sort=False)
    T['moved'] = (T.upd_c.abs() >= MOVE_EPS).astype(float)
    T.loc[T.upd_c.isna(), 'moved'] = np.nan
    T['prev_upd'] = g.upd_c.shift(1)
    T['prev2_upd'] = g.upd_c.shift(2)
    T['prev_pe'] = g.pe.shift(1)
    T['prev2_pe'] = g.pe.shift(2)
    T['prev_hit'] = g.hit.shift(1)
    T['prev_large'] = g.large.shift(1)
    T['next_large'] = g.large.shift(-1)
    T['prev_moved'] = g.moved.shift(1)
    T['next_err'] = g.err_mean.shift(-1)
    T['wchange'] = (T.next_large != T.large).astype(float)
    T.loc[T.next_large.isna(), 'wchange'] = np.nan
    # run lengths (ending at t, inclusive): same-sign pe, consecutive misses, consecutive hits
    s = np.sign(T.pe.values)
    blk = (T['sub'].astype(int) * 100 + T.block).values
    hit = T.hit.values
    run_s = np.ones(len(T), int); miss_run = np.zeros(len(T), int); hit_run = np.zeros(len(T), int)
    for i in range(len(T)):
        new = i == 0 or blk[i] != blk[i - 1]
        if not new and s[i] == s[i - 1]:
            run_s[i] = run_s[i - 1] + 1
        miss_run[i] = 0 if hit[i] else (1 if new else miss_run[i - 1] + 1)
        hit_run[i] = 0 if not hit[i] else (1 if new else hit_run[i - 1] + 1)
    T['run_pe'] = run_s; T['miss_run'] = miss_run; T['hit_run'] = hit_run
    # regime run id (within block) and trials since switch
    T['reg_run'] = g.hsd_switch.cumsum()
    return T


# ---------------------------------------------------------------- null agents
def _simulate(T, gain_fn, noise_sd=None, move_thr=None, seed=0):
    """Generic delta-rule agent run on each participant's actual beam sequences.
    gain_fn(sub, hi, t, P) -> (gain, newP). Width is copied from the human (only matters for hit).
    The agent's paddle on trial 0 equals the human's trial-0 paddle.
    noise_sd: dict sub -> execution-noise SD (deg), added to the paddle and kept (belief = paddle).
    move_thr: dict sub -> threshold; the agent does not move when |intended update| < thr."""
    rng = np.random.default_rng(seed)
    out = []
    for (s, b), d in T.groupby(['sub', 'block'], sort=False):
        d = d.sort_values('trial')
        obs = d.obs.values; hi = d.hi.values
        n = len(d); loc = np.empty(n); loc[0] = d.betloc.values[0]
        P = 1e4
        for t in range(n - 1):
            k, P = gain_fn(s, hi[t], t, P)
            u = k * cdiff(obs[t], loc[t])
            if move_thr is not None and abs(u) < move_thr[s]:
                u = 0.0
            elif noise_sd is not None:
                u = u + rng.normal(0, noise_sd[s])
            loc[t + 1] = (loc[t] + u) % 360
        e = d.copy()
        e['betloc'] = loc
        e['pe'] = cdiff(obs, loc)
        e['err_mean'] = cdiff(loc, d.hmean.values)
        e['hit'] = (np.abs(e.pe) <= e.betwid / 2).astype(int)
        u = np.append(cdiff(loc[1:], loc[:-1]), np.nan)
        e['upd_c'] = u; e['upd'] = u
        out.append(e)
    return pd.concat(out)


def sim_kalman(T):
    """Null 1: Kalman filter that knows the current regime (q = 15^2, r = 10^2/30^2), flat prior at block start."""
    def gf(s, hi, t, P):
        r = R_HI if hi else R_LO
        k = P / (P + r)
        Ppost = (1 - k) * P
        return k, Ppost + Q
    return _simulate(T, gf)


def fit_human_gains(T):
    """Per-subject, per-regime OLS slope of upd_c on pe (|pe| < 90), residual SD (MAD-based) on moved trials,
    and a no-move threshold matched to the subject's no-move rate."""
    G = {}
    for s, d in T.groupby('sub'):
        d = d[d.upd_c.notna() & (d.pe.abs() < 90)]
        ks = {}
        for h in (0, 1):
            x = d[d.hi == h]
            ks[h] = np.sum(x.pe * x.upd_c) / np.sum(x.pe ** 2)
        res = d.upd_c - np.where(d.hi == 1, ks[1], ks[0]) * d.pe
        mv = d.upd_c.abs() >= MOVE_EPS
        sd = 1.4826 * np.median(np.abs(res[mv] - np.median(res[mv])))
        # threshold on |k*pe| so that P(|k*pe| < thr) matches observed no-move rate
        kp = np.abs(np.where(d.hi == 1, ks[1], ks[0]) * d.pe)
        thr = np.quantile(kp, 1 - mv.mean())
        G[s] = dict(k_lo=ks[0], k_hi=ks[1], sd=sd, thr=thr, p_nomove=1 - mv.mean())
    return pd.DataFrame(G).T


def sim_human_delta(T, G, seed=0):
    """Null 2: fixed-gain delta rule with each participant's own regime-specific gains, execution noise and
    a no-move threshold matched to the participant's no-move rate (knows the regime; no momentum)."""
    def gf(s, hi, t, P):
        return (G.loc[s, 'k_hi'] if hi else G.loc[s, 'k_lo']), P
    return _simulate(T, gf, noise_sd=G['sd'].to_dict(), move_thr=G['thr'].to_dict(), seed=seed)


# ---------------------------------------------------------------- stats helpers
def ols(y, X):
    X = np.column_stack([np.ones(len(y))] + list(X))
    b, *_ = np.linalg.lstsq(X, y, rcond=None)
    return b


def summ(x, name=''):
    """mean +- sem, bootstrap CI, t test vs 0, Wilcoxon, n positive."""
    x = np.asarray(x, float); x = x[~np.isnan(x)]
    ci = boot_ci(x)
    t = stats.ttest_1samp(x, 0)
    try:
        w = stats.wilcoxon(x).pvalue
    except ValueError:
        w = np.nan
    return dict(name=name, n=len(x), mean=x.mean(), sem=sem(x), ci_lo=ci[0], ci_hi=ci[1], median=np.median(x),
                q25=np.percentile(x, 25), q75=np.percentile(x, 75), min=x.min(), max=x.max(),
                t=t.statistic, p_t=t.pvalue, p_wilcoxon=w, n_pos=int((x > 0).sum()))


def fmt(d, nd=3):
    return (f"{d['name']}: {d['mean']:.{nd}f} ± {d['sem']:.{nd}f} (CI [{d['ci_lo']:.{nd}f}, {d['ci_hi']:.{nd}f}]; "
            f"median {d['median']:.{nd}f} [IQR {d['q25']:.{nd}f}, {d['q75']:.{nd}f}]; range {d['min']:.{nd}f}..{d['max']:.{nd}f}; "
            f"t={d['t']:.2f}, p={d['p_t']:.2g}; Wilcoxon p={d['p_wilcoxon']:.2g}; {d['n_pos']}/{d['n']} > 0)")
