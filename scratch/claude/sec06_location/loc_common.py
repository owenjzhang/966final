"""Shared prep for section 06 (paddle location / update rule)."""
import sys
sys.path.insert(0, '/Users/owenjz/Workspace/Docs/966/final/scratch/claude/shared')
from common import *
from scipy import stats

SEC = '/Users/owenjz/Workspace/Docs/966/final/scratch/claude/sec06_location'
MOVE_TH = 1.5   # a "move" is |upd_c| >= 1.5 deg (one keyboard step; removes mouse jitter)

def prep():
    T, B = load()
    kb = T.groupby('sub').on_grid.mean() > 0.5
    T['kbd'] = T['sub'].map(kb).astype(bool)
    T['apos'] = T.pe.abs()
    T['fu'] = T.upd_c * np.sign(T.pe)            # update folded so that + = toward the beam
    T['move'] = (T.upd_c.abs() >= MOVE_TH).astype(float)
    T.loc[T.upd_c.isna(), 'move'] = np.nan
    T['zero'] = (T.upd_c.abs() < 1e-6).astype(float)
    T.loc[T.upd_c.isna(), 'zero'] = np.nan
    return T, B, kb

def lr0(u, p):
    """Learning rate = OLS slope of update on pe through the origin."""
    u = np.asarray(u, float); p = np.asarray(p, float)
    m = ~(np.isnan(u) | np.isnan(p))
    u, p = u[m], p[m]
    if len(p) < 5: return np.nan
    return (u * p).sum() / (p * p).sum()

def kalman_gain(q=15**2, r=10**2):
    p = (q + np.sqrt(q*q + 4*q*r)) / 2
    return p / (p + r), np.sqrt(p + r)

def paired(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    m = ~(np.isnan(a) | np.isnan(b)); a, b = a[m], b[m]
    t = stats.ttest_rel(a, b); w = stats.wilcoxon(a, b)
    return dict(n=len(a), mean_a=a.mean(), sem_a=sem(a), mean_b=b.mean(), sem_b=sem(b),
                mean_diff=(a-b).mean(), sem_diff=sem(a-b), ci=boot_ci(a-b), t=t.statistic, p_t=t.pvalue,
                p_w=w.pvalue, n_a_gt_b=int((a > b).sum()))

def fmt(d):
    return ', '.join(f'{k}={v:.4g}' if isinstance(v, (float, np.floating)) else f'{k}={v}' for k, v in d.items())

class Log:
    def __init__(self, name):
        self.f = open(f'{SEC}/tables/{name}.txt', 'w')
    def __call__(self, *a):
        s = ' '.join(str(x) for x in a); print(s); self.f.write(s + '\n'); self.f.flush()
