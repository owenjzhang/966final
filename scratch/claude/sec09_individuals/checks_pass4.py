"""Reconcile split-half reliabilities with s05/s06 definitions."""
import sys; sys.path.insert(0, '/Users/owenjz/Workspace/Docs/966/final/scratch/claude/shared')
from common import *
T, B = load()
odd = T.block % 2 == 1
def ws_pooled(d): return d[d.hi == 1].large.mean() - d[d.hi == 0].large.mean()
def ws_blockmean(d): return d.groupby('block').apply(ws_pooled, include_groups=False).mean()
def lr0(d):
    u = d[d.upd_c.notna()]
    f = lambda e: (e.pe * e.upd_c).sum() / (e.pe ** 2).sum()
    return f(u[u.hi == 0]) - f(u[u.hi == 1])
def lr1(d):
    u = d[d.upd_c.notna()]
    f = lambda e: np.polyfit(e.pe, e.upd_c, 1)[0]
    return f(u[u.hi == 0]) - f(u[u.hi == 1])
for nm, fn in [('ws pooled', ws_pooled), ('ws mean of per-block', ws_blockmean), ('lrdiff through-origin', lr0), ('lrdiff with intercept', lr1)]:
    a = T[odd].groupby('sub').apply(fn, include_groups=False); b = T[~odd].groupby('sub').apply(fn, include_groups=False)
    r = np.corrcoef(a, b)[0, 1]; print(f'{nm:25s} r={r:.3f} SB={2*r/(1+r):.3f}')
# first-half vs second-half blocks (maybe s05 used this split)
first = T.block < 7.5
for nm, fn in [('ws pooled first/second', ws_pooled)]:
    a = T[first].groupby('sub').apply(fn, include_groups=False); b = T[~first].groupby('sub').apply(fn, include_groups=False)
    r = np.corrcoef(a, b)[0, 1]; print(f'{nm:25s} r={r:.3f}')
