"""Paired human-vs-null comparisons for overshoot / wrong-way by |pe| range."""
from seqlib import *
lines = []
res = {}
for name in ['human', 'delta']:
    X = pd.read_pickle(f'{SEC}/cache/{name}.pkl'); X = X[X.upd_c.notna()].copy()
    same = np.sign(X.upd_c) == np.sign(X.pe)
    X['over'] = (same & (X.upd_c.abs() > X.pe.abs() + 0.5)).astype(float)
    X['wrong'] = ((~same) & (X.upd_c.abs() >= 1)).astype(float)
    X['over_mv'] = np.where(X.moved == 1, X.over, np.nan)
    res[name] = dict(
        over_all=X.groupby('sub').over.mean(), wrong_all=X.groupby('sub').wrong.mean(),
        over_small=X[X.pe.abs() <= 5].groupby('sub').over.mean(), wrong_small=X[X.pe.abs() <= 5].groupby('sub').wrong.mean(),
        over_big=X[X.pe.abs() > 60].groupby('sub').over.mean(), wrong_big=X[X.pe.abs() > 60].groupby('sub').wrong.mean(),
        # among moves with |pe|<=5, fraction that are 'away from beam or past it': direction-independence
        p_away_moves_small=X[(X.pe.abs() <= 5) & (X.moved == 1)].groupby('sub').wrong.mean())
for k in res['human']:
    h, d = res['human'][k], res['delta'][k]
    lines.append(f'{k}: human {h.mean():.3f}±{sem(h):.3f}, delta null {d.mean():.3f}±{sem(d):.3f}; ' + fmt(summ(h - d, 'human-null')))
# large-|pe| overshoot: how big? median overshoot ratio among overshoot trials with |pe|>60
X = pd.read_pickle(f'{SEC}/cache/human.pkl'); X = X[X.upd_c.notna() & (X.pe.abs() > 60)]
r = X.upd_c / X.pe
lines.append(f'|pe|>60 pooled: n={len(X)}, median gain {r.median():.2f}, frac gain>1 {np.mean(r > 1):.3f}, frac gain>1.5 {np.mean(r > 1.5):.3f}')
open(f'{SEC}/tables/a09_overshoot_check.txt', 'w').write('\n'.join(lines)); print('\n'.join(lines))
