"""Verification numbers for the third pass of section.tex."""
import sys; sys.path.insert(0, '/Users/owenjz/Workspace/Docs/966/final/scratch/claude/shared')
from common import *
import statsmodels.api as sm
D = '/Users/owenjz/Workspace/Docs/966/final/scratch/claude/sec09_individuals'
T, B = load(); M = pd.read_csv(f'{D}/tables/participant_metrics.csv')
z = lambda x: (x - x.mean()) / x.std(ddof=1)
X = pd.DataFrame({p: z(M[p]) for p in ['track_sd', 'p_large', 'width_sens', 'secs_trial']}); X['keyboard'] = M.keyboard
f = sm.OLS(M.score, sm.add_constant(X)).fit(); print('raw keyboard coef', f.params.keyboard.round(2), 'p', f.pvalues.keyboard.round(3), ' secs coef/SD', f.params.secs_trial.round(2), f.pvalues.secs_trial.round(3))
E = pd.read_csv(f'{D}/tables/metrics_early.csv'); L = pd.read_csv(f'{D}/tables/metrics_late.csv')
print('improve score', (L.score > E.score).sum(), ' improve track', (L.track_sd < E.track_sd).sum())
sc = B.pivot(index='sub', columns='block', values='score'); print('block0', sc[0].mean().round(1), 'blocks1-14', sc.loc[:, 1:].values.mean().round(1))
d = T[(T['sub'] == 21) & (T.upd_c.abs() >= 0.01)]
a = d.upd_c.abs(); print('P21 median move', a.median(), 'IQR', a.quantile([.25, .75]).values)
for lo, hi in [(0, 10), (10, 1e9), (0, 20), (60, 1e9)]:
    e = d[(d.pe.abs() >= lo) & (d.pe.abs() < hi)]
    print(f'P21 |pe| {lo}-{hi}: n {len(e)} median |upd| {e.upd_c.abs().median():.1f} wrong-dir {(np.sign(e.upd_c) != np.sign(e.pe)).mean():.2f}')
print('upd noise rank', M.sort_values('upd_resid_sd', ascending=False)[['sub', 'upd_resid_sd']].head(5).values.tolist())
# switches per block (count of within-block changes per block, mean over blocks)
spb = T.groupby(['sub', 'block']).apply(lambda g: (g.large.diff().abs() > 0).sum(), include_groups=False).groupby('sub').mean()
print('rare switchers (<=2.33/block):', (spb <= 2.34).sum(), sorted(spb[spb <= 2.34].index.tolist()), 'next', spb[spb > 2.34].min().round(2))
# P(no move) by |pe| small paddle pooled
u = T[T.upd_c.notna() & (T.large == 0)].copy(); u['b'] = pd.cut(u.pe.abs(), [0, 5, 10, 15, 20, 25, 30, 40, 60, 180])
print((u.upd_c.abs() < 0.01).groupby(u.b, observed=True).mean().round(2).to_dict())
