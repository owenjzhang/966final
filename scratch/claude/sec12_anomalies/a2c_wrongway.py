"""Wrong-way updates: does their rate depend on where on the ring the paddle is (keyboard direction confusion)?"""
import sys; sys.path.insert(0, '/Users/owenjz/Workspace/Docs/966/final/scratch/claude/shared')
from common import *
T = pd.read_pickle('work/T.pkl')
u = T[T.upd_c.notna() & (T.abspe > 20) & (T.trial >= 1)].copy()
u['moved'] = u.upd_c.abs() > 5
u = u[u.moved]
u['wrong'] = (np.sign(u.upd_c) != np.sign(u.pe)).astype(int)
u['bin'] = (u.betloc // 45 * 45).astype(int) % 360
print('wrong-way share of moves (|pe|>20, |upd|>5), by input:', u.groupby('kb').wrong.mean().round(4).to_dict(), ' n', u.groupby('kb').size().to_dict())
tab = u.groupby(['kb', 'bin']).wrong.mean().unstack().round(4)
print(tab.to_string())
per = u.groupby(['sub', 'bin']).wrong.mean().unstack()
print('per-sub wrong-way share (top):', u.groupby('sub').wrong.mean().sort_values(ascending=False).head(8).round(3).to_dict())
for s in u.groupby('sub').wrong.mean().sort_values(ascending=False).head(4).index:
    print(s, 'kb', int(u[u['sub'] == s].kb.iloc[0]), per.loc[s].round(2).to_dict())
# per-sub sinusoid test: logistic regression of wrong on sin/cos of position
import statsmodels.formula.api as smf
u['s'] = np.sin(np.deg2rad(u.betloc)); u['c'] = np.cos(np.deg2rad(u.betloc))
for s in u.groupby('sub').wrong.mean().sort_values(ascending=False).head(6).index:
    d = u[u['sub'] == s]
    try:
        m = smf.logit('wrong ~ s + c', d).fit(disp=0); m0 = smf.logit('wrong ~ 1', d).fit(disp=0)
        from scipy import stats
        lr = 2 * (m.llf - m0.llf); print(f'sub {s}: n={len(d)} wrong={d.wrong.sum()} position LR chi2(2)={lr:.1f} p={stats.chi2.sf(lr, 2):.2g} peak angle={np.rad2deg(np.arctan2(m.params.s, m.params.c)) % 360:.0f}')
    except Exception as e: print(s, e)
# where on the ring (pooled keyboard): logistic
for kb in [1, 0]:
    d = u[u.kb == kb]; m = smf.logit('wrong ~ s + c', d).fit(disp=0); m0 = smf.logit('wrong ~ 1', d).fit(disp=0)
    from scipy import stats
    lr = 2 * (m.llf - m0.llf); print(f'kb={kb}: position LR chi2(2)={lr:.1f} p={stats.chi2.sf(lr, 2):.2g} peak angle={np.rad2deg(np.arctan2(m.params.s, m.params.c)) % 360:.0f}')
