"""Second-pass corrections: tracking error excluding early trials, shuffled-width average, misc definitions."""
import sys; sys.path.insert(0, '/Users/owenjz/Workspace/Docs/966/final/scratch/claude/shared')
from common import *
from scipy import stats
T, B = load()
def ms(x): x = np.asarray(x, float); return f'{np.nanmean(x):.3f} ± {sem(x):.3f}'
for tmin in (0, 1, 10):
    d = T[T.trial >= tmin]
    for hi in (0, 1):
        g = d[d.hi == hi].groupby('sub')
        rms = g.err_mean.apply(lambda x: np.sqrt(np.mean(x**2)))
        ku = g.err_mean.apply(lambda x: stats.kurtosis(x))
        gt60 = g.err_mean.apply(lambda x: (abs(x) > 60).mean())
        dd = d[d.hi == hi]
        share = dd.err_mean.var() / dd.pe.var()
        print(f'trial>={tmin} hi={hi}: rms {ms(rms)} kurt {ms(ku)} >60 {ms(gt60)} share var {share:.3f} (var err {dd.err_mean.var():.0f}, var pe {dd.pe.var():.0f})')
# small paddle miss when |noise|<=5, by regime
for hi in (0, 1):
    m = (T.large == 0) & (abs(T.noise) <= 5) & (T.hi == hi)
    print(f'hi={hi} small |noise|<=5 miss pooled {1 - T.hit[m].mean():.3f}; trials>=10: {1 - T.hit[m & (T.trial >= 10)].mean():.3f}')
m = (T.large == 0) & (abs(T.noise) <= 5)
print('both regimes pooled', 1 - T.hit[m].mean())
# trial-1 median tracking error
t1 = T[T.trial == 1]; print('trial1 median |err| pooled', abs(t1.err_mean).median(), ' mean of participant medians', abs(t1.err_mean).groupby(t1['sub']).median().mean())
t2 = T[T.trial == 2]; print('trial2 pooled median', abs(t2.err_mean).median(), ' mean of sub medians', abs(t2.err_mean).groupby(t2['sub']).median().mean())
ss = T[T.trial >= 20]; print('steady pooled median', abs(ss.err_mean).median(), ' mean sub medians', abs(ss.err_mean).groupby(ss['sub']).median().mean())
# large on trials 0-2 in low regime
e = T[(T.trial <= 2) & (T.hi == 0)]
print('P(large | low, trials 0-2): per-sub', ms(e.groupby('sub').large.mean()), ' pooled', e.large.mean())
e = T[(T.trial == 4) & (T.hi == 0)]; print('P(large|low, trial 4) per-sub', ms(e.groupby('sub').large.mean()))
# transient cost
early = T[T.trial < 10].groupby('sub').points.sum() / 15
for lo in (10, 20):
    r = 10 * T[T.trial >= lo].groupby('sub').points.mean()
    print(f'transient cost vs trials>={lo} rate: {ms(r - early)}')
# shuffled-width counterfactual averaged over 200 permutations
rng = np.random.default_rng(1)
ap = abs(T.pe.values); lg = T.large.values; keys = T['sub'].values * 100 + T.block.values
idx = [np.where(keys == k)[0] for k in np.unique(keys)]
act = T.groupby('sub').points.sum().values / 15 + 110
res = []
for p in range(200):
    pts = np.empty(len(T))
    for ix in idx:
        l = rng.permutation(lg[ix]); a = ap[ix]
        pts[ix] = np.where(l == 1, np.where(a <= 60, 5, -10), np.where(a <= 30, 10, -10))
    res.append(pd.Series(pts).groupby(T['sub']).sum().values / 15 + 110)
res = np.mean(res, 0)
d = res - act
print(f'shuffled widths (mean over 200 perms): score {res.mean():.1f} ± {sem(res):.1f}; diff {d.mean():.1f} ± {sem(d):.1f}; n better {(d > 0).sum()}; wilcoxon p {stats.wilcoxon(d).pvalue:.2g}')
pd.DataFrame({'shuffled_mean200': res, 'actual': act}).to_csv(f'{WORK}/sec05_performance/tables/shuffled_width_200perm.csv')
