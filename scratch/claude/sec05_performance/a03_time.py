"""Time: learning across blocks and within-block time course (start transient, end effects)."""
import sys; sys.path.insert(0, '/Users/owenjz/Workspace/Docs/966/final/scratch/claude/shared')
from common import *
from scipy import stats
import statsmodels.formula.api as smf
OUT = f'{WORK}/sec05_performance'
T, B = load()
T['aerr'] = abs(T.err_mean); T['ape'] = abs(T.pe)
def ms(x): x = np.asarray(x, float); return f'{np.nanmean(x):.3f} ± {sem(x):.3f}'

# ---------------- block-level metrics ----------------
def blockmet(g):
    pl = g.groupby('hi').large.mean()
    return pd.Series(dict(hit=g.hit.mean(), large=g.large.mean(),
                          err_rms=np.sqrt(np.mean(g.err_mean[g.trial >= 10] ** 2)),
                          approp=pl.get(1, np.nan) - pl.get(0, np.nan), pts=g.points.sum()))
BM = T.groupby(['sub', 'block']).apply(blockmet, include_groups=False).reset_index()
BM = BM.merge(B[['sub', 'block', 'seq', 'score']], on=['sub', 'block'])
BM.to_csv(f'{OUT}/tables/block_metrics.csv', index=False)
BM['subf'] = 's' + BM['sub'].astype(str); BM['seqf'] = 'q' + BM['seq'].astype(str)
print('blocks missing one regime:', BM.approp.isna().sum())
mets = ['score', 'hit', 'large', 'err_rms', 'approp']
print('=== trend across blocks ===')
trend = []
for m in mets:
    sl = BM.groupby('sub').apply(lambda g: np.polyfit(g.block, g[m], 1)[0] if g[m].notna().sum() > 2 else np.nan, include_groups=False)
    tt = stats.ttest_1samp(sl.dropna(), 0)
    first = BM[BM.block <= 2].groupby('sub')[m].mean(); last = BM[BM.block >= 12].groupby('sub')[m].mean()
    pw = stats.wilcoxon((last - first).dropna())
    # OLS with participant and sequence fixed effects (controls for sequence difficulty)
    fit = smf.ols(f'{m} ~ block + subf + seqf', BM.dropna(subset=[m])).fit()
    trend.append(dict(metric=m, slope_per_block=sl.mean(), slope_sem=sem(sl), t=tt.statistic, p=tt.pvalue,
                      first3=first.mean(), last3=last.mean(), p_wilcoxon_last_vs_first=pw.pvalue,
                      slope_FE=fit.params['block'], p_FE=fit.pvalues['block'], change_over_14_blocks=14 * sl.mean()))
TR = pd.DataFrame(trend); print(TR.round(4).to_string())
TR.to_csv(f'{OUT}/tables/block_trends.csv', index=False)
# is first block special?
for m in mets:
    b0 = BM[BM.block == 0].groupby('sub')[m].mean(); rest = BM[BM.block > 0].groupby('sub')[m].mean()
    print(f'{m}: block0 {b0.mean():.3f} vs blocks1-14 {rest.mean():.3f}, wilcoxon p={stats.wilcoxon(b0 - rest).pvalue:.4f}')
# slope excluding block 0
for m in mets:
    d = BM[BM.block > 0]
    fit = smf.ols(f'{m} ~ block + subf + seqf', d.dropna(subset=[m])).fit()
    print(f'{m}: FE slope excluding block 0: {fit.params["block"]:.4f}, p={fit.pvalues["block"]:.4f}')

# ---------------- within-block time course ----------------
print('\n=== within-block ===')
W = T.groupby(['sub', 'trial']).agg(hit=('hit', 'mean'), large=('large', 'mean'), aerr=('aerr', 'median'),
                                    aerr_mean=('aerr', 'mean'), pts=('points', 'mean'), hi=('hi', 'mean')).reset_index()
Wm = W.groupby('trial')[['hit', 'large', 'aerr', 'aerr_mean', 'pts', 'hi']].mean()
print(Wm.head(16).round(3))
W.to_csv(f'{OUT}/tables/within_block_per_sub.csv', index=False)
t0 = T[T.trial == 0]
print('trial0: paddle at exactly 0 deg (default?)', (t0.betloc_raw == 0).mean(), ' n', (t0.betloc_raw == 0).sum())
print('trial0 by default:', t0.groupby(t0.betloc_raw == 0)[['hit', 'aerr', 'large']].mean())
print('trial0 default use per sub (n blocks of 15):', t0.groupby('sub').betloc_raw.apply(lambda x: (x == 0).sum()).values)
print('trial0 width large frac', t0.large.mean(), ' trial0 mean |err|', t0.aerr.mean(), '(uniform expectation 90)')
print('trial0 hit rate by width', t0.groupby('large').hit.mean().to_dict(), 'chance would be 1/6 small, 1/3 large')
# trial-0 paddle location vs previous block end, vs trial-0 beam? (can't see beam). Distribution of nonzero trial0 betloc
nz = t0[t0.betloc_raw != 0]
print('nonzero trial0 betloc: mean |err|', nz.aerr.mean(), ' Rayleigh-ish resultant of betloc', np.abs(np.mean(np.exp(1j * np.deg2rad(nz.betloc)))))
# steady state
ss = T[T.trial >= 20]
print('steady state (trials 20-99): hit', ss.hit.mean(), 'median aerr', ss.aerr.median(), 'mean aerr', ss.aerr.mean())
# trials to find mean: first trial with |err|<=30 in each block, and first trial after which running median is at ss
ft = T.groupby(['sub', 'block']).apply(lambda g: g.trial[g.aerr <= 30].min() if (g.aerr <= 30).any() else np.nan, include_groups=False)
print('first trial with |err|<=30: median', ft.median(), 'quantiles', ft.quantile([.25, .75, .9, .99]).values, 'mean', ft.mean())
print('per-sub mean first-trial-within-30', ms(ft.groupby('sub').mean()))
ft.rename('first_within30').to_csv(f'{OUT}/tables/first_within30.csv')
# how many trials until per-trial mean |err| within 10% of steady state
ssv = Wm.aerr_mean.loc[20:].mean()
print('steady mean |err| (avg of per-sub trial means, trials 20-99)', ssv)
print('first trial where mean |err| <= 1.1*ss:', Wm.index[Wm.aerr_mean <= 1.1 * ssv].min())
print('hit rate by trial 0..10:', Wm.hit.loc[:10].round(3).values)
# per regime within-block: control for regime
Wr = T[T.trial < 15].groupby(['hi', 'trial']).hit.mean().unstack(0); print(Wr.round(3))
# first-block extra transient? trial 0..4 hit block0 vs others
print('trials 0-4 hit block0 vs later', T[(T.trial < 5) & (T.block == 0)].hit.mean(), T[(T.trial < 5) & (T.block > 0)].hit.mean())
# points lost to start transient: points on trials 0-9 relative to steady per-trial points
sspt = T[T.trial >= 20].groupby('sub').points.mean()
early = T[T.trial < 10].groupby('sub').points.sum() / 15
print('points per block in trials 0-9:', ms(early), 'vs steady-state expectation', ms(10 * sspt), ' shortfall', ms(10 * sspt - early))
# end-of-block effects
print('\n=== end-of-block ===')
def per(m, lo, hi): return T[(T.trial >= lo) & (T.trial <= hi)].groupby('sub')[m].mean()
for m in ['hit', 'large', 'aerr', 'points']:
    mid = per(m, 20, 89); end = per(m, 90, 99); last = per(m, 99, 99); end5 = per(m, 95, 99)
    print(f'{m}: mid(20-89) {mid.mean():.3f}  end(90-99) {end.mean():.3f}  p={stats.wilcoxon(end - mid).pvalue:.3f};  '
          f'95-99 {end5.mean():.3f} p={stats.wilcoxon(end5 - mid).pvalue:.3f}; trial99 {last.mean():.3f} p={stats.wilcoxon(last - mid).pvalue:.3f}')
# regime controlled end effect for large: compare P(large | hi) at end vs mid
for hi in (0, 1):
    d = T[T.hi == hi]
    mid = d[(d.trial >= 20) & (d.trial <= 89)].groupby('sub').large.mean(); end = d[d.trial >= 90].groupby('sub').large.mean()
    print(f'P(large|hi={hi}) mid {mid.mean():.3f} end {end.mean():.3f} p={stats.wilcoxon((end - mid).dropna()).pvalue:.3f}')
# regime composition by trial index
print('P(hi) trial 0', T[T.trial == 0].hi.mean(), ' trials 90-99', T[T.trial >= 90].hi.mean(), ' 20-89', T[(T.trial >= 20) & (T.trial < 90)].hi.mean())
Wm.to_csv(f'{OUT}/tables/within_block_mean.csv')
# regime-controlled end-of-block effect on points and hit (per sub, within regime, then averaged over regimes)
for m in ['points', 'hit', 'aerr']:
    dd = []
    for hi in (0, 1):
        d = T[T.hi == hi]
        mid = d[(d.trial >= 20) & (d.trial <= 89)].groupby('sub')[m].mean(); end = d[d.trial >= 90].groupby('sub')[m].mean()
        dd.append(end - mid)
    dm = (dd[0] + dd[1]) / 2
    print(f'regime-controlled end(90-99) - mid(20-89) {m}: {dm.mean():.3f} ± {sem(dm):.3f}, wilcoxon p={stats.wilcoxon(dm).pvalue:.4f}')
