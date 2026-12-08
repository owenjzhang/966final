"""Between participants: distributions, variance decomposition (participant / sequence / residual),
split-half reliability, score drivers (hit rate vs width use), streaks."""
import sys; sys.path.insert(0, '/Users/owenjz/Workspace/Docs/966/final/scratch/claude/shared')
from common import *
from scipy import stats
import statsmodels.formula.api as smf
import statsmodels.api as sm
OUT = f'{WORK}/sec05_performance'
T, B = load()
BM = pd.read_csv(f'{OUT}/tables/block_metrics.csv')
def ms(x): x = np.asarray(x, float); return f'{np.nanmean(x):.3f} ± {sem(x):.3f}'

# ---------- participant-level core metrics ----------
def submet(g):
    pl = g.groupby('hi').large.mean()
    hits = g[g.hit == 1]
    return pd.Series(dict(score=g.points.sum() / 15 + 110, hit=g.hit.mean(), large=g.large.mean(),
                          err_rms=np.sqrt(np.mean(g.err_mean[g.trial >= 10] ** 2)),
                          approp=pl[1] - pl[0], large_share_hits=hits.large.mean(),
                          kbd=g.on_grid.mean() > 0.5))
S = T.groupby('sub').apply(submet, include_groups=False)
S.to_csv(f'{OUT}/tables/per_sub_core.csv')
print(S.describe().T.round(3))
print('best participant', S.score.idxmax(), S.loc[S.score.idxmax()].to_dict())
print('worst participant', S.score.idxmin(), S.loc[S.score.idxmin()].to_dict())
print('n keyboard', S.kbd.sum())
print('correlations across participants (spearman):'); print(S[['score', 'hit', 'large', 'err_rms', 'approp']].corr('spearman').round(2))

# ---------- score drivers ----------
# exact identity: points/trial = h*(r+10) - 10, r = mean reward per hit = 10 - 5*large_share_hits
S['ppt'] = (S.score - 110) / 100
chk = S.hit * (20 - 5 * S.large_share_hits) - 10
print('identity check max err', (chk - S.ppt).abs().max())
Z = (S[['score', 'hit', 'large', 'err_rms', 'approp']] - S[['score', 'hit', 'large', 'err_rms', 'approp']].mean()) / S[['score', 'hit', 'large', 'err_rms', 'approp']].std()
for f in ['score ~ hit', 'score ~ large', 'score ~ hit + large', 'score ~ err_rms', 'score ~ err_rms + large', 'score ~ err_rms + large + approp', 'hit ~ err_rms + large']:
    fit = smf.ols(f, Z).fit()
    print(f'{f:35s} R2={fit.rsquared:.3f}  betas', fit.params.drop('Intercept').round(3).to_dict(), 'p', fit.pvalues.drop('Intercept').round(4).to_dict())
# within-participant across blocks: same regression with participant FE
BMz = BM.copy()
fit = smf.ols('score ~ hit + large', BMz).fit(); print('block-level score~hit+large R2', round(fit.rsquared, 3), fit.params.round(2).to_dict())

# ---------- variance decomposition of block score ----------
print('\n=== variance decomposition (crossed random effects: participant, sequence) ===')
BM['one'] = 1
BM['subf'] = 's' + BM['sub'].astype(str); BM['seqf'] = 'q' + BM['seq'].astype(str)
vc_rows = []
for m in ['score', 'hit', 'large', 'err_rms', 'approp']:
    d = BM.dropna(subset=[m]).copy()
    d['y'] = d[m]
    md = sm.MixedLM.from_formula('y ~ block', groups='one', vc_formula={'sub': '0 + subf', 'seq': '0 + seqf'},
                                 data=d, re_formula='0')
    try:
        r = md.fit(reml=True, method='lbfgs')
        vs = dict(zip(md.exog_vc.names, r.vcomp)); res = r.scale
    except Exception as e:
        print('fail', m, e); continue
    tot = vs['sub'] + vs['seq'] + res
    vc_rows.append(dict(metric=m, var_sub=vs['sub'], var_seq=vs['seq'], var_resid=res,
                        frac_sub=vs['sub'] / tot, frac_seq=vs['seq'] / tot, frac_resid=res / tot,
                        sd_sub=np.sqrt(vs['sub']), sd_seq=np.sqrt(vs['seq']), sd_resid=np.sqrt(res)))
VC = pd.DataFrame(vc_rows); print(VC.round(3).to_string()); VC.to_csv(f'{OUT}/tables/variance_decomposition.csv', index=False)
# cross-check with a simple fixed-effects two-way ANOVA (type II sums of squares, partial)
from statsmodels.stats.anova import anova_lm
BM['subf'] = 's' + BM['sub'].astype(str); BM['seqf'] = 'q' + BM['seq'].astype(str)
a = anova_lm(smf.ols('score ~ subf + seqf + block', BM).fit(), typ=2); print(a.round(1))
print('raw block-score SD', BM.score.std(), ' between-sub SD of means', BM.groupby('sub').score.mean().std(),
      ' mean within-sub SD', BM.groupby('sub').score.std().mean())
# what makes a sequence hard? sequence-level properties vs mean score (residualised on participant)
fit = smf.ols('score ~ subf + block', BM).fit(); BM['res_sub'] = fit.resid
seqprop = T.groupby('seq').agg(frac_hi=('hi', 'mean'), step_sd=('d_hmean', 'std'),
                               n_switch=('hsd_switch', 'sum'), noise_abs=('noise', lambda x: np.abs(x).mean()))
seqprop['n_switch'] = seqprop.n_switch / T.groupby('seq').size() * 100
sq = BM.groupby('seq').res_sub.mean().to_frame().join(seqprop)
sq['n_uses'] = BM.groupby('seq').size()
print('sequence-level (n=100) Spearman with participant-residualised score:')
for c in ['frac_hi', 'step_sd', 'n_switch', 'noise_abs']:
    r = stats.spearmanr(sq[c], sq.res_sub); print(f'  {c}: rho={r[0]:.3f} p={r[1]:.4f}')
print('block-level OLS: score ~ subf + frac_hi + step_sd')
BMx = BM.merge(seqprop, left_on='seq', right_index=True)
fit = smf.ols('score ~ subf + frac_hi + step_sd + n_switch + block', BMx).fit()
print(fit.params[['frac_hi', 'step_sd', 'n_switch', 'block']].round(2).to_dict(), fit.pvalues[['frac_hi', 'step_sd', 'n_switch', 'block']].round(4).to_dict())
print('frac_hi range over seq', seqprop.frac_hi.min(), seqprop.frac_hi.max(), 'sd', seqprop.frac_hi.std())
sq.to_csv(f'{OUT}/tables/sequence_difficulty.csv')

# ---------- split-half reliability ----------
print('\n=== split-half reliability (odd vs even blocks) ===')
rel = []
for m in ['score', 'hit', 'large', 'err_rms', 'approp']:
    od = BM[BM.block % 2 == 1].groupby('sub')[m].mean(); ev = BM[BM.block % 2 == 0].groupby('sub')[m].mean()
    r = stats.pearsonr(od, ev)[0]; rs = stats.spearmanr(od, ev)[0]
    # metric recomputed from pooled trials of the half, not block means (for approp)
    rel.append(dict(metric=m, r_odd_even=r, spearman=rs, spearman_brown=2 * r / (1 + r)))
REL = pd.DataFrame(rel); print(REL.round(3)); REL.to_csv(f'{OUT}/tables/split_half.csv', index=False)

# ---------- streaks ----------
print('\n=== streaks ===')
def runs(x):
    x = np.asarray(x); out = {0: [], 1: []}
    start = 0
    for i in range(1, len(x) + 1):
        if i == len(x) or x[i] != x[start]:
            out[x[start]].append(i - start); start = i
    return out
emp = {0: [], 1: []}; sim = {0: [], 1: []}; simc = {0: [], 1: []}
rng = np.random.default_rng(0)
for (s, b), g in T.groupby(['sub', 'block']):
    h = g.hit.values.astype(int)
    r = runs(h); emp[0] += r[0]; emp[1] += r[1]
    for k in range(20):  # null 1: shuffle within block (keeps the block's hit rate)
        r = runs(rng.permutation(h)); sim[0] += r[0]; sim[1] += r[1]
# null 2: Bernoulli with each trial's own regime x width hit probability for that participant (keeps the regime structure)
ph = T.groupby(['sub', 'hi', 'large']).hit.transform('mean').values
T['_p'] = ph
for (s, b), g in T.groupby(['sub', 'block']):
    for k in range(20):
        r = runs((rng.random(len(g)) < g._p.values).astype(int)); simc[0] += r[0]; simc[1] += r[1]
for v, name in ((1, 'hit'), (0, 'miss')):
    e = np.array(emp[v]); n1 = np.array(sim[v]); n2 = np.array(simc[v])
    print(f'{name} runs: mean length emp {e.mean():.3f} shuffle {n1.mean():.3f} regime-width null {n2.mean():.3f}; '
          f'max emp {e.max()} ; P(len>=3) emp {(e >= 3).mean():.3f} shuf {(n1 >= 3).mean():.3f} null2 {(n2 >= 3).mean():.3f}; '
          f'P(len>=5) emp {(e >= 5).mean():.4f} shuf {(n1 >= 5).mean():.4f} null2 {(n2 >= 5).mean():.4f}')
    for L in range(1, 16):
        pass
np.save(f'{OUT}/tables/_runs.npy', dict(emp=emp, shuf=sim, null2=simc), allow_pickle=True)
# per-participant conditional: P(miss | prev miss) vs P(miss | prev hit)
d = T.dropna(subset=['prev_hit'])
pm = d.groupby(['sub', 'prev_hit']).hit.mean().unstack()
print('P(hit | prev miss)', ms(pm[0.0]), ' P(hit | prev hit)', ms(pm[1.0]), stats.wilcoxon(pm[1.0] - pm[0.0]))
# same within regime (to remove regime autocorrelation)
for hi in (0, 1):
    dd = d[d.hi == hi]; pm = dd.groupby(['sub', 'prev_hit']).hit.mean().unstack()
    print(f' regime {hi}: P(hit|prev miss) {ms(pm[0.0])}  P(hit|prev hit) {ms(pm[1.0])}  p={stats.wilcoxon(pm[1.0] - pm[0.0]).pvalue:.4g}')
# same within regime and width
for hi in (0, 1):
    for lg in (0, 1):
        dd = d[(d.hi == hi) & (d.large == lg)]; pm = dd.groupby(['sub', 'prev_hit']).hit.mean().unstack().dropna()
        print(f' regime {hi} large {lg}: P(hit|prev miss) {ms(pm[0.0])}  P(hit|prev hit) {ms(pm[1.0])}  p={stats.wilcoxon(pm[1.0] - pm[0.0]).pvalue:.4g} n={len(pm)}')
# lag-1 autocorrelation of err_mean magnitude (tracking lapses persist?)
ac = T.groupby('sub').apply(lambda g: pd.Series(np.abs(g.err_mean.values)).autocorr(1), include_groups=False)
print('lag-1 autocorr of |err_mean| per sub', ms(ac))
