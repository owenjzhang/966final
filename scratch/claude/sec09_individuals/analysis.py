"""Between-participant statistics: reliability, correlations, score predictors, PCA, clustering,
early-late stability, strategy-change flags. Prints a log (analysis_log.txt) and writes tables/."""
import sys, itertools; sys.path.insert(0, '/Users/owenjz/Workspace/Docs/966/final/scratch/claude/shared')
from common import *
from scipy import stats
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.metrics import silhouette_score

D = '/Users/owenjz/Workspace/Docs/966/final/scratch/claude/sec09_individuals'
M = pd.read_csv(f'{D}/tables/participant_metrics.csv')
O = pd.read_csv(f'{D}/tables/metrics_odd.csv'); Ev = pd.read_csv(f'{D}/tables/metrics_even.csv')
Ea = pd.read_csv(f'{D}/tables/metrics_early.csv'); La = pd.read_csv(f'{D}/tables/metrics_late.csv')
PB = pd.read_csv(f'{D}/tables/metrics_perblock.csv')
log = open(f'{D}/analysis_log.txt', 'w')
def P(*a):
    s = ' '.join(str(x) for x in a); print(s); log.write(s + '\n')

METRICS = ['score', 'score_sd', 'score_slope', 'hit', 'hit_lo', 'hit_hi', 'p_large', 'p_large_lo', 'p_large_hi',
           'width_sens', 'width_switch_100', 'large_after_miss', 'track_sd', 'track_sd_lo', 'track_sd_hi',
           'abs_pe_lo', 'abs_pe_hi', 'lr', 'lr_lo', 'lr_hi', 'lr_diff', 'lr_median_ratio', 'no_move', 'no_move_hit', 'no_move_miss', 'full_upd',
           'partial_upd', 'over_upd', 'wrong_dir', 'med_abs_upd_move', 'upd_resid_sd', 'upd_resid_mad', 'upd_r2',
           'kbd_step_frac', 'secs_trial']

# ---------- 1. distributions + split-half reliability ----------
rows = []
for m in METRICS:
    x = M[m]
    r = np.corrcoef(O[m], Ev[m])[0, 1]
    rs = stats.spearmanr(O[m], Ev[m]).statistic
    # bootstrap CI on SB-corrected Pearson reliability over participants
    rng = np.random.default_rng(1); bs = []
    for _ in range(2000):
        i = rng.integers(0, 30, 30)
        rr = np.corrcoef(O[m].values[i], Ev[m].values[i])[0, 1]; bs.append(2 * rr / (1 + rr))
    lo, hi = np.nanpercentile(bs, [2.5, 97.5])
    rows.append(dict(metric=m, mean=x.mean(), sd=x.std(ddof=1), median=x.median(), min=x.min(), max=x.max(),
                     r_oe=r, rel_SB=2 * r / (1 + r), rel_SB_lo=lo, rel_SB_hi=hi, rel_SB_spearman=2 * rs / (1 + rs),
                     r_early_late=stats.spearmanr(Ea[m], La[m]).statistic,
                     early_mean=Ea[m].mean(), late_mean=La[m].mean(),
                     p_early_late=stats.wilcoxon(La[m], Ea[m]).pvalue if m != 'score_slope' else np.nan))
R = pd.DataFrame(rows); R.to_csv(f'{D}/tables/metric_reliability.csv', index=False)
P('=== distributions & reliability (odd vs even blocks, Spearman-Brown) ===')
P(R.round(3).to_string(index=False))

# ---------- 2. device ----------
P('\n=== device: keyboard (on_grid>0.5) n =', M.keyboard.sum(), 'mouse n =', (1 - M.keyboard).sum())
for m in ['score', 'hit', 'p_large', 'width_sens', 'track_sd', 'lr', 'no_move', 'full_upd', 'over_upd',
          'med_abs_upd_move', 'secs_trial', 'width_switch_100']:
    k, mo = M.loc[M.keyboard == 1, m], M.loc[M.keyboard == 0, m]
    P(f'{m:18s} kbd {k.mean():8.3f} ({k.median():.3f})  mouse {mo.mean():8.3f} ({mo.median():.3f})  MWU p={stats.mannwhitneyu(k, mo).pvalue:.3g}')

# ---------- 3. correlation with score ----------
P('\n=== Spearman correlation with score (n=30), bootstrap 95% CI ===')
cs = []
for m in METRICS + ['keyboard']:
    if m == 'score': continue
    rho, p = stats.spearmanr(M[m], M.score)
    rng = np.random.default_rng(2); bs = []
    for _ in range(2000):
        i = rng.integers(0, 30, 30); bs.append(stats.spearmanr(M[m].values[i], M.score.values[i]).statistic)
    cs.append(dict(metric=m, rho=rho, p=p, lo=np.nanpercentile(bs, 2.5), hi=np.nanpercentile(bs, 97.5)))
CS = pd.DataFrame(cs).sort_values('rho', key=abs, ascending=False); CS.to_csv(f'{D}/tables/score_correlations.csv', index=False)
P(CS.round(3).to_string(index=False))

# ---------- 4. regression / dominance for score ----------
import statsmodels.api as sm
def z(x): return (x - x.mean()) / x.std(ddof=1)
preds = ['track_sd', 'p_large', 'width_sens', 'keyboard', 'secs_trial']
preds2 = ['upd_resid_sd', 'lr', 'no_move', 'p_large', 'width_sens', 'keyboard', 'secs_trial']
X = pd.DataFrame({p: z(M[p]) for p in preds}); y = M.score
fit = sm.OLS(y, sm.add_constant(X)).fit()
P('\n=== OLS score ~ standardised predictors ===\n', fit.summary().tables[1], '\nR2 =', round(fit.rsquared, 3), 'adjR2 =', round(fit.rsquared_adj, 3))
# leave-one-out CV R2
pr = []
for i in range(30):
    tr = np.arange(30) != i
    f = sm.OLS(y[tr], sm.add_constant(X[tr])).fit(); pr.append(f.predict(sm.add_constant(X, has_constant='add').iloc[[i]]).iloc[0])
pr = np.array(pr); P('LOO-CV R2 =', round(1 - np.sum((y - pr) ** 2) / np.sum((y - y.mean()) ** 2), 3))
# general dominance: average incremental R2 of each predictor over all subsets of the others
def r2(cols):
    if not cols: return 0.0
    return sm.OLS(y, sm.add_constant(X[list(cols)])).fit().rsquared
dom = {}
for p in preds:
    others = [q for q in preds if q != p]; incs = []
    for k in range(len(others) + 1):
        incs.append(np.mean([r2(list(s) + [p]) - r2(list(s)) for s in itertools.combinations(others, k)]))
    dom[p] = np.mean(incs)
P('general dominance (share of R2):', {k: round(v, 3) for k, v in dom.items()}, 'sum', round(sum(dom.values()), 3))
# simpler 2-predictor model
f2 = sm.OLS(y, sm.add_constant(X[['track_sd', 'p_large']])).fit()
P('score ~ track_sd + p_large: R2', round(f2.rsquared, 3), 'betas', f2.params.round(1).to_dict(), 'p', f2.pvalues.round(4).to_dict())
P('univariate R2 track_sd:', round(r2(['track_sd']), 3), ' p_large:', round(r2(['p_large']), 3), ' width_sens:', round(r2(['width_sens']), 3))
# behavioural-only model (no tracking error): update noise, gain, stickiness, width policy, device, pace
X2 = pd.DataFrame({p: z(M[p]) for p in preds2})
f3 = sm.OLS(y, sm.add_constant(X2)).fit()
P('\n=== OLS score ~ behavioural predictors ===\n', f3.summary().tables[1], '\nR2 =', round(f3.rsquared, 3))
# what predicts tracking error across people
Xt = pd.DataFrame({p: z(M[p]) for p in ['lr', 'no_move', 'upd_resid_sd', 'secs_trial', 'keyboard']})
ft = sm.OLS(M.track_sd, sm.add_constant(Xt)).fit()
P('\ntrack_sd ~ lr + no_move + secs_trial + keyboard: R2', round(ft.rsquared, 3), '\n', ft.summary().tables[1])
P('Spearman track_sd vs upd_resid_sd', stats.spearmanr(M.track_sd, M.upd_resid_sd), 'vs upd_resid_mad', stats.spearmanr(M.track_sd, M.upd_resid_mad))
P('Spearman track_sd vs secs_trial', stats.spearmanr(M.track_sd, M.secs_trial))
P('Spearman score vs secs_trial', stats.spearmanr(M.score, M.secs_trial))

# ---------- 5. strategy-level groupings by width ----------
def wgroup(r):
    if r.p_large < 0.10: return 'fixed-small'
    if r.p_large > 0.90: return 'fixed-large'
    return 'mixed'
M['width_type'] = M.apply(wgroup, axis=1)
P('\n=== width types (p_large <0.10 / >0.90 overall) ===')
P(M.groupby('width_type').agg(n=('sub', 'size'), score=('score', 'mean'), score_min=('score', 'min'), score_max=('score', 'max'),
                              hit=('hit', 'mean'), track_sd=('track_sd', 'mean')).round(2).to_string())
P(M.groupby('width_type')['sub'].apply(list).to_dict())
P('MWU fixed-small vs mixed score p =', stats.mannwhitneyu(M.score[M.width_type == 'fixed-small'], M.score[M.width_type == 'mixed']).pvalue)

# ---------- 6. PCA ----------
PCV = ['p_large', 'width_sens', 'width_switch_100', 'large_after_miss', 'track_sd', 'upd_resid_sd', 'lr', 'lr_diff',
       'no_move', 'full_upd', 'over_upd', 'wrong_dir', 'med_abs_upd_move', 'secs_trial']
Z = M[PCV].apply(z)
pca = PCA().fit(Z); S = pca.transform(Z)
P('\n=== PCA on', len(PCV), 'standardised behavioural metrics ===')
P('variance explained:', pca.explained_variance_ratio_.round(3)[:6], 'cum', pca.explained_variance_ratio_.cumsum().round(3)[:6])
# parallel analysis (permute columns independently)
rng = np.random.default_rng(3); null = []
for _ in range(500):
    Zp = np.column_stack([rng.permutation(Z[c].values) for c in PCV]); null.append(PCA().fit(Zp).explained_variance_ratio_)
null = np.array(null); P('parallel analysis 95th pct:', np.percentile(null, 95, axis=0).round(3)[:6])
L = pd.DataFrame(pca.components_[:4].T, index=PCV, columns=['PC1', 'PC2', 'PC3', 'PC4'])
# sign convention: PC1 + = larger tracking error (imprecise); PC2 + = larger gain (lr); PC3 + = more no-move trials
for k, (var, sgn) in enumerate([('track_sd', 1), ('lr', 1), ('no_move', 1)]):
    col = f'PC{k+1}'
    if np.sign(L.loc[var, col]) != sgn: L[col] *= -1; S[:, k] *= -1
P(L.round(2).to_string())
L.to_csv(f'{D}/tables/pca_loadings.csv')
for k in range(3):
    M[f'PC{k+1}'] = S[:, k]
    o = M.sort_values(f'PC{k+1}')
    P(f'PC{k+1} lowest subs:', o['sub'].values[:4].tolist(), ' highest:', o['sub'].values[-4:][::-1].tolist(),
      ' rho with score', round(stats.spearmanr(M[f"PC{k+1}"], M.score).statistic, 3),
      ' rho with keyboard', round(stats.spearmanr(M[f"PC{k+1}"], M.keyboard).statistic, 3))

# ---------- 7. clustering: is the structure clumpy? ----------
P('\n=== clustering on first 3 PCs: silhouette vs Gaussian null with same covariance ===')
X3 = S[:, :3]; cov = np.cov(X3.T)
for k in range(2, 6):
    sil = silhouette_score(X3, KMeans(k, n_init=20, random_state=0).fit_predict(X3))
    ns = []
    for i in range(200):
        Xn = rng.multivariate_normal(np.zeros(3), cov, 30)
        ns.append(silhouette_score(Xn, KMeans(k, n_init=10, random_state=0).fit_predict(Xn)))
    P(f'k={k}: silhouette {sil:.3f}; null mean {np.mean(ns):.3f}, 95th pct {np.percentile(ns, 95):.3f}, p={np.mean(np.array(ns) >= sil):.3f}')
# 1-D clumpiness: dip-like check via bimodality of p_large and no_move (Sarle's bimodality coefficient)
for m in ['p_large', 'width_sens', 'no_move', 'lr', 'full_upd', 'track_sd', 'width_switch_100']:
    x = M[m]; g = stats.skew(x, bias=False); k_ = stats.kurtosis(x, bias=False)
    bc = (g ** 2 + 1) / (k_ + 3 * (29 ** 2) / (28 * 27))
    P(f'bimodality coefficient {m:18s} {bc:.3f} (>0.555 suggests bimodal)')

# ---------- 8. stability early (0-4) vs late (10-14) ----------
P('\n=== early (blocks 0-4) vs late (10-14): Spearman across subs, mean change, Wilcoxon ===')
P(R[['metric', 'r_early_late', 'early_mean', 'late_mean', 'p_early_late']].round(3).to_string(index=False))
# strategy change flags: for each sub & metric, max over split points (blocks 3..11) of the between-segment
# difference in per-block means, compared with a permutation null of the 15 block values (1000 perms).
P('\n=== strategy-change scan per participant (per-block series, best single split point) ===')
flags = []
for m, thr in [('p_large', 0.3), ('width_sens', 0.25), ('no_move', 0.25), ('lr', 0.2)]:
    for s in range(30):
        v = PB[PB['sub'] == s].sort_values('block')[m].values
        def best(v):
            ds = [abs(v[k:].mean() - v[:k].mean()) for k in range(3, 13)]
            return max(ds), 3 + int(np.argmax(ds))
        d0, k0 = best(v)
        nl = np.array([best(rng.permutation(v))[0] for _ in range(1000)])
        p = np.mean(nl >= d0)
        flags.append(dict(sub=s, metric=m, change=d0, split_block=k0, before=v[:k0].mean(), after=v[k0:].mean(), p_perm=p))
F = pd.DataFrame(flags); F.to_csv(f'{D}/tables/strategy_change_scan.csv', index=False)
sel = F[((F.metric == 'p_large') & (F.change > 0.3)) | ((F.metric == 'width_sens') & (F.change > 0.25)) |
        ((F.metric == 'no_move') & (F.change > 0.25)) | ((F.metric == 'lr') & (F.change > 0.2))]
sel = sel[sel.p_perm < 0.01]
P(sel.round(3).to_string(index=False))

M.to_csv(f'{D}/tables/participant_metrics_with_pcs.csv', index=False)
log.close()

# ---------- 9. block-level width policy: blocks played with a single width ----------
log = open(f'{D}/analysis_log.txt', 'a')
T, B = load()
nl = T.groupby(['sub', 'block']).large.sum().unstack()
single_small = (nl <= 2); single_large = (nl >= 98)
P('\n=== single-width blocks (<=2 of 100 trials with the other width) ===')
P('pooled share of the 450 blocks: all-small', round(single_small.values.mean(), 3), ' all-large', round(single_large.values.mean(), 3))
cnt = pd.DataFrame({'n_all_small': single_small.sum(1), 'n_all_large': single_large.sum(1)})
P('participants with >=1 all-small block:', int((cnt.n_all_small > 0).sum()), ' with >=1 all-large block:', int((cnt.n_all_large > 0).sum()),
  ' with both:', int(((cnt.n_all_small > 0) & (cnt.n_all_large > 0)).sum()))
P(cnt[(cnt.n_all_small > 0) | (cnt.n_all_large > 0)].T.to_string())
cnt.to_csv(f'{D}/tables/single_width_blocks.csv')
# score in first block vs rest
sc = B.pivot(index='sub', columns='block', values='score')
P('block-0 score mean', round(sc[0].mean(), 1), ' blocks 1-14 mean', round(sc.loc[:, 1:].values.mean(), 1),
  ' Wilcoxon p', stats.wilcoxon(sc[0], sc.loc[:, 1:].mean(1)).pvalue)
P('lowest single-block scores:', B.nsmallest(6, 'score')[['sub', 'block', 'score']].values.tolist())
log.close()
