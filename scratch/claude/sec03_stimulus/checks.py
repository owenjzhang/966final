"""Follow-up checks on surprising numbers (per-seq step-SD dispersion, high-noise tails, run length 30 bump)."""
from seqlib import *
rng = np.random.default_rng(11)
S, T, B = seqs(); HM, U, H, O = arrays(S)
d = np.diff(U, axis=1); sd = d.std(1, ddof=1)
sims = np.array([np.diff(sim_walk(100, rng), axis=1).std(1, ddof=1).std(ddof=1) for _ in range(2000)])
print('per-seq step SD dispersion obs %.3f; sim median %.3f, p(sim>=obs)=%.4f' % (sd.std(ddof=1), np.median(sims), (sims >= sd.std(ddof=1)).mean()))
print('kurtosis-based check: per-seq SDs sorted ends', np.sort(sd)[:5], np.sort(sd)[-5:])
# alternative: is the dispersion driven by a few seqs with heavy steps?
from scipy import stats
print('Levene across seqs p', stats.levene(*d).pvalue, 'Bartlett p', stats.bartlett(*d).pvalue)
nz = cdiff(O, HM)
x = nz[H == 30]
for z in [2, 2.5, 3, 3.5]:
    print('hi |noise|>%.1fSD obs %d exp %.1f  poisson p(>=obs) %.4f' % (z, (np.abs(x) > z * 30).sum(), x.size * 2 * stats.norm.sf(z), stats.poisson.sf((np.abs(x) > z * 30).sum() - 1, x.size * 2 * stats.norm.sf(z))))
xl = nz[H == 10]
for z in [2, 2.5, 3, 3.5]:
    print('lo |noise|>%.1fSD obs %d exp %.1f' % (z, (np.abs(xl) > z * 10).sum(), xl.size * 2 * stats.norm.sf(z)))
big = np.argwhere((np.abs(nz) > 90) & (H == 30)); print('hi |noise|>90 at (seq,trial):', big.tolist())
print('Anderson-Darling hi', stats.anderson(x / 30, 'norm').statistic, 'crit', stats.anderson(x / 30, 'norm').critical_values)
print('Shapiro hi (n>5000 warn) p', stats.shapiro(x).pvalue, 'lo', stats.shapiro(xl).pvalue)
hz = pd.read_csv(f'{SEC}/tables/hazard.csv'); print(hz.iloc[24:40].to_string())
a = hz.loc[hz.age == 30]
print('age30 binom p', stats.binomtest(int(a.events.iloc[0]), int(a.at_risk.iloc[0]), 1 / 16, alternative='greater').pvalue)
# chi2 of hazard 5..39 vs 1/16
m = (hz.age >= 5) & (hz.age <= 39)
e = hz.events[m]; n = hz.at_risk[m]; ex = n / 16
print('hazard homogeneity chi2', ((e - ex) ** 2 / (ex * (15 / 16))).sum(), 'df', m.sum(), 'p', stats.chi2.sf(((e - ex) ** 2 / (ex * (15 / 16))).sum(), m.sum()))
# hazard trend ages 5..39: logistic slope
import statsmodels.api as sm
rows = []
for _, r in hz[m].iterrows():
    rows += [(r.age, 1)] * int(r.events) + [(r.age, 0)] * int(r.at_risk - r.events)
X = np.array(rows); f = sm.Logit(X[:, 1], sm.add_constant(X[:, 0])).fit(disp=0); print('hazard age slope', f.params, f.pvalues)
# first-trial regime and first-run lengths: first run lengths vs model A KS-like via simulation
RT = pd.read_csv(f'{SEC}/tables/runs.csv')
fr = RT[RT['first']].len.values
simH = sim_regimes(20000, rng); sf = np.array([runs_of(h)[0][1] for h in simH])
print('first run KS vs simA p', stats.ks_2samp(fr, sf).pvalue, 'sim mean', sf.mean())
# per-seq noise SD dispersion vs simulation (same regime vectors)
ps_obs = np.array([nz[k][H[k] == 30].std(ddof=1) for k in range(100) if (H[k] == 30).sum() > 5])
sims = []
for _ in range(1000):
    Z = rng.normal(0, 1, H.shape) * H
    sims.append(np.array([Z[k][H[k] == 30].std(ddof=1) for k in range(100) if (H[k] == 30).sum() > 5]).std(ddof=1))
sims = np.array(sims); print('per-seq hi noise SD dispersion obs %.3f sim med %.3f p %.3f' % (ps_obs.std(ddof=1), np.median(sims), (sims >= ps_obs.std(ddof=1)).mean()))
# MSD at long lags: per-seq consistency
# --- per-seq step SD heterogeneity: what is it associated with?
SQ = pd.read_csv(f'{SEC}/tables/per_sequence.csv')
for c in ['frac_hi', 'n_switch', 'seq', 'n_copies']:
    print('spearman step_sd vs', c, stats.spearmanr(SQ.step_sd, SQ[c]))
print('step sd histogram', np.histogram(sd, bins=np.arange(11.5, 19.6, 1)))
# remove 5 most extreme seqs: still overdispersed?
o = np.argsort(np.abs(sd - 15))[:-6]
print('dispersion without 6 most extreme', sd[o].std(ddof=1))
# per-seq excess kurtosis of steps
ks = stats.kurtosis(d, axis=1); print('per-seq step exkurt mean', ks.mean(), 'sd', ks.std())
simk = stats.kurtosis(np.diff(sim_walk(20000, rng), axis=1), axis=1); print('sim exkurt mean sd', simk.mean(), simk.std())
# within-sequence: first half vs second half step SD correlation (persistent volatility?)
a = d[:, :49].std(1); b = d[:, 50:].std(1); print('half-split step SD corr', stats.pearsonr(a, b))
