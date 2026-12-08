"""Extra numbers: small-update composition per group; P(no move) definition sensitivity."""
import sys, json
sys.path.insert(0, '/Users/owenjz/Workspace/Docs/966/final/scratch/claude/shared')
from common import *
from scipy import stats
HERE = f'{WORK}/sec10_motor'
T = pd.read_pickle(f'{HERE}/derived/T.pkl'); S = pd.read_pickle(f'{HERE}/derived/S.pkl')
x = T[T.upd_c.notna()].copy(); a = x.upd_c.abs()
N = {}
nzm = a > 1e-9
f = x[nzm].assign(a=a[nzm]).groupby('sub').a.apply(lambda v: pd.Series({'lt1.5': (v < 1.5).mean(), 'lt6': (v < 6).mean()})).unstack()
for k, lab in [(True, 'kbd'), (False, 'mouse')]:
    v = f[S.kbd == k]
    N[f'{lab}_nonzero_lt6'] = [float(v['lt6'].mean()), float(sem(v['lt6']))]
    N[f'{lab}_nonzero_lt1.5'] = [float(v['lt1.5'].mean()), float(sem(v['lt1.5']))]
N['p_lt6_nonzero_mwu'] = float(stats.mannwhitneyu(f.loc[S.kbd, 'lt6'], f.loc[~S.kbd, 'lt6']).pvalue)
# mouse excess below 1 deg: density per deg in (0,1) vs (1,5)
m = a[(~x.kbd) & nzm]
N['mouse_density_0_1_per_deg'] = float(((m < 1)).sum() / 1.0); N['mouse_density_1_5_per_deg'] = float(((m >= 1) & (m < 5)).sum() / 4.0)
N['mouse_density_0_0.25_vs_0.25_1'] = [float((m < .25).sum() / .25), float(((m >= .25) & (m < 1)).sum() / .75)]
# P(no move) under different thresholds, per group (participant means)
for thr in [1e-9, 0.5, 1, 1.5, 3]:
    pn = x.assign(nm=(a < thr)).groupby('sub').nm.mean()
    N[f'p_nomove_thr_{thr}'] = {'kbd': [float(pn[S.kbd].mean()), float(sem(pn[S.kbd]))], 'mouse': [float(pn[~S.kbd].mean()), float(sem(pn[~S.kbd]))]}
# keyboard long-way participant 21
lw = x[(np.abs(x.upd - x.upd_c) > 1e-6)]
N['sub21_longway_examples'] = lw[lw['sub'] == 21][['block', 'trial', 'betloc_raw', 'upd', 'upd_c']].round(1).values.tolist()[:10]
# score difference controlling for tracking error: correlation within groups
N['corr_score_abs_err_all'] = float(stats.pearsonr(S.score, S.abs_err_mean)[0])
N['corr_abs_err_lr_slope_all'] = float(stats.pearsonr(S.abs_err_mean, S.lr_slope)[0])
import statsmodels.formula.api as smf
d = S.assign(kbdi=S.kbd.astype(int))
r = smf.ols('abs_err_mean ~ kbdi + lr_slope', d).fit()
N['ols_abs_err_on_kbd_and_slope'] = {'b_kbd': float(r.params.kbdi), 'p_kbd': float(r.pvalues.kbdi), 'b_slope': float(r.params.lr_slope), 'p_slope': float(r.pvalues.lr_slope)}
r = smf.ols('sec_per_trial ~ kbdi', d).fit(); N['pace_diff'] = float(r.params.kbdi)
json.dump(N, open(f'{HERE}/tables/numbers_extra.json', 'w'), indent=1)
print(json.dumps(N, indent=1))
