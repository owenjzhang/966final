"""Section 07 - paddle width. Computes all numbers + tables. Run: python3 analysis.py
Writes tables/*.csv and results.json (all numbers quoted in findings.md come from here)."""
import sys, json
sys.path.insert(0, '/Users/owenjz/Workspace/Docs/966/final/scratch/claude/shared')
from common import *
from scipy import stats
import statsmodels.api as sm
import warnings; warnings.filterwarnings('ignore')

OUT = '/Users/owenjz/Workspace/Docs/966/final/scratch/claude/sec07_width'
R = {}
def rec(k, v):
    R[k] = v if not isinstance(v, (np.floating, np.integer)) else v.item()

T, B = load()
T = T.sort_values(['sub', 'gtrial']).reset_index(drop=True)
T['abspe'] = T.pe.abs()
T['sw_in'] = (T.large != T.prev_large).astype(float).where(T.prev_large.notna())  # width changed from t-1 to t
T['sw_next'] = (T.next_large != T.large).astype(float).where(T.next_large.notna())  # width changes t -> t+1
T['obs_inc'] = np.nan
grp = T.groupby(['sub', 'block'])
T['obs_inc'] = cdiff(T.obs, grp.obs.shift(1)); T.loc[T.trial == 0, 'obs_inc'] = np.nan
T['absinc'] = T.obs_inc.abs()
T['absnoise'] = T.noise.abs(); T['abserr'] = T.err_mean.abs()
T['miss'] = 1 - T.hit
subs = np.arange(30)

def msem(x):
    x = np.asarray(x, float); return float(np.nanmean(x)), float(sem(x))

# ---------------- 1. base rates and sensitivity ----------------
P = pd.DataFrame(index=subs)
P['n'] = T.groupby('sub').size()
P['pL'] = T.groupby('sub').large.mean()
P['pL_lo'] = T[T.hi == 0].groupby('sub').large.mean()
P['pL_hi'] = T[T.hi == 1].groupby('sub').large.mean()
P['d'] = P.pL_hi - P.pL_lo
n_lo = T[T.hi == 0].groupby('sub').size(); n_hi = T[T.hi == 1].groupby('sub').size()
def zc(p, n): return stats.norm.ppf(np.clip(p, 0.5 / n, 1 - 0.5 / n))
P['dprime'] = zc(P.pL_hi, n_hi) - zc(P.pL_lo, n_lo)
P['auc'] = 0.5 + P.d / 2          # AUC of binary width as a classifier of the regime
# lagged regime (what the participant could know: regime of the previous beam)
T['hi_prev'] = grp.hi.shift(1)
P['d_lag1'] = T[T.hi_prev == 1].groupby('sub').large.mean() - T[T.hi_prev == 0].groupby('sub').large.mean()
# block-level test of sensitivity (blocks are the independent-ish unit)
bd = T.groupby(['sub', 'block', 'hi']).large.mean().unstack()
bd['d'] = bd[1] - bd[0]
P['d_block_p'] = [stats.ttest_1samp(bd.loc[s, 'd'].dropna(), 0).pvalue for s in subs]
P['d_block_t'] = [stats.ttest_1samp(bd.loc[s, 'd'].dropna(), 0).statistic for s in subs]
# switching
P['sw_rate'] = T.groupby('sub').sw_in.mean()
P['n_sw'] = T.groupby('sub').sw_in.sum()
P['sw_per_block'] = P.n_sw / 15
first = T[T.trial == 0][['sub', 'block', 'large']]
last = T[T.trial == 99][['sub', 'block', 'large']].assign(block=lambda d: d.block + 1)
bb = first.merge(last, on=['sub', 'block'], suffixes=('', '_prev'))
P['n_sw_between_blocks'] = bb.assign(c=lambda d: d.large != d.large_prev).groupby('sub').c.sum()
P['kbd'] = (T.groupby('sub').on_grid.mean() > 0.5).astype(int)
P['appropriate'] = T.assign(a=(T.large == T.hi)).groupby('sub').a.mean()
P['hit'] = T.groupby('sub').hit.mean()
P['pts'] = T.groupby('sub').points.mean()
P['track_sd'] = T.groupby('sub').err_mean.apply(lambda x: np.sqrt(np.mean(x ** 2)))
# groups: natural gap in switch rate (see fig); rare = fewer within-block switches than ~2.5/block
P['group'] = np.where(P.sw_rate < 0.04, 'rare', 'regular')
P['sens_sig'] = (P.d_block_p < 0.05) & (P.d > 0)
def cat(r):
    if r.pL < 0.1: return 'always-small'
    if r.pL > 0.9: return 'always-large'
    if r.d < 0 and r.d_block_p < 0.05: return 'inverted'
    if r.sens_sig: return 'sensitive'
    return 'insensitive (mixed)'
P['category'] = P.apply(cat, axis=1)
P.to_csv(f'{OUT}/tables/per_participant_width.csv', index_label='sub')

rec('pL_pooled', T.large.mean())
for c in ['pL', 'pL_lo', 'pL_hi', 'd', 'dprime', 'auc', 'd_lag1', 'sw_rate', 'sw_per_block', 'appropriate']:
    m, s = msem(P[c]); rec(f'{c}_mean', m); rec(f'{c}_sem', s)
    rec(f'{c}_median', float(P[c].median())); rec(f'{c}_min', float(P[c].min())); rec(f'{c}_max', float(P[c].max()))
t = stats.ttest_rel(P.pL_hi, P.pL_lo); rec('t_hi_lo', t.statistic); rec('p_hi_lo', t.pvalue)
rec('wilcoxon_p_hi_lo', stats.wilcoxon(P.pL_hi, P.pL_lo).pvalue)
rec('d_ci', list(boot_ci(P.d)))
rec('n_d_pos', int((P.d > 0).sum())); rec('n_d_neg', int((P.d < 0).sum()))
rec('n_sens_sig', int(P.sens_sig.sum()))
rec('categories', P.category.value_counts().to_dict())
rec('n_rare', int((P.group == 'rare').sum()))
rec('rare_subs', P.index[P.group == 'rare'].tolist())
rec('sw_rate_gap', [float(P.sw_rate[P.group == 'rare'].max()), float(P.sw_rate[P.group == 'regular'].min())])
for g in ['rare', 'regular']:
    q = P[P.group == g]
    for c in ['d', 'pL', 'sw_per_block', 'appropriate', 'pts', 'hit', 'track_sd']:
        m, s = msem(q[c]); rec(f'{g}_{c}_mean', m); rec(f'{g}_{c}_sem', s)
rec('rare_vs_regular_pts_p', stats.mannwhitneyu(P.pts[P.group == 'rare'], P.pts[P.group == 'regular']).pvalue)
rec('n_kbd', int(P.kbd.sum()))
rec('rare_n_kbd', int(P.kbd[P.group == 'rare'].sum()))
rec('swrate_kbd_vs_mouse_p', stats.mannwhitneyu(P.sw_rate[P.kbd == 1], P.sw_rate[P.kbd == 0]).pvalue)
rec('swrate_kbd_median', float(P.sw_rate[P.kbd == 1].median())); rec('swrate_mouse_median', float(P.sw_rate[P.kbd == 0].median()))
rec('corr_d_swrate_spearman', stats.spearmanr(P.d, P.sw_rate)[0])
rec('corr_pL_tracksd_spearman', list(stats.spearmanr(P.pL, P.track_sd)))
rec('corr_d_pts_spearman', list(stats.spearmanr(P.d, P.pts)))
rec('trial0_pL', T[T.trial == 0].large.mean())
rec('trial0_same_as_prev_block_last', float((bb.large == bb.large_prev).mean()))
rec('n_sw_between_blocks_mean', float(P.n_sw_between_blocks.mean()))
rec('d_lag1_vs_d_t', list(stats.ttest_rel(P.d_lag1, P.d)))

# ---------------- 2. sequence dynamics: runs ----------------
def runs(x):
    x = np.asarray(x); idx = np.flatnonzero(np.diff(x) != 0)
    starts = np.r_[0, idx + 1]; ends = np.r_[idx + 1, len(x)]
    return [(s, e - s, x[s]) for s, e in zip(starts, ends)]
wr, rr = [], []
for (s, b), d in grp:
    for st, L, v in runs(d.large.values):
        wr.append((s, b, st, L, v, st == 0, st + L == 100))
    for st, L, v in runs(d.hsd.values):
        rr.append((s, b, st, L, v, st == 0, st + L == 100))
WR = pd.DataFrame(wr, columns=['sub', 'block', 'start', 'len', 'val', 'left', 'right'])
RR = pd.DataFrame(rr, columns=['sub', 'block', 'start', 'len', 'val', 'left', 'right'])
WR['interior'] = ~(WR.left | WR.right); RR['interior'] = ~(RR.left | RR.right)
WR.to_csv(f'{OUT}/tables/width_runs.csv', index=False)
ri = RR[RR.interior]
rec('regime_run_interior_min_max', [int(ri.len.min()), int(ri.len.max())])
rec('regime_run_interior_median', float(ri.len.median()))
rec('regime_switches_per_block_mean', float(T.groupby(['sub', 'block']).hsd_switch.sum().mean()))
reg = P.index[P.group == 'regular']
wi = WR[WR.interior & WR['sub'].isin(reg)]
rec('width_run_interior_median_regular', float(wi.len.median()))
rec('width_run_interior_frac_len1_regular', float((wi.len == 1).mean()))
rec('width_run_interior_frac_le3_regular', float((wi.len <= 3).mean()))
med_by_sub = wi.groupby(['sub', 'val']).len.median().unstack()
rec('width_run_median_small_regular', msem(med_by_sub[0])); rec('width_run_median_large_regular', msem(med_by_sub[1]))
# per block: width switches vs regime switches
pb = T.groupby(['sub', 'block']).agg(wsw=('sw_in', 'sum'), rsw=('hsd_switch', 'sum')).reset_index()
pb.to_csv(f'{OUT}/tables/switches_per_block.csv', index=False)
cc = []
for s in reg:
    q = pb[pb['sub'] == s]
    cc.append(stats.spearmanr(q.wsw, q.rsw)[0] if q.wsw.std() > 0 else np.nan)
rec('regular_within_sub_corr_wsw_rsw', msem(cc))
rec('regular_corr_p_ttest', stats.ttest_1samp(np.array(cc)[~np.isnan(cc)], 0).pvalue)
rec('regular_wsw_per_block', msem(pb[pb['sub'].isin(reg)].groupby('sub').wsw.mean()))
rec('n_regular_more_wsw_than_rsw', int((pb[pb['sub'].isin(reg)].groupby('sub').apply(lambda q: q.wsw.mean() > q.rsw.mean())).sum()))
# "flip-flop" switch-backs: fraction of width switches reverted on the very next trial
T['sw_back'] = ((T.sw_in == 1) & (T.sw_next == 1)).astype(float).where(T.sw_in == 1)
rec('regular_frac_switch_reverted_next_trial', msem(T[T['sub'].isin(reg)].groupby('sub').sw_back.mean()))

# ---------------- 3. event-locked to regime switches ----------------
K = np.arange(-10, 26)
ep = []
for (s, b), d in grp:
    hs = d.hsd.values; L = d.large.values
    sw = np.flatnonzero(np.r_[False, hs[1:] != hs[:-1]])
    for j, t0 in enumerate(sw):
        prev_sw = sw[j - 1] if j > 0 else 0
        next_sw = sw[j + 1] if j + 1 < len(sw) else 100
        direc = 'up' if hs[t0] == 30 else 'down'
        for k in K:
            t = t0 + k
            if 0 <= t < 100:
                clean = (prev_sw <= t < next_sw)
                ep.append((s, b, t0, direc, k, L[t], clean, next_sw - t0))
EP = pd.DataFrame(ep, columns=['sub', 'block', 't0', 'dir', 'k', 'large', 'clean', 'runlen'])
EP.to_csv(f'{OUT}/tables/event_epochs.csv.gz', index=False)
rec('n_switch_events', EP[EP.k == 0].groupby('dir').size().to_dict())
curves = {}
for mode in ['clean', 'all']:
    q = EP[EP.clean] if mode == 'clean' else EP
    c = q.groupby(['dir', 'sub', 'k']).large.mean().unstack('k')
    curves[mode] = c
    c.to_csv(f'{OUT}/tables/eventlocked_{mode}.csv')
# latency: halfway between baseline (k=-3..0) and plateau (k=8..15), clean epochs
def halfway(y, k, up):
    base = np.nanmean(y[(k >= -3) & (k <= 0)]); plat = np.nanmean(y[(k >= 8) & (k <= 15)])
    amp = plat - base
    if (up and amp <= 0.1) or ((not up) and amp >= -0.1): return base, plat, np.nan
    h = base + amp / 2; kk = k[k >= 0]; yy = y[k >= 0]
    for i in range(1, len(kk)):
        a, b2 = yy[i - 1] - h, yy[i] - h
        if (up and b2 >= 0 and a < 0) or ((not up) and b2 <= 0 and a > 0):
            return base, plat, kk[i - 1] + a / (a - b2)
        if (up and a >= 0) or ((not up) and a <= 0):
            return base, plat, kk[i - 1]
    return base, plat, np.nan
lat = []
cl = curves['clean']
for s in subs:
    row = dict(sub=s)
    for dr in ['up', 'down']:
        y = cl.loc[(dr, s)].values; base, plat, h = halfway(y, K, dr == 'up')
        row[f'{dr}_base'] = base; row[f'{dr}_plat'] = plat; row[f'{dr}_half'] = h
    lat.append(row)
LAT = pd.DataFrame(lat).set_index('sub'); LAT['group'] = P.group
LAT.to_csv(f'{OUT}/tables/eventlocked_latency.csv')
both = LAT.dropna(subset=['up_half', 'down_half'])
rec('lat_n_both', len(both)); rec('lat_up', msem(both.up_half)); rec('lat_down', msem(both.down_half))
rec('lat_up_median', float(both.up_half.median())); rec('lat_down_median', float(both.down_half.median()))
rec('lat_wilcoxon_p', stats.wilcoxon(both.up_half, both.down_half).pvalue if len(both) > 5 else np.nan)
rec('lat_n_up_faster', int((both.up_half < both.down_half).sum()))
# group mean curves and halfway on group curve (regular switchers + all)
for gname, ss in [('all', subs), ('regular', reg)]:
    for dr in ['up', 'down']:
        y = cl.loc[dr].loc[ss].mean().values
        base, plat, h = halfway(y, K, dr == 'up')
        rec(f'grp_{gname}_{dr}_base', base); rec(f'grp_{gname}_{dr}_plat', plat); rec(f'grp_{gname}_{dr}_half', h)
        rec(f'grp_{gname}_{dr}_k1', float(y[K == 1][0])); rec(f'grp_{gname}_{dr}_k0', float(y[K == 0][0]))
        rec(f'grp_{gname}_{dr}_k3', float(y[K == 3][0]))
    # crossing of up and down curves (paper's "detection time")
    up = cl.loc['up'].loc[ss].mean(); dn = cl.loc['down'].loc[ss].mean()
    diff = (up - dn)[K >= 0]
    i = np.flatnonzero(diff.values > 0)[0]; kk = diff.index.values
    rec(f'grp_{gname}_crossing', float(kk[i - 1] + (0 - diff.values[i - 1]) / (diff.values[i] - diff.values[i - 1])) if i > 0 else float(kk[0]))
# step at k=1 per participant (one beam from the new regime)
for dr in ['up', 'down']:
    st = cl.loc[dr][1] - cl.loc[dr][[-1, 0]].mean(axis=1)
    rec(f'step_k1_{dr}_regular', msem(st.loc[reg]))
    rec(f'step_k1_{dr}_regular_p', stats.ttest_1samp(st.loc[reg], 0).pvalue)

# time since switch (1..40) by current regime (only runs started by a within-block switch)
ts = []
for (s, b), d in grp:
    hs = d.hsd.values; L = d.large.values
    sw = np.flatnonzero(np.r_[False, hs[1:] != hs[:-1]])
    for j, t0 in enumerate(sw):
        nxt = sw[j + 1] if j + 1 < len(sw) else 100
        for t in range(t0, nxt):
            ts.append((s, int(hs[t0] == 30), t - t0 + 1, L[t]))  # k = t-t0+1: number of new-regime beams seen... see note
TS = pd.DataFrame(ts, columns=['sub', 'hi', 'since', 'large'])
# NOTE: since = t - t0 + 1 means width on trial t0 (chosen before the first new beam) gets since=1 - recode below
TS['since'] = TS.since - 1   # since = number of new-regime beams observed before choosing the width
tsc = TS.groupby(['hi', 'sub', 'since']).large.mean().unstack('since')
tsc.to_csv(f'{OUT}/tables/p_large_by_time_since_switch.csv')
tsn = TS.groupby(['hi', 'since']).size().unstack('hi'); tsn.to_csv(f'{OUT}/tables/n_by_time_since_switch.csv')
for h in [0, 1]:
    for a, b2 in [(5, 9), (10, 19), (20, 39)]:
        rec(f'since_{h}_{a}_{b2}_regular', msem(tsc.loc[h].loc[reg, a:b2].mean(axis=1)))
# slope of P(large) with time since switch beyond 10 (still drifting?)
for h in [0, 1]:
    sl = []
    for s in reg:
        q = TS[(TS['sub'] == s) & (TS.hi == h) & (TS.since >= 8)]
        sl.append(np.polyfit(q.since, q.large, 1)[0] * 10)
    rec(f'since_slope_per10_{h}_regular', msem(sl)); rec(f'since_slope_per10_{h}_regular_p', stats.ttest_1samp(sl, 0).pvalue)

# ---------------- 4. trial-by-trial drivers ----------------
V = T[T.next_large.notna()].copy()
bins = [0, 10, 20, 30, 45, 60, 90, 181]
V['pebin'] = pd.cut(V.abspe, bins, right=False)
pl = V.groupby(['large', 'pebin', 'sub']).next_large.agg(['mean', 'size']).reset_index()
pl.to_csv(f'{OUT}/tables/p_next_large_by_abspe.csv', index=False)
# outcome categories
def ocat(r):
    if r.large == 0:
        return 'S hit' if r.abspe <= 30 else ('S miss, near (30-60)' if r.abspe <= 60 else 'S miss, far (>60)')
    return 'L hit, inner (<=30)' if r.abspe <= 30 else ('L hit, outer (30-60)' if r.abspe <= 60 else 'L miss (>60)')
V['ocat'] = np.select([(V.large == 0) & (V.abspe <= 30), (V.large == 0) & (V.abspe <= 60), (V.large == 0),
                       (V.abspe <= 30), (V.abspe <= 60)],
                      ['S hit', 'S miss near (30-60)', 'S miss far (>60)', 'L hit inner (<=30)', 'L hit outer (30-60)'],
                      'L miss (>60)')
oc = V.groupby(['sub', 'ocat']).agg(psw=('sw_next', 'mean'), n=('sw_next', 'size')).reset_index()
oc.to_csv(f'{OUT}/tables/p_switch_by_outcome.csv', index=False)
oct_ = oc[oc['sub'].isin(reg) & (oc.n >= 5)].groupby('ocat').psw.agg(['mean', sem, 'size'])
oct_.to_csv(f'{OUT}/tables/p_switch_by_outcome_regular_summary.csv')
R['outcome_psw_regular'] = {k: [float(v['mean']), float(v['sem']), int(v['size'])] for k, v in oct_.iterrows()}
# 2x2 width x hit
v2 = V.groupby(['sub', 'large', 'hit']).sw_next.mean().unstack(['large', 'hit'])
v2.to_csv(f'{OUT}/tables/p_switch_width_x_hit.csv')
R['wsls_regular'] = {f'{"L" if l else "S"}_{"hit" if h else "miss"}': msem(v2.loc[reg, (l, h)]) for l in [0, 1] for h in [0, 1]}
R['wsls_all'] = {f'{"L" if l else "S"}_{"hit" if h else "miss"}': msem(v2[(l, h)]) for l in [0, 1] for h in [0, 1]}
# within-large: inner vs outer hit (wasted vs saved)
a = oc[oc['sub'].isin(reg)].pivot(index='sub', columns='ocat', values='psw')
rec('L_inner_vs_outer_p', stats.wilcoxon(a['L hit inner (<=30)'], a['L hit outer (30-60)']).pvalue)
rec('S_near_vs_far_p', stats.wilcoxon(a['S miss near (30-60)'].dropna().loc[a['S miss far (>60)'].dropna().index.intersection(a['S miss near (30-60)'].dropna().index)],
                                     a['S miss far (>60)'].dropna().loc[a['S miss far (>60)'].dropna().index.intersection(a['S miss near (30-60)'].dropna().index)]).pvalue)
# P(switch) after S miss by regime (does the same error count differently?)
sm_reg = V[(V.large == 0) & (V.hit == 0)].groupby(['sub', 'hi']).sw_next.mean().unstack()
rec('S_miss_psw_lo_regular', msem(sm_reg.loc[reg, 0])); rec('S_miss_psw_hi_regular', msem(sm_reg.loc[reg, 1]))
lh = V[(V.large == 1) & (V.abspe <= 30)].groupby(['sub', 'hi']).sw_next.mean().unstack()
rec('L_inner_psw_lo_regular', msem(lh.loc[reg, 0])); rec('L_inner_psw_hi_regular', msem(lh.loc[reg, 1]))

# one-shot vs accumulation: small on t-1 and t; count of |pe|>30 on t-1, t
T['abspe_l1'] = grp.abspe.shift(1); T['large_l1'] = grp.large.shift(1)
W = T[(T.large == 0) & (T.large_l1 == 0) & T.next_large.notna() & T.abspe_l1.notna()].copy()
W['e0'] = (W.abspe > 30).astype(int); W['e1'] = (W.abspe_l1 > 30).astype(int)
W['pat'] = W.e1.astype(str) + W.e0.astype(str)   # '01' = only most recent trial was a miss
acc = W.groupby(['sub', 'pat']).next_large.agg(['mean', 'size']).reset_index()
acc.to_csv(f'{OUT}/tables/accumulation_two_trials.csv', index=False)
ac = acc[acc['sub'].isin(reg)].pivot(index='sub', columns='pat', values='mean')
R['accum_regular'] = {p: msem(ac[p]) for p in ['00', '10', '01', '11']}
R['accum_n_regular'] = {p: int(ac[p].notna().sum()) for p in ['00', '10', '01', '11']}
x = ac[['01', '11', '00', '10']].dropna()
rec('accum_11_vs_01_p', stats.wilcoxon(x['11'], x['01']).pvalue)
rec('accum_super_additive', msem((x['11'] - x['00']) - ((x['01'] - x['00']) + (x['10'] - x['00']))))

# logistic regressions per participant (regular switchers): next_large ~ large_t + large_{t-1} + lags of a regressor
NL = 8
for c in ['abspe', 'absinc', 'miss', 'absnoise']:
    for l in range(NL):
        T[f'{c}_lag{l}'] = grp[c].shift(l)
T['large_lag1'] = grp.large.shift(1)
def fit(s, cols):
    q = T[(T['sub'] == s)].dropna(subset=cols + ['next_large'])
    X = q[cols].copy()
    for c in X.columns:
        if c.startswith(('abspe', 'absinc', 'absnoise', 'abserr')): X[c] = X[c] / 30.0
    X = sm.add_constant(X)
    m = sm.Logit(q.next_large, X).fit(disp=0, maxiter=200)
    return m
models = {
    'pe': ['large', 'large_lag1'] + [f'abspe_lag{l}' for l in range(NL)],
    'inc': ['large', 'large_lag1'] + [f'absinc_lag{l}' for l in range(NL)],
    'miss': ['large', 'large_lag1'] + [f'miss_lag{l}' for l in range(NL)],
    'noise': ['large', 'large_lag1'] + [f'absnoise_lag{l}' for l in range(NL)],
    'pe_nowidth': [f'abspe_lag{l}' for l in range(NL)],
    'base': ['large', 'large_lag1'],
}
# ensure identical rows across models: require all lag cols present (obs_inc lag7 needs trial>=8)
allcols = sorted(set(sum(models.values(), [])) | {f'absinc_lag{l}' for l in range(NL)})
coef, ll = [], []
for s in reg:
    q = T[T['sub'] == s].dropna(subset=allcols + ['next_large'])
    for name, cols in models.items():
        X = q[cols].astype(float).copy()
        for c in X.columns:
            if c.startswith(('abspe', 'absinc', 'absnoise')): X[c] = X[c] / 30.0
        X = sm.add_constant(X)
        try:
            m = sm.Logit(q.next_large.astype(float), X).fit(disp=0, maxiter=300)
            for k_, v_ in m.params.items(): coef.append((s, name, k_, v_, m.bse[k_]))
            ll.append((s, name, m.llf, m.aic, len(q)))
        except Exception as e:
            print('fail', s, name, e)
COEF = pd.DataFrame(coef, columns=['sub', 'model', 'term', 'b', 'se']); COEF.to_csv(f'{OUT}/tables/logit_coefs_regular.csv', index=False)
LL = pd.DataFrame(ll, columns=['sub', 'model', 'llf', 'aic', 'n']); LL.to_csv(f'{OUT}/tables/logit_fit_regular.csv', index=False)
aic = LL.pivot(index='sub', columns='model', values='aic')
for a_, b_ in [('pe', 'inc'), ('pe', 'miss'), ('pe', 'base'), ('noise', 'pe')]:
    d_ = aic[a_] - aic[b_]
    rec(f'aic_{a_}_minus_{b_}', msem(d_)); rec(f'aic_{a_}_better_than_{b_}_n', int((d_ < 0).sum()))
    rec(f'aic_{a_}_vs_{b_}_wilcoxon_p', stats.wilcoxon(aic[a_], aic[b_]).pvalue)
cp = COEF[COEF.model == 'pe'].pivot(index='sub', columns='term', values='b')
R['kernel_pe'] = {f'lag{l}': msem(cp[f'abspe_lag{l}']) for l in range(NL)}
R['kernel_pe_p'] = {f'lag{l}': float(stats.ttest_1samp(cp[f'abspe_lag{l}'], 0).pvalue) for l in range(NL)}
R['kernel_pe_npos'] = {f'lag{l}': int((cp[f'abspe_lag{l}'] > 0).sum()) for l in range(NL)}
rec('stick_large', msem(cp['large'])); rec('stick_large_lag1', msem(cp['large_lag1'])); rec('intercept', msem(cp['const']))
cpn = COEF[COEF.model == 'pe_nowidth'].pivot(index='sub', columns='term', values='b')
R['kernel_pe_nowidth'] = {f'lag{l}': msem(cpn[f'abspe_lag{l}']) for l in range(NL)}
ci = COEF[COEF.model == 'inc'].pivot(index='sub', columns='term', values='b')
R['kernel_inc'] = {f'lag{l}': msem(ci[f'absinc_lag{l}']) for l in range(NL)}
cm = COEF[COEF.model == 'miss'].pivot(index='sub', columns='term', values='b')
R['kernel_miss'] = {f'lag{l}': msem(cm[f'miss_lag{l}']) for l in range(NL)}
# effective "half-life" of kernel: sum lags1..7 / lag0
rec('kernel_pe_sum_lag1_7_over_lag0', msem(cp[[f'abspe_lag{l}' for l in range(1, NL)]].sum(axis=1) / cp['abspe_lag0']))
# noise vs own tracking error at lag 0
tq = []
for s in reg:
    q = T[T['sub'] == s].dropna(subset=['next_large'])
    X = sm.add_constant(pd.DataFrame({'large': q.large, 'absnoise': q.absnoise / 30, 'abserr': q.abserr / 30}))
    m = sm.Logit(q.next_large, X).fit(disp=0)
    tq.append((s, m.params.absnoise, m.params.abserr))
TQ = pd.DataFrame(tq, columns=['sub', 'b_noise', 'b_err']).set_index('sub'); TQ.to_csv(f'{OUT}/tables/logit_noise_vs_trackerr.csv')
rec('b_noise', msem(TQ.b_noise)); rec('b_err', msem(TQ.b_err)); rec('b_noise_vs_err_p', stats.wilcoxon(TQ.b_noise, TQ.b_err).pvalue)
# same with signed-pe-composition but using |pe| = combined (for ref): does |noise| alone beat |pe|? (aic above)

# ---------------- 5. trial position / mean uncertainty ----------------
pos = T.groupby(['sub', 'trial']).large.mean().unstack('trial')
pos.to_csv(f'{OUT}/tables/p_large_by_trial.csv')
posr = T.groupby(['sub', 'hi', 'trial']).large.mean()
for g_, ss in [('regular', reg), ('all', subs)]:
    e = pos.loc[ss]
    rec(f'pos_{g_}_t0', msem(e[0])); rec(f'pos_{g_}_t1_5', msem(e.loc[:, 1:5].mean(axis=1)))
    rec(f'pos_{g_}_t10_99', msem(e.loc[:, 10:99].mean(axis=1)))
d_ = pos.loc[reg].loc[:, 1:5].mean(axis=1) - pos.loc[reg].loc[:, 10:99].mean(axis=1)
rec('pos_regular_t1_5_minus_rest_p', stats.ttest_1samp(d_, 0).pvalue)

for a_, b_ in [(0, 0), (1, 1), (2, 2), (0, 2)]:
    e = pos.loc[reg]; dd = e.loc[:, a_:b_].mean(axis=1) - e.loc[:, 10:99].mean(axis=1)
    rec(f'pos_regular_t{a_}_{b_}_minus_10_99', msem(dd)); rec(f'pos_regular_t{a_}_{b_}_minus_10_99_p', stats.ttest_1samp(dd, 0).pvalue)
    rec(f'pos_regular_t{a_}_{b_}_minus_10_99_wilcoxon_p', stats.wilcoxon(dd).pvalue)
rec('pos_regular_by_trial_0_7', pos.loc[reg].loc[:, 0:7].mean().round(3).tolist())
bbr = bb[bb['sub'].isin(reg)]
rec('regular_trial0_pL_given_prevlast_small', float(bbr[bbr.large_prev == 0].large.mean()))
rec('regular_trial0_pL_given_prevlast_large', float(bbr[bbr.large_prev == 1].large.mean()))
rec('regular_block0_trial0_pL', float(T[(T.trial == 0) & (T.block == 0) & T['sub'].isin(reg)].large.mean()))
# control for regime: within first-run trials 1..5 vs later trials of same regime
z = T[T['sub'].isin(reg)].copy(); z['early'] = z.trial.between(1, 5); z['late'] = z.trial >= 10
e2 = z[z.early | z.late].groupby(['sub', 'hi', 'early']).large.mean().unstack('early')
for h in [0, 1]:
    dd = e2.loc[(slice(None), h), True] - e2.loc[(slice(None), h), False]
    rec(f'pos_early_minus_late_regime{h}_regular', msem(dd)); rec(f'pos_early_minus_late_regime{h}_regular_p', stats.ttest_1samp(dd, 0).pvalue)
# trial 1 specifically: after the first beam (first beam is pure mean uncertainty -> huge |pe|)
rec('abspe_trial0_median', float(T[T.trial == 0].abspe.median())); rec('abspe_other_median', float(T[T.trial > 0].abspe.median()))
# large random-walk steps: within low regime, does |d_hmean[t]| predict next_large beyond |pe|? (it drives pe)
lo = V[(V.hi == 0) & V['sub'].isin(reg) & V.d_hmean.notna()].copy()
lo['stepbin'] = pd.cut(lo.d_hmean.abs(), [0, 5, 10, 15, 20, 30, 181], right=False)
st_ = lo.groupby(['sub', 'stepbin']).next_large.mean().unstack()
R['p_next_large_by_step_lowregime_regular'] = {str(k): msem(st_[k]) for k in st_.columns}
lo2 = V[V['sub'].isin(reg) & V.d_hmean.notna()].copy()
bs = []
for s in reg:
    q = lo2[lo2['sub'] == s]
    X = sm.add_constant(pd.DataFrame({'large': q.large, 'abspe': q.abspe / 30, 'step': q.d_hmean.abs() / 30}))
    m = sm.Logit(q.next_large, X).fit(disp=0); bs.append(m.params.step)
rec('b_step_given_pe', msem(bs)); rec('b_step_given_pe_p', stats.ttest_1samp(bs, 0).pvalue)

# ---------------- 6. appropriateness and cost ----------------
cost = T.groupby(['sub', 'hi', 'large']).agg(pts=('points', 'mean'), hit=('hit', 'mean'), n=('points', 'size')).reset_index()
cost.to_csv(f'{OUT}/tables/points_by_regime_width.csv', index=False)
cw = cost[cost.n >= 20].pivot_table(index='sub', columns=['hi', 'large'], values='pts')
ch = cost[cost.n >= 20].pivot_table(index='sub', columns=['hi', 'large'], values='hit')
R['pts_cell'] = {f'{"hi" if h else "lo"}_{"L" if l else "S"}': list(msem(cw[(h, l)])) + [int(cw[(h, l)].notna().sum())] for h in [0, 1] for l in [0, 1]}
R['hit_cell'] = {f'{"hi" if h else "lo"}_{"L" if l else "S"}': msem(ch[(h, l)]) for h in [0, 1] for l in [0, 1]}
both_lo = cw[[(0, 0), (0, 1)]].dropna(); both_hi = cw[[(1, 0), (1, 1)]].dropna()
rec('n_large_better_in_low', [int((both_lo[(0, 1)] > both_lo[(0, 0)]).sum()), len(both_lo)])
rec('subs_large_better_in_low', both_lo.index[both_lo[(0, 1)] > both_lo[(0, 0)]].tolist())
rec('n_large_better_in_high', [int((both_hi[(1, 1)] > both_hi[(1, 0)]).sum()), len(both_hi)])
rec('subs_small_better_in_high', both_hi.index[both_hi[(1, 0)] >= both_hi[(1, 1)]].tolist())
# break-even hit rate: small beats large iff 20*h_S - 10 > 15*h_L - 10, i.e. h_S > 0.75 h_L
# per block sensitivity and switch rate
pbk = T.groupby(['sub', 'block']).apply(lambda q: pd.Series({
    'd': q[q.hi == 1].large.mean() - q[q.hi == 0].large.mean() if q.hi.nunique() == 2 else np.nan,
    'sw': q.sw_in.mean(), 'pL': q.large.mean(), 'pts': q.points.mean()})).reset_index()
pbk.to_csv(f'{OUT}/tables/per_block_width.csv', index=False)
for c in ['d', 'sw', 'pL']:
    sl = []
    for s in subs:
        q = pbk[pbk['sub'] == s].dropna(subset=[c]); sl.append(np.polyfit(q.block, q[c], 1)[0] * 14)
    sl = np.array(sl)
    rec(f'block_slope_{c}_all', msem(sl)); rec(f'block_slope_{c}_all_p', stats.ttest_1samp(sl, 0).pvalue)
    slr = sl[np.isin(subs, reg)]
    rec(f'block_slope_{c}_regular', msem(slr)); rec(f'block_slope_{c}_regular_p', stats.ttest_1samp(slr, 0).pvalue)
for c in ['d', 'sw']:
    e = pbk[pbk['sub'].isin(reg)].pivot(index='sub', columns='block', values=c)
    rec(f'{c}_regular_blocks0_2', msem(e[[0, 1, 2]].mean(axis=1))); rec(f'{c}_regular_blocks12_14', msem(e[[12, 13, 14]].mean(axis=1)))
# stimulus-sequence check: same seq seen by several participants; does width track seq-specific features?
rec('n_seq', int(T.seq.nunique()))
json.dump(R, open(f'{OUT}/results.json', 'w'), indent=1, default=lambda o: o.item() if hasattr(o, 'item') else str(o))
print(json.dumps(R, indent=1, default=str))
