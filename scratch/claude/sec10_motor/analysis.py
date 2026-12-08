"""Section 10 - input device and motor signatures. Computes all numbers/tables; figures in figures.py.
Run: python analysis.py  (writes tables/*.csv, tables/numbers.json, derived/trials_dev.pkl)"""
import sys, json, os
sys.path.insert(0, '/Users/owenjz/Workspace/Docs/966/final/scratch/claude/shared')
from common import *
from scipy import stats
from load_raw import load_raw

HERE = f'{WORK}/sec10_motor'
os.makedirs(f'{HERE}/tables', exist_ok=True); os.makedirs(f'{HERE}/derived', exist_ok=True)
N = {}  # numbers for findings
T, B = load()
R = load_raw()
assert np.abs(R.raw.values - T.betloc_raw.values).max() < 1e-9   # shared CSV keeps full precision
TOL = 1e-6

def on(v, step, tol=TOL):
    v = np.asarray(v, float); return np.abs(v - step * np.round(v / step)) < tol

g = T.groupby(['sub', 'block'])
T['next_raw'] = g.betloc_raw.shift(-1)
T['next_betloc'] = g.betloc.shift(-1)
T['prev_raw'] = g.betloc_raw.shift(1)

# ---------------- 1. device classification ----------------
nz = T[T.upd.notna() & (T.upd.abs() > 1e-9)].copy()
nz['ug'] = on(nz.upd, 1.5)
S = pd.DataFrame({
    'sub_id': T.groupby('sub').sub_id.first(),
    'pos_on_grid': T.groupby('sub').on_grid.mean(),
    'upd_on_grid': nz.groupby('sub').ug.mean(),
    'n_nonzero_upd': nz.groupby('sub').size(),
    'p_exact_zero_upd': T[T.upd.notna()].groupby('sub').upd.apply(lambda v: (v.abs() < 1e-9).mean()),
})
# per-block fraction of non-zero updates on the 1.5 grid
BU = nz.groupby(['sub', 'block']).ug.mean().unstack()
BP = T.groupby(['sub', 'block']).on_grid.mean().unstack()
BU.to_csv(f'{HERE}/tables/block_upd_on_grid.csv'); BP.to_csv(f'{HERE}/tables/block_pos_on_grid.csv')
S['n_blocks_upd_grid_ge95'] = (BU >= 0.95).sum(1)
S['n_blocks_upd_grid_le05'] = (BU <= 0.05).sum(1)
def classify(r):
    if r.n_blocks_upd_grid_ge95 == 15: return 'keyboard'
    if r.n_blocks_upd_grid_le05 == 15: return 'mouse'
    return 'mixed'
S['device_strict'] = S.apply(classify, axis=1)
S['device'] = np.where(S.upd_on_grid > 0.5, 'keyboard', 'mouse')   # grouping used for comparisons
S['kbd'] = (S.device == 'keyboard')
T['kbd'] = T['sub'].map(S.kbd)
nz['kbd'] = nz['sub'].map(S.kbd)
N['n_by_device'] = S.device.value_counts().to_dict()
N['n_by_device_strict'] = S.device_strict.value_counts().to_dict()
N['mixed_subs'] = S.index[S.device_strict == 'mixed'].tolist()
# trial-level: are there off-grid updates within keyboard users, and on-grid within mouse users?
N['kbd_offgrid_nonzero_upd'] = int((~nz.ug & nz.kbd).sum())
N['kbd_offgrid_by_sub'] = nz[~nz.ug & nz.kbd].groupby('sub').size().to_dict()
N['mouse_ongrid_nonzero_upd'] = int((nz.ug & ~nz.kbd).sum())
N['mouse_ongrid_by_sub'] = nz[nz.ug & ~nz.kbd].groupby('sub').size().to_dict()
mo = T[~T.kbd & (T.on_grid == 1)]
N['mouse_ongrid_positions'] = int(len(mo)); N['mouse_ongrid_positions_exact0'] = int((mo.betloc_raw == 0).sum())
N['mouse_ongrid_positions_nonzero'] = mo[mo.betloc_raw != 0][['sub', 'block', 'trial', 'betloc_raw']].values.tolist()
# chance that a continuous value lands within TOL of the grid: 2*TOL/1.5 per value
N['chance_ongrid_per_value'] = 2 * TOL / 1.5

# sub 8: mixed usage details
s8 = T[T['sub'] == 8]
N['sub8_block_pos_on_grid'] = BP.loc[8].round(3).tolist()
N['sub8_block_upd_on_grid'] = BU.loc[8].round(3).tolist()
off8 = s8[s8.on_grid == 0]
N['sub8_offgrid_blocks_first_trial'] = off8.groupby('block').trial.min().to_dict()
# within sub-8 off-grid stretches, are updates 1.5-multiples (keyboard keys on an off-grid base)?
s8n = nz[(nz['sub'] == 8) & nz.block.isin(off8.block.unique())]
s8n = s8n.merge(T[['sub', 'block', 'trial', 'on_grid']], on=['sub', 'block', 'trial'], suffixes=('', '_pos'))
N['sub8_offgrid_pos_nonzero_upd_on_grid_frac'] = float(s8n[s8n.on_grid_pos == 0].ug.mean())
# sub 22 (mouse) first trials of block 0
N['sub22_block0_first6'] = T[(T['sub'] == 22) & (T.block == 0)].betloc_raw.values[:6].round(3).tolist()

# grid size: is it 1.5 (not 3, 0.75)?
K = nz[nz.kbd & nz.ug].copy()
K['steps'] = np.round(K.upd.abs() / 1.5).astype(int)
N['kbd_nonzero_upd_n'] = int(len(K))
N['kbd_upd_frac_odd_steps'] = float((K.steps % 2 == 1).mean())     # if grid were 3 deg this would be 0
N['kbd_frac_1step'] = float((K.steps == 1).mean())
kp = T[T.kbd & (T.on_grid == 1)]
N['kbd_pos_frac_on_3deg'] = float(on(kp.betloc_raw, 3).mean())
kall = T[T.kbd]
N['kbd_pos_frac_on_0p75_not_1p5'] = float((on(kall.betloc_raw, 0.75) & ~on(kall.betloc_raw, 1.5)).mean())
mall = nz[~nz.kbd]
N['mouse_upd_on_0p75'] = float(on(mall.upd, 0.75).mean()); N['mouse_upd_on_0p1'] = float(on(mall.upd, 0.1).mean())
N['gcd_check_kbd_steps_gcd'] = int(np.gcd.reduce(K.steps.values))
# float residues of keyboard positions (to see how positions were computed)
res = (kall.betloc_raw - 1.5 * np.round(kall.betloc_raw / 1.5)).abs()
N['kbd_pos_float_residue_max'] = float(res[kall.on_grid == 1].max())
N['kbd_pos_frac_exact_float_multiple'] = float((res[kall.on_grid == 1] == 0).mean())
# steps distribution
sd = K.steps.value_counts().sort_index()
sd.to_csv(f'{HERE}/tables/kbd_step_counts.csv')
N['kbd_steps_quantiles'] = K.steps.quantile([.1, .25, .5, .75, .9, .99]).to_dict()
N['kbd_steps_max'] = int(K.steps.max())
N['kbd_steps_parity_by_size'] = {f'{a}-{b}': float((K[(K.steps >= a) & (K.steps <= b)].steps % 2 == 0).mean()) for a, b in [(1, 5), (6, 10), (11, 20), (21, 40)]}

# ---------------- 2. mouse resolution, jitter, thresholds ----------------
M = T[~T.kbd]
mb = M.betloc.values
N['mouse_pos_exact_multiples'] = {str(m): int(on(mb, m).sum()) for m in [90, 45, 15, 1, 0.5, 0.1]}
mu = M.upd_c.dropna()
amu = mu.abs()
N['mouse_min_nonzero_upd'] = float(amu[amu > 1e-9].min())
N['mouse_upd_zero_tiny_float'] = int(((amu > 0) & (amu < 1e-9)).sum())
# per-sub small update fractions (denominator: all updates with defined upd)
def small(v):
    a = v.abs()
    return pd.Series({'p_zero': (a < 1e-9).mean(), 'p_0_0.5': ((a >= 1e-9) & (a < .5)).mean(),
                      'p_0_1': ((a >= 1e-9) & (a < 1)).mean(), 'p_0_3': ((a >= 1e-9) & (a < 3)).mean(),
                      'p_lt1_incl0': (a < 1).mean(), 'p_lt3_incl0': (a < 3).mean()})
SM = T[T.upd_c.notna()].groupby('sub').upd_c.apply(small).unstack()
S = S.join(SM)
# pooled log10|upd| histogram dip search for mouse users (non-zero)
lg = np.log10(amu[amu > 1e-9])
h, e = np.histogram(lg, bins=np.arange(-2.5, 2.6, 0.1))
N['mouse_log10_hist'] = dict(zip(np.round(e[:-1], 1).tolist(), h.tolist()))
# P(|upd| < thr) as function of |pe| (if small updates were intentional corrections, they would scale with |pe|)
M2 = M[M.upd_c.notna()].copy(); M2['apeb'] = pd.cut(M2.pe.abs(), [0, 5, 10, 20, 40, 180])
N['mouse_p_small_by_ape'] = M2.groupby('apeb', observed=True).upd_c.apply(lambda v: ((v.abs() > 1e-9) & (v.abs() < 1)).mean()).round(4).to_dict()
N['mouse_p_zero_by_ape'] = M2.groupby('apeb', observed=True).upd_c.apply(lambda v: (v.abs() < 1e-9).mean()).round(4).to_dict()
N['mouse_p_zero_by_ape'] = {str(k): v for k, v in N['mouse_p_zero_by_ape'].items()}
N['mouse_p_small_by_ape'] = {str(k): v for k, v in N['mouse_p_small_by_ape'].items()}
# correlation of small-update sign with pe sign (intentional corrections move toward the beam)
sm = M2[(M2.upd_c.abs() > 1e-9) & (M2.upd_c.abs() < 1)]
N['mouse_small_upd_toward_beam'] = float((np.sign(sm.upd_c) == np.sign(sm.pe)).mean()); N['mouse_small_upd_n'] = int(len(sm))
for lo_, hi_ in [(1, 3), (3, 6)]:
    mm = M2[(M2.upd_c.abs() >= lo_) & (M2.upd_c.abs() < hi_)]
    N[f'mouse_upd_{lo_}_{hi_}_toward_beam'] = float((np.sign(mm.upd_c) == np.sign(mm.pe)).mean())
# for comparison: keyboard 1-step updates
k1 = T[T.kbd & (T.upd_c.abs().between(1.4, 1.6))]
N['kbd_1step_toward_beam'] = float((np.sign(k1.upd_c) == np.sign(k1.pe)).mean()); N['kbd_1step_n'] = int(len(k1))
# angle bias for mouse users: Rayleigh-ish uniformity of betloc mod 90 (cardinal attraction) & of betloc
def circ_R(a, k=1): z = np.exp(1j * np.deg2rad(a) * k); return float(np.abs(z.mean()))
N['mouse_betloc_R_k4'] = circ_R(M.betloc, 4); N['kbd_betloc_R_k4'] = circ_R(T[T.kbd].betloc, 4)
N['obs_R_k4'] = circ_R(T.obs, 4)
N['mouse_err_R_k4'] = None
# cardinal attraction: is the paddle closer to the nearest cardinal than the beam/hmean would predict?
def dcard(a): return np.abs(cdiff(a, 90 * np.round(np.asarray(a) / 90)))
for lab, d in [('mouse', M), ('kbd', T[T.kbd])]:
    N[f'{lab}_mean_dist_to_cardinal_paddle'] = float(dcard(d.betloc).mean())
    N[f'{lab}_mean_dist_to_cardinal_hmean'] = float(dcard(d.hmean).mean())
pc = T.assign(dc_p=dcard(T.betloc), dc_h=dcard(T.hmean)).groupby('sub')[['dc_p', 'dc_h']].mean()
pc['diff'] = pc.dc_p - pc.dc_h
N['cardinal_diff_mouse'] = [float(pc.loc[S.kbd == False, 'diff'].mean()), float(sem(pc.loc[S.kbd == False, 'diff']))]
N['cardinal_diff_kbd'] = [float(pc.loc[S.kbd, 'diff'].mean()), float(sem(pc.loc[S.kbd, 'diff']))]
N['cardinal_diff_p_all'] = float(stats.ttest_1samp(pc['diff'], 0).pvalue)

# ---------------- 3. unwrapped coordinate ----------------
x = T[T.upd.notna()].copy()
same = np.abs(x.upd - x.upd_c) < 1e-6
s_ = x.betloc_raw + x.upd_c
fwrap = (~same) & ((s_ >= 360) | (s_ <= -360)) & (np.abs(np.fmod(s_, 360) - x.next_raw) < 1e-6)
x['cls'] = np.where(same, 'same', np.where(fwrap, 'fmod_wrap_360', 'long_way'))
ct = pd.crosstab(x['sub'].map(S.device), x.cls); ct.to_csv(f'{HERE}/tables/upd_vs_updc_classes.csv')
N['upd_class_counts'] = {d: ct.loc[d].to_dict() for d in ct.index}
N['upd_ne_updc_total'] = int((~same).sum()); N['upd_n'] = int(len(x))
N['raw_abs_max'] = float(T.betloc_raw.abs().max())
N['raw_range_by_sub'] = T.groupby('sub').betloc_raw.agg(['min', 'max']).round(1).values.tolist()
lw = x[x.cls == 'long_way']
N['long_way_by_device_abs_upd_q'] = lw.groupby(lw['sub'].map(S.device)).upd.apply(lambda v: v.abs().quantile([0, .5, 1]).round(1).tolist()).to_dict()
N['long_way_by_device_abs_updc_q'] = lw.groupby(lw['sub'].map(S.device)).upd_c.apply(lambda v: v.abs().quantile([0, .5, 1]).round(1).tolist()).to_dict()
N['long_way_kbd_by_sub'] = lw[lw.kbd].groupby('sub').size().to_dict()
N['long_way_mouse_by_sub'] = lw[~lw.kbd].groupby('sub').size().to_dict()
N['long_way_abs_upd_gt360'] = int((lw.upd.abs() > 360).sum())
# long-way: does the paddle land near the beam (so the long way is a real motion to a target)?
N['long_way_land_within_10_of_obs'] = float((np.abs(cdiff(lw.next_betloc, lw.obs)) < 10).mean())
N['all_land_within_10_of_obs'] = float((np.abs(cdiff(x.next_betloc, x.obs)) < 10).mean())
# long way with tiny upd_c (|upd_c|<10) -> raw jumps by ~360 without crossing +-360 => cursor wound round centre
N['long_way_small_updc_lt10'] = lw.groupby(lw['sub'].map(S.device)).upd_c.apply(lambda v: int((v.abs() < 10).sum())).to_dict()
# sign changes: crossing zero continuously
sc = x[same & (np.sign(x.betloc_raw) * np.sign(x.next_raw) < 0)]
N['zero_crossings_same'] = int(len(sc)); N['zero_crossings_median_abs_raw'] = float(np.median(np.abs(sc.betloc_raw)))
# trial-0 raw equals net displacement from 0: |raw| at trial0 distribution
t0 = T[T.trial == 0].copy()
N['t0_absraw_le180_frac'] = t0.groupby('kbd').betloc_raw.apply(lambda v: (v.abs() <= 180).mean()).to_dict()
# example of error magnitude from using raw upd in a regression
xx = x[x.pe.abs() < 180]
for col in ['upd', 'upd_c']:
    sl = []
    for s, d in xx.groupby('sub'):
        sl.append(np.polyfit(d.pe, d[col], 1)[0])
    N[f'slope_{col}_mean'] = float(np.mean(sl)); N[f'slope_{col}_sem'] = float(sem(sl))

# ---------------- 4. block starts ----------------
prev_last = T[T.trial == 99][['sub', 'block', 'betloc_raw', 'betloc', 'betwid', 'large']].copy()
prev_last['block'] += 1
t0 = t0.merge(prev_last, on=['sub', 'block'], how='left', suffixes=('', '_prevlast'))
t0['zero'] = t0.betloc_raw.abs() < 1e-9   # zero up to float rounding (P29 block 0 is -4e-16)
t0['dev'] = t0['sub'].map(S.device)
N['t0_zero_frac_by_dev'] = t0.groupby('dev').zero.mean().to_dict()
N['t0_zero_frac_all'] = float(t0.zero.mean())
z_sub = t0.groupby('sub').zero.mean()
S['t0_zero_frac'] = z_sub
N['t0_zero_per_sub_by_dev'] = {d: [float(z_sub[S.device == d].mean()), float(sem(z_sub[S.device == d]))] for d in ['keyboard', 'mouse']}
N['t0_zero_mwu_p'] = float(stats.mannwhitneyu(z_sub[S.kbd], z_sub[~S.kbd]).pvalue)
N['t0_zero_frac_block0'] = float(t0[t0.block == 0].zero.mean())
N['t0_zero_by_block'] = t0.groupby('block').zero.mean().round(3).tolist()
nzt0 = t0[~t0.zero & (t0.block > 0)]
N['t0_nonzero_equals_prev_last_raw'] = float((np.abs(nzt0.betloc_raw - nzt0.betloc_raw_prevlast) < 1e-9).mean())
N['t0_nonzero_equals_prev_last_circ'] = float((np.abs(cdiff(nzt0.betloc, nzt0.betloc_prevlast)) < 1e-6).mean())
N['t0_nonzero_kbd_on_grid'] = float(nzt0[nzt0.kbd].on_grid.mean())
# if the paddle starts at 0 each block and keyboard moves are cumulative, keyboard t0 values are on grid -> yes
# trial 0 betloc vs obs: trial 0 is a blind guess -> hit rate
N['t0_hit'] = float(t0.hit.mean()); N['t0_hit_small'] = float(t0[t0.large == 0].hit.mean()); N['t0_hit_large'] = float(t0[t0.large == 1].hit.mean())
N['t0_hit_zero_vs_moved'] = t0.groupby('zero').hit.mean().to_dict()
N['t0_hit_n_zero'] = int(t0.zero.sum())
# is 0 (the default) a special direction? circular distribution of t0 betloc when moved
N['t0_moved_abs_circ_from0_median'] = float(np.median(np.abs(cdiff(t0[~t0.zero].betloc, 0))))
# trial-0 width
N['t0_large_frac'] = float(t0.large.mean())
N['t0_large_by_zero'] = t0.groupby('zero').large.mean().to_dict()
tt = t0[t0.block > 0]
N['t0_width_eq_prevlast'] = float((tt.large == tt.large_prevlast).mean())
N['t0_large_given_prevlast_large'] = tt.groupby('large_prevlast').large.mean().to_dict()
# overall within-block switch rate for comparison
N['within_block_width_repeat'] = float(1 - (T.next_large != T.large)[T.next_large.notna()].mean())
N['t0_large_block0'] = float(t0[t0.block == 0].large.mean())
# zero-position, small width at t0 (untouched default?)
N['t0_large_by_dev_zero_prevlast'] = {str(k): v for k, v in tt.groupby([tt['sub'].map(S.device), 'zero', 'large_prevlast']).large.mean().round(3).to_dict().items()}
N['t0_obs_within30_of_0'] = float((np.abs(cdiff(t0.obs, 0)) <= 30).mean())
N['t0_zero_and_small'] = float(((t0.zero) & (t0.large == 0)).sum() / t0.zero.sum())
# zero run: how many trials does a zero start persist
runs = []
for (s, b), d in T[T.trial < 20].groupby(['sub', 'block']):
    v = d.betloc_raw.values
    if abs(v[0]) < 1e-9:
        r = 0
        while r < len(v) and abs(v[r]) < 1e-9: r += 1
        runs.append(r)
N['t0_zero_run_lengths'] = pd.Series(runs).value_counts().sort_index().to_dict()
t0.to_csv(f'{HERE}/tables/block_starts.csv', index=False)

# ---------------- 5. per-participant behavioural metrics ----------------
E = load_events()
def pace(sid):
    e = E[sid]; st = dict((v, t) for t, v in e['startBlock']); fi = dict((v, t) for t, v in e['finishBlock'])
    return np.median([(fi[k] - st[k]) / 1000 / 100 for k in st if k in fi])
x = T[T.upd_c.notna()].copy()
x['land_err'] = np.abs(cdiff(x.next_betloc, x.obs))
rows = []
for s, d in T.groupby('sub'):
    du = x[x['sub'] == s]
    sl = np.polyfit(du.pe, du.upd_c, 1)[0]
    sl60 = np.polyfit(du[du.pe.abs() < 60].pe, du[du.pe.abs() < 60].upd_c, 1)[0]
    rows.append(dict(sub=s,
        score=B[B['sub'] == s].score.mean(), hit=d.hit.mean(), abs_err_mean=d.err_mean.abs().mean(),
        abs_pe=d.pe.abs().mean(), lr_slope=sl, lr_slope_pe60=sl60,
        p_no_move=(du.upd_c.abs() < 1e-9).mean(), p_lt1=(du.upd_c.abs() < 1).mean(),
        p_jump_beam_3=(du.land_err < 3).mean(), p_jump_beam_1p5=(du.land_err < 1.5).mean(),
        p_large=d.large.mean(), p_switch=(du.next_large != du.large).mean(),
        width_sens=d[d.hi == 1].large.mean() - d[d.hi == 0].large.mean(),
        sec_per_trial=pace(d.sub_id.iloc[0])))
P = pd.DataFrame(rows).set_index('sub')
S = S.join(P)
S.to_csv(f'{HERE}/tables/participants_device.csv')
metrics = ['score', 'hit', 'abs_err_mean', 'lr_slope', 'lr_slope_pe60', 'p_no_move', 'p_lt1', 'p_jump_beam_3', 'p_large', 'p_switch', 'width_sens', 'sec_per_trial']
cmp = []
for m in metrics:
    a, b = S.loc[S.kbd, m], S.loc[~S.kbd, m]
    cmp.append(dict(metric=m, kbd_mean=a.mean(), kbd_sem=sem(a), mouse_mean=b.mean(), mouse_sem=sem(b),
                    welch_p=stats.ttest_ind(a, b, equal_var=False).pvalue, mwu_p=stats.mannwhitneyu(a, b).pvalue,
                    hedges_g=(a.mean() - b.mean()) / np.sqrt((a.var() + b.var()) / 2)))
CMP = pd.DataFrame(cmp); CMP.to_csv(f'{HERE}/tables/group_comparison.csv', index=False)
print(CMP.round(4).to_string())
# robustness: excluding sub 8 (mixed) from keyboard group
cmp2 = []
for m in metrics:
    a, b = S.loc[S.kbd & (S.index != 8), m], S.loc[~S.kbd, m]
    cmp2.append(dict(metric=m, welch_p_excl8=stats.ttest_ind(a, b, equal_var=False).pvalue))
pd.DataFrame(cmp2).to_csv(f'{HERE}/tables/group_comparison_excl_sub8.csv', index=False)

# ---------------- 6. matched-|pe| curves ----------------
bins = np.array([0, 2.5, 5, 7.5, 10, 15, 20, 30, 45, 60, 90, 180])
x['apeb'] = pd.cut(x.pe.abs(), bins)
x['spe'] = np.sign(x.pe)
x['upd_toward'] = x.upd_c * x.spe        # update in the direction of the error
x['nomove'] = (x.upd_c.abs() < 1e-9).astype(float)
x['lt1'] = (x.upd_c.abs() < 1).astype(float)
x['frac_corr'] = x.upd_toward / x.pe.abs()
x['jump'] = (x.land_err < 3).astype(float)
cur = x.groupby(['sub', 'apeb'], observed=True)[['nomove', 'lt1', 'upd_toward', 'jump']].mean()
cur['frac_corr'] = x.groupby(['sub', 'apeb'], observed=True).frac_corr.median()   # median: robust to tiny |pe|
cur = cur.reset_index()
cur['kbd'] = cur['sub'].map(S.kbd)
cur.to_csv(f'{HERE}/tables/curves_by_abspe.csv', index=False)
# matched-|pe| test: within bins, compare groups
mt = []
for bnd, d in cur.groupby('apeb', observed=True):
    a, b = d[d.kbd], d[~d.kbd]
    mt.append(dict(bin=str(bnd), nomove_k=a.nomove.mean(), nomove_m=b.nomove.mean(), p_nomove=stats.mannwhitneyu(a.nomove, b.nomove).pvalue,
                   frac_corr_k=a.frac_corr.mean(), frac_corr_m=b.frac_corr.mean(), p_frac=stats.mannwhitneyu(a.frac_corr, b.frac_corr).pvalue,
                   jump_k=a.jump.mean(), jump_m=b.jump.mean()))
MT = pd.DataFrame(mt); MT.to_csv(f'{HERE}/tables/matched_abspe_tests.csv', index=False)
print(MT.round(3).to_string())
# regression: P(no move) ~ device + log|pe|, participant-level logistic isn't needed; use per-sub intercept on matched bins
# average over bins with equal weights (controls for |pe| distribution differences)
avg = cur[cur.apeb.astype(str) != '(0.0, 2.5]'].groupby('sub')[['nomove', 'frac_corr']].mean()   # bins >2.5 deg, equal weight
N['nomove_binavg_kbd'] = [float(avg.loc[S.kbd, 'nomove'].mean()), float(sem(avg.loc[S.kbd, 'nomove']))]
N['nomove_binavg_mouse'] = [float(avg.loc[~S.kbd, 'nomove'].mean()), float(sem(avg.loc[~S.kbd, 'nomove']))]
N['nomove_binavg_p'] = float(stats.mannwhitneyu(avg.loc[S.kbd, 'nomove'], avg.loc[~S.kbd, 'nomove']).pvalue)
N['fraccorr_binavg_kbd'] = [float(avg.loc[S.kbd, 'frac_corr'].mean()), float(sem(avg.loc[S.kbd, 'frac_corr']))]
N['fraccorr_binavg_mouse'] = [float(avg.loc[~S.kbd, 'frac_corr'].mean()), float(sem(avg.loc[~S.kbd, 'frac_corr']))]
N['fraccorr_binavg_p'] = float(stats.mannwhitneyu(avg.loc[S.kbd, 'frac_corr'], avg.loc[~S.kbd, 'frac_corr']).pvalue)
# keyboard: big moves (>N presses) cost - fraction of updates > 40 presses (60 deg) given |pe|>90
for lab, msk in [('kbd', x.kbd), ('mouse', ~x.kbd)]:
    d = x[msk & (x.pe.abs() > 90)]
    N[f'{lab}_pe_gt90_frac_corr_median'] = float(d.groupby('sub').frac_corr.median().mean())
    N[f'{lab}_pe_gt90_n'] = int(len(d))
# heaping of keyboard steps: count of updates by steps for multiples of 5/10 vs neighbours
c = sd.reindex(range(1, 121), fill_value=0)
N['kbd_step_counts_1_30'] = c.loc[1:30].tolist()
# p(no move) zero vs |pe| for keyboard (exact zero) and mouse (exact zero and <1)
N['matched_bins'] = MT.round(4).to_dict(orient='records')

S.round(5).to_csv(f'{HERE}/tables/participants_device.csv')
x[['sub', 'block', 'trial', 'kbd', 'pe', 'upd', 'upd_c', 'land_err', 'cls'] if 'cls' in x else ['sub', 'block', 'trial', 'kbd', 'pe', 'upd', 'upd_c', 'land_err']].to_pickle(f'{HERE}/derived/x.pkl')
T.to_pickle(f'{HERE}/derived/T.pkl'); S.to_pickle(f'{HERE}/derived/S.pkl')
json.dump(N, open(f'{HERE}/tables/numbers.json', 'w'), indent=1, default=lambda o: o.item() if hasattr(o, 'item') else str(o))
print(json.dumps(N, indent=1, default=str)[:12000])
