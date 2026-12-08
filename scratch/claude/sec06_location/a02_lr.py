"""Update vs prediction error; per-participant learning rates by regime / width / outcome."""
from loc_common import *
import statsmodels.api as sm
import warnings; warnings.filterwarnings('ignore')
T, B, kb = prep()
L = Log('a02_lr')
d = T.dropna(subset=['upd_c']).copy()
K_LO, K_HI = kalman_gain()[0], kalman_gain(r=900)[0]
L(f'normative steady-state gains: low {K_LO:.3f}, high {K_HI:.3f}')

# ---------- estimators
def estimators(g):
    p, u = g.pe.values, g.upd_c.values
    X = sm.add_constant(p); fi = sm.OLS(u, X).fit().params
    m10 = np.abs(p) > 10; m90 = np.abs(p) <= 90
    mv = np.abs(u) >= MOVE_TH
    return dict(ols0=lr0(u, p), ols_slope=fi[1], ols_int=fi[0],
                huber=sm.RLM(u, p, M=sm.robust.norms.HuberT()).fit().params[0],
                ols0_pe90=lr0(u[m90], p[m90]),
                ratio_sums=np.sum(u*np.sign(p)) / np.sum(np.abs(p)),
                med_ratio10=np.median(u[m10]/p[m10]),
                ols0_moves=lr0(u[mv], p[mv]))
E = pd.DataFrame({s: estimators(g) for s, g in d.groupby('sub')}).T
E['kbd'] = kb
E.to_csv(f'{SEC}/tables/lr_estimators_per_subject.csv')
L('per-participant learning-rate estimators (mean, sem, median, min, max):')
for c in E.columns[:-1]:
    x = E[c].astype(float); L(f'  {c:12s} {x.mean():.3f} +- {sem(x):.3f}  median {x.median():.3f}  range [{x.min():.3f}, {x.max():.3f}]')
L('spearman between estimators:\n', E.drop(columns=['kbd', 'ols_int']).astype(float).corr('spearman').round(2))
L('|intercept| median', E.ols_int.abs().median().round(2), 'deg; max', E.ols_int.abs().max().round(2))
L('kbd vs mouse ols0:', E.ols0[kb].mean().round(3), E.ols0[~kb].mean().round(3), 'MWU p', stats.mannwhitneyu(E.ols0[kb], E.ols0[~kb]).pvalue.round(3))

# ---------- by regime
def lr_by(mask_a, mask_b, est=lr0, dd=d):
    a = dd[mask_a].groupby('sub').apply(lambda g: est(g.upd_c, g.pe))
    b = dd[mask_b].groupby('sub').apply(lambda g: est(g.upd_c, g.pe))
    return a, b
lo, hi = lr_by(d.hi == 0, d.hi == 1)
L('LR (ols0) low vs high regime:', fmt(paired(lo, hi)))
L(f'   ratio hi/lo: mean {(hi/lo).mean():.3f}, median {(hi/lo).median():.3f}; normative ratio {K_HI/K_LO:.3f}; n with hi<lo: {(hi<lo).sum()}/30')
L('   spearman(lo, hi) across participants:', stats.spearmanr(lo, hi))
rs = lambda u, p: np.sum(u*np.sign(p)) / np.sum(np.abs(p))
lo2, hi2 = lr_by(d.hi == 0, d.hi == 1, rs)
L('LR (ratio of sums) low vs high:', fmt(paired(lo2, hi2)))
mv = d.move == 1
lo3, hi3 = lr_by(mv & (d.hi == 0), mv & (d.hi == 1))
L('LR (ols0, moves only) low vs high:', fmt(paired(lo3, hi3)))
m90 = d.apos <= 90
lo4, hi4 = lr_by(m90 & (d.hi == 0), m90 & (d.hi == 1))
L('LR (ols0, |pe|<=90) low vs high:', fmt(paired(lo4, hi4)))
# matched |pe|: within bands
for a_, b_ in [(0, 15), (15, 30), (30, 60), (60, 180)]:
    band = (d.apos > a_) & (d.apos <= b_)
    x, y = lr_by(band & (d.hi == 0), band & (d.hi == 1))
    L(f'  |pe| in ({a_},{b_}]: LR low {x.mean():.3f} vs high {y.mean():.3f}; diff {np.nanmean(x-y):.3f} +- {sem(x-y):.3f}, n hi<lo {(y<x).sum()}/{(~(x-y).isna()).sum()}, p_w={stats.wilcoxon(x, y, nan_policy="omit").pvalue:.3g}')
# |pe| distribution by regime
L('mean |pe| low/high (per-subj mean):', d[d.hi == 0].groupby('sub').apos.mean().mean().round(2), d[d.hi == 1].groupby('sub').apos.mean().mean().round(2))
pd.DataFrame(dict(lo=lo, hi=hi, lo_rs=lo2, hi_rs=hi2, lo_moves=lo3, hi_moves=hi3)).to_csv(f'{SEC}/tables/lr_by_regime_per_subject.csv')

# ---------- by width and outcome, with |pe|-band decomposition
L('\nwidth / outcome:')
x, y = lr_by(d.large == 0, d.large == 1); L('LR small vs large paddle (all trials):', fmt(paired(x, y)))
x, y = lr_by(d.hit == 1, d.hit == 0); L('LR hit vs miss (all trials):', fmt(paired(x, y)))
bands = {}
for a_, b_, lab in [(0, 30, 'both hit'), (30, 60, 'small=miss, large=hit'), (60, 180, 'both miss')]:
    band = (d.apos > a_) & (d.apos <= b_)
    x, y = lr_by(band & (d.large == 0), band & (d.large == 1))
    bands[(a_, b_)] = (x, y)
    L(f'  |pe| in ({a_},{b_}] [{lab}]: LR small {x.mean():.3f} vs large {y.mean():.3f}:', fmt(paired(x, y)))
    for h in [0, 1]:
        x2, y2 = lr_by(band & (d.large == 0) & (d.hi == h), band & (d.large == 1) & (d.hi == h))
        L(f'      regime hi={h}: small {np.nanmean(x2):.3f} large {np.nanmean(y2):.3f} diff {np.nanmean(x2-y2):.3f}+-{sem(x2-y2):.3f} n={(~(x2-y2).isna()).sum()}')
# fine-bin check: width effect within 10-deg |pe| bins (per subj, bins with >=8 trials each), averaged over bins
fbins = np.arange(0, 100, 10)
dd_ = []
for s_, g in d.groupby('sub'):
    for a_ in fbins:
        gg = g[(g.apos > a_) & (g.apos <= a_ + 10)]
        sm_, lg_ = gg[gg.large == 0], gg[gg.large == 1]
        if len(sm_) >= 8 and len(lg_) >= 8:
            dd_.append(dict(sub=s_, bin=a_, diff=lr0(sm_.upd_c, sm_.pe) - lr0(lg_.upd_c, lg_.pe)))
DD = pd.DataFrame(dd_)
L('fine-bin width effect (small - large LR), mean over subj of per-bin diffs:\n', DD.groupby('bin')['diff'].agg(['mean', sem, 'count']).round(3))
# finer: 30-60 band split in 30-45, 45-60
for a_, b_ in [(30, 45), (45, 60)]:
    band = (d.apos > a_) & (d.apos <= b_)
    x, y = lr_by(band & (d.large == 0), band & (d.large == 1))
    L(f'  |pe| in ({a_},{b_}]: LR small(miss) {np.nanmean(x):.3f} vs large(hit) {np.nanmean(y):.3f}; diff {np.nanmean(x-y):.3f}+-{sem(x-y):.3f}')
# moves only, 30-60
band = (d.apos > 30) & (d.apos <= 60) & mv
x, y = lr_by(band & (d.large == 0), band & (d.large == 1))
L('  30-60, moves only: small(miss)', np.nanmean(x).round(3), 'large(hit)', np.nanmean(y).round(3), 'p_w', stats.wilcoxon(x, y, nan_policy='omit').pvalue)
pd.DataFrame({f'{k[0]}-{k[1]}_{w}': v[i] for k, v in bands.items() for i, w in enumerate(['small', 'large'])}).to_csv(f'{SEC}/tables/lr_by_band_width.csv')

# ---------- conditional mean of update vs signed pe (per-subject bins, then averaged)
edges = np.arange(-180, 181, 10)
d['sb'] = pd.cut(d.pe, edges, labels=False)
CM = {}
for h in [0, 1]:
    m = d[d.hi == h].groupby(['sub', 'sb']).upd_c.mean().unstack()
    n = d[d.hi == h].groupby(['sub', 'sb']).upd_c.count().unstack()
    CM[h] = m.where(n >= 5)
mids = (edges[:-1] + edges[1:]) / 2
# LR vs |pe| (folded), per subject
fb = np.array([0, 5, 10, 15, 20, 30, 40, 50, 60, 80, 100, 180])
d['fb'] = pd.cut(d.apos, fb, labels=False)
LRB = {}
for h in [0, 1]:
    for which, sub_d in [('all', d), ('moves', d[mv])]:
        s = sub_d[sub_d.hi == h]
        num = s.groupby(['sub', 'fb']).fu.sum().unstack(); den = s.groupby(['sub', 'fb']).apos.sum().unstack()
        n = s.groupby(['sub', 'fb']).fu.count().unstack()
        LRB[(h, which)] = (num/den).where(n >= 5)
fmid = np.array([2.5, 7.5, 12.5, 17.5, 25, 35, 45, 55, 70, 90, 130])
out = []
for (h, which), M in LRB.items():
    for j in M.columns:
        out.append(dict(hi=h, which=which, bin=f'{fb[j]}-{fb[j+1]}', mean=M[j].mean(), sem=sem(M[j]), n=M[j].count()))
O = pd.DataFrame(out); O.to_csv(f'{SEC}/tables/lr_vs_abs_pe.csv', index=False)
L('LR (ratio of folded sums) vs |pe| bin, mean over participants:\n', O.pivot_table(index='bin', columns=['which', 'hi'], values='mean', sort=False).round(3))
# linearity check: slope of conditional mean for |pe|<30 vs 30-90 (per subject ols0)
for h in [0, 1]:
    s = d[d.hi == h]
    a = s[s.apos <= 30].groupby('sub').apply(lambda g: lr0(g.upd_c, g.pe))
    b = s[(s.apos > 30) & (s.apos <= 90)].groupby('sub').apply(lambda g: lr0(g.upd_c, g.pe))
    c = s[s.apos > 90].groupby('sub').apply(lambda g: lr0(g.upd_c, g.pe) if len(g) >= 8 else np.nan)
    L(f'hi={h}: ols0 |pe|<=30 {a.mean():.3f}+-{sem(a):.3f}; 30-90 {b.mean():.3f}+-{sem(b):.3f}; >90 {np.nanmean(c):.3f}+-{sem(c):.3f} (n={c.count()})')

# ---------- FIGURE 2: density + conditional mean, LR vs |pe|
fig, ax = plt.subplots(1, 3, figsize=(FULL_W, 2.45))
for i, (h, col, lab, K) in enumerate([(0, C['lo'], 'low variance (SD 10°)', K_LO), (1, C['hi'], 'high variance (SD 30°)', K_HI)]):
    s = d[d.hi == h]
    H, xe, ye = np.histogram2d(s.pe, s.upd_c, bins=[np.arange(-120, 121, 4), np.arange(-120, 121, 4)])
    nn = H.sum(axis=1, keepdims=True)
    H = H / nn.clip(1)   # column-normalised: P(update | pe bin)
    H[nn[:, 0] < 40] = np.nan   # hide sparse pe columns
    ax[i].pcolormesh(xe, ye, H.T, cmap=SEQ, vmin=0, vmax=0.25, rasterized=True)
    xx = np.array([-120, 120])
    ax[i].plot(xx, xx, color=C['grey'], lw=0.7, ls='--')
    ax[i].plot(xx, K*xx, color=C['ideal'], lw=1.1, label=f'Kalman gain {K:.2f}')
    M = CM[h]; ok = M.count() >= 15
    ax[i].plot(mids[M.columns[ok].astype(int)], M.mean()[ok], color=C['ink'], marker='o', ms=2.2, lw=1.1, label='mean update (30 pp.)')
    ax[i].set_xlim(-120, 120); ax[i].set_ylim(-120, 120); ax[i].set_aspect('equal')
    ax[i].set_xticks([-90, -45, 0, 45, 90]); ax[i].set_yticks([-90, -45, 0, 45, 90])
    ax[i].set_xlabel('prediction error pe on t (deg)'); ax[i].set_ylabel('update after t (deg)')
    ax[i].set_title(lab, color=col); ax[i].grid(False)
    ax[i].legend(loc='upper left', fontsize=6.3, handlelength=1.2)
    panel_label(ax[i], 'ab'[i])
for h, col, lab in [(0, C['lo'], 'low'), (1, C['hi'], 'high')]:
    for which, ls in [('all', '-'), ('moves', ':')]:
        M = LRB[(h, which)]
        ax[2].errorbar(fmid[M.columns.astype(int)], M.mean(), M.apply(sem), color=col, ls=ls, marker='o' if which == 'all' else None,
                       ms=2.3, lw=1.2, capsize=0, label=f'{lab}, all trials' if which == 'all' else f'{lab}, moves only')
ax[2].axhline(K_LO, color=C['lo'], lw=0.7, ls='--'); ax[2].axhline(K_HI, color=C['hi'], lw=0.7, ls='--')
ax[2].text(178, K_LO + 0.015, 'Kalman 0.75', color=C['lo'], fontsize=6.3, ha='right', va='bottom')
ax[2].text(178, K_HI - 0.015, 'Kalman 0.39', color=C['hi'], fontsize=6.3, ha='right', va='top')
ax[2].set_xlim(0, 180); ax[2].set_ylim(0, 1.0)
ax[2].set_xlabel('|prediction error| (deg)'); ax[2].set_ylabel('learning rate Σ(update·sign pe)/Σ|pe|')
ax[2].set_title('Learning rate vs |pe|'); ax[2].legend(fontsize=6, loc='lower right', ncol=1)
panel_label(ax[2], 'c')
save(fig, f'{SEC}/figs/f2_update_vs_pe')

# ---------- FIGURE 3: per-participant LR lo vs hi; band x width; estimator comparison
fig, ax = plt.subplots(1, 3, figsize=(FULL_W, 2.5), gridspec_kw=dict(width_ratios=[0.8, 1.25, 1.1]))
for s in lo.index:
    ax[0].plot([0, 1], [lo[s], hi[s]], color=C['grey'], lw=0.5, alpha=0.7)
ax[0].scatter(np.zeros(30), lo, s=8, color=C['lo'], zorder=3); ax[0].scatter(np.ones(30), hi, s=8, color=C['hi'], zorder=3)
ax[0].errorbar([-0.18, 1.18], [lo.mean(), hi.mean()], [sem(lo), sem(hi)], color=C['ink'], marker='s', ms=3.5, lw=0, elinewidth=1.2)
ax[0].scatter([-0.3, 1.3], [K_LO, K_HI], marker='*', s=50, color=C['ideal'], zorder=4, label='Kalman gain')
ax[0].set_xticks([0, 1]); ax[0].set_xticklabels(['low var.', 'high var.']); ax[0].set_xlim(-0.5, 1.5); ax[0].set_ylim(0.2, 1.0)
ax[0].set_ylabel('learning rate (OLS slope, no intercept)'); ax[0].set_title('Per participant, by regime')
ax[0].legend(loc='upper right', fontsize=6.3); panel_label(ax[0], 'a')
xs = 0
labels = []
for (a_, b_), (x, y) in bands.items():
    for s_ in x.index:
        ax[1].plot([xs, xs + 0.8], [x[s_], y.get(s_, np.nan)], color=C['grey'], lw=0.4, alpha=0.6)
    for k_, (v, col) in enumerate([(x, C['small']), (y, C['large'])]):
        pos = xs + k_*0.8
        ax[1].scatter(np.full(len(v), pos), v, s=6, color=col, lw=0, zorder=3)
        ax[1].errorbar(pos + (0.22 if k_ else -0.22), np.nanmean(v), sem(v), color=C['ink'], marker='s', ms=3, elinewidth=1.2)
    xs += 2
ax[1].set_xticks([0.4, 2.4, 4.4]); ax[1].set_xticklabels(['|pe|≤30\nboth hit', '30<|pe|≤60\nsmall miss / large hit', '|pe|>60\nboth miss'], fontsize=6.5)
ax[1].set_ylabel('learning rate'); ax[1].set_title('By paddle width on t, matched |pe|'); ax[1].set_ylim(-0.1, 1.2)
from matplotlib.patches import Patch
ax[1].legend(handles=[Patch(color=C['small'], label='small paddle (60°)'), Patch(color=C['large'], label='large paddle (120°)')], loc='upper left', fontsize=6.3)
panel_label(ax[1], 'b')
est = [('ols0', 'OLS\nno int.'), ('huber', 'Huber'), ('ratio_sums', 'ratio\nof sums'), ('med_ratio10', 'median\nu/pe'), ('ols0_moves', 'OLS\nmoves')]
for j, (c, lab) in enumerate(est):
    v = E[c].astype(float)
    ax[2].scatter(j + np.random.default_rng(2).uniform(-0.15, 0.15, 30), v, s=5, color=[C['kbd'] if kb[s] else C['mouse'] for s in v.index], lw=0)
    ax[2].errorbar(j + 0.3, v.mean(), sem(v), color=C['ink'], marker='s', ms=3, elinewidth=1.2)
ax[2].set_xticks(range(len(est))); ax[2].set_xticklabels([e[1] for e in est], fontsize=6, rotation=0)
ax[2].set_ylabel('learning rate (per participant)'); ax[2].set_title('Estimator choice matters'); ax[2].set_ylim(-0.05, 1.05)
ax[2].legend(handles=[Patch(color=C['kbd'], label='keyboard'), Patch(color=C['mouse'], label='mouse')], loc='lower left', fontsize=6.3)
panel_label(ax[2], 'c')
save(fig, f'{SEC}/figs/f3_lr_per_participant')
