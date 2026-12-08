"""All figures for sec05 (run after a01-a04)."""
import sys; sys.path.insert(0, '/Users/owenjz/Workspace/Docs/966/final/scratch/claude/shared')
from common import *
from matplotlib.colors import LinearSegmentedColormap
from scipy import stats
import statsmodels.formula.api as smf
OUT = f'{WORK}/sec05_performance'
FIG = f'{OUT}/figs'
T, B = load()
T['ape'] = abs(T.pe); T['aerr'] = abs(T.err_mean); T['anoise'] = abs(T.noise)
BM = pd.read_csv(f'{OUT}/tables/block_metrics.csv')
S = pd.read_csv(f'{OUT}/tables/per_sub_core.csv', index_col=0)
rng = np.random.default_rng(0)
cell_lab = {(0, 0): 'low · small', (0, 1): 'low · large', (1, 0): 'high · small', (1, 1): 'high · large'}
cells = [(0, 0), (0, 1), (1, 0), (1, 1)]

def jit(n, w=0.12): return rng.uniform(-w, w, n)

# ============ Fig 1: outcome table ============
fig, axs = plt.subplots(1, 3, figsize=(FULL_W, 2.6), gridspec_kw=dict(width_ratios=[1, 1, 1.25]))
ax = axs[0]
gain = [T[(T.hi == h) & (T.large == l) & (T.hit == 1)].points.sum() / 450 for h, l in cells]
loss = [-10 * ((T.hi == h) & (T.large == l) & (T.hit == 0)).sum() / 450 for h, l in cells]
share = [((T.hi == h) & (T.large == l)).mean() for h, l in cells]
y = np.arange(4)[::-1]
for i, (h, l) in enumerate(cells):
    col = C['small'] if l == 0 else C['large']
    ax.barh(y[i], gain[i], color=col, height=0.6)
    ax.barh(y[i], loss[i], color=col, alpha=0.4, height=0.6)
    ax.text(gain[i] + 4, y[i], f'net {gain[i] + loss[i]:+.0f}', va='center', fontsize=7)
ax.axvline(0, color=C['ink2'], lw=0.6)
ax.set_yticks(y); ax.set_yticklabels([f'{cell_lab[c]}\n{share[i]*100:.0f}% of trials' for i, c in enumerate(cells)], fontsize=7)
ax.set_xlabel('points per block (pooled)'); ax.set_xlim(-130, 310)
ax.set_title('Won (solid) / lost (pale)')
panel_label(ax, 'a', dx=-0.45)
for h, col in ((0, C['lo']), (1, C['hi'])):
    pass
ax = axs[1]
for i, (h, l) in enumerate(cells):
    v = T[(T.hi == h) & (T.large == l)].groupby('sub').hit.mean()
    col = C['small'] if l == 0 else C['large']
    ax.scatter(i + jit(len(v)), v, s=6, color=col, alpha=0.6, lw=0, rasterized=True)
    ax.errorbar(i, v.mean(), sem(v), fmt='o', color=C['ink'], ms=3.5, capsize=0, lw=1)
    # ideal Gaussian reference (steady-state KF, known regime)
ref = {(0, 0): 0.866, (0, 1): 0.997, (1, 0): 0.565, (1, 1): 0.882}
for i, c in enumerate(cells):
    ax.plot([i - 0.3, i + 0.3], [ref[c]] * 2, color=C['ideal'], lw=1.2)
ax.text(3.35, 0.882, 'KF', color=C['ideal'], fontsize=6.5, va='center')
ax.set_xticks(range(4)); ax.set_xticklabels(['low\nsmall', 'low\nlarge', 'high\nsmall', 'high\nlarge'], fontsize=7)
ax.set_ylabel('hit rate'); ax.set_ylim(0.3, 1.02)
ax.set_title('Hit rate per cell')
panel_label(ax, 'b', dx=-0.2)
ax = axs[2]
P = pd.read_csv(f'{OUT}/tables/counterfactual_per_sub.csv', index_col=0)
P['shuffled_width'] = pd.read_csv(f'{OUT}/tables/shuffled_width_200perm.csv', index_col=0).shuffled_mean200.values  # mean over 200 permutations
pols = ['actual', 'always_small', 'always_large', 'regime_rule', 'shuffled_width']
labs = ['actual', 'always\nsmall', 'always\nlarge', 'small|low\nlarge|high', 'widths\nshuffled']
for i, p in enumerate(pols):
    v = P[p]
    ax.scatter(i + jit(30), v, s=6, color=C['human'] if i == 0 else C['grey'], alpha=0.6, lw=0, rasterized=True)
    ax.errorbar(i, v.mean(), sem(v), fmt='o', color=C['ink'], ms=3.5, lw=1)
ax.axhline(P.actual.mean(), color=C['ink'], lw=0.6, ls='--')
ax.set_xticks(range(len(pols))); ax.set_xticklabels(labs, fontsize=6.5)
ax.set_ylabel('score per block (points)')
ax.set_title('Same paddle locations, other width rules')
panel_label(ax, 'c', dx=-0.15)
save(fig, f'{FIG}/fig1_outcome_table')

# ============ Fig 2: error distributions ============
fig, axs = plt.subplots(1, 4, figsize=(FULL_W, 2.3))
ax = axs[0]
bins = np.arange(0, 181, 5)
for h, col, lab in ((0, C['lo'], 'low SD'), (1, C['hi'], 'high SD')):
    ax.hist(T.ape[T.hi == h], bins=bins, density=True, histtype='step', color=col, lw=1.2, label=lab)
for x in (30, 60): ax.axvline(x, color=C['grey'], lw=0.6, ls=':')
ax.set_yscale('log'); ax.set_xlabel('|prediction error| (deg)'); ax.set_ylabel('density')
ax.set_title('Prediction error'); ax.legend(loc='upper right'); ax.set_xticks([0, 30, 60, 90, 180])
panel_label(ax, 'a')
ax = axs[1]
bins = np.arange(-180, 181, 5); xx = np.linspace(-180, 180, 400)
for h, col, sd in ((0, C['lo'], 17.32), (1, C['hi'], 24.01)):
    ax.hist(T.err_mean[(T.hi == h) & (T.trial >= 10)], bins=bins, density=True, histtype='step', color=col, lw=1.2)
    ax.plot(xx, stats.norm.pdf(xx, 0, sd), color=col, lw=0.8, ls='--')
ax.set_yscale('log'); ax.set_ylim(1e-5, 0.05); ax.set_xlim(-180, 180)
ax.set_xlabel('paddle − mean (deg)'); ax.set_title('Tracking error, trials ≥10'); ax.set_xticks([-180, -90, 0, 90, 180])
panel_label(ax, 'b')
ax = axs[2]
M = T[T.hit == 0].copy(); M['excess'] = M.ape - M.betwid / 2
bins = np.arange(0, 125, 4)
for l, col, lab in ((0, C['small'], 'small'), (1, C['large'], 'large')):
    ax.hist(M.excess[M.large == l], bins=bins, density=True, histtype='step', color=col, lw=1.2, label=lab)
ax.set_xlabel('miss distance past edge (deg)'); ax.set_ylabel('density'); ax.set_title('Miss distance')
ax.legend(loc='upper right')
panel_label(ax, 'c')
ax = axs[3]
nb = np.array([0, 5, 10, 15, 20, 25, 30, 40, 50, 60, 80, 120])
mid = (nb[:-1] + nb[1:]) / 2
for l, col in ((0, C['small']), (1, C['large'])):
    d = T[T.large == l]; b = pd.cut(d.anoise, nb, include_lowest=True)
    per = d.groupby(['sub', b], observed=True).hit.mean().unstack()
    m = per.mean(); e = per.apply(sem)
    ax.errorbar(mid[:len(m)], m.values, e.values, color=col, marker='o', ms=2.5, lw=1)
for x in (30, 60): ax.axvline(x, color=C['grey'], lw=0.6, ls=':')
ax.set_xlabel('|beam − true mean| (deg)'); ax.set_ylabel('hit rate'); ax.set_title('Hit vs beam noise')
ax.set_ylim(0, 1)
panel_label(ax, 'd')
save(fig, f'{FIG}/fig2_error_distributions')

# ============ Fig 3: learning across blocks ============
BM['subf'] = 's' + BM['sub'].astype(str); BM['seqf'] = 'q' + BM['seq'].astype(str)
fit = smf.ols('score ~ subf + seqf + block', BM).fit()
seq_eff = {q: fit.params.get(f'seqf[T.{q}]', 0.0) for q in BM.seqf.unique()}
se = pd.Series(seq_eff); BM['score_adj'] = BM.score - BM.seqf.map(se) + se.mean()
mets = [('score', 'score per block (points)', 'Score'), ('hit', 'hit rate', 'Hit rate'), ('large', 'fraction large', 'Large-paddle use'),
        ('err_rms', 'RMS tracking error (deg)', 'Tracking error'), ('approp', 'P(large|high) − P(large|low)', 'Width sensitivity')]
fig, axs = plt.subplots(1, 5, figsize=(FULL_W, 2.2))
TR = pd.read_csv(f'{OUT}/tables/block_trends.csv').set_index('metric')
for k, (m, yl, tt) in enumerate(mets):
    ax = axs[k]
    piv = BM.pivot(index='block', columns='sub', values=m)
    ax.plot(piv.index, piv.values, color=C['light'], lw=0.5)
    ax.errorbar(piv.index, piv.mean(1), piv.apply(sem, axis=1), color=C['ink'], lw=1.2, marker='o', ms=2)
    if m == 'score':
        pa = BM.pivot(index='block', columns='sub', values='score_adj')
        ax.plot(pa.index, pa.mean(1), color=C['grey'], lw=1, ls='--', label='seq-adjusted')
        ax.legend(loc='upper left', fontsize=6.5)
        ax.set_ylim(150, 700)
    lo, hi = np.nanpercentile(piv.values, [3, 97]) if m != 'score' else (None, None)
    if m != 'score': ax.set_ylim(lo, hi)
    ax.set_title(tt); ax.set_xlabel('block'); ax.set_ylabel(yl, fontsize=7)
    ax.text(0.97, 0.03 if m not in ('err_rms',) else 0.9, f"slope p={TR.loc[m, 'p']:.2g}", ha='right', transform=ax.transAxes, fontsize=6.5, color=C['ink2'])
    ax.set_xticks([0, 7, 14])
    panel_label(ax, 'abcde'[k], dx=-0.25)
save(fig, f'{FIG}/fig3_learning_across_blocks')

# ============ Fig 4: within-block time course ============
fig, axs = plt.subplots(2, 3, figsize=(FULL_W, 4.0))
early = T[T.trial < 16]
def per_sub_curve(d, m, by='trial', fn='mean'):
    p = d.groupby(['sub', by])[m].agg(fn).unstack(); return p.mean(), p.apply(sem)
# top row: first 16 trials
ax = axs[0, 0]
for h, col, lab in ((0, C['lo'], 'low SD'), (1, C['hi'], 'high SD')):
    m, e = per_sub_curve(early[early.hi == h], 'hit')
    ax.errorbar(m.index, m, e, color=col, marker='o', ms=2, lw=1, label=lab)
ss = T[T.trial >= 20].groupby(['sub', 'hi']).hit.mean().unstack().mean()
for h, col in ((0, C['lo']), (1, C['hi'])): ax.axhline(ss[h], color=col, lw=0.6, ls=':')
ax.set_ylabel('hit rate'); ax.set_title('Hit rate, first 16 trials'); ax.legend(loc='lower right', fontsize=6.5); ax.set_ylim(0, 1)
panel_label(ax, 'a', dx=-0.08)
ax = axs[0, 1]
m, e = per_sub_curve(early, 'aerr', fn='median')
ax.errorbar(m.index, m, e, color=C['ink'], marker='o', ms=2, lw=1)
ax.axhline(T[T.trial >= 20].groupby('sub').aerr.median().mean(), color=C['grey'], lw=0.6, ls=':')
ax.axhline(90, color=C['grey'], lw=0.6, ls='--'); ax.text(15, 92, 'random guess', fontsize=6.5, ha='right', color=C['ink2'], va='bottom')
ax.set_ylabel('median |paddle − mean| (deg)'); ax.set_title('Tracking error, first 16 trials'); ax.set_ylim(0, 105)
panel_label(ax, 'b', dx=-0.08)
ax = axs[0, 2]
for h, col in ((0, C['lo']), (1, C['hi'])):
    m, e = per_sub_curve(early[early.hi == h], 'large')
    ax.errorbar(m.index, m, e, color=col, marker='o', ms=2, lw=1)
ax.set_ylabel('fraction large'); ax.set_title('Large use, first 16 trials'); ax.set_ylim(0, 1)
panel_label(ax, 'c', dx=-0.08)
for a in axs[0]: a.set_xlabel('trial in block'); a.set_xticks([0, 5, 10, 15])
# bottom row: whole block, 5-trial bins
T['tbin'] = (T.trial // 5) * 5 + 2
for k, (m, yl, tt) in enumerate((('points', 'points per trial', 'Points by regime, whole block'), ('large', 'fraction large', 'Large use, whole block'),
                                 ('aerr', 'mean |paddle − mean| (deg)', 'Tracking error, whole block'))):
    ax = axs[1, k]
    if m in ('large', 'points'):
        for h, col in ((0, C['lo']), (1, C['hi'])):
            mm, e = per_sub_curve(T[T.hi == h], m, by='tbin')
            ax.errorbar(mm.index, mm, e, color=col, marker='o', ms=2, lw=1)
        if m == 'large': ax.set_ylim(0.2, 0.75)
    else:
        mm, e = per_sub_curve(T, m, by='tbin')
        ax.errorbar(mm.index, mm, e, color=C['ink'], marker='o', ms=2, lw=1)
        if m == 'aerr': ax.set_ylim(15, 45)
    ax.axvspan(89.5, 99.5, color=C['light'], alpha=0.5, lw=0)
    ax.set_xlabel('trial in block (5-trial bins)'); ax.set_ylabel(yl); ax.set_title(tt)
    panel_label(ax, 'def'[k], dx=-0.08)
save(fig, f'{FIG}/fig4_within_block')

# ============ Fig 5: participant distributions + variance decomposition ============
VC = pd.read_csv(f'{OUT}/tables/variance_decomposition_both.csv').query("fixed == 'y ~ 1'").set_index('metric')  # same spec as s11
REL = pd.read_csv(f'{OUT}/tables/split_half.csv').set_index('metric')
fig = plt.figure(figsize=(FULL_W, 2.6))
gs = fig.add_gridspec(1, 6, width_ratios=[1, 1, 1, 1, 1, 1.9])
names = [('score', 'score\n(pts/block)', None), ('hit', 'hit\nrate', None), ('large', 'fraction\nlarge', None),
         ('err_rms', 'RMS track.\nerror (deg)', None), ('approp', 'width\nsensitivity', None)]
for k, (m, lab, _) in enumerate(names):
    ax = fig.add_subplot(gs[k])
    v = S[m]
    ax.scatter(jit(30, 0.15), v, s=7, color=C['human'], alpha=0.7, lw=0)
    ax.boxplot(v, positions=[0.45], widths=0.25, showfliers=False, medianprops=dict(color=C['ink'], lw=1),
               boxprops=dict(color=C['grey'], lw=0.6), whiskerprops=dict(color=C['grey'], lw=0.6), capprops=dict(color=C['grey'], lw=0.6))
    ax.set_xlim(-0.35, 0.7); ax.set_xticks([]); ax.set_title(lab, fontsize=7.5)
    ax.text(0.5, -0.06, f'split-half\nr={REL.loc[m, "r_odd_even"]:.2f}', transform=ax.transAxes, ha='center', va='top', fontsize=6.5, color=C['ink2'])
    if k == 0: panel_label(ax, 'a', dx=-0.3)
ax = fig.add_subplot(gs[5])
order = ['score', 'hit', 'large', 'err_rms', 'approp']
lab2 = ['score', 'hit rate', 'frac. large', 'track. err', 'width sens.']
left = np.zeros(5)
for comp, col, lab in (('frac_sub', C['human'], 'participant'), ('frac_seq', C['grey'], 'sequence'), ('frac_resid', C['light'], 'residual')):
    v = VC.loc[order, comp].values
    ax.barh(range(5)[::-1], v, left=left, color=col, height=0.6, label=lab)
    for i in range(5):
        if v[i] > 0.08: ax.text(left[i] + v[i] / 2, 4 - i, f'{v[i]*100:.0f}', ha='center', va='center', fontsize=6.5,
                                color='white' if comp != 'frac_resid' else C['ink'])
    left += v
ax.set_yticks(range(5)[::-1]); ax.set_yticklabels(lab2, fontsize=7); ax.set_xlim(0, 1)
ax.set_xlabel('share of block-level variance'); ax.set_title('Who vs which sequence')
ax.legend(loc='upper center', bbox_to_anchor=(0.45, -0.22), ncol=3, fontsize=6.5, handlelength=1, columnspacing=0.8)
panel_label(ax, 'b', dx=-0.25)
save(fig, f'{FIG}/fig5_participants')

# ============ Fig 6: trade-off plane ============
fig, axs = plt.subplots(1, 2, figsize=(FULL_W, 2.9))
ax = axs[0]
xs = np.linspace(0, 1, 200)
for sc in range(250, 651, 50):
    ppt = (sc - 110) / 100
    h = (ppt + 10) / (20 - 5 * xs)
    ok = h <= 1
    ax.plot(xs[ok], h[ok], color=C['light'], lw=0.7)
    j = np.where(ok)[0][-1] if sc > 520 else 199
    ax.text(xs[j], h[j], f'{sc}', fontsize=6, color=C['grey'], ha='left' if sc <= 520 else 'right', va='bottom')
sca = ax.scatter(S.large_share_hits, S.hit, c=S.score, cmap=SEQ, s=22, edgecolor=C['ink'], lw=0.4, vmin=280, vmax=545, zorder=3)
cb = fig.colorbar(sca, ax=ax, fraction=0.05, pad=0.02); cb.set_label('score per block')
ax.set_xlabel('share of hits made with the large paddle'); ax.set_ylabel('hit rate')
ax.set_title('Hit rate vs width use (iso-score lines)'); ax.set_xlim(-0.02, 1.0); ax.set_ylim(0.55, 1.0)
panel_label(ax, 'a')
ax = axs[1]
sca = ax.scatter(S.err_rms, S.score, c=S.large, cmap=LinearSegmentedColormap.from_list('mag', ['#fbeef3', '#e87ba4', '#8f2f57']), s=22, edgecolor=C['ink'], lw=0.4, vmin=0, vmax=1, zorder=3)
cb = fig.colorbar(sca, ax=ax, fraction=0.05, pad=0.02); cb.set_label('fraction large')
r = stats.pearsonr(S.err_rms, S.score)
b = np.polyfit(S.err_rms, S.score, 1); xx = np.linspace(S.err_rms.min(), S.err_rms.max(), 10)
ax.plot(xx, np.polyval(b, xx), color=C['grey'], lw=0.8)
ax.text(0.97, 0.95, f'r = {r[0]:.2f}', transform=ax.transAxes, ha='right', va='top', fontsize=7)
ax.set_xlabel('RMS tracking error, trials ≥10 (deg)'); ax.set_ylabel('score per block (points)')
ax.set_title('Score tracks how well the mean is tracked')
panel_label(ax, 'b')
save(fig, f'{FIG}/fig6_tradeoff_plane')
print('done')
