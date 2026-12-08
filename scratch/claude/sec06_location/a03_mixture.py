"""Single-trial ratio upd/pe: mixture of no-move / partial / full / overshoot / away."""
from loc_common import *
import warnings; warnings.filterwarnings('ignore')
T, B, kb = PREP = prep()
L = Log('a03_mixture')
d = T.dropna(subset=['upd_c']).copy()
d['r'] = d.upd_c / d.pe
TH = 10
x = d[d.apos > TH].copy()
L(f'trials with |pe|>{TH}: {len(x)} ({len(x)/len(d):.3f} of all)')
def cat(r, mv):
    c = np.select([~mv, r < 0, r < 0.25, r < 0.75, r < 1.25], ['none', 'away', 'tiny', 'partial', 'full'], 'over')
    return c
x['cat'] = cat(x.r.values, x.move.values == 1)
order = ['none', 'away', 'tiny', 'partial', 'full', 'over']
names = dict(none='no move (|u|<1.5°)', away='away (r<0)', tiny='tiny (0–0.25)', partial='partial (0.25–0.75)', full='≈full (0.75–1.25)', over='overshoot (>1.25)')
F = x.groupby('sub').cat.value_counts(normalize=True).unstack().reindex(columns=order).fillna(0)
F['lr'] = x.groupby('sub').apply(lambda g: lr0(g.upd_c, g.pe))
F['kbd'] = kb
F.to_csv(f'{SEC}/tables/mixture_categories_per_subject.csv')
L('category fractions (|pe|>10), mean +- sem over participants, [min,max]:')
for c in order:
    L(f'  {names[c]:24s} {F[c].mean():.3f} +- {sem(F[c]):.3f} [{F[c].min():.3f}, {F[c].max():.3f}]  pooled {np.mean(x.cat==c):.3f}')
for h in [0, 1]:
    Fh = x[x.hi == h].groupby('sub').cat.value_counts(normalize=True).unstack().reindex(columns=order).fillna(0)
    L(f'  regime hi={h}: ' + ', '.join(f'{c} {Fh[c].mean():.3f}' for c in order))
# moved trials only: ratio distribution
mv = x[x.move == 1]
L('moves only, |pe|>10: ratio quantiles', mv.r.quantile([.05, .1, .25, .5, .75, .9, .95]).round(3).to_dict())
for lo_, hi_ in [(10, 20), (20, 40), (40, 180)]:
    s = mv[(mv.apos > lo_) & (mv.apos <= hi_)]
    L(f'  moves, |pe| in ({lo_},{hi_}]: median r {s.r.median():.3f}, IQR [{s.r.quantile(.25):.3f},{s.r.quantile(.75):.3f}], frac in [0.75,1.25] {((s.r>=0.75)&(s.r<1.25)).mean():.3f}')
# per-participant mode of the ratio among moves (|pe|>20) via KDE
from scipy.stats import gaussian_kde
modes = {}
grid = np.linspace(-0.5, 1.8, 461)
for s, g in mv[mv.apos > 20].groupby('sub'):
    r = g.r.clip(-1, 2.5).values
    kd = gaussian_kde(r, bw_method=0.15)(grid); modes[s] = grid[np.argmax(kd)]
modes = pd.Series(modes)
L(f'KDE mode of r among moves (|pe|>20): median {modes.median():.3f} IQR [{modes.quantile(.25):.3f},{modes.quantile(.75):.3f}] range [{modes.min():.3f},{modes.max():.3f}]')
L('n participants with mode in [0.8,1.2]:', ((modes >= .8) & (modes <= 1.2)).sum(), '; in [0.3,0.8):', ((modes >= .3) & (modes < .8)).sum())
F['mode_moves'] = modes
# decomposition LR ~ P(move) * E[r | move]
pm = x.groupby('sub').move.mean()
lr_m = mv.groupby('sub').apply(lambda g: lr0(g.upd_c, g.pe))
L('(|pe|>10): P(move) mean', pm.mean().round(3), '; LR (OLS) given move', lr_m.mean().round(3), '; LR (OLS) all', F.lr.mean().round(3))
L('spearman across participants: LR vs P(move)', stats.spearmanr(F.lr, pm), '\n   LR vs LR|move', stats.spearmanr(F.lr, lr_m))
L('  sd across participants: P(move)', pm.std().round(3), ' LR|move', lr_m.std().round(3))
# snapping onto the beam: |betloc[t+1]-obs[t]| < 3 deg
x['dist_to_beam'] = np.abs(x.pe - x.upd_c)
L('fraction of trials (|pe|>10) where next paddle centre is within 3 deg of the last beam:', (x.dist_to_beam < 3).mean().round(3),
  ' per-subj range', x.groupby('sub').dist_to_beam.apply(lambda v: (v < 3).mean()).agg(['min', 'max']).round(3).values)
# bimodality index per participant: fraction of moves with r in [0.75,1.25] vs fraction in (0.25,0.75)
bm = mv.groupby('sub').r.apply(lambda v: ((v >= .75) & (v < 1.25)).mean() / max(((v >= .25) & (v < .75)).mean(), 1e-9))
L('per-subj ratio (#full / #partial) among moves:', bm.describe().round(2).to_dict())
# does r (moves) vary with |pe|? tie to LR rising with |pe|.
# away moves: where are they? relation to large |pe| ?
aw = x[x.cat == 'away']
L('away moves: median |pe|', aw.apos.median().round(1), 'vs all', x.apos.median().round(1), '; median |upd|', aw.upd_c.abs().median().round(1),
  '; frac with |pe|>90:', (aw.apos > 90).mean().round(3))
# Are away moves "corrections back" toward previous position? corr of upd with -prev upd
d = d.sort_values(['sub', 'block', 'trial']); d['prev_upd'] = d.groupby(['sub', 'block']).upd_c.shift()
xa = d.loc[aw.index]
L('away moves: fraction whose direction is opposite the previous update (undo):', (np.sign(xa.upd_c) == -np.sign(xa.prev_upd)).mean().round(3),
  'vs all moves:', (np.sign(d[d.move == 1].upd_c) == -np.sign(d[d.move == 1].prev_upd)).mean().round(3))
F.to_csv(f'{SEC}/tables/mixture_categories_per_subject.csv')

# ---------- FIGURE 4: pooled histogram by regime + per-participant category stack
fig, ax = plt.subplots(1, 2, figsize=(FULL_W, 2.6), gridspec_kw=dict(width_ratios=[1, 1.35]))
bins = np.arange(-0.5, 1.81, 0.05)
for h, col, lab in [(0, C['lo'], 'low var.'), (1, C['hi'], 'high var.')]:
    r = x[x.hi == h].r.clip(-0.499, 1.799)
    ax[0].hist(r, bins=bins, density=True, histtype='step', color=col, lw=1.2, label=lab)
for k, ls in [(0.75, '-'), (0.39, '-')]:
    pass
ax[0].axvline(F.lr.mean(), color=C['ink'], lw=0.8, ls='--')
ax[0].text(F.lr.mean() + 0.03, 3.0, f'mean OLS\nlearning rate\n{F.lr.mean():.2f}', fontsize=6.5, va='top')
ax[0].set_ylim(0, 5.6); ax[0].set_xlim(-0.5, 1.8)
ax[0].set_xlabel('single-trial ratio update/pe  (|pe| > 10°)'); ax[0].set_ylabel('density')
ax[0].set_title('Single-trial learning rate (pooled)'); ax[0].legend(loc='upper right'); panel_label(ax[0], 'a')
ax[0].text(0.08, 4.9, 'no move', fontsize=6.5, va='center')
o = F.sort_values('lr').index
catcol = dict(none=C['light'], away=C['bad'], tiny='#cde2fb', partial='#86b6ef', full='#1c5cab', over=C['alt'])
bottom = np.zeros(30)
for c in order:
    ax[1].bar(np.arange(30), F.loc[o, c], bottom=bottom, color=catcol[c], width=0.85, label=names[c])
    bottom += F.loc[o, c].values
ax[1].plot(np.arange(30), F.loc[o, 'lr'], color=C['ink'], marker='o', ms=2, lw=0.8, label='learning rate (OLS)')
ax[1].set_xticks([]); ax[1].set_xlabel('participant (sorted by learning rate)'); ax[1].set_ylabel('fraction of trials with |pe| > 10°')
ax[1].set_ylim(0, 1); ax[1].set_xlim(-0.6, 29.6); ax[1].grid(False)
ax[1].set_title('What single updates look like, per participant')
ax[1].legend(loc='upper left', bbox_to_anchor=(1.0, 1.0), fontsize=6.2)
panel_label(ax[1], 'b')
save(fig, f'{SEC}/figs/f4_ratio_mixture')

# ---------- FIGURE 5: small multiples, all 30 participants
fig, axs = plt.subplots(5, 6, figsize=(FULL_W, 6.0), sharex=True)
for i, s in enumerate(o):
    a = axs.flat[i]; g = x[x['sub'] == s]
    for h, col in [(0, C['lo']), (1, C['hi'])]:
        a.hist(g[g.hi == h].r.clip(-0.499, 1.799), bins=np.arange(-0.5, 1.81, 0.1), histtype='step', color=col, lw=0.9, density=True)
    a.axvline(F.lr[s], color=C['ink'], lw=0.7, ls='--')
    a.set_title(f"P{s:02d} {'kbd' if kb[s] else 'mouse'} LR {F.lr[s]:.2f}", fontsize=6.3, fontweight='normal')
    a.set_yticks([]); a.tick_params(labelsize=6)
    a.set_xticks([0, 1]); a.set_xlim(-0.5, 1.8)
    a.set_ylim(0, a.get_ylim()[1])
for a in axs[-1]: a.set_xlabel('update/pe', fontsize=6.5)
fig.suptitle('Single-trial ratio update/pe (|pe|>10°) per participant, sorted by OLS learning rate (dashed); blue = low, orange = high variance', fontsize=7, fontweight='normal')
save(fig, f'{SEC}/figs/f5_ratio_per_participant')
