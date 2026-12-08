"""Same-sequence vs different-sequence agreement (location, stimulus-locked correlations, width)."""
from core import *

ds = np.load(f'{HERE}/tables/absdiff_same.npy'); dd = np.load(f'{HERE}/tables/absdiff_diff.npy')
PS = pd.read_csv(f'{HERE}/tables/pair_same_per_sub.csv', index_col=0)
PD = pd.read_csv(f'{HERE}/tables/pair_diff_per_sub.csv', index_col=0)
RN = pd.read_csv(f'{HERE}/tables/width_regime_null_per_sub.csv', index_col=0)
rng = np.random.default_rng(0)

fig, axs = plt.subplots(1, 3, figsize=(FULL_W, 2.5), gridspec_kw=dict(width_ratios=[1.2, 1.1, 1.3]))
ax = axs[0]
bins = np.arange(0, 181, 5)
ax.hist(ds, bins, density=True, histtype='step', color=C['human'], lw=1.3, label='same sequence')
ax.hist(dd, bins, density=True, histtype='step', color=C['grey'], lw=1.3, label='different sequences')
ax.axvline(np.median(ds), color=C['human'], lw=0.8, ls=':')
ax.text(np.median(ds) + 3, ax.get_ylim()[1] * 0.85, f'median {np.median(ds):.0f}°', fontsize=6.5)
ax.set_xlabel('|paddle A − paddle B| on same trial (deg)'); ax.set_ylabel('density (pooled trials)')
ax.set_title('Distance between 2 paddles'); ax.legend(loc='upper right', bbox_to_anchor=(1, 0.8)); ax.set_xlim(0, 180)
panel_label(ax, 'a')

ax = axs[1]
labs = [('r_err', 'tracking\nerror'), ('r_upd', 'update'), ('r_pe', 'prediction\nerror')]
for k, (c, nm) in enumerate(labs):
    for off, df, col in [(-0.17, PS, C['human']), (0.17, PD, C['grey'])]:
        y = df[c].to_numpy()
        ax.scatter(k + off + rng.uniform(-0.06, 0.06, len(y)), y, s=6, color=col, alpha=0.6, lw=0, rasterized=True)
        ax.errorbar(k + off, y.mean(), yerr=1.96 * sem(y), fmt='o', ms=4, color=col, mfc='white', lw=1.1, zorder=4)
ax.set_xticks(range(3)); ax.set_xticklabels([n for _, n in labs])
ax.axhline(0, color=C['grey'], lw=0.6)
ax.set_ylabel('trial-by-trial correlation r'); ax.set_title('Stimulus-locked correlation')
ax.scatter([], [], color=C['human'], s=8, label='same seq.'); ax.scatter([], [], color=C['grey'], s=8, label='different seq.')
ax.legend(loc='upper left', fontsize=6.5); ax.set_ylim(-0.15, 1.0)
panel_label(ax, 'b')

ax = axs[2]
items = [(PS.w_agree, 'same\nseq.', C['human']), (PD.w_agree, 'diff.\nseq.', C['grey']),
         (PS.w_agree_null, 'null:\nbase rate', C['light']), (RN.regime_null, 'null:\nregime', '#77766f'),
         (PS.w_agree_hi, 'own vs\nregime', '#3d3c39')]
for k, (y, nm, col) in enumerate(items):
    y = np.asarray(y)
    ax.scatter(k + rng.uniform(-0.12, 0.12, len(y)), y, s=6, color=col if col != C['light'] else C['grey'], alpha=0.6, lw=0, rasterized=True)
    ax.errorbar(k, y.mean(), yerr=1.96 * sem(y), fmt='o', ms=4, color=C['ink'], mfc='white', lw=1.1, zorder=4)
ax.axhline(0.5, color=C['grey'], lw=0.6, ls=':')
ax.set_xticks(range(len(items))); ax.set_xticklabels([n for _, n, _ in items], fontsize=6.2)
ax.set_ylabel('fraction of trials agreeing'); ax.set_title('Width agreement')
panel_label(ax, 'c')
save(fig, f'{HERE}/figs/pairwise_agreement')
