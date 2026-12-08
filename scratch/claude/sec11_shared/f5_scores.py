"""Sequence difficulty, variance shares, wisdom of the crowd and sequence luck."""
from core import *
from scipy import stats

VS = pd.read_csv(f'{HERE}/tables/score_variance_shares.csv').iloc[0]
TD = pd.read_csv(f'{HERE}/tables/trial_variance_decomposition.csv').set_index('var')
SPp = pd.read_csv(f'{HERE}/tables/sequence_properties.csv')
WC = pd.read_csv(f'{HERE}/tables/wisdom_of_crowd_by_seq.csv')
LU = pd.read_csv(f'{HERE}/tables/sequence_luck_per_sub.csv')

fig, axs = plt.subplots(2, 2, figsize=(FULL_W, 4.9))
ax = axs[0, 0]
rows = [('block score', [VS.participant, 0, VS.sequence, VS.residual])]
for v, nm in [('large', 'width (trial)'), ('upd_c', 'update (trial)'), ('err_mean', 'tracking err. (trial)')]:
    d = TD.loc[v]
    rows.append((nm, [d.participant, d.block_within_participant, d.within_stim_locked + d.block_mean_shared_by_seq * 0, d.within_idiosyncratic]))
cols = [('#2b2a28', 'participant'), ('#b4b3ae', 'block within participant'), ('#6f6e6a', 'sequence / stimulus-locked'), ('#dcdbd6', 'residual / idiosyncratic')]
for r, (nm, sh) in enumerate(rows):
    left = 0
    for v, (col, lab) in zip(sh, cols):
        ax.barh(r, v, left=left, color=col, height=0.6, label=lab if (r == 1) else None)
        if v > 0.07: ax.text(left + v / 2, r, f'{100 * v:.0f}%', ha='center', va='center', fontsize=6.3, color='white' if col in ('#2b2a28', '#6f6e6a') else C['ink'])
        left += v
ax.set_yticks(range(len(rows))); ax.set_yticklabels([n for n, _ in rows]); ax.invert_yaxis()
ax.set_xlim(0, 1); ax.set_xlabel('share of variance'); ax.grid(False)
h, l = ax.get_legend_handles_labels()
ax.legend(h, l, ncol=2, loc='upper center', bbox_to_anchor=(0.45, -0.2), fontsize=6.2)
ax.set_title('Who or what explains the variance')
panel_label(ax, 'a')

ax = axs[0, 1]
sc = ax.scatter(SPp.rms_noise, SPp.seq_eff_fe, c=SPp.frac_hi, cmap=SEQ, s=12 + 3 * SPp.n_viewers, edgecolor=C['ink2'], lw=0.3, vmin=0.15, vmax=0.75)
r, p = stats.pearsonr(SPp.rms_noise, SPp.seq_eff_fe)
b = np.polyfit(SPp.rms_noise, SPp.seq_eff_fe, 1); xx = np.linspace(SPp.rms_noise.min(), SPp.rms_noise.max(), 10)
ax.plot(xx, np.polyval(b, xx), color=C['ink'], lw=0.8)
ax.text(0.97, 0.95, f'r = {r:.2f}', transform=ax.transAxes, ha='right', va='top', fontsize=7)
cb = fig.colorbar(sc, ax=ax, shrink=0.8, pad=0.01); cb.set_label('fraction high-variance trials', fontsize=6.5); cb.ax.tick_params(labelsize=6)
ax.set_xlabel('realised RMS beam noise |obs − mean| (deg)'); ax.set_ylabel('sequence effect on score (points)')
ax.set_title('Sequence difficulty (100 sequences)')
panel_label(ax, 'b')

ax = axs[1, 0]
WCs = WC.sort_values('indiv_mean').reset_index(drop=True)
for k, row in WCs.iterrows():
    bl = BY_SEQ[int(row.seq)]
    ax.scatter(np.full(len(bl), k), SCORE[bl], s=3, color=C['light'], lw=0, rasterized=True)
ax.plot(WCs.index, WCs.indiv_mean, color=C['grey'], lw=1.2, ls='--', label='individuals: mean')
ax.plot(WCs.index, WCs.crowd, 'o', ms=2.5, color=C['ink'], label='crowd paddle')
ax.scatter([], [], s=4, color=C['light'], label='individuals: blocks')
ax.set_xlabel('sequence (sorted by mean individual score; ≥3 viewers)'); ax.set_ylabel('block score (points)')
ax.set_title(f'Crowd beats {100 * WC.frac_beaten.mean():.0f}% of individuals'); ax.legend(loc='lower right', fontsize=6.2)
panel_label(ax, 'c')

ax = axs[1, 1]
for _, r_ in LU.iterrows():
    col = C['bad'] if r_.seq_luck_blup < -15 else (C['good'] if r_.seq_luck_blup > 10 else C['grey'])
    ax.plot([0, 1], [r_.raw_mean, r_.adj_mean_blup], color=col, lw=0.8, marker='o', ms=2.5)
ax.set_xticks([0, 1]); ax.set_xticklabels(['raw mean score', 'sequence-adjusted']); ax.set_xlim(-0.25, 1.25)
ax.set_ylabel('mean block score (points)')
rho = stats.spearmanr(LU.raw_mean, LU.adj_mean_blup)[0]
ax.set_title(f'Luck of the draw (SD {LU.seq_luck_blup.std():.0f} pts/block, rank ρ = {rho:.2f})')
ax.plot([], [], color=C['bad'], label='drew hard sequences (< −15)'); ax.plot([], [], color=C['good'], label='drew easy sequences (> +10)')
ax.legend(loc='upper center', ncol=1, fontsize=6.2); ax.set_ylim(270, 610)
panel_label(ax, 'd')
save(fig, f'{HERE}/figs/sequence_difficulty_crowd_luck')
