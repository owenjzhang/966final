"""Noise ceilings: how well the consensus of k other participants predicts a held-out participant."""
from core import *

S = pd.read_csv(f'{HERE}/tables/consensus_by_k.csv')
EXT = pd.read_csv(f'{HERE}/tables/consensus_extrapolation.csv')
R = pd.read_csv(f'{HERE}/tables/style_vs_noise_per_sub.csv')
M = pd.read_csv(f'{HERE}/tables/consensus_by_k_raw.csv')
r1 = M[M.k == 1].groupby('sub')[['r_upd', 'r_err']].mean().mean()
fx = S[S.set == 'nseq>=7']; al = S[(S.set == 'all') & (S.nsub >= 25)]
kk = np.linspace(1, 30, 200)
rng = np.random.default_rng(0)

fig, axs = plt.subplots(2, 2, figsize=(FULL_W, 4.8))
ax = axs[0, 0]
e = EXT[(EXT.set == 'nseq>=7') & (EXT.metric == 'mse_loc')].iloc[0]
ax.errorbar(fx.k, fx.rmse_loc, yerr=fx.rmse_loc_sem, fmt='o-', color=C['human'], ms=3.5, lw=1, label='sequences seen by ≥7 people')
ax.plot(al.k, al.rmse_loc, 's', color=C['grey'], ms=3, mfc='white', label='all sequences')
ax.plot(kk, np.sqrt(e.a_inf + e.b / kk), color=C['ink2'], lw=1, ls='--', label='fit √(a + b/k)')
ax.axhline(np.sqrt(e.a_inf), color=C['ink2'], lw=0.7, ls=':')
ax.text(1.0, np.sqrt(e.a_inf) - 0.4, f'extrapolated limit: {np.sqrt(e.a_inf):.1f}°', ha='left', va='top', fontsize=6.5, color=C['ink2'])
rms_err = np.sqrt(np.mean(E[:, 1:] ** 2))
_io = pd.read_csv(f'{HERE}/tables/io_like_for_like.csv').iloc[0].rmse_loc
ax.plot([20], [_io], 'D', color=C['ideal'], ms=4.5, mec=C['ink'], mew=0.5)
ax.text(20, _io + 0.6, f'ideal observer {_io:.1f}°', fontsize=6, color=C['ideal'], ha='center', va='bottom')
ax.axhline(rms_err, color=C['hmean'], lw=0.7)
ax.text(29, rms_err + 0.3, f'RMS distance to generative mean: {rms_err:.1f}°', ha='right', va='bottom', fontsize=6.5, color=C['hmean'])
ax.set_xscale('log'); ax.set_xticks([1, 2, 3, 5, 10, 20, 30]); ax.set_xticklabels([1, 2, 3, 5, 10, 20, 30])
ax.set_xlabel('k = others in consensus'); ax.set_ylabel('RMSE of paddle location (deg)')
ax.set_title('Location: consensus of others vs held-out person'); ax.legend(loc='upper right', bbox_to_anchor=(1, 0.6), fontsize=6.3)
ax.set_ylim(15, 36)
panel_label(ax, 'a')

ax = axs[0, 1]
LFL = pd.read_csv(f'{HERE}/tables/io_like_for_like.csv').iloc[0]
Mf = M[M.nseq >= 7]
r1f = Mf[Mf.k == 1].groupby('sub')[['r_upd', 'r_err']].mean().mean()
c2 = Mf[Mf.k <= 6].groupby(['k', 'i']).mean(numeric_only=True).groupby(['k', 'sub']).mean(numeric_only=True)
c2 = c2.assign(c_upd=c2.r_upd ** 2, c_err=c2.r_err ** 2).groupby('k')[['c_upd', 'c_err']].mean()
for col, rr, cc, nm, c, ioR2, ext in [('R2_upd', r1f.r_upd, 'c_upd', 'update', C['human'], LFL.R2_upd, 'mse_upd'),
                                    ('R2_err', r1f.r_err, 'c_err', 'tracking error', C['grey'], LFL.R2_err, 'mse_err')]:
    ax.errorbar(fx.k, fx[col], yerr=fx[col + '_sem'], fmt='o', color=c, ms=3.5, lw=1)
    ax.plot(c2.index, c2[cc], 'o', color=c, mfc='white', ms=3.5)
    sb = rr * kk * rr / (1 + (kk - 1) * rr)
    ax.plot(kk, sb, color=c, lw=1, ls='--')
    ax.axhline(rr, color=c, lw=0.7, ls=':')
    lim = EXT[(EXT.set == 'nseq>=7') & (EXT.metric == ext)].iloc[0].R2_inf
    ax.plot([8, 30], [lim, lim], color=c, lw=0.9, ls='-.')
    ax.text(1.01, rr, f'{rr:.2f}', fontsize=6, color=c, va='center', ha='left', transform=ax.get_yaxis_transform(), clip_on=False)
    ax.text(1.01, lim, f'{lim:.2f}', fontsize=6, color=c, va='center', ha='left', transform=ax.get_yaxis_transform(), clip_on=False)
    ax.plot([20], [ioR2], 'D', color=C['ideal'], ms=4.5, mec=c, mew=0.8)
ax.text(20, LFL.R2_upd - 0.05, 'ideal\nobserver', fontsize=6, color=C['ideal'], ha='center', va='top')
ax.plot([], [], color=C['grey'], ls=':', lw=0.9, label='rescaled ceiling (pairwise r)')
ax.plot([], [], color=C['grey'], ls='-.', lw=0.9, label='unscaled limit (a+b/k)')
ax.plot([], [], color=C['human'], lw=2, label='update'); ax.plot([], [], color=C['grey'], lw=2, label='tracking error')
ax.errorbar([], [], fmt='o', color=C['grey'], ms=3.5, label='unscaled R² (filled)')
ax.plot([], [], 'o', color=C['grey'], mfc='white', ms=3.5, label='corr² (open)')
ax.plot([], [], color=C['grey'], ls='--', lw=1, label='Spearman–Brown')
ax.set_xscale('log'); ax.set_xticks([1, 2, 3, 5, 10, 20, 30]); ax.set_xticklabels([1, 2, 3, 5, 10, 20, 30])
ax.set_xlabel('k = others in consensus'); ax.set_ylabel('variance explained')
ax.set_ylim(-0.62, 0.72); ax.axhline(0, color=C['grey'], lw=0.6)
ax.set_title('Updates and tracking errors'); ax.legend(loc='lower right', fontsize=5.8, ncol=2, columnspacing=0.8, handlelength=1.6)
panel_label(ax, 'b')

ax = axs[1, 0]
ax.errorbar(fx.k, fx.acc, yerr=fx.acc_sem, fmt='o-', color=C['human'], ms=3.5, lw=1, label='majority width of k others')
levels = [('w_base_acc', 'own base rate (from other blocks)', '#a9a8a2'), ('w_base_regime_acc', '', '#77766f'),
          ('w_base_cons_acc', 'own base rate + true regime, or + consensus', '#77766f'), ('w_base_cons_prev_acc', 'own base rate + consensus + own previous width', '#3d3c39')]
for c, nm, col in levels:
    ax.axhline(R[c].mean(), color=col, lw=1, ls='--')
    if nm: ax.text(0.6, R[c].mean() + (0.004 if c != 'w_base_acc' else -0.006), f'{nm}: {R[c].mean():.2f}', fontsize=6.2, color=col,
                   va='bottom' if c != 'w_base_acc' else 'top', ha='left')
ax.axhline(0.5, color=C['grey'], lw=0.6, ls=':')
ax.set_xlabel('k = others in consensus'); ax.set_ylabel('accuracy predicting large/small')
ax.set_ylim(0.45, 0.95); ax.set_xlim(0.5, 6.5)
ax.set_title('Width: consensus vs personal style'); ax.legend(loc='lower left', fontsize=6.3, bbox_to_anchor=(0, 0.2))
panel_label(ax, 'c')

ax = axs[1, 1]
items = [('upd_cons_raw', 'crowd update\n(raw)'), ('upd_cons_scaled', 'crowd update\n× own gain'),
         ('upd_target_scaled', 'gain × (crowd\nnext − own now)'), ('upd_own_delta', 'own delta rule\nlr × own PE')]
for k, (c, nm) in enumerate(items):
    y = R[c].to_numpy()
    ax.scatter(k + rng.uniform(-0.12, 0.12, len(y)), y, s=6, color=C['human'] if k < 2 else C['grey'], alpha=0.6, lw=0, rasterized=True)
    ax.errorbar(k, y.mean(), yerr=1.96 * sem(y), fmt='o', ms=4, color=C['ink'], mfc='white', lw=1.1, zorder=4)
ax.axhline(r1.r_upd, color=C['human'], lw=0.7, ls=':'); ax.text(-0.4, r1.r_upd + 0.01, 'rescaled stimulus-only ceiling', fontsize=6.2, ha='left', va='bottom')
ax.set_xticks(range(len(items))); ax.set_xticklabels([n for _, n in items], fontsize=6.2)
ax.set_ylabel('cross-validated R² of upd_c'); ax.set_title('Updates: stimulus-only vs own-state predictors')
ax.axvline(1.5, color=C['light'], lw=0.8)
ax.text(0.5, 0.86, 'stimulus only', ha='center', fontsize=6.5, transform=ax.get_xaxis_transform())
ax.text(2.5, 0.86, 'uses own paddle', ha='center', fontsize=6.5, transform=ax.get_xaxis_transform(), color=C['ink2'])
ax.set_ylim(-0.25, 0.95)
panel_label(ax, 'd')
save(fig, f'{HERE}/figs/noise_ceiling')
