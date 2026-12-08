"""Tracking quality vs simple reference rules; lag behind the generative mean."""
from loc_common import *
import warnings; warnings.filterwarnings('ignore')
T, B, kb = prep()
L = Log('a05_tracking')
T = T.sort_values(['sub', 'block', 'trial']).reset_index(drop=True)
T0 = 5   # ignore the first 5 trials of each block (initial paddle placement)

def simulate(alpha_lo, alpha_hi):
    P = np.empty(len(T)); o = T.obs.values; h = T.hi.values
    for (s, b), idx in T.groupby(['sub', 'block']).indices.items():
        p = T.betloc.values[idx[0]]
        for k, i in enumerate(idx):
            P[i] = p
            a = alpha_hi if h[i] else alpha_lo
            p = (p + a*cdiff(o[i], p)) % 360
    return P
def rms(x): return np.sqrt(np.mean(np.asarray(x)**2))
m = T.trial >= T0
H = pd.DataFrame({'human': T[m].groupby(['sub', 'hi']).err_mean.apply(rms)}).unstack()
H.columns = ['lo', 'hi']
L('human RMS tracking error (trials>=5) low: %.2f +- %.2f [%.1f, %.1f]; high: %.2f +- %.2f [%.1f, %.1f]' % (
  H.lo.mean(), sem(H.lo), H.lo.min(), H.lo.max(), H.hi.mean(), sem(H.hi), H.hi.min(), H.hi.max()))
L('human mean |err_mean| low %.2f high %.2f' % (T[m & (T.hi == 0)].groupby('sub').err_mean.apply(lambda x: x.abs().mean()).mean(),
                                                T[m & (T.hi == 1)].groupby('sub').err_mean.apply(lambda x: x.abs().mean()).mean()))
refs = {'last beam (α=1)': (1, 1), 'delta α=0.55': (0.55, 0.55), 'Kalman gains 0.75/0.39 (regime known)': (0.75, 0.39)}
# best fixed alpha (grid) for each regime separately, pooled over all sequences
grid = np.round(np.arange(0.2, 1.001, 0.05), 2)
gr = {}
for a in grid:
    e = cdiff(simulate(a, a), T.hmean)
    gr[a] = [rms(e[m & (T.hi == 0)]), rms(e[m & (T.hi == 1)])]
G = pd.DataFrame(gr, index=['lo', 'hi']).T
L('fixed-alpha grid RMS (pooled):\n', G.round(2).T.to_string())
best_lo, best_hi = G.lo.idxmin(), G.hi.idxmin()
L(f'best fixed alpha: low {best_lo} (RMS {G.lo.min():.2f}), high {best_hi} (RMS {G.hi.min():.2f})')
refs[f'best fixed α per regime ({best_lo}/{best_hi})'] = (best_lo, best_hi)
R = {}
for lab, (al, ah) in refs.items():
    e = cdiff(simulate(al, ah), T.hmean)
    T['_e'] = e
    r = T[m].groupby(['sub', 'hi'])._e.apply(rms).unstack(); R[lab] = r
    L(f'  ref {lab:45s} low {r[0].mean():.2f}  high {r[1].mean():.2f}')
L('human minus delta-0.55 RMS (same sequences): low %.2f +- %.2f, high %.2f +- %.2f' % (
  (H.lo - R['delta α=0.55'][0]).mean(), sem(H.lo - R['delta α=0.55'][0]), (H.hi - R['delta α=0.55'][1]).mean(), sem(H.hi - R['delta α=0.55'][1])))
# individual LR vs RMS error
E = pd.read_csv(f'{SEC}/tables/lr_estimators_per_subject.csv', index_col=0)
L('spearman(subject LR ols0, RMS err low/high):', stats.spearmanr(E.ols0, H.lo).statistic.round(3), stats.spearmanr(E.ols0, H.hi).statistic.round(3))
Mv = pd.read_csv(f'{SEC}/tables/moves_per_subject.csv').set_index('sub')
L('spearman(no-move fraction, RMS err low/high):', stats.spearmanr(Mv.lt15, H.lo).statistic.round(3), stats.spearmanr(Mv.lt15, H.hi).statistic.round(3))
H.to_csv(f'{SEC}/tables/tracking_rms_per_subject.csv')

# ---- lag: regress err_mean[t] on generative steps d_hmean[t-k], k=0..6 (per subject); compare with delta 0.55 and Kalman
KL = 7
def lagreg(err):
    T['_err'] = err
    for k in range(KL): T[f'dh{k}'] = T.groupby(['sub', 'block']).d_hmean.shift(k)
    cols = [f'dh{k}' for k in range(KL)]
    dd = T[m].dropna(subset=cols)
    W = np.array([np.linalg.lstsq(np.c_[np.ones(len(g)), g[cols].values], g._err.values, rcond=None)[0][1:] for s, g in dd.groupby('sub')])
    return W
Wh = lagreg(T.err_mean.values)
Wd = lagreg(cdiff(simulate(0.55, 0.55), T.hmean))
Wk = lagreg(cdiff(simulate(0.75, 0.39), T.hmean))
L('coef of err_mean[t] on d_hmean[t-k], k=0..6 (human mean): ', np.round(Wh.mean(0), 3), ' sem', np.round(sem(Wh), 3))
L('   delta 0.55: ', np.round(Wd.mean(0), 3), '  Kalman 0.75/0.39:', np.round(Wk.mean(0), 3))
# effective lag in trials: sum_k (-coef_k) over k>=1 approximates mean lag ( for delta: (1-a)/a )
L('sum of -coef over k=1..6: human %.3f, delta0.55 %.3f, Kalman %.3f; theory (1-a)/a for a=0.55: %.3f' % (
  -Wh[:, 1:].sum(1).mean(), -Wd[:, 1:].sum(1).mean(), -Wk[:, 1:].sum(1).mean(), 0.45/0.55))
# signed error relative to recent drift direction
T['drift3'] = sum(T.groupby(['sub', 'block']).d_hmean.shift(k) for k in range(3))
dd = T[m].dropna(subset=['drift3'])
dd = dd[dd.drift3 != 0]
sb = dd.assign(se=dd.err_mean*np.sign(dd.drift3)).groupby('sub').se.mean()
L('mean err_mean signed by direction of last-3 mean steps (neg = lagging): %.2f +- %.2f deg (n<0: %d/30)' % (sb.mean(), sem(sb), (sb < 0).sum()))
for lab, a1, a2 in [('delta0.55', .55, .55), ('Kalman', .75, .39)]:
    e = cdiff(simulate(a1, a2), T.hmean); T['_e'] = e
    dd2 = T[m].dropna(subset=['drift3']); dd2 = dd2[dd2.drift3 != 0]
    L(f'   reference {lab}: %.2f' % (dd2._e*np.sign(dd2.drift3)).groupby(dd2['sub']).mean().mean())
# overall mean err (constant bias) and circular wrap check
L('mean signed err_mean per subject: mean %.2f, range [%.2f, %.2f]' % tuple([T[m].groupby('sub').err_mean.mean().agg(f) for f in ['mean', 'min', 'max']]))
# cross-correlation of paddle increments with mean increments at lags
T['dp'] = T.groupby(['sub', 'block']).upd_c.shift(1)   # betloc[t]-betloc[t-1]
xc = {}
for k in range(-2, 7):
    T['_dh'] = T.groupby(['sub', 'block']).d_hmean.shift(k)
    dd = T[m].dropna(subset=['dp', '_dh'])
    xc[k] = dd.groupby('sub').apply(lambda g: np.corrcoef(g.dp, g._dh)[0, 1])
X = pd.DataFrame(xc)
L('corr(paddle increment into t, mean increment into t-k) human mean by k:', X.mean().round(3).to_dict())

# ---------- FIGURE 7
fig, ax = plt.subplots(1, 2, figsize=(FULL_W, 2.4), gridspec_kw=dict(width_ratios=[1, 1.2]))
for s in H.index: ax[0].plot([0, 1], [H.lo[s], H.hi[s]], color=C['grey'], lw=0.5, alpha=0.6)
ax[0].scatter(np.zeros(30), H.lo, s=7, color=C['lo'], zorder=3); ax[0].scatter(np.ones(30), H.hi, s=7, color=C['hi'], zorder=3)
mk = {'last beam (α=1)': ('x', C['ink2']), 'delta α=0.55': ('v', C['alt']), 'Kalman gains 0.75/0.39 (regime known)': ('*', C['ideal'])}
for lab, (mkr, col) in mk.items():
    ax[0].scatter([-0.25, 1.25], [R[lab][0].mean(), R[lab][1].mean()], marker=mkr, s=28 if mkr == '*' else 16, color=col, zorder=4, label=lab)
ax[0].set_xticks([0, 1]); ax[0].set_xticklabels(['low var.', 'high var.']); ax[0].set_xlim(-0.5, 1.6)
ax[0].set_ylabel('RMS paddle − mean (deg)'); ax[0].set_title('Tracking error per participant'); ax[0].legend(fontsize=6, loc='upper left')
panel_label(ax[0], 'a')
ks = np.arange(KL)
for W, col, lab, ls in [(Wh, C['human'], 'participants', '-'), (Wd, C['alt'], 'delta α=0.55', '--'), (Wk, C['ideal'], 'Kalman 0.75/0.39', ':')]:
    ax[1].errorbar(ks, W.mean(0), sem(W) if W is Wh else None, color=col, ls=ls, marker='o' if W is Wh else None, ms=3, lw=1.2, capsize=0, label=lab)
ax[1].axhline(0, color=C['grey'], lw=0.6)
ax[1].set_xlabel('k (generative step into trial t−k)'); ax[1].set_ylabel('effect on paddle − mean at t (deg/deg)')
ax[1].set_title('How far behind the mean is the paddle?'); ax[1].legend(fontsize=6.5, loc='lower right')
panel_label(ax[1], 'b')
save(fig, f'{SEC}/figs/f7_tracking')
