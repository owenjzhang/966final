"""No-move trials, P(move) vs |pe|, size of non-zero updates."""
from loc_common import *
from scipy.optimize import minimize
import warnings; warnings.filterwarnings('ignore')
T, B, kb = prep()
L = Log('a01_moves')
d = T.dropna(subset=['upd_c']).copy()
L('trials with an update defined:', len(d))

# ---- per participant no-move fractions
g = d.groupby('sub')
P = pd.DataFrame(dict(kbd=kb, zero=g.zero.mean(), lt05=g.upd_c.apply(lambda x: (x.abs() < 0.5).mean()),
                      lt15=g.upd_c.apply(lambda x: (x.abs() < 1.5).mean())))
for c in ['zero', 'lt05', 'lt15']:
    x = P[c]
    L(f'{c}: mean {x.mean():.3f} +- {sem(x):.3f}, median {x.median():.3f} IQR [{x.quantile(.25):.3f},{x.quantile(.75):.3f}] range [{x.min():.3f},{x.max():.3f}]')
    L(f'   kbd (n={kb.sum()}) mean {x[kb].mean():.3f}, mouse (n={(~kb).sum()}) mean {x[~kb].mean():.3f}; MWU p={stats.mannwhitneyu(x[kb], x[~kb]).pvalue:.3g}')
L('pooled exact-zero fraction', d.zero.mean().round(4), 'pooled <1.5', (d.upd_c.abs() < 1.5).mean().round(4))
# mouse jitter: fraction of mouse updates 0<|u|<1.5
m = d[~d.kbd]
L('mouse users: fraction of trials 0<|upd|<1.5 =', ((m.upd_c.abs() > 1e-6) & (m.upd_c.abs() < 1.5)).mean().round(4))
k = d[d.kbd]
L('kbd users: fraction of updates not multiple of 1.5 =', (np.abs(k.upd_c/1.5 - np.round(k.upd_c/1.5)) > 1e-3).mean().round(4))

# ---- by regime, by outcome
for var, lab in [('hi', 'regime(hi=1)'), ('hit', 'outcome(hit=1)'), ('large', 'width(large=1)')]:
    a = d[d[var] == 1].groupby('sub').move.mean(); b = d[d[var] == 0].groupby('sub').move.mean()
    L(f'P(move) by {lab}: ', fmt(paired(a, b)))
# matched |pe|: P(move) by regime within |pe| bins, and hit vs miss within 30-60 (large-hit vs small-miss)
bins = [0, 5, 10, 15, 20, 30, 45, 60, 90, 180]
d['b'] = pd.cut(d.apos, bins)
tab = d.groupby(['b', 'hi'], observed=True).move.mean().unstack()
L('pooled P(move) by |pe| bin x regime\n', tab.round(3))
per = d.groupby(['sub', 'b', 'hi'], observed=True).move.mean().unstack()
diffs = (per[1] - per[0]).groupby(level='b', observed=True)
L('per-subject P(move) hi - lo, by |pe| bin: mean, sem, n\n', pd.DataFrame(dict(mean=diffs.mean(), sem=diffs.apply(sem), n=diffs.count())).round(3))
band = d[(d.apos > 30) & (d.apos <= 60)]
a = band[band.hit == 1].groupby('sub').move.mean(); b = band[band.hit == 0].groupby('sub').move.mean()
L('30<|pe|<=60: P(move) after hit (large paddle) vs miss (small paddle):', fmt(paired(a, b)))
for lo_, hi_ in [(0, 30), (60, 180)]:
    s = d[(d.apos > lo_) & (d.apos <= hi_)]
    a = s[s.large == 1].groupby('sub').move.mean(); b = s[s.large == 0].groupby('sub').move.mean()
    L(f'{lo_}<|pe|<={hi_}: P(move) large vs small paddle (same outcome):', fmt(paired(a, b)))

# ---- logistic per participant: P(move) = lapse_hi... simple: logit P = b0 + b1*log(|pe|+1)
def fitlog(x, y):
    X = np.c_[np.ones_like(x), np.log(x + 1)]
    def nll(w):
        z = X @ w; return np.sum(np.logaddexp(0, z) - y*z)
    w = minimize(nll, [0, 1], method='BFGS').x
    pe50 = max(np.exp(-w[0]/w[1]) - 1, 0.0) if w[1] > 0 else np.nan  # 0 = P(move)>0.5 even at pe=0
    return w, pe50
rows = []
for s, gg in d.groupby('sub'):
    w, pe50 = fitlog(gg.apos.values, gg.move.values)
    big = gg[gg.apos > 60].move.mean(); small = gg[gg.apos < 5].move.mean()
    rows.append(dict(sub=s, kbd=kb[s], b0=w[0], b1=w[1], pe50=pe50, pmove_lt5=small, pmove_gt60=big,
                     **P.loc[s, ['zero', 'lt05', 'lt15']].to_dict()))
M = pd.DataFrame(rows)
M.to_csv(f'{SEC}/tables/moves_per_subject.csv', index=False)
x = M.pe50
L(f'|pe| at which P(move)=0.5 (logistic in log|pe|): median {x.median():.1f} IQR [{x.quantile(.25):.1f},{x.quantile(.75):.1f}] range [{x.min():.1f},{x.max():.1f}]')
L(f'P(move | |pe|<5): mean {M.pmove_lt5.mean():.3f} range [{M.pmove_lt5.min():.3f},{M.pmove_lt5.max():.3f}]')
L(f'P(move | |pe|>60): mean {M.pmove_gt60.mean():.3f} range [{M.pmove_gt60.min():.3f},{M.pmove_gt60.max():.3f}]; n subj with <0.9: {(M.pmove_gt60<0.9).sum()}')
L('spearman(no-move fraction, pe50)', stats.spearmanr(M.lt15, M.pe50))

# ---- stickiness: P(move_t | move_{t-1})
d = d.sort_values(['sub', 'block', 'trial'])
d['prev_move'] = d.groupby(['sub', 'block']).move.shift()
a = d[d.prev_move == 1].groupby('sub').move.mean(); b = d[d.prev_move == 0].groupby('sub').move.mean()
L('P(move) after a move vs after a no-move:', fmt(paired(a, b)))
# matched |pe| via logistic regression with pooled subject FE
import statsmodels.formula.api as smf
dd = d.dropna(subset=['prev_move']).copy(); dd['lape'] = np.log(dd.apos + 1)
res = []
for s, gg in dd.groupby('sub'):
    try:
        f = smf.logit('move ~ lape + prev_move', gg).fit(disp=0); res.append(f.params['prev_move'])
    except Exception: res.append(np.nan)
res = np.array(res)
L(f'logit coef on prev_move controlling log|pe|: mean {np.nanmean(res):.3f} +- {sem(res):.3f}, n>0: {(res>0).sum()}/30, t-test p={stats.ttest_1samp(res[~np.isnan(res)],0).pvalue:.3g}')
# no move but width changed?
d['wchange'] = (d.next_large != d.large).astype(float)
L('P(width change | no move)=', d[d.move == 0].wchange.mean().round(3), ' P(width change | move)=', d[d.move == 1].wchange.mean().round(3))

# ---- sizes of non-zero updates
mv = d[d.move == 1]
L('|upd| of moves: median', mv.upd_c.abs().median().round(2), 'IQR', mv.upd_c.abs().quantile([.25, .75]).round(2).values,
  'p95', mv.upd_c.abs().quantile(.95).round(2), ' >90 deg:', (mv.upd_c.abs() > 90).mean().round(4))
L('moves toward the beam (fu>0) fraction:', (mv.fu > 0).mean().round(3), ' per-subject min:', mv.groupby('sub').fu.apply(lambda x: (x > 0).mean()).min().round(3))
L('upd vs upd_c differ (long-way rotation recorded in raw):', (np.abs(d.upd - d.upd_c) > 1e-6).mean().round(4))

# ---------- figure
fig, ax = plt.subplots(1, 3, figsize=(FULL_W, 2.5), gridspec_kw=dict(width_ratios=[1.05, 1.1, 1]))
o = P.sort_values('lt15').index
xs = np.arange(30)
cols = [C['kbd'] if kb[s] else C['mouse'] for s in o]
ax[0].bar(xs, P.loc[o, 'lt15'], color=cols, width=0.75)
ax[0].scatter(xs, P.loc[o, 'zero'], s=6, color=C['ink'], zorder=3, label='exactly 0')
ax[0].set_xticks([]); ax[0].set_xlabel('participant (sorted)'); ax[0].set_ylabel('fraction of trials')
ax[0].set_title('No-move trials per participant'); ax[0].set_ylim(0, 0.75)
from matplotlib.patches import Patch
ax[0].legend(handles=[Patch(color=C['kbd'], label='keyboard, |upd|<1.5°'), Patch(color=C['mouse'], label='mouse, |upd|<1.5°'),
                      plt.Line2D([], [], marker='o', ls='', ms=3, color=C['ink'], label='upd exactly 0')], loc='upper left', fontsize=6.5)
panel_label(ax[0], 'a')
cb = np.array([0, 2.5, 5, 7.5, 10, 15, 20, 25, 30, 40, 50, 60, 80, 100, 180])
mid = (cb[:-1] + cb[1:]) / 2; mid[-1] = 120
d['cb'] = pd.cut(d.apos, cb, labels=False)
for h, col, lab in [(0, C['lo'], 'low var.'), (1, C['hi'], 'high var.')]:
    pp = d[d.hi == h].groupby(['sub', 'cb']).move.mean().unstack()
    nn = d[d.hi == h].groupby(['sub', 'cb']).move.count().unstack()
    pp = pp.where(nn >= 5)
    for s in pp.index: ax[1].plot(mid[pp.columns.astype(int)], pp.loc[s], color=col, lw=0.35, alpha=0.3)
    ax[1].errorbar(mid[pp.columns.astype(int)], pp.mean(), pp.apply(sem), color=col, lw=1.4, marker='o', ms=2.5, label=lab, capsize=0)
ax[1].set_xscale('symlog', linthresh=10); ax[1].set_xticks([0, 5, 10, 20, 50, 100]); ax[1].set_xticklabels(['0', '5', '10', '20', '50', '100'])
ax[1].set_xlabel('|prediction error| on trial t (deg)'); ax[1].set_ylabel('P(move ≥1.5° after t)'); ax[1].set_ylim(0, 1.02)
ax[1].set_title('Probability of moving vs |pe|'); ax[1].legend(loc='lower right'); panel_label(ax[1], 'b')
for kk, col, lab in [(True, C['kbd'], 'keyboard'), (False, C['mouse'], 'mouse')]:
    x = mv[mv.kbd == kk].upd_c.abs()
    ax[2].hist(x, bins=np.arange(0, 121, 3), density=True, histtype='step', color=col, lw=1.2, label=lab)
ax[2].set_xlabel('|update| of moves (deg)'); ax[2].set_ylabel('density'); ax[2].set_title('Size of non-zero updates')
ax[2].legend(); panel_label(ax[2], 'c')
save(fig, f'{SEC}/figs/f1_moves')
