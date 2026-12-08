"""Learning rate around variance switches, across blocks, and within block."""
from loc_common import *
import warnings; warnings.filterwarnings('ignore')
T, B, kb = prep()
L = Log('a06_dynamics')
T = T.sort_values(['sub', 'block', 'trial']).reset_index(drop=True)
# run id within block: increments at each switch
T['run'] = T.groupby(['sub', 'block']).hsd_switch.cumsum()
T['run_pos'] = T.groupby(['sub', 'block', 'run']).cumcount()            # trials since the run started
T['run_len'] = T.groupby(['sub', 'block', 'run']).trial.transform('size')
L('run lengths (complete runs only, i.e. not touching block edges):')
rl = T.groupby(['sub', 'block', 'run']).agg(n=('trial', 'size'), first=('trial', 'min'), last=('trial', 'max'))
cr = rl[(rl['first'] > 0) & (rl['last'] < 99)].n
L('   min', cr.min(), 'max', cr.max(), 'mean', round(cr.mean(), 2), 'n runs', len(cr))
L('switches per participant: mean', T.groupby('sub').hsd_switch.sum().mean())
# event-locked: for each switch at trial s, trials t in [s-5, s+15] in the run just before (t<s) or the run starting at s (t>=s)
ev = []
idx = np.where(T.hsd_switch.values == 1)[0]
for i in idx:
    s_sub, s_blk, s_run = T.at[i, 'sub'], T.at[i, 'block'], T.at[i, 'run']
    direction = 'lo→hi' if T.at[i, 'hi'] == 1 else 'hi→lo'
    for j in range(-5, 16):
        k = i + j
        if k < 0 or k >= len(T) or T.at[k, 'sub'] != s_sub or T.at[k, 'block'] != s_blk: continue
        if (j < 0 and T.at[k, 'run'] != s_run - 1) or (j >= 0 and T.at[k, 'run'] != s_run): continue
        ev.append((s_sub, direction, j, T.at[k, 'upd_c'], T.at[k, 'pe'], T.at[k, 'move']))
EV = pd.DataFrame(ev, columns=['sub', 'dir', 'lag', 'upd_c', 'pe', 'move']).dropna()
EV['apos'] = EV.pe.abs()
res = EV.groupby(['dir', 'sub', 'lag']).apply(lambda g: pd.Series(dict(lr=lr0(g.upd_c, g.pe) if len(g) >= 8 else np.nan, apos=g.apos.mean(), pm=g.move.mean(), n=len(g))))
agg = res.groupby(['dir', 'lag']).agg(lr=('lr', 'mean'), lr_sem=('lr', sem), apos=('apos', 'mean'), apos_sem=('apos', sem), pm=('pm', 'mean'), n_sub=('lr', 'count'), n_tr=('n', 'sum'))
agg.to_csv(f'{SEC}/tables/event_locked_switch.csv')
L(agg.round(3).to_string())
# pre (-5..-1) vs post early (0..2) vs post late (5..15)
for dr in ['lo→hi', 'hi→lo']:
    r = res.loc[dr].reset_index()
    def win(a, b):
        g = EV[(EV.dir == dr) & (EV.lag >= a) & (EV.lag <= b)]
        return g.groupby('sub').apply(lambda x: lr0(x.upd_c, x.pe))
    pre, early, late = win(-5, -1), win(0, 2), win(5, 15)
    L(f'{dr}: LR pre {pre.mean():.3f}+-{sem(pre):.3f}, post 0..2 {early.mean():.3f}+-{sem(early):.3f}, post 5..15 {late.mean():.3f}+-{sem(late):.3f}')
    L('    pre vs late:', fmt(paired(pre, late)))
    L('    pre vs early:', fmt(paired(pre, early)))
# ---- across blocks
blk = T.dropna(subset=['upd_c']).groupby(['sub', 'block', 'hi']).apply(lambda g: lr0(g.upd_c, g.pe)).unstack()
blk_all = T.dropna(subset=['upd_c']).groupby(['sub', 'block']).apply(lambda g: lr0(g.upd_c, g.pe)).unstack()
pmb = T.dropna(subset=['upd_c']).groupby(['sub', 'block']).move.mean().unstack()
L('LR by block (mean over participants):', blk_all.mean().round(3).values)
L('P(move) by block:', pmb.mean().round(3).values)
sl = blk_all.apply(lambda r: np.polyfit(np.arange(15), r.values, 1)[0], axis=1)
L('per-subj slope of LR over blocks: mean %.4f +- %.4f per block, t-test p=%.3g, n>0 %d/30' % (sl.mean(), sem(sl), stats.ttest_1samp(sl, 0).pvalue, (sl > 0).sum()))
sp = pmb.apply(lambda r: np.polyfit(np.arange(15), r.values, 1)[0], axis=1)
L('per-subj slope of P(move) over blocks: mean %.4f +- %.4f per block, p=%.3g' % (sp.mean(), sem(sp), stats.ttest_1samp(sp, 0).pvalue))
first3, last3 = blk_all[[0, 1, 2]].mean(1), blk_all[[12, 13, 14]].mean(1)
L('LR blocks 0-2 vs 12-14:', fmt(paired(first3, last3)))
d_lohi = (blk[0] - blk[1]).unstack()
L('LR low - high by block (mean over subj):', d_lohi.mean().round(3).values)
e3, l3 = d_lohi[[0, 1, 2]].mean(1), d_lohi[[12, 13, 14]].mean(1)
L('regime difference (lo-hi) early blocks 0-2 vs late 12-14:', fmt(paired(e3, l3)))
# block-wise individual consistency: split-half reliability of LR (odd vs even blocks)
odd = T[T.block % 2 == 1].dropna(subset=['upd_c']).groupby('sub').apply(lambda g: lr0(g.upd_c, g.pe))
even = T[T.block % 2 == 0].dropna(subset=['upd_c']).groupby('sub').apply(lambda g: lr0(g.upd_c, g.pe))
L('split-half (odd/even blocks) correlation of LR: r=%.3f' % np.corrcoef(odd, even)[0, 1])
odd_d = T[T.block % 2 == 1].dropna(subset=['upd_c']).groupby(['sub', 'hi']).apply(lambda g: lr0(g.upd_c, g.pe)).unstack()
even_d = T[T.block % 2 == 0].dropna(subset=['upd_c']).groupby(['sub', 'hi']).apply(lambda g: lr0(g.upd_c, g.pe)).unstack()
L('split-half correlation of individual regime effect (LR lo - hi): r=%.3f' % np.corrcoef(odd_d[0]-odd_d[1], even_d[0]-even_d[1])[0, 1])
# ---- within block
T['tb'] = T.trial // 10
wb = T.dropna(subset=['upd_c']).groupby(['sub', 'tb']).apply(lambda g: lr0(g.upd_c, g.pe)).unstack()
L('LR by within-block decile:', wb.mean().round(3).values)
L('trial 0-9 vs 10-99 LR:', fmt(paired(wb[0], wb.drop(columns=0).mean(1))))
first = T[(T.trial <= 2)].dropna(subset=['upd_c'])
L('updates after trials 0-2: median |upd|', first.upd_c.abs().median(), 'vs later', T[T.trial > 2].upd_c.abs().median())

# ---------- FIGURE 8
fig, ax = plt.subplots(1, 3, figsize=(FULL_W, 2.45), gridspec_kw=dict(width_ratios=[1.25, 1, 1]))
for dr, col, ls in [('lo→hi', C['hi'], '-'), ('hi→lo', C['lo'], '-')]:
    a = agg.loc[dr]
    ax[0].errorbar(a.index, a.lr, a.lr_sem, color=col, marker='o', ms=2.3, lw=1.2, capsize=0, label=f'switch {dr.replace("→", " to ")}')
ax[0].axvline(-0.5, color=C['grey'], lw=0.7, ls='--')
ax[0].step([-5.5, -0.5, 15.5], [0.75, 0.39, 0.39], where='post', color=C['ideal'], lw=0.9, ls=':', label='Kalman, lo to hi')
ax[0].step([-5.5, -0.5, 15.5], [0.39, 0.75, 0.75], where='post', color=C['ideal'], lw=0.9, ls='-.', label='Kalman, hi to lo')
ax[0].set_xlabel('trial relative to variance switch'); ax[0].set_ylabel('learning rate (OLS, no int.)')
ax[0].set_title('Around variance switches'); ax[0].set_ylim(0.15, 0.85); ax[0].set_xlim(-5.5, 15.5)
ax[0].legend(fontsize=5.8, loc='lower center', ncol=2); panel_label(ax[0], 'a')
bx = np.arange(15)
for h, col, lab in [(0, C['lo'], 'low var.'), (1, C['hi'], 'high var.')]:
    v = blk[h].unstack()
    ax[1].errorbar(bx, v.mean(), v.apply(sem), color=col, marker='o', ms=2.3, lw=1.2, capsize=0, label=lab)
ax[1].set_xlabel('block'); ax[1].set_ylabel('learning rate'); ax[1].set_title('Across the session'); ax[1].set_ylim(0.3, 0.8)
ax[1].legend(fontsize=6.5, loc='upper right'); panel_label(ax[1], 'b')
ax[2].errorbar(np.arange(10)*10 + 4.5, wb.mean(), wb.apply(sem), color=C['human'], marker='o', ms=2.5, lw=1.2, capsize=0)
ax[2].set_xlabel('trial within block (bins of 10)'); ax[2].set_ylabel('learning rate'); ax[2].set_title('Within a block'); ax[2].set_ylim(0.3, 0.8)
panel_label(ax[2], 'c')
save(fig, f'{SEC}/figs/f8_lr_dynamics')
