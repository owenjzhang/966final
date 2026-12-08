"""Integration kernel over past observations; dependence on previous pe / previous update."""
from loc_common import *
from scipy.optimize import minimize_scalar
import warnings; warnings.filterwarnings('ignore')
T, B, kb = prep()
L = Log('a04_kernel')
T = T.sort_values(['sub', 'block', 'trial']).reset_index(drop=True)
K = 8
obs = T.obs.values; bl = T.betloc.values; hi = T.hi.values
key = (T['sub'].values*100 + T.block.values); tr = T.trial.values
rows = []
for i in range(len(T)):
    t = tr[i]
    if t < K - 1 or t >= 99: continue     # need betloc[t+1] and obs[t-K+1..t]
    j0 = i - (K - 1)                       # index of trial t-K+1
    ref = bl[j0]
    y = cdiff(bl[i+1], ref)
    x = cdiff(obs[j0:i+1][::-1], ref)      # x[0]=obs[t], x[k]=obs[t-k]
    rows.append((T['sub'][i], hi[j0:i+1].min(), hi[j0:i+1].max(), y, *x))
D = pd.DataFrame(rows, columns=['sub', 'hmin', 'hmax', 'y'] + [f'x{k}' for k in range(K)])
D = D[(D.y.abs() < 150) & (D[[f'x{k}' for k in range(K)]].abs().max(axis=1) < 150)]
L('kernel windows (K=8):', len(D), '; pure low:', ((D.hmax == 0)).sum(), '; pure high:', (D.hmin == 1).sum())
xc = [f'x{k}' for k in range(K)]
def kern_fit(g):
    X = g[xc].values; y = g.y.values
    w = np.linalg.lstsq(X, y, rcond=None)[0]
    # best single exponential kernel alpha*(1-alpha)^k
    def sse(a): return np.sum((y - X @ (a*(1-a)**np.arange(K)))**2)
    a = minimize_scalar(sse, bounds=(0.01, 1), method='bounded').x
    r2_free = 1 - np.sum((y - X@w)**2)/np.sum((y - y.mean())**2)
    r2_exp = 1 - sse(a)/np.sum((y - y.mean())**2)
    return w, a, r2_free, r2_exp
KW = {}
for lab, mask in [('all', np.ones(len(D), bool)), ('low', D.hmax == 0), ('high', D.hmin == 1)]:
    W, A, R = [], [], []
    for s, g in D[mask].groupby('sub'):
        w, a, r2f, r2e = kern_fit(g); W.append(w); A.append(a); R.append((r2f, r2e))
    W = np.array(W); A = np.array(A); R = np.array(R)
    KW[lab] = (W, A)
    L(f'[{lab}] kernel weights mean (sem): ' + ', '.join(f'{m:.3f}({s:.3f})' for m, s in zip(W.mean(0), sem(W))))
    L(f'[{lab}] sum of weights {W.sum(1).mean():.3f}; fitted exponential alpha {A.mean():.3f} +- {sem(A):.3f}; R2 free {R[:,0].mean():.3f} vs exp {R[:,1].mean():.3f}')
    # w1/w0 ratio vs (1-alpha)
    L(f'[{lab}] w1/w0 mean {np.mean(W[:,1]/W[:,0]):.3f}; implied (1-alpha) from fitted alpha {np.mean(1-A):.3f}')
    pd.DataFrame(W, columns=[f'lag{k}' for k in range(K)]).assign(alpha=A).to_csv(f'{SEC}/tables/kernel_{lab}.csv', index=False)
# residual test: weights on lags>=1 after accounting for the paddle: regression of upd on pe[t], pe[t-1], upd[t-1]
T['prev_upd'] = T.groupby(['sub', 'block']).upd_c.shift()
T['prev_move'] = T.groupby(['sub', 'block']).move.shift()
T['pe_prevobs'] = cdiff(T.groupby(['sub', 'block']).obs.shift(), T.betloc)   # previous beam relative to current paddle
d = T.dropna(subset=['upd_c', 'prev_pe', 'prev_upd']).copy()
def ols(g, cols):
    X = g[cols].values; y = g.upd_c.values
    return np.linalg.lstsq(X, y, rcond=None)[0]
for cols in [['pe', 'prev_pe'], ['pe', 'prev_upd'], ['pe', 'prev_pe', 'prev_upd'], ['pe', 'pe_prevobs']]:
    Wc = np.array([ols(g, cols) for s, g in d.groupby('sub')])
    msg = '; '.join(f'{c}: {Wc[:,k].mean():.3f}+-{sem(Wc[:,k]):.3f} (n>0 {(Wc[:,k]>0).sum()}/30, p={stats.ttest_1samp(Wc[:,k],0).pvalue:.2g})' for k, c in enumerate(cols))
    L('upd ~', ' + '.join(cols), '(no intercept):', msg)
# conditional on previous no-move vs move: does the unexpressed previous pe get added?
for pm in [0, 1]:
    Wc = np.array([ols(g, ['pe', 'pe_prevobs']) for s, g in d[d.prev_move == pm].groupby('sub')])
    L(f'prev_move={pm}: upd ~ pe + (obs[t-1]-betloc[t]):  pe {Wc[:,0].mean():.3f}+-{sem(Wc[:,0]):.3f}; prev-obs {Wc[:,1].mean():.3f}+-{sem(Wc[:,1]):.3f} (n>0 {(Wc[:,1]>0).sum()}/30, p={stats.ttest_1samp(Wc[:,1],0).pvalue:.2g})')
    Wc2 = np.array([ols(g, ['pe', 'prev_pe']) for s, g in d[d.prev_move == pm].groupby('sub')])
    L(f'prev_move={pm}: upd ~ pe + prev_pe:  pe {Wc2[:,0].mean():.3f}; prev_pe {Wc2[:,1].mean():.3f}+-{sem(Wc2[:,1]):.3f} (n>0 {(Wc2[:,1]>0).sum()}/30, p={stats.ttest_1samp(Wc2[:,1],0).pvalue:.2g})')
# by regime
for h in [0, 1]:
    Wc = np.array([ols(g, ['pe', 'prev_pe', 'prev_upd']) for s, g in d[d.hi == h].groupby('sub')])
    L(f'hi={h}: upd ~ pe + prev_pe + prev_upd: ' + ', '.join(f'{Wc[:,k].mean():.3f}+-{sem(Wc[:,k]):.3f}' for k in range(3)))
# lag-1 autocorrelation of updates (raw) per participant and of the generative mean increments
ac = d.groupby('sub').apply(lambda g: np.corrcoef(g.upd_c, g.prev_upd)[0, 1])
L('corr(upd[t], upd[t-1]) per subject: mean', ac.mean().round(3), '+-', sem(ac).round(3), 'range', ac.min().round(3), ac.max().round(3))
# reference: same regression for a fixed-alpha delta rule and Kalman on the same beam sequences (no motor noise)
def simulate(alpha_lo, alpha_hi):
    out = []
    for (s, b), g in T.groupby(['sub', 'block']):
        o = g.obs.values; h = g.hi.values; p = np.empty(100); p[0] = g.betloc.values[0]
        for t in range(99):
            a = alpha_hi if h[t] else alpha_lo
            p[t+1] = (p[t] + a*cdiff(o[t], p[t])) % 360
        pe = cdiff(o, p); up = np.r_[cdiff(p[1:], p[:-1]), np.nan]
        out.append(pd.DataFrame(dict(sub=s, block=b, trial=np.arange(100), pe=pe, upd_c=up, hi=h, hmean=g.hmean.values, obs=o, betloc=p)))
    return pd.concat(out, ignore_index=True)
for lab, al, ah in [('delta a=0.55', 0.55, 0.55), ('Kalman 0.75/0.39', 0.75, 0.39)]:
    S = simulate(al, ah); S['prev_pe'] = S.groupby(['sub', 'block']).pe.shift(); S['prev_upd'] = S.groupby(['sub', 'block']).upd_c.shift()
    S = S.dropna(subset=['upd_c', 'prev_pe'])
    Wc = np.array([ols(g, ['pe', 'prev_pe', 'prev_upd']) for s, g in S.groupby('sub')])
    L(f'  reference {lab}: upd ~ pe + prev_pe + prev_upd: ' + ', '.join(f'{Wc[:,k].mean():.3f}' for k in range(3)))

# reference: dead-zone models on the same beams. alpha=0.55; per-participant response probability
# P(move) = logistic(b0 + b1*log(|intended move|/alpha + 1)) using that participant's fit from a01 (P(move) vs |pe|).
Mv = pd.read_csv(f'{SEC}/tables/moves_per_subject.csv').set_index('sub')
rng = np.random.default_rng(7)
def sim_deadzone(hidden, alpha=0.55, reps=3):
    out = []
    for rep in range(reps):
        for (s, b), g in T.groupby(['sub', 'block']):
            b0, b1 = Mv.loc[s, 'b0'], Mv.loc[s, 'b1']
            o = g.obs.values; p = np.empty(100); p[0] = g.betloc.values[0]; bel = p[0]; mvv = np.full(100, np.nan)
            for t in range(99):
                if hidden:
                    bel = (bel + alpha*cdiff(o[t], bel)) % 360; intended = cdiff(bel, p[t])
                else:
                    intended = alpha*cdiff(o[t], p[t])
                pm = 1/(1 + np.exp(-(b0 + b1*np.log(abs(intended)/alpha + 1))))
                mvv[t] = rng.random() < pm
                p[t+1] = (p[t] + intended) % 360 if mvv[t] else p[t]
            pe = cdiff(o, p); up = np.r_[cdiff(p[1:], p[:-1]), np.nan]
            out.append(pd.DataFrame(dict(sub=s, block=b, rep=rep, trial=np.arange(100), pe=pe, upd_c=up, move=mvv, obs=o, betloc=p)))
    S = pd.concat(out, ignore_index=True)
    gb = S.groupby(['sub', 'block', 'rep'])
    S['prev_move'] = gb.move.shift(); S['pe_prevobs'] = cdiff(gb.obs.shift(), S.betloc)
    return S.dropna(subset=['upd_c', 'pe_prevobs', 'prev_move'])
REF = {}
for lab, hid in [('hidden belief, paddle catches up', True), ('paddle = belief (skipped updates lost)', False)]:
    S = sim_deadzone(hid)
    for pm in [1, 0]:
        Wc = np.array([ols(g, ['pe', 'pe_prevobs']) for s, g in S[S.prev_move == pm].groupby('sub')])
        REF[(lab, pm)] = Wc[:, 1].mean()
        L(f'  sim [{lab}] prev_move={pm}: pe {Wc[:,0].mean():.3f}; prev-beam weight {Wc[:,1].mean():.3f}+-{sem(Wc[:,1]):.3f}')
    L(f'  sim [{lab}] overall no-move fraction {1 - S.move.mean():.3f}')

# ---------- FIGURE 6: kernel
fig, ax = plt.subplots(1, 2, figsize=(FULL_W, 2.4))
lags = np.arange(K)
for lab, col in [('low', C['lo']), ('high', C['hi'])]:
    W, A = KW[lab]
    for w in W: ax[0].plot(lags, w, color=col, lw=0.3, alpha=0.25)
    ax[0].errorbar(lags, W.mean(0), sem(W), color=col, marker='o', ms=3, lw=1.3, capsize=0, label=f'{lab} var. (data, 30 pp.)')
Aall = KW['all'][1].mean()
ax[0].plot(lags, Aall*(1-Aall)**lags, color=C['ink'], ls=':', lw=1.1, label=f'delta rule α={Aall:.2f} (best fit)')
ax[0].plot(lags, 0.75*0.25**lags, color=C['ideal'], ls='--', lw=1.0, label='delta rule α=0.75 (Kalman, low)')
ax[0].plot(lags, 0.39*0.61**lags, color=C['ideal'], ls='-.', lw=1.0, label='delta rule α=0.39 (Kalman, high)')
ax[0].set_xlabel('lag k (beam on trial t−k)'); ax[0].set_ylabel('weight on beam in paddle[t+1]')
ax[0].set_title('Integration kernel (8 past beams)'); ax[0].legend(fontsize=6, loc='upper right'); ax[0].set_ylim(-0.1, 0.85)
panel_label(ax[0], 'a')
# panel b: coefficient on previous beam, after a move vs after a no-move
res = {}
for pm in [1, 0]:
    res[pm] = pd.Series({s: ols(g, ['pe', 'pe_prevobs'])[1] for s, g in d[d.prev_move == pm].groupby('sub')})
for s in res[0].index: ax[1].plot([0, 1], [res[1][s], res[0][s]], color=C['grey'], lw=0.5, alpha=0.7)
for k, pm in enumerate([1, 0]):
    ax[1].scatter(np.full(30, k), res[pm], s=7, color=C['human'], zorder=3)
    ax[1].errorbar(k - 0.18, res[pm].mean(), sem(res[pm]), color=C['bad'], marker='s', ms=3.5, elinewidth=1.3, label='data mean ± s.e.m.' if k == 0 else None)
ax[1].axhline(0, color=C['grey'], lw=0.7)
for (lab, pm), v in REF.items():
    hid = lab.startswith('hidden')
    ax[1].scatter((0 if pm else 1) + 0.25, v, marker='D' if hid else 'v', s=16, color=C['ideal'] if hid else C['ink2'], zorder=4,
                  label=('sim: hidden belief, paddle catches up' if hid else 'sim: paddle = belief') if pm == 0 else None)
ax[1].legend(fontsize=6, loc='upper left')
ax[1].set_xticks([0, 1]); ax[1].set_xticklabels(['paddle moved\nafter t−1', 'paddle did not move\nafter t−1']); ax[1].set_xlim(-0.5, 1.5)
ax[1].set_ylabel('weight on (beam[t−1] − paddle[t])'); ax[1].set_title('Is a skipped update made up later?')
panel_label(ax[1], 'b')
save(fig, f'{SEC}/figs/f6_kernel')
L('fig6b: prev-beam weight after move', res[1].mean().round(3), '+-', sem(res[1]).round(3), ' after no-move', res[0].mean().round(3), '+-', sem(res[0]).round(3),
  ' paired:', fmt(paired(res[0], res[1])))
