"""Overshoot beyond the last beam, wrong-way updates, and whether the paddle leads or lags the drift."""
from seqlib import *
import statsmodels.api as sm
A = {n: pd.read_pickle(f'{SEC}/cache/{n}.pkl') for n in ['human', 'kalman', 'delta']}
lines = []
rows = []
for name, X in A.items():
    for s, d in X.groupby('sub'):
        d = d[d.upd_c.notna()]
        mv = d.upd_c.abs() >= MOVE_EPS
        same = np.sign(d.upd_c) == np.sign(d.pe)
        over = same & (d.upd_c.abs() > d.pe.abs() + 0.5)          # moved past the beam (0.5 deg tolerance)
        onto = (d.upd_c / d.pe).between(0.9, 1.1) & (d.pe.abs() > 5)
        wrong = (~same) & (d.upd_c.abs() >= 1.0)                  # moved >= 1 deg away from the beam
        # lead/lag: err_mean projected on drift direction over last 3 steps (hmean[t]-hmean[t-3])
        rows.append(dict(agent=name, sub=s, p_over=over.mean(), p_wrong=wrong.mean(), p_onto=onto.mean(),
                         p_over_mv=over[mv].mean(), p_wrong_mv=wrong[mv].mean(), p_nomove=1 - mv.mean(),
                         p_over_bigpe=over[d.pe.abs() > 30].mean(), p_over_smallpe=over[d.pe.abs() <= 10].mean(),
                         p_wrong_smallpe=wrong[d.pe.abs() <= 10].mean(), p_wrong_bigpe=wrong[d.pe.abs() > 30].mean()))
R = pd.DataFrame(rows); R.to_csv(f'{SEC}/tables/overshoot_per_subject.csv', index=False)
for name in A:
    x = R[R.agent == name]
    for c in R.columns[2:]:
        lines.append(f'[{name}] ' + fmt(summ(x[c], c)))

# what predicts wrong-way updates (human): per-subject logistic, predictors standardised-ish
H = A['human']
H = H[H.upd_c.notna() & H.prev_upd.notna()].copy()
H['wrong'] = ((np.sign(H.upd_c) != np.sign(H.pe)) & (H.upd_c.abs() >= 1)).astype(int)
H['over'] = ((np.sign(H.upd_c) == np.sign(H.pe)) & (H.upd_c.abs() > H.pe.abs() + 0.5)).astype(int)
# wrong-way: is it in the direction of the previous update (continuation) ?
W = H[H.wrong == 1]
cont = (np.sign(W.upd_c) == np.sign(W.prev_upd)) & (W.prev_upd.abs() >= MOVE_EPS)
pw = W.assign(cont=cont).groupby('sub').cont.mean()
# baseline: among all moved trials with prev move, P(sign(upd)==sign(prev_upd))
M = H[(H.upd_c.abs() >= 1) & (H.prev_upd.abs() >= MOVE_EPS)]
pb = (np.sign(M.upd_c) == np.sign(M.prev_upd)).groupby(M['sub']).mean()
lines.append('\nWrong-way updates: P(same direction as previous update) ' + fmt(summ(pw, 'wrong-way cont')))
lines.append('All moved trials (|upd|>=1): P(same direction as previous update) ' + fmt(summ(pb, 'baseline cont')))
lines.append('difference ' + fmt(summ(pw - pb, 'wrong cont - baseline')))
# wrong-way toward previous beam? sign(upd) == sign(cdiff(obs[t-1], betloc[t+1]))? simpler: toward prev pe sign
cw = (np.sign(W.upd_c) == np.sign(W.prev_pe)).groupby(W['sub']).mean()
lines.append('wrong-way in direction of previous pe: ' + fmt(summ(cw, 'wrong toward prev pe')))
# wrong-way: by |pe| bin (pooled per-subject means)
H['pebin'] = pd.cut(H.pe.abs(), [0, 2, 5, 10, 20, 30, 60, 180])
tab = H.groupby(['sub', 'pebin'], observed=True)[['wrong', 'over']].mean().groupby('pebin', observed=True).agg(['mean', sem])
lines.append('\nP(wrong), P(over) by |pe| bin (mean over subjects ± sem):\n' + tab.round(3).to_string())
tab.round(4).to_csv(f'{SEC}/tables/wrong_over_by_pe.csv')
# by regime / hit
tab2 = H.groupby(['sub', 'hi', 'hit'])[['wrong', 'over']].mean().groupby(['hi', 'hit']).agg(['mean', sem])
lines.append('\nby regime x hit:\n' + tab2.round(3).to_string())
# keyboard vs mouse
kb = H.groupby('sub').on_grid.mean() > 0.5
w_s = H.groupby('sub').wrong.mean(); o_s = H.groupby('sub').over.mean()
lines.append(f'\nwrong-way rate kbd {w_s[kb].mean():.4f}±{sem(w_s[kb]):.4f} (n={kb.sum()}), mouse {w_s[~kb].mean():.4f}±{sem(w_s[~kb]):.4f}; MWU p={stats.mannwhitneyu(w_s[kb], w_s[~kb]).pvalue:.3g}')
lines.append(f'overshoot rate kbd {o_s[kb].mean():.4f}±{sem(o_s[kb]):.4f}, mouse {o_s[~kb].mean():.4f}±{sem(o_s[~kb]):.4f}; MWU p={stats.mannwhitneyu(o_s[kb], o_s[~kb]).pvalue:.3g}')
lines.append('per-subject wrong-way rates sorted: ' + ' '.join(f'{v:.3f}' for v in np.sort(w_s.values)))
lines.append('per-subject overshoot rates sorted: ' + ' '.join(f'{v:.3f}' for v in np.sort(o_s.values)))

# lead vs lag relative to drift: E[err_mean * sign(hmean[t]-hmean[t-3])] and P(paddle beyond hmean in drift dir)
lr = []
for name, X in A.items():
    X = X.copy()
    g = X.groupby(['sub', 'block'])
    X['drift3'] = cdiff(X.hmean, g.hmean.shift(3))
    for s, d in X.groupby('sub'):
        d = d[d.drift3.notna() & (d.drift3.abs() >= 10)]
        sd = np.sign(d.drift3)
        lr.append(dict(agent=name, sub=s, lead=np.mean(d.err_mean * sd), p_lead=np.mean(d.err_mean * sd > 0)))
LR = pd.DataFrame(lr); LR.to_csv(f'{SEC}/tables/lead_lag.csv', index=False)
lines.append('\nPaddle relative to generative mean, projected on drift direction over last 3 steps (|drift3|>=10 deg):')
for name in A:
    x = LR[LR.agent == name]
    lines.append(f'[{name}] ' + fmt(summ(x.lead, 'mean signed lead (deg)')) + ' | ' + fmt(summ(x.p_lead, 'P(lead)')))
open(f'{SEC}/tables/a02_overshoot.txt', 'w').write('\n'.join(lines)); print('\n'.join(lines))
