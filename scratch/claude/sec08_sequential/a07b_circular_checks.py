"""Follow-up checks for a07: (i) wrap/ring effects excluding trial 0 and relative to the Kalman agent on the same
sequences; (ii) fine-grained folded histogram near cardinals, keyboard vs mouse."""
from seqlib import *
H = pd.read_pickle(f'{SEC}/cache/human.pkl'); K = pd.read_pickle(f'{SEC}/cache/kalman.pkl')
lines = []
kb = H.groupby('sub').on_grid.mean() > 0.5
H = H[H.trial >= 3]; K = K[K.trial >= 3]
for name, X in [('human', H), ('kalman', K)]:
    X = X.copy(); X['ring'] = (X.hmean // 30).astype(int)
    X['zone0'] = np.abs(cdiff(X.hmean, 0)) <= 15
X = H.copy(); X['ring'] = (X.hmean // 30).astype(int); Y = K.copy(); Y['ring'] = (Y.hmean // 30).astype(int)
ph = X.groupby(['sub', 'ring']).err_mean.apply(lambda v: v.abs().mean()).unstack()
pk = Y.groupby(['sub', 'ring']).err_mean.apply(lambda v: v.abs().mean()).unstack()
d = ph - pk
lines.append('trial>=3: |err_mean| by hmean sector, human, kalman, human-kalman (mean over subjects):')
lines.append(pd.DataFrame({'human': ph.mean(), 'kalman': pk.mean(), 'diff': d.mean(), 'diff_sem': d.apply(sem)}).round(2).to_string())
# Friedman test on human-kalman differences across sectors
lines.append(f'Friedman test across 12 sectors on human-kalman |err|: p={stats.friedmanchisquare(*[d[c].values for c in d.columns]).pvalue:.3g}')
hh = X.groupby(['sub', 'ring']).hit.mean().unstack(); hk = Y.groupby(['sub', 'ring']).hit.mean().unstack()
lines.append(f'Friedman on human-kalman hit rate across sectors: p={stats.friedmanchisquare(*[(hh-hk)[c].values for c in hh.columns]).pvalue:.3g}')
# zone around 0/360 vs others
def zstat(X):
    out = {}
    for c in (0, 90, 180, 270):
        out[c] = X[np.abs(cdiff(X.hmean, c)) <= 15].groupby('sub').err_mean.apply(lambda v: v.abs().mean())
    return pd.DataFrame(out)
zh, zk = zstat(X), zstat(Y)
dz = (zh[0] - zh[[90, 180, 270]].mean(axis=1)) - (zk[0] - zk[[90, 180, 270]].mean(axis=1))
lines.append(fmt(summ(dz, 'hmean within ±15 of 0/360 minus other cardinal zones, |err| human minus same contrast for Kalman (trial>=3)')))
lines.append(fmt(summ(zh[0] - zh[[90, 180, 270]].mean(axis=1), 'same contrast, human only')))
# fine folded histogram near cardinals, 0.5-deg bins, by input device, trial >= 1
T, _ = load(); T = T[T.trial >= 1]
fold = cdiff(T.betloc, np.round(T.betloc / 90) * 90)
for dev, m in [('kbd', T['sub'].map(kb)), ('mouse', ~T['sub'].map(kb))]:
    f = fold[m.values]
    h, e = np.histogram(f, bins=np.arange(-6, 6.01, 0.5))
    lines.append(f'{dev}: counts of paddle offset from nearest cardinal in 0.5-deg bins from -6 to 6: ' + ' '.join(str(v) for v in h))
    hm = np.histogram(cdiff(T.hmean[m.values], np.round(T.hmean[m.values] / 90) * 90), bins=np.arange(-6.25, 6.26, 1))[0]
    lines.append(f'{dev}: hmean offset counts in 1-deg bins centred -6..6: ' + ' '.join(str(v) for v in hm))
    # compare: paddle exactly at a cardinal vs exactly at cardinal +- 45 (multiples of 1.5 exist at both)
    lines.append(f'{dev}: P(|offset|<0.25) = {np.mean(np.abs(f) < 0.25):.4f}; P(|offset-? around 45| <0.25) = {np.mean(np.abs(np.abs(f) - 45) < 0.25):.4f}')
open(f'{SEC}/tables/a07b_circular_checks.txt', 'w').write('\n'.join(lines)); print('\n'.join(lines))
