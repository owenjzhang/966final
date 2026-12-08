"""Autocorrelation of signed pe, updates, |upd|, no-move indicator (within blocks; lags 1..10 or 1..20).
For pe and upd: correlation over pairs (t, t+k) in the same block and the same regime run.
For no-move: residualised on subject x regime x |pe| bin, pairs within block (permutation null within block)."""
from seqlib import *
A = {n: pd.read_pickle(f'{SEC}/cache/{n}.pkl') for n in ['human', 'kalman', 'delta']}
lines = []; rows = []
LAGS = range(1, 11)
def acf_pairs(d, col, k, same_regime=True):
    x = d[col].values; blk = d.block.values; rr = d.reg_run.values
    a = x[:-k]; b = x[k:]
    ok = (blk[:-k] == blk[k:]) & ~np.isnan(a) & ~np.isnan(b)
    if same_regime: ok &= rr[:-k] == rr[k:]
    return np.corrcoef(a[ok], b[ok])[0, 1] if ok.sum() > 30 else np.nan
for name, X in A.items():
    X = X.copy(); X['absupd'] = X.upd_c.abs()
    for s, d in X.groupby('sub'):
        d = d.sort_values('gtrial')
        for h in (0, 1, 'all'):
            dd = d if h == 'all' else d.assign(pe=np.where(d.hi == h, d.pe, np.nan), upd_c=np.where(d.hi == h, d.upd_c, np.nan),
                                                absupd=np.where(d.hi == h, d.absupd, np.nan))
            for k in LAGS:
                rows.append(dict(agent=name, sub=s, regime=h, lag=k, pe=acf_pairs(dd, 'pe', k), upd=acf_pairs(dd, 'upd_c', k),
                                 absupd=acf_pairs(dd, 'absupd', k)))
R = pd.DataFrame(rows); R.to_csv(f'{SEC}/tables/acf_per_subject.csv', index=False)
for v in ['pe', 'upd', 'absupd']:
    lines.append(f'\nACF of {v} (pairs in same block and same regime run); mean ± sem over 30 subjects')
    for name in A:
        for h in (0, 1, 'all'):
            x = R[(R.agent == name) & (R.regime == h)].groupby('lag')[v]
            lines.append(f'[{name}] regime={h}: ' + '  '.join(f'{k}:{m:.3f}±{e:.3f}' for k, m, e in
                                                              zip(LAGS, x.mean(), x.apply(sem))))
# lag-1 pe ACF stats
for name in A:
    for h in (0, 1):
        x = R[(R.agent == name) & (R.regime == h) & (R.lag == 1)].set_index('sub').pe
        lines.append(f'[{name}] lag-1 pe ACF regime {h}: ' + fmt(summ(x, 'acf1')))
h1 = R[(R.agent == 'human') & (R.lag == 1)].pivot_table(index='sub', columns='regime', values='pe')
d1 = R[(R.agent == 'delta') & (R.lag == 1)].pivot_table(index='sub', columns='regime', values='pe')
for h in (0, 1):
    lines.append(f'human - delta null, lag-1 pe ACF regime {h}: ' + fmt(summ(h1[h] - d1[h], 'diff')))
# relation of lag-1 pe ACF with the participant's gain (sanity: under-updaters should have positive ACF)
G = pd.read_csv(f'{SEC}/tables/null2_params.csv', index_col=0)
for h, kc in [(0, 'k_lo'), (1, 'k_hi')]:
    rr = stats.spearmanr(G[kc].values, h1[h].values)
    lines.append(f'Spearman(gain, lag-1 pe ACF) regime {h}: rho={rr.statistic:.2f}, p={rr.pvalue:.2g}')

# no-move indicator: residualised on subject x regime x |pe| bin; ACF over lags 1..20; null = permute residuals within block
H = A['human']; H = H[H.upd_c.notna()].copy()
H['nomove'] = 1 - H.moved
H['pb'] = pd.cut(H.pe.abs(), [0, 2, 5, 10, 20, 30, 60, 180], include_lowest=True)
H['res'] = H.nomove - H.groupby(['sub', 'hi', 'pb'], observed=True).nomove.transform('mean')
H['wres'] = H.next_large - H.groupby(['sub', 'hi'], observed=True).next_large.transform('mean')
rng = np.random.default_rng(0)
nm = []
for s, d in H.groupby('sub'):
    d = d.sort_values('gtrial')
    perm = d.groupby('block').res.transform(lambda v: rng.permutation(v.values))
    for k in range(1, 21):
        nm.append(dict(sub=s, lag=k, acf=acf_pairs(d, 'res', k, False), acf_perm=acf_pairs(d.assign(res=perm), 'res', k, False)))
NM = pd.DataFrame(nm); NM.to_csv(f'{SEC}/tables/acf_nomove.csv', index=False)
g = NM.groupby('lag')
lines.append('\nNo-move residual ACF (lags 1..20): ' + '  '.join(f'{k}:{m:.3f}' for k, m in zip(range(1, 21), g.acf.mean())))
lines.append('Permutation-within-block null: ' + '  '.join(f'{k}:{m:.3f}' for k, m in zip(range(1, 21), g.acf_perm.mean())))
for k in (1, 5, 10, 20):
    x = NM[NM.lag == k]
    lines.append(f'lag {k}: ' + fmt(summ(x.acf - x.acf_perm, 'acf - perm')))
# block-level drift of no-move: correlation of block no-move rate with block index per subject
bl = H.groupby(['sub', 'block']).nomove.mean().reset_index()
rr = bl.groupby('sub').apply(lambda z: stats.spearmanr(z.block, z.nomove).statistic, include_groups=False)
lines.append('Per-subject Spearman(block index, block no-move rate): ' + fmt(summ(rr, 'rho')))
# hit autocorrelation beyond regime: residualised on subject x regime x width; long lags
H['hres'] = H.hit - H.groupby(['sub', 'hi', 'large']).hit.transform('mean')
hh = []
for s, d in H.groupby('sub'):
    d = d.sort_values('gtrial')
    for k in (1, 2, 5, 10, 20):
        hh.append(dict(sub=s, lag=k, acf=acf_pairs(d, 'hres', k, True)))
HH = pd.DataFrame(hh)
lines.append('Hit residual ACF (same regime run): ' + '  '.join(f'{k}:{m:.3f}±{e:.3f}' for k, m, e in
             zip(HH.groupby('lag').acf.mean().index, HH.groupby('lag').acf.mean(), HH.groupby('lag').acf.apply(sem))))
open(f'{SEC}/tables/a06_autocorr.txt', 'w').write('\n'.join(lines)); print('\n'.join(lines))
