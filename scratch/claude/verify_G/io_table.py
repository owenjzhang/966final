"""Independent re-derivation of participants-vs-ideal-observer table (verify_G)."""
import sys, warnings; warnings.filterwarnings('ignore')
sys.path.insert(0, '/Users/owenjz/Workspace/Docs/966/final/scratch/claude/shared')
from common import load, cdiff, sem, WORK
import numpy as np, pandas as pd
T, B = load()
io = pd.read_csv(f'{WORK}/sec04_benchmarks/tables/ideal_observer_by_seq.csv').set_index(['seq', 'trial'])

def stats(sub, loc, large):
    """loc, large: arrays (15,100) for this participant's blocks in block order."""
    d = T[T['sub'] == sub].sort_values(['block', 'trial'])
    obs = d.obs.values.reshape(15, 100); hm = d.hmean.values.reshape(15, 100); hi = d.hi.values.reshape(15, 100)
    pe = cdiff(obs, loc); err = cdiff(loc, hm)
    hw = np.where(large == 1, 60, 30); hit = np.abs(pe) <= hw
    pts = np.where(hit, np.where(large == 1, 5, 10), -10)
    out = {}
    out['score'] = pts.sum(1).mean() + 110
    out['hit'] = hit.mean(); out['PL'] = large.mean()
    out['PLlo'] = large[hi == 0].mean(); out['PLhi'] = large[hi == 1].mean(); out['sens'] = out['PLhi'] - out['PLlo']
    out['wsw'] = (large[:, 1:] != large[:, :-1]).sum() / 15
    tr = np.arange(100)[None, :].repeat(15, 0)
    m = tr >= 3
    out['rmslo'] = np.sqrt((err[m & (hi == 0)] ** 2).mean()); out['rmshi'] = np.sqrt((err[m & (hi == 1)] ** 2).mean())
    upd = np.full_like(loc, np.nan); upd[:, :-1] = cdiff(loc[:, 1:], loc[:, :-1])
    v = m & ~np.isnan(upd)
    sl = lambda mm: np.nansum(upd[mm] * pe[mm]) / np.sum(pe[mm] ** 2)
    out['lrlo'] = sl(v & (hi == 0)); out['lrhi'] = sl(v & (hi == 1)); out['lrd'] = out['lrhi'] - out['lrlo']
    out['lrS'] = sl(v & (large == 0)); out['lrL'] = sl(v & (large == 1)); out['lrLd'] = out['lrL'] - out['lrS']
    for h in (0, 1):
        for w in (0, 1):
            out[f'lr_h{h}_w{w}'] = sl(v & (hi == h) & (large == w))
    # lag-1 autocorr within same regime run: pairs (t-1,t), both trials>=3, same hi
    a = pe[:, 3:]; b = pe[:, 2:-1]; same = hi[:, 3:] == hi[:, 2:-1]
    for h, nm in [(0, 'aclo'), (1, 'achi')]:
        mm = same & (hi[:, 3:] == h); out[nm] = np.corrcoef(a[mm], b[mm])[0, 1]
    # LR by |PE| bins
    bins = [0, 5, 10, 20, 30, 45, 60, 90]
    for h in (0, 1):
        for k in range(len(bins) - 1):
            mm = v & (hi == h) & (np.abs(pe) > bins[k]) & (np.abs(pe) <= bins[k + 1])
            out[f'bin_h{h}_{bins[k]}'] = sl(mm) if mm.sum() >= 15 else np.nan
    # matched |PE| regime gap: mean over bins of (hi - lo)
    return out

R = {}
for s in range(30):
    d = T[T['sub'] == s].sort_values(['block', 'trial'])
    hl = d.betloc.values.reshape(15, 100); hL = d.large.values.reshape(15, 100)
    key = list(zip(d.seq, d.trial))
    il = io.loc[key, 'io_loc'].values.reshape(15, 100); iL = io.loc[key, 'io_large'].values.reshape(15, 100)
    R[('human', s)] = stats(s, hl, hL); R[('ideal', s)] = stats(s, il, iL)
R = pd.DataFrame(R).T
R.index.names = ['agent', 'sub']
summ = R.groupby('agent').agg(['mean', sem]).T
pd.set_option('display.width', 200); pd.set_option('display.max_rows', 200)
print(summ.round(3).to_string())
print('n subs with lrL<lrS:', (R.loc['human'].lrLd < 0).sum(), ' hi<lo:', (R.loc['human'].lrd < 0).sum())
bincols = [c for c in R.columns if c.startswith('bin')]
# matched-PE gap: per participant per bin hi-lo, average
for ag in ['human', 'ideal']:
    X = R.loc[ag]
    gaps = []
    for b in [0, 5, 10, 20, 30, 45, 60]:
        g = X[f'bin_h1_{b}'] - X[f'bin_h0_{b}']
        gaps.append(g)
        print(ag, b, 'lo', round(X[f'bin_h0_{b}'].mean(), 3), X[f'bin_h0_{b}'].count(), 'hi', round(X[f'bin_h1_{b}'].mean(), 3), X[f'bin_h1_{b}'].count(), 'gap', round(g.mean(), 3), g.count())
    G = pd.concat(gaps, axis=1)
    print(ag, 'mean gap over bins (per-sub mean over available bins):', round(G.mean(1).mean(), 3), ' grand mean all cells', round(np.nanmean(G.values), 3))
R.to_csv(f'{WORK}/verify_G/io_table_mine.csv')
