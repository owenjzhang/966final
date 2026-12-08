"""Check: does the stimulus itself (beam noise obs-hmean, random-walk steps) have autocorrelation?
Computed on the 100 distinct sequences (one copy each), within sequence, by regime run."""
from seqlib import *
T, B = load()
S = T.drop_duplicates(['seq', 'trial']).sort_values(['seq', 'trial']).copy()
S['zn'] = S.noise / S.hsd
S['reg_run'] = S.groupby('seq').hsd_switch.cumsum()
lines = [f'distinct sequences: {S.seq.nunique()}, trials: {len(S)}']
def acf(d, col, k, same_run=True):
    x = d[col].values; sq = d.seq.values; rr = d.reg_run.values
    ok = (sq[:-k] == sq[k:]) & ~np.isnan(x[:-k]) & ~np.isnan(x[k:])
    if same_run: ok &= rr[:-k] == rr[k:]
    return np.corrcoef(x[:-k][ok], x[k:][ok])[0, 1], ok.sum()
rows = []
for k in range(1, 31):
    r = dict(lag=k)
    for col in ['zn', 'd_hmean']:
        r[col], r['n_' + col] = acf(S, col, k, col == 'zn')
    for h in (0, 1):
        r[f'zn_h{h}'], _ = acf(S.assign(zn=np.where(S.hi == h, S.zn, np.nan)), 'zn', k)
    rows.append(r)
R = pd.DataFrame(rows); R.to_csv(f'{SEC}/tables/stimulus_acf.csv', index=False)
lines.append(R.round(3).to_string())
lines.append(f'approx 2/sqrt(n) for lag 1 (zn): {2/np.sqrt(R.n_zn[0]):.3f}')
# sequence-level check: is lag-10 noise correlation present in most sequences or a few?
per = []
for q, d in S.groupby('seq'):
    v, n = acf(d, 'zn', 10)
    per.append(v)
per = np.array(per)
lines.append(f'per-sequence lag-10 zn ACF: mean {np.nanmean(per):.3f}, median {np.nanmedian(per):.3f}, frac<0 {np.mean(per<0):.2f}')
open(f'{SEC}/tables/a06b_stimulus_acf.txt', 'w').write('\n'.join(lines)); print('\n'.join(lines))
