"""Outcome (hit/miss) effects beyond error size: regression discontinuity at the paddle edge.
For trials with the small paddle (edge at |pe| = 30) or large paddle (edge at 60), within a window |pe - edge| < W,
fit per subject  y = a + b*(|pe|-edge) + c*miss  (common slope; also a version with separate slopes).
Outcomes: gain = upd_c/pe, P(move), |upd_c|, next_large, 'jump onto beam' (gain in [0.9, 1.1]).
Null agents (which ignore outcomes) give the expected c from the smooth pe-dependence alone."""
from seqlib import *
A = {n: pd.read_pickle(f'{SEC}/cache/{n}.pkl') for n in ['human', 'kalman', 'delta']}
W = 10
lines = []; rows = []
for name, X in A.items():
    X = X[X.upd_c.notna()].copy()
    X['gain'] = X.upd_c / X.pe
    X['onto'] = X.gain.between(0.9, 1.1).astype(float)
    X['absupd'] = X.upd_c.abs()
    X['wch'] = X.wchange
    for wid, edge in [(60, 30), (120, 60)]:
        for s, d in X[(X.betwid == wid) & ((X.pe.abs() - edge).abs() < W)].groupby('sub'):
            if d.hit.sum() < 8 or (1 - d.hit).sum() < 8: continue
            x = d.pe.abs() - edge; miss = 1 - d.hit
            r = dict(agent=name, sub=s, wid=wid, n=len(d), n_miss=int(miss.sum()))
            for y in ['gain', 'moved', 'absupd', 'next_large', 'onto', 'wch']:
                yy = d[y].values.astype(float)
                ok = ~np.isnan(yy)
                b = ols(yy[ok], [x.values[ok], miss.values[ok]])
                b2 = ols(yy[ok], [x.values[ok], miss.values[ok], (x * miss).values[ok]])
                r[y] = b[2]; r[y + '_sep'] = b2[2]
                r[y + '_hitmean'] = np.nanmean(yy[(miss == 0).values]); r[y + '_missmean'] = np.nanmean(yy[(miss == 1).values])
            rows.append(r)
R = pd.DataFrame(rows); R.to_csv(f'{SEC}/tables/rd_per_subject.csv', index=False)
for wid in [60, 120]:
    lines.append(f'\n=== paddle {wid} (edge {wid//2}), window +-{W} deg; per-subject RD jump c (miss minus hit at the edge) ===')
    for name in A:
        x = R[(R.agent == name) & (R.wid == wid)]
        lines.append(f'[{name}] n subjects={len(x)}, median trials/subject={x.n.median():.0f}, median misses={x.n_miss.median():.0f}')
        for y in ['gain', 'moved', 'absupd', 'next_large', 'onto', 'wch']:
            lines.append(f'  [{name}] ' + fmt(summ(x[y], y)) + f' | sep-slope version mean {x[y+"_sep"].mean():.3f}±{sem(x[y+"_sep"]):.3f}'
                         + f' | raw means hit {x[y+"_hitmean"].mean():.3f} miss {x[y+"_missmean"].mean():.3f}')
# human minus delta null, paired
for wid in [60, 120]:
    h = R[(R.agent == 'human') & (R.wid == wid)].set_index('sub'); dn = R[(R.agent == 'delta') & (R.wid == wid)].set_index('sub')
    ix = h.index.intersection(dn.index)
    for y in ['gain', 'moved', 'next_large']:
        lines.append(f'[human-delta, wid {wid}] ' + fmt(summ(h.loc[ix, y] - dn.loc[ix, y], y)))

# binned curves for the figure: per subject mean of outcomes in 2-deg |pe| bins around each edge (human only)
H = A['human']; H = H[H.upd_c.notna()].copy(); H['gain'] = H.upd_c / H.pe
cur = []
for wid, edge in [(60, 30), (120, 60)]:
    d = H[(H.betwid == wid) & ((H.pe.abs() - edge).abs() < 20)].copy()
    d['bin'] = (np.floor((d.pe.abs() - edge) / 2.5) * 2.5 + 1.25)
    m = d.groupby(['sub', 'bin'])[['gain', 'moved', 'next_large']].mean().reset_index()
    m['wid'] = wid; cur.append(m)
pd.concat(cur).to_csv(f'{SEC}/tables/rd_binned_curves.csv', index=False)
open(f'{SEC}/tables/a03_outcome_rd.txt', 'w').write('\n'.join(lines)); print('\n'.join(lines))
