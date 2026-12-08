"""Robustness check for 'gain is lower with the large paddle': matched |pe| bins, and control for recent error history."""
from seqlib import *
H = pd.read_pickle(f'{SEC}/cache/human.pkl'); H = H[H.upd_c.notna() & H.prev_pe.notna()].copy()
H['abspe'] = H.pe.abs(); H['gain'] = H.upd_c / H.pe
H['pebin'] = pd.cut(H.abspe, [5, 10, 20, 30, 45, 60, 90])
lines = []
rows = []
for s, d in H[H.abspe.between(5, 90)].groupby('sub'):
    r = dict(sub=s)
    for key, grp in [('L', ['hi', 'pebin']), ('reg', ['large', 'pebin'])]:
        cond = 'large' if key == 'L' else 'hi'
        out, w = [], []
        for _, c in d.groupby(grp, observed=True):
            a = c[c[cond] == 1].gain; b = c[c[cond] == 0].gain
            if len(a) >= 5 and len(b) >= 5:
                out.append(a.median() - b.median()); w.append(len(c))
        r['dgain_' + key] = np.average(out, weights=w) if out else np.nan
    # regression with recent-error controls: pe interactions with regime, large, |pe|, |prev_pe|, |prev2_pe|
    x = d[d.prev2_pe.notna()]
    b = ols(x.upd_c.values, [x.pe, x.pe * x.hi, x.hi, x.large, x.pe * x.large, x.pe * x.abspe / 30,
                             x.pe * x.prev_pe.abs() / 30, x.pe * x.prev2_pe.abs() / 30])
    r.update(b_large=b[5], b_hi=b[2], b_abspe=b[6], b_absprev=b[7], b_absprev2=b[8])
    rows.append(r)
R = pd.DataFrame(rows); R.to_csv(f'{SEC}/tables/gain_width_check.csv', index=False)
lines.append('Matched-bin (regime x |pe| bin, |pe| 5..90) difference in median gain upd/pe:')
lines.append(fmt(summ(R.dgain_L, 'large - small (within regime)')))
lines.append(fmt(summ(R.dgain_reg, 'high - low regime (within width)')))
lines.append('Regression upd ~ pe*(1 + hi + large + |pe|/30 + |prev_pe|/30 + |prev2_pe|/30) per subject; pe-interaction coefficients:')
for c in ['b_hi', 'b_large', 'b_abspe', 'b_absprev', 'b_absprev2']:
    lines.append(fmt(summ(R[c], c)))
open(f'{SEC}/tables/a04b_gain_width_check.txt', 'w').write('\n'.join(lines)); print('\n'.join(lines))
