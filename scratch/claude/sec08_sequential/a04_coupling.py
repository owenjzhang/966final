"""Coupling between the two responses (width and location)."""
from seqlib import *
H = pd.read_pickle(f'{SEC}/cache/human.pkl')
H = H[H.upd_c.notna()].copy()
H['abspe'] = H.pe.abs(); H['absupd'] = H.upd_c.abs()
H['pebin'] = pd.cut(H.abspe, [0, 5, 10, 20, 30, 45, 60, 90, 180])
lines = []

def matched_diff(d, y, cond):
    """mean over (regime x |pe| bin) cells of [mean y | cond=1] - [mean y | cond=0], weighted by cell size; per subject"""
    out = []; w = []
    for _, c in d.groupby(['hi', 'pebin'], observed=True):
        a = c[c[cond] == 1][y]; b = c[c[cond] == 0][y]
        if len(a) >= 3 and len(b) >= 3:
            out.append(a.mean() - b.mean()); w.append(len(c))
    return np.average(out, weights=w) if out else np.nan

rows = []
for s, d in H.groupby('sub'):
    d = d.copy()
    d['up'] = ((d.next_large == 1) & (d.large == 0)).astype(int)   # small -> large on this trial
    d['down'] = ((d.next_large == 0) & (d.large == 1)).astype(int)
    r = dict(sub=s)
    # same-trial coupling: width change vs location move
    r['p_move_wch'] = d[d.wchange == 1].moved.mean(); r['p_move_nowch'] = d[d.wchange == 0].moved.mean()
    r['d_move_wch'] = matched_diff(d, 'moved', 'wchange')
    dm = d[d.moved == 1].copy(); dm['gain'] = dm.upd_c / dm.pe
    dm2 = dm[dm.abspe > 5]
    r['d_gain_wch'] = matched_diff(dm2, 'gain', 'wchange')
    r['d_absupd_wch'] = matched_diff(dm, 'absupd', 'wchange')
    # gain depends on current width (chosen before obs) at matched |pe| and regime -- slope version per regime
    for h in (0, 1):
        x = d[(d.hi == h) & (d.abspe < 90)]
        for L in (0, 1):
            z = x[x.large == L]
            r[f'k_h{h}_L{L}'] = np.sum(z.pe * z.upd_c) / np.sum(z.pe ** 2) if len(z) > 20 else np.nan
            z = x[x.next_large == L]
            r[f'kn_h{h}_L{L}'] = np.sum(z.pe * z.upd_c) / np.sum(z.pe ** 2) if len(z) > 20 else np.nan
    # regression version: upd ~ pe*lo + pe*hi + pe*large (+large) within |pe|<90
    x = d[d.abspe < 90]
    b = ols(x.upd_c.values, [x.pe * (1 - x.hi), x.pe * x.hi, x.hi, x.large, x.pe * x.large])
    r['b_pe_x_large'] = b[5]
    b = ols(x.upd_c.values, [x.pe * (1 - x.hi), x.pe * x.hi, x.hi, x.next_large, x.pe * x.next_large])
    r['b_pe_x_nextlarge'] = b[5]
    # tracking error by chosen width within regime: |err_mean| at trial t by large[t]
    for h in (0, 1):
        x = d[d.hi == h]
        r[f'err_h{h}_L0'] = x[x.large == 0].err_mean.abs().mean() if (x.large == 0).sum() > 20 else np.nan
        r[f'err_h{h}_L1'] = x[x.large == 1].err_mean.abs().mean() if (x.large == 1).sum() > 20 else np.nan
    # same but controlling previous |pe| (the uncertainty signal that drives width): matched on prev |pe| bin
    dd = d[d.prev_pe.notna()].copy(); dd['pebin'] = pd.cut(dd.prev_pe.abs(), [0, 5, 10, 20, 30, 45, 60, 90, 180])
    dd['abserr'] = dd.err_mean.abs()
    r['d_err_large_matched'] = matched_diff(dd, 'abserr', 'large')
    r['frac_wch'] = d.wchange.mean()
    rows.append(r)
R = pd.DataFrame(rows); R.to_csv(f'{SEC}/tables/coupling_per_subject.csv', index=False)
lines.append('P(move | width changed on this trial) vs P(move | width kept): '
             f'{R.p_move_wch.mean():.3f}±{sem(R.p_move_wch):.3f} vs {R.p_move_nowch.mean():.3f}±{sem(R.p_move_nowch):.3f}')
for c in ['d_move_wch', 'd_gain_wch', 'd_absupd_wch', 'b_pe_x_large', 'b_pe_x_nextlarge', 'd_err_large_matched', 'frac_wch']:
    lines.append(fmt(summ(R[c], c)))
for h in (0, 1):
    a, b = R[f'k_h{h}_L0'], R[f'k_h{h}_L1']; ok = a.notna() & b.notna()
    lines.append(f'regime hi={h}: gain small {a[ok].mean():.3f}±{sem(a[ok]):.3f}, large {b[ok].mean():.3f}±{sem(b[ok]):.3f}; ' + fmt(summ((b - a)[ok], 'large-small gain')))
    a, b = R[f'err_h{h}_L0'], R[f'err_h{h}_L1']; ok = a.notna() & b.notna()
    lines.append(f'regime hi={h}: |err_mean| small {a[ok].mean():.2f}±{sem(a[ok]):.2f}, large {b[ok].mean():.2f}±{sem(b[ok]):.2f}; ' + fmt(summ((b - a)[ok], 'large-small |err|')))
# kbd vs mouse for move-with-width-change coupling
kb = H.groupby('sub').on_grid.mean().values > 0.5
lines.append(f'd_move_wch kbd {R.d_move_wch[kb].mean():.3f}±{sem(R.d_move_wch[kb]):.3f}, mouse {R.d_move_wch[~kb].mean():.3f}±{sem(R.d_move_wch[~kb]):.3f}')

# 'large paddle updated less carefully': precision of location given width. Residual spread of upd around the
# subject's regime gain, by next width (the width chosen together with the new location), matched |pe| bins
pr = []
for s, d in H[H.abspe < 90].groupby('sub'):
    for h in (0, 1):
        x = d[d.hi == h]
        k = np.sum(x.pe * x.upd_c) / np.sum(x.pe ** 2)
        res = (x.upd_c - k * x.pe).abs()
        for L in (0, 1):
            m = x.next_large == L
            pr.append(dict(sub=s, hi=h, L=L, n=m.sum(), mad=np.median(res[m]) if m.sum() > 20 else np.nan,
                           nomove=1 - x[m].moved.mean() if m.sum() > 20 else np.nan))
PR = pd.DataFrame(pr).pivot_table(index='sub', columns=['hi', 'L'], values=['mad', 'nomove'])
for h in (0, 1):
    for v in ['mad', 'nomove']:
        a = PR[(v, h, 0)]; b = PR[(v, h, 1)]; ok = a.notna() & b.notna()
        lines.append(f'regime hi={h} {v} of update by next width: small {a[ok].mean():.3f}, large {b[ok].mean():.3f}; ' + fmt(summ((b - a)[ok], f'{v} large-small')))
open(f'{SEC}/tables/a04_coupling.txt', 'w').write('\n'.join(lines)); print('\n'.join(lines))
