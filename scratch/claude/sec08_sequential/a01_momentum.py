"""Trend extrapolation / momentum: does the update after t depend on the previous update / previous pe beyond pe_t?"""
from seqlib import *
A = {n: pd.read_pickle(f'{SEC}/cache/{n}.pkl') for n in ['human', 'kalman', 'delta']}
rows = []; lines = []
def valid(d):
    return d[d.upd_c.notna() & d.prev_upd.notna() & (d.pe.abs() < 90) & (d.prev_pe.abs() < 90)]
for name, X in A.items():
    for s, d in X.groupby('sub'):
        d = valid(d)
        lo = (1 - d.hi).values; hi = d.hi.values
        # M1: upd ~ pe*lo + pe*hi + prev_upd ; M2: + prev_pe instead ; M3: both
        b1 = ols(d.upd_c.values, [d.pe * lo, d.pe * hi, hi, d.prev_upd])
        b2 = ols(d.upd_c.values, [d.pe * lo, d.pe * hi, hi, d.prev_pe])
        b3 = ols(d.upd_c.values, [d.pe * lo, d.pe * hi, hi, d.prev_upd, d.prev_pe])
        # flexible-pe residual: residual from per-regime binned mean of upd_c on pe (5 deg bins), then
        # projected on the sign of the previous update ("continuation in direction of previous move")
        bins = np.arange(-90, 91, 5)
        d = d.assign(pb=pd.cut(d.pe, bins), )
        f = d.groupby(['hi', 'pb'], observed=True).upd_c.transform('mean')
        r = d.upd_c - f
        sp = np.sign(d.prev_upd)
        cont = np.nanmean((r * sp)[sp != 0])
        # same, restricted to trials where pe and previous update agree vs disagree
        agree = np.sign(d.pe) == sp
        rows.append(dict(agent=name, sub=s, b_prevupd=b1[4], b_prevpe=b2[4], b3_prevupd=b3[4], b3_prevpe=b3[5],
                         k_lo=b1[1], k_hi=b1[2], cont_resid=cont,
                         cont_agree=np.nanmean((r * sp)[agree & (sp != 0)]),
                         cont_disagree=np.nanmean((r * sp)[~agree & (sp != 0)])))
R = pd.DataFrame(rows); R.to_csv(f'{SEC}/tables/momentum_per_subject.csv', index=False)
for name in A:
    x = R[R.agent == name]
    for c in ['b_prevupd', 'b_prevpe', 'b3_prevupd', 'b3_prevpe', 'cont_resid', 'cont_agree', 'cont_disagree']:
        lines.append(f'[{name}] ' + fmt(summ(x[c], c)))
# human minus delta-null, paired
h = R[R.agent == 'human'].set_index('sub'); dn = R[R.agent == 'delta'].set_index('sub')
for c in ['b_prevupd', 'b_prevpe', 'cont_resid']:
    lines.append('[human-delta] ' + fmt(summ(h[c] - dn[c], c)))

# runs of same-sign pe: gain (slope of upd on pe) by run length, regime-pooled, controlling regime via per-regime slope
rr = []
for name, X in A.items():
    for s, d in X.groupby('sub'):
        d = d[d.upd_c.notna() & (d.pe.abs() < 90) & (d.pe.abs() > 5)]
        for k in [1, 2, 3, 4]:
            x = d[(d.run_pe == k) if k < 4 else (d.run_pe >= 4)]
            if len(x) < 15: continue
            g = np.median(x.upd_c / x.pe)
            sl = np.sum(x.pe * x.upd_c) / np.sum(x.pe ** 2)
            rr.append(dict(agent=name, sub=s, run=k, n=len(x), med_gain=g, slope=sl, frac_hi=x.hi.mean(),
                           mean_abs_pe=x.pe.abs().mean()))
RR = pd.DataFrame(rr); RR.to_csv(f'{SEC}/tables/gain_by_samesign_run.csv', index=False)
lines.append('\nGain by same-sign pe run length (|pe| in (5,90)); per-subject median upd/pe, then mean±sem over subjects')
P = RR.pivot_table(index=['agent', 'sub'], columns='run', values='med_gain')
for name in A:
    p = P.loc[name]
    lines.append(f'[{name}] ' + '  '.join(f'run{k}: {p[k].mean():.3f}±{sem(p[k]):.3f} (n={p[k].notna().sum()})' for k in p.columns))
    lines.append(f'[{name}] ' + fmt(summ(p[4] - p[1], 'run4+ minus run1 median gain')))
P2 = RR.pivot_table(index=['agent', 'sub'], columns='run', values='mean_abs_pe')
for name in A:
    lines.append(f'[{name}] mean|pe| by run: ' + '  '.join(f'{k}:{P2.loc[name][k].mean():.1f}' for k in P2.columns))
open(f'{SEC}/tables/a01_momentum.txt', 'w').write('\n'.join(lines)); print('\n'.join(lines))
