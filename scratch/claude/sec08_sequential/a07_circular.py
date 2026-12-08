"""Direction asymmetries, preferred ring locations (cardinal attraction), performance vs ring position, 0/360 wrap."""
from seqlib import *
H = pd.read_pickle(f'{SEC}/cache/human.pkl'); K = pd.read_pickle(f'{SEC}/cache/kalman.pkl')
lines = []
kb = H.groupby('sub').on_grid.mean() > 0.5
# 1) CW vs CCW: P(upd>0 | moved), mean signed update, gain for pe>0 vs pe<0
rows = []
for s, d in H[H.upd_c.notna()].groupby('sub'):
    mv = d[d.moved == 1]
    x = d[d.pe.abs() < 90]
    kp = np.sum(x[x.pe > 0].pe * x[x.pe > 0].upd_c) / np.sum(x[x.pe > 0].pe ** 2)
    kn = np.sum(x[x.pe < 0].pe * x[x.pe < 0].upd_c) / np.sum(x[x.pe < 0].pe ** 2)
    rows.append(dict(sub=s, p_pos=(mv.upd_c > 0).mean(), p_pos_pe=(d.pe > 0).mean(), mean_upd=d.upd_c.mean(),
                     mean_pe=d.pe.mean(), mean_err=d.err_mean.mean(), k_pos=kp, k_neg=kn, dk=kp - kn,
                     resid_mean=np.mean(x.upd_c - np.where(x.pe > 0, kp, kn) * x.pe)))
R = pd.DataFrame(rows); R.to_csv(f'{SEC}/tables/direction_per_subject.csv', index=False)
for c in ['p_pos', 'p_pos_pe', 'mean_upd', 'mean_pe', 'mean_err', 'dk']:
    v = R[c] - (0.5 if c.startswith('p_') else 0)
    lines.append(fmt(summ(v, c + (' - 0.5' if c.startswith('p_') else ''))))
lines.append('mean signed tracking error err_mean (paddle - hmean, + = counter-clockwise ahead), per subject sorted: '
             + ' '.join(f'{v:.1f}' for v in np.sort(R.mean_err)))
# 2) distribution of betloc vs hmean: excess mass at cardinal angles; exact-value spikes
H2 = H.copy()
def near_card(a, w):
    return np.abs(cdiff(a, np.round(a / 90) * 90)) <= w
for w in (1, 3, 5):
    pb = H2.groupby('sub').apply(lambda z: near_card(z.betloc, w).mean(), include_groups=False)
    ph = H2.groupby('sub').apply(lambda z: near_card(z.hmean, w).mean(), include_groups=False)
    lines.append(f'P(within ±{w} deg of a cardinal): paddle {pb.mean():.4f}, hmean {ph.mean():.4f}, chance {(2*w+ (1 if w else 0))/90:.4f}; ' + fmt(summ(pb - ph, 'paddle - hmean')))
# exclude trial 0 (default start at 0) check
z = H2[H2.trial > 0]
pb = z.groupby('sub').apply(lambda q: near_card(q.betloc, 1).mean(), include_groups=False); ph = z.groupby('sub').apply(lambda q: near_card(q.hmean, 1).mean(), include_groups=False)
lines.append('excluding trial 0: ' + fmt(summ(pb - ph, 'paddle-hmean within ±1 of cardinal')))
# attraction: signed err_mean as function of hmean offset from nearest cardinal (x in [-45,45))
H2['off'] = cdiff(H2.hmean, np.round(H2.hmean / 90) * 90)
K['off'] = cdiff(K.hmean, np.round(K.hmean / 90) * 90)
att = []
for name, X in [('human', H2), ('kalman', K)]:
    for s, d in X.groupby('sub'):
        d = d[d.off.abs() <= 30]
        b = ols(d.err_mean.values, [d.off.values])
        att.append(dict(agent=name, sub=s, slope=b[1]))
AT = pd.DataFrame(att)
for name in ['human', 'kalman']:
    lines.append(f'[{name}] slope of err_mean on offset-from-cardinal (|offset|<=30; negative = attraction): ' + fmt(summ(AT[AT.agent == name].slope, 'slope')))
lines.append('[human-kalman] ' + fmt(summ(AT[AT.agent == 'human'].slope.values - AT[AT.agent == 'kalman'].slope.values, 'slope diff')))
# binned for figure
H2['offb'] = (np.floor(H2.off / 7.5) * 7.5 + 3.75)
K['offb'] = (np.floor(K.off / 7.5) * 7.5 + 3.75)
fb = pd.concat([X.groupby(['sub', 'offb']).err_mean.mean().reset_index().assign(agent=n) for n, X in [('human', H2), ('kalman', K)]])
fb.to_csv(f'{SEC}/tables/err_by_cardinal_offset.csv', index=False)
# histogram of betloc and hmean (pooled, 2-deg bins, folded mod 90) for figure
np.save(f'{SEC}/cache/fold_hist.npy', np.vstack([np.histogram(H2.betloc % 90, bins=np.arange(0, 90.01, 1.5))[0],
                                                 np.histogram(H2.hmean % 90, bins=np.arange(0, 90.01, 1.5))[0]]))
# 3) performance vs absolute ring position (12 bins of hmean)
H2['ring'] = (H2.hmean // 30).astype(int)
pr = H2.groupby(['sub', 'ring']).agg(hit=('hit', 'mean'), aerr=('err_mean', lambda v: v.abs().mean())).reset_index()
pr.to_csv(f'{SEC}/tables/perf_by_ring.csv', index=False)
g = pr.groupby('ring')[['hit', 'aerr']].agg(['mean', sem])
lines.append('Performance by ring sector (hmean // 30):\n' + g.round(3).to_string())
# repeated-measures style test: per-subject range across sectors vs a within-subject permutation
rng = np.random.default_rng(0)
obs_sd = pr.groupby('ring').aerr.mean().std()
null = []
for i in range(500):
    H2['rp'] = H2.groupby('sub').ring.transform(lambda v: rng.permutation(v.values))
    null.append(H2.groupby(['sub', 'rp']).err_mean.apply(lambda v: v.abs().mean()).groupby('rp').mean().std())
lines.append(f'SD across sectors of mean |err_mean|: {obs_sd:.3f}; permutation null 95th pct {np.percentile(null, 95):.3f}, p={np.mean(np.array(null) >= obs_sd):.3f}')
# 4) wrap at 0/360: behaviour when hmean within 15 deg of 0 vs within 15 deg of 180 (control)
def zone(a, c, w=15): return np.abs(cdiff(a, c)) <= w
wz = []
for s, d in H2[H2.upd_c.notna()].groupby('sub'):
    for c in (0, 90, 180, 270):
        z = d[zone(d.betloc, c)]
        x = z[z.pe.abs() < 90]
        wz.append(dict(sub=s, c=c, n=len(z), hit=z.hit.mean(), aerr=z.err_mean.abs().mean(), gain=np.sum(x.pe * x.upd_c) / np.sum(x.pe ** 2),
                       nomove=1 - z.moved.mean()))
WZ = pd.DataFrame(wz); WZ.to_csv(f'{SEC}/tables/wrap_zones.csv', index=False)
P = WZ.pivot_table(index='sub', columns='c', values=['hit', 'aerr', 'gain', 'nomove'])
for v in ['hit', 'aerr', 'gain', 'nomove']:
    other = P[v][[90, 180, 270]].mean(axis=1)
    lines.append(f'paddle within ±15 of 0/360 vs mean of 90/180/270 zones, {v}: {P[v][0].mean():.3f} vs {other.mean():.3f}; ' + fmt(summ(P[v][0] - other, 'diff')))
# raw unwrapped jumps
d = H.upd - H.upd_c
lines.append(f'raw-vs-circular update mismatch (|upd-upd_c|>0.5): {int((d.abs() > 0.5).sum())} of {int(H.upd.notna().sum())} updates; values are ±360 multiples: {np.unique(np.round(d[d.abs()>0.5]/360))}')
lines.append(f'betloc_raw range: {H.betloc_raw.min():.1f}..{H.betloc_raw.max():.1f} (consistent with JS signed modulo, i.e. raw in (-360,360))')
open(f'{SEC}/tables/a07_circular.txt', 'w').write('\n'.join(lines)); print('\n'.join(lines))
