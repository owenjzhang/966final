"""Post-miss and post-streak dynamics; 'lose-shift' (jumping onto the beam)."""
from seqlib import *
A = {n: pd.read_pickle(f'{SEC}/cache/{n}.pkl') for n in ['human', 'delta']}
lines = []
H = A['human']; H = H[H.upd_c.notna()].copy(); H['gain'] = H.upd_c / H.pe; H['abspe'] = H.pe.abs()
H['pebin'] = pd.cut(H.abspe, [0, 5, 10, 20, 30, 45, 60, 90, 180])
# 1) consecutive misses ending at t: gain on the update after t, P(next large), P(move); matched on regime x |pe| bin
#    reference = miss_run==1 (a single miss)
rows = []
for s, d in H.groupby('sub'):
    m = d[d.hit == 0].copy(); m['mr'] = m.miss_run.clip(upper=3)
    r = dict(sub=s)
    for k in (1, 2, 3):
        z = m[(m.mr == k) & (m.abspe < 90)]
        r[f'n_{k}'] = len(z)
        r[f'gain_{k}'] = z.gain.median() if len(z) >= 5 else np.nan
        r[f'nextL_{k}'] = z.next_large.mean() if len(z) >= 5 else np.nan
        r[f'abspe_{k}'] = z.abspe.mean() if len(z) >= 5 else np.nan
        r[f'hi_{k}'] = z.hi.mean() if len(z) >= 5 else np.nan
    # matched difference: miss_run>=2 vs ==1 within regime x |pe| bin
    for y in ['gain', 'next_large']:
        out, w = [], []
        for _, c in m[m.abspe < 90].groupby(['hi', 'pebin'], observed=True):
            a = c[c.mr >= 2][y]; b = c[c.mr == 1][y]
            if len(a) >= 3 and len(b) >= 3:
                out.append((a.median() - b.median()) if y == 'gain' else (a.mean() - b.mean())); w.append(len(c))
        r[f'd_{y}_2v1'] = np.average(out, weights=w) if out else np.nan
    rows.append(r)
R = pd.DataFrame(rows); R.to_csv(f'{SEC}/tables/postmiss_per_subject.csv', index=False)
lines.append('After k consecutive misses (ending at t), |pe|<90: per-subject median gain / P(next large) (subjects with >=5 trials)')
for k in (1, 2, 3):
    lines.append(f'  k={k}{"+" if k==3 else ""}: gain {R[f"gain_{k}"].mean():.3f}±{sem(R[f"gain_{k}"]):.3f} (n={R[f"gain_{k}"].notna().sum()}), '
                 f'P(next large) {R[f"nextL_{k}"].mean():.3f}±{sem(R[f"nextL_{k}"]):.3f}, mean|pe| {R[f"abspe_{k}"].mean():.1f}, frac hi {R[f"hi_{k}"].mean():.2f}, trials/subj {R[f"n_{k}"].mean():.0f}')
lines.append(fmt(summ(R.d_gain_2v1, 'matched gain, >=2 misses minus 1 miss')))
lines.append(fmt(summ(R.d_next_large_2v1, 'matched P(next large), >=2 misses minus 1 miss')))

# 2) lose-shift: distribution of gain after misses vs hits with |pe|>15 ; fraction 'onto beam' |gain-1|<0.1
ls = []
for name, X in A.items():
    X = X[X.upd_c.notna()].copy(); X['gain'] = X.upd_c / X.pe
    for s, d in X.groupby('sub'):
        for hit in (0, 1):
            z = d[(d.hit == hit) & (d.pe.abs().between(15, 90))]
            ls.append(dict(agent=name, sub=s, hit=hit, n=len(z), onto=z.gain.between(0.9, 1.1).mean(),
                           ge09=(z.gain >= 0.9).mean(), med=z.gain.median()))
LS = pd.DataFrame(ls); LS.to_csv(f'{SEC}/tables/loseshift.csv', index=False)
for name in A:
    for hit in (0, 1):
        x = LS[(LS.agent == name) & (LS.hit == hit)]
        lines.append(f'[{name}] after {"hit" if hit else "miss"} (|pe| 15..90): P(gain in [0.9,1.1]) {x.onto.mean():.3f}±{sem(x.onto):.3f}, '
                     f'P(gain>=0.9) {x.ge09.mean():.3f}±{sem(x.ge09):.3f}, median gain {x.med.mean():.3f}±{sem(x.med):.3f}; max subj onto {x.onto.max():.3f}')
h = LS[(LS.agent == 'human') & (LS.hit == 0)].set_index('sub'); dn = LS[(LS.agent == 'delta') & (LS.hit == 0)].set_index('sub')
lines.append(fmt(summ(h.onto - dn.onto, 'human - delta null, P(onto) after miss')))
lines.append('per-subject P(onto | miss) sorted: ' + ' '.join(f'{v:.2f}' for v in np.sort(h.onto.values)))
# pooled human gain histogram for figure
G = H[H.pe.abs().between(15, 90)][['sub', 'hit', 'hi', 'gain']]; G.to_csv(f'{SEC}/cache/gain_hist.csv', index=False)

# 3) hit streaks and no-move ('complacency'): P(no move at t) vs length of hit streak ending at t, among hits
#    with |pe| <= 15, matched on regime x |pe| bin; per subject slope of no-move on log2(streak)
st = []; curve = []
for name, X in A.items():
    X = X[X.upd_c.notna() & (X.hit == 1) & (X.pe.abs() <= 15)].copy()
    X['pb'] = pd.cut(X.pe.abs(), [0, 2, 5, 10, 15], include_lowest=True)
    X['nomove'] = 1 - X.moved
    X['sb'] = pd.cut(X.hit_run, [0, 1, 3, 7, 15, 100], labels=['1', '2-3', '4-7', '8-15', '16+'])
    for s, d in X.groupby('sub'):
        # residualise no-move on regime x |pe| bin, then regress on log2(streak)
        res = d.nomove - d.groupby(['hi', 'pb'], observed=True).nomove.transform('mean')
        b = ols(res.values, [np.log2(d.hit_run.values)])
        st.append(dict(agent=name, sub=s, slope=b[1]))
        for lab, z in d.assign(res=res).groupby('sb', observed=True):
            curve.append(dict(agent=name, sub=s, sb=lab, nomove=z.nomove.mean(), res=z.res.mean(), n=len(z)))
ST = pd.DataFrame(st); CV = pd.DataFrame(curve); CV.to_csv(f'{SEC}/tables/nomove_by_hitstreak.csv', index=False)
for name in A:
    lines.append(f'[{name}] ' + fmt(summ(ST[ST.agent == name].slope, 'no-move residual per doubling of hit streak')))
lines.append(CV[CV.agent == 'human'].groupby('sb', observed=True)[['nomove', 'res', 'n']].mean().round(3).to_string())
# width during hit streaks: P(next small | large) vs streak? -> P(next large) by hit streak, residual on regime
X = H[(H.hit == 1)].copy(); X['sb'] = pd.cut(X.hit_run, [0, 1, 3, 7, 15, 100], labels=['1', '2-3', '4-7', '8-15', '16+'])
X['res'] = X.next_large - X.groupby(['sub', 'hi']).next_large.transform('mean')
lines.append('P(next large) residual (vs subject x regime mean) by hit streak:\n' +
             X.groupby(['sub', 'sb'], observed=True).res.mean().groupby('sb', observed=True).agg(['mean', sem]).round(3).to_string())
open(f'{SEC}/tables/a05_streaks.txt', 'w').write('\n'.join(lines)); print('\n'.join(lines))
