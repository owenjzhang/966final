"""Second check of the regime null: LR on trials deep in a run (>=5 trials since switch, not first run of block), interaction regression."""
from loc_common import *
T, B, kb = prep()
L = Log('check_regime_lr')
T = T.sort_values(['sub', 'block', 'trial']).reset_index(drop=True)
T['run'] = T.groupby(['sub', 'block']).hsd_switch.cumsum()
T['run_pos'] = T.groupby(['sub', 'block', 'run']).cumcount()
d = T.dropna(subset=['upd_c'])
deep = d[(d.run_pos >= 5) & (d.run > 0)]
lo = deep[deep.hi == 0].groupby('sub').apply(lambda g: lr0(g.upd_c, g.pe)); hi = deep[deep.hi == 1].groupby('sub').apply(lambda g: lr0(g.upd_c, g.pe))
L('deep-in-run trials (>=5 after a switch):', fmt(paired(lo, hi)))
co = []
for s, g in d.groupby('sub'):
    X = np.c_[g.pe, g.pe*g.hi, g.pe*g.apos/100, g.pe*g.large]
    co.append(np.linalg.lstsq(X, g.upd_c.values, rcond=None)[0])
co = np.array(co)
for k, nm in enumerate(['pe', 'pe x hi', 'pe x |pe|/100', 'pe x large']):
    L(f'upd ~ pe*(1 + hi + |pe|/100 + large), per subject: {nm} {co[:,k].mean():.3f} +- {sem(co[:,k]):.3f}, p={stats.ttest_1samp(co[:,k],0).pvalue:.2g}, n>0 {(co[:,k]>0).sum()}/30')
