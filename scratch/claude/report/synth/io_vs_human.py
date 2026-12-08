"""Humans vs the ideal observer (sec04 table) on identical statistics, per participant's own 15 sequences."""
import sys, warnings; warnings.filterwarnings('ignore')
sys.path.insert(0, '/Users/owenjz/Workspace/Docs/966/final/scratch/claude/shared')
from common import *
T, B = load()
io = pd.read_csv(f'{WORK}/sec04_benchmarks/tables/ideal_observer_by_seq.csv')
H = T[['sub', 'block', 'seq', 'trial', 'obs', 'hmean', 'hi', 'betloc', 'large']].copy(); H['agent'] = 'human'
I = T[['sub', 'block', 'seq', 'trial', 'obs', 'hmean', 'hi']].merge(io[['seq', 'trial', 'io_loc', 'io_large']], on=['seq', 'trial'])
I = I.rename(columns={'io_loc': 'betloc', 'io_large': 'large'}); I['agent'] = 'ideal'
D = pd.concat([H, I], ignore_index=True).sort_values(['agent', 'sub', 'block', 'trial']).reset_index(drop=True)
D['pe'] = cdiff(D.obs, D.betloc); D['err'] = cdiff(D.betloc, D.hmean)
D['hit'] = (D.pe.abs() <= np.where(D.large == 1, 60, 30)).astype(int)
D['pts'] = np.where(D.hit == 1, np.where(D.large == 1, 5, 10), -10)
g = D.groupby(['agent', 'sub', 'block'])
D['upd'] = cdiff(g.betloc.shift(-1), D.betloc); D['pe1'] = g.pe.shift(1); D['hi1'] = g.hi.shift(1); D['lg1'] = g.large.shift(1)
D['wsw'] = ((D.large != D.lg1) & (D.trial > 0)).astype(int)
slope = lambda x: (x.upd * x.pe).sum() / (x.pe ** 2).sum()
rows = {}
def add(name, ser):  # ser indexed by (agent, sub)
    u = ser.unstack(0); rows[name] = (u['human'].mean(), sem(u['human'].values), u['ideal'].mean(), sem(u['ideal'].values))
ga = ['agent', 'sub']
add('score (points per block, incl. 110)', D.groupby(ga).pts.sum() / 15 + 110)
add('hit rate', D.groupby(ga).hit.mean())
add('P(large)', D.groupby(ga).large.mean())
pl = D.groupby(ga + ['hi']).large.mean().unstack()
add('P(large | low)', pl[0]); add('P(large | high)', pl[1]); add('width sensitivity', pl[1] - pl[0])
add('width switches per block', D.groupby(ga).wsw.sum() / 15)
S = D[D.trial >= 3]
rm = S.groupby(ga + ['hi']).err.apply(lambda x: np.sqrt((x ** 2).mean())).unstack()
add('RMS tracking error, low (deg)', rm[0]); add('RMS tracking error, high (deg)', rm[1])
U = S.dropna(subset=['upd'])
lr = U.groupby(ga + ['hi']).apply(slope).unstack(); add('learning rate, low', lr[0]); add('learning rate, high', lr[1]); add('learning rate, high - low', lr[1] - lr[0])
lw = U.groupby(ga + ['large']).apply(slope).unstack(); add('learning rate, small paddle', lw[0]); add('learning rate, large paddle', lw[1]); add('learning rate, large - small', lw[1] - lw[0])
A = S[(S.hi == S.hi1)].dropna(subset=['pe1'])
ac = A.groupby(ga + ['hi']).apply(lambda x: np.corrcoef(x.pe, x.pe1)[0, 1]).unstack(); add('lag-1 PE autocorrelation, low', ac[0]); add('lag-1 PE autocorrelation, high', ac[1])
R = pd.DataFrame(rows, index=['human', 'human_sem', 'ideal', 'ideal_sem']).T
R.to_csv('io_vs_human.csv'); print(R.round(3).to_string())
# LR by regime x width
rw = U.groupby(ga + ['hi', 'large']).apply(slope).unstack(['hi', 'large'])
print(rw.groupby('agent').mean().round(3)); 
# LR vs |PE| bins by regime
bins = [0, 5, 10, 20, 30, 45, 60, 90]; U = U.assign(b=pd.cut(U.pe.abs(), bins))
lb = U.groupby(ga + ['hi', 'b'], observed=True).apply(slope)
cnt = U.groupby(ga + ['hi', 'b'], observed=True).size()
lb = lb[cnt >= 15]
m = lb.groupby(['agent', 'hi', 'b'], observed=True).agg(['mean', sem, 'count']); print(m.round(3))
# figure
fig, ax = plt.subplots(1, 3, figsize=(FULL_W, 2.45), gridspec_kw=dict(width_ratios=[1.25, 1.25, 1]))
xc = [2.5, 7.5, 15, 25, 37.5, 52.5, 75]
for a, (ag, ttl) in zip(ax[:2], [('human', 'Participants'), ('ideal', 'Ideal observer')]):
    for hi, col, lab in [(0, C['lo'], 'low variance'), (1, C['hi'], 'high variance')]:
        mm = m.loc[ag, hi]; mm = mm[mm['count'] >= 10]
        x = [xc[bins.index(iv.left)] for iv in mm.index]
        a.errorbar(x, mm['mean'], mm['sem'], color=col, marker='o', ms=3.5, lw=1.4, label=lab, capsize=0)
    a.set_ylim(0, 0.85); a.set_xlim(0, 80); a.set_xlabel('|prediction error| (deg)'); a.set_title(ttl)
    a.axvline(30, color=C['grey'], lw=0.6, ls=':'); a.axvline(60, color=C['grey'], lw=0.6, ls=':')
ax[0].set_ylabel('learning rate (slope of update on PE)'); ax[0].legend(loc='lower right')
panel_label(ax[0], 'a'); panel_label(ax[1], 'b'); panel_label(ax[2], 'c')
a = ax[2]; w = 0.36
for k, (ag, off, alpha) in enumerate([('human', -w / 2, 1.0), ('ideal', w / 2, 1.0)]):
    vals = rw.loc[ag]; cells = [(0, 0), (0, 1), (1, 0), (1, 1)]
    mu = [vals[c].mean() for c in cells]; se = [sem(vals[c].values) for c in cells]
    a.bar(np.arange(4) + off, mu, w - 0.04, color=C['human'] if ag == 'human' else C['ideal'], label='participants' if ag == 'human' else 'ideal observer')
    a.errorbar(np.arange(4) + off, mu, se, fmt='none', ecolor=C['grey'], lw=0.8)
a.set_xticks(range(4)); a.set_xticklabels(['low\nsmall', 'low\nlarge', 'high\nsmall', 'high\nlarge']); a.set_ylim(0, 0.85)
a.set_title('By regime and paddle'); a.legend(loc='upper right', fontsize=6.5); a.set_xlabel('regime / chosen paddle')
save(fig, 'io_vs_human_lr')
