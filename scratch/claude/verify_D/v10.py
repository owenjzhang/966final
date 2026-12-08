import sys, json, glob
sys.path.insert(0, '/Users/owenjz/Workspace/Docs/966/final/scratch/claude/shared')
from common import *
from scipy import stats
import numpy as np, pandas as pd
D = '/Users/owenjz/Workspace/Docs/966/final/data/random-walk-env'
subs = pd.read_csv(f'{D}/subjects.csv').sub_id.tolist()
raw = {}
for i, s in enumerate(subs):
    bl = []
    for k in range(1, 16):
        d = json.load(open(f'{D}/sub-{s}/infer-bet_version-rw_sub-{s}_block-{k}.json'))
        bl.append(d)
    raw[i] = bl
def ongrid(x, g=1.5, tol=1e-6):
    r = np.mod(x, g); return (np.minimum(r, g - r) < tol)
# 1. device classification from raw diffs
fr = {}; frpos = {}
for i in range(30):
    U = []; P = []
    for b, d in enumerate(raw[i]):
        x = np.array(d['betloc'], float); u = np.diff(x); U.append(u); P.append(x)
    U = np.concatenate(U); P = np.concatenate(P); nz = U[np.abs(U) > 1e-9]
    fr[i] = ongrid(nz).mean(); frpos[i] = ongrid(P).mean()
fr = pd.Series(fr); print('frac nz upd on grid sorted'); print(fr.round(4).sort_values().to_string())
kb = sorted([i for i in range(30) if fr[i] > 0.5]); ms = sorted([i for i in range(30) if fr[i] <= 0.5])
print('kbd', kb, len(kb)); print('mouse', ms, len(ms))
print('n==1', (fr == 1).sum(), 'n<=0.003', (fr <= 0.003).sum(), 'P8', fr[8], 'P8 pos', frpos[8])
# per-block for P8
for b, d in enumerate(raw[8]):
    x = np.array(d['betloc'], float); u = np.diff(x); nz = np.abs(u) > 1e-9
    f = ongrid(u[nz]).mean()
    if f < 0.99:
        off = np.where(nz & ~ongrid(u))[0]
        print('P8 block', b, 'frac', round(f, 3), 'first offgrid upd at trial', off[:3], 'last', off[-3:])
# odd steps
K = np.concatenate([np.diff(np.array(d['betloc'], float)) for i in kb for d in raw[i]])
K = K[np.abs(K) > 1e-9]; K = K[ongrid(K)]
steps = np.round(np.abs(K) / 1.5).astype(int)
print('odd step frac', (steps % 2 == 1).mean())
Pk = np.concatenate([np.array(d['betloc'], float) for i in kb for d in raw[i]])
print('kbd positions on .75 grid but not 1.5', (ongrid(Pk, .75) & ~ongrid(Pk)).sum())
# mouse on-grid positions
Pm = [];
for i in ms:
    for b, d in enumerate(raw[i]):
        x = np.array(d['betloc'], float)
        for t in np.where(ongrid(x))[0]: Pm.append((i, b, t, x[t]))
Pm = pd.DataFrame(Pm, columns=['s', 'b', 't', 'x'])
print('mouse on-grid positions', len(Pm), 'zeros', (Pm.x == 0).sum()); print(Pm[Pm.x != 0])
nposm = sum(len(d['betloc']) for i in ms for d in raw[i]); print('mouse on-grid pos frac', len(Pm) / nposm)
T, B = load()
dev = pd.Series({i: 'k' if i in kb else 'm' for i in range(30)})
T['dev'] = T['sub'].map(dev)
z = T.dropna(subset=['upd_c']).copy()
pz = z.groupby('sub').apply(lambda g: (g.upd_c == 0).mean())
print('P(upd_c==0) range kbd', pz[kb].min(), pz[kb].max(), 'mouse', pz[ms].min(), pz[ms].max())
# check multiples of 90,45,15,1 among mouse positions
Pmall = np.concatenate([np.array(d['betloc'], float) for i in ms for d in raw[i]])
for g in [90, 45, 15, 1]:
    print('mouse pos multiple of', g, 'nonzero', (ongrid(Pmall, g) & (Pmall != 0)).sum())
# 2. raw coord
allraw = np.concatenate([np.array(d['betloc'], float) for i in range(30) for d in raw[i]])
print('max raw', allraw.max(), 'min raw', allraw.min(), 'any |raw|>=360', (np.abs(allraw) >= 360).sum())
print('T matches raw', np.abs(allraw - T.sort_values(['sub', 'block', 'trial']).betloc_raw.values).max())
sc = [];
for i in range(30):
    for d in raw[i]:
        x = np.array(d['betloc'], float)
        s = np.where(np.sign(x[1:]) * np.sign(x[:-1]) < 0)[0]
        for j in s: sc.append(min(abs(x[j]), abs(x[j + 1])))
print('sign changes', len(sc), 'median |raw| at crossing (min of pair)', np.median(sc))
# mismatches
rows = []
for i in range(30):
    for b, d in enumerate(raw[i]):
        x = np.array(d['betloc'], float)
        for t in range(99):
            u = x[t + 1] - x[t]; uc = cdiff(x[t + 1], x[t])
            if abs(u - uc) > 1e-6:
                s = x[t] + uc
                fold = abs(s) >= 360 and abs(np.fmod(s, 360) - x[t + 1]) < 1e-6
                rows.append((i, b, t, x[t], x[t + 1], u, uc, fold, dev[i]))
M = pd.DataFrame(rows, columns=['s', 'b', 't', 'x0', 'x1', 'u', 'uc', 'fold', 'dev'])
print('mismatches', len(M), 'of', 30 * 15 * 99)
print(M.groupby(['dev', 'fold']).size())
lw = M[~M.fold]; print('long-way |u|>360', (lw.u.abs() > 360).sum(), 'by dev', lw[lw.u.abs() > 360].dev.value_counts().to_dict())
print('long-way kbd by sub', lw[lw.dev == 'k'].s.value_counts().to_dict())
print('diff u-uc values', np.round((M.u - M.uc)).value_counts().to_dict())
# fold test: for every row, does next == fmod(raw+uc,360) whenever |raw+uc|>=360?
cnt = 0; bad = 0
for i in range(30):
    for d in raw[i]:
        x = np.array(d['betloc'], float)
        for t in range(99):
            s = x[t] + cdiff(x[t + 1], x[t])
            if abs(s) >= 360:
                cnt += 1; bad += abs(np.fmod(s, 360) - x[t + 1]) > 1e-6
print('cases |raw+uc|>=360', cnt, 'not matching fmod', bad)
# block starts
T0 = T[T.trial == 0].copy()
T0['z'] = T0.betloc_raw == 0
print('trial0 raw==0', T0.z.sum(), T0.z.mean(), T0.groupby('dev').z.mean().to_dict())
pr = T0.groupby('sub').z.mean()
print('per-sub kbd', pr[kb].mean(), sem(pr[kb]), 'mouse', pr[ms].mean(), sem(pr[ms]), stats.mannwhitneyu(pr[kb], pr[ms]).pvalue, 'range', pr.min(), pr.max())
# moved on next trial
T1 = T[T.trial == 1].set_index(['sub', 'block']).betloc_raw
zz = T0[T0.z].set_index(['sub', 'block'])
print('of zero-start blocks, trial1 raw !=0', (T1.loc[zz.index] != 0).sum())
# trial 0 raw == upd 0? i.e. upd_c at trial0==0 for zero blocks
# P(large t0 | prev last large)
last = T[T.trial == 99].set_index(['sub', 'block'])
T0i = T0.set_index(['sub', 'block'])
pl = []
for (s, b), r in T0i.iterrows():
    if b == 0: continue
    pl.append((last.loc[(s, b - 1), 'large'], r.large, last.loc[(s, b - 1), 'betloc_raw'], r.betloc_raw))
pl = pd.DataFrame(pl, columns=['pl', 'l', 'xl', 'x0'])
print('P(large t0|prev large)', pl[pl.pl == 1].l.mean(), '|prev small', pl[pl.pl == 0].l.mean())
nzp = pl[pl.x0 != 0]; print('nonzero t0 equal to prev final', (np.abs(cdiff(nzp.x0, nzp.xl)) < 1e-6).sum(), len(nzp), 'of all blocks frac', (np.abs(cdiff(nzp.x0, nzp.xl)) < 1e-6).sum() / 450)
T0k = T0[T0.dev == 'k']; print('kbd trial0 |raw|<=180', (T0k.betloc_raw.abs() <= 180).mean())
# update sizes
zk = z[z.dev == 'k']; nzk = zk[zk.upd_c != 0]; pk = np.round(nzk.upd_c.abs() / 1.5)
print('kbd presses median', pk.median(), 'p90', np.percentile(pk, 90), 'max', pk.max(), nzk.loc[nzk.upd_c.abs().idxmax(), 'sub'], 'single', (pk == 1).mean())
zm = z[z.dev == 'm']; nzm = zm[zm.upd_c != 0].upd_c.abs()
print('mouse min', nzm.min(), 'per deg <1', (nzm < 1).sum(), 'per deg 1-5', ((nzm >= 1) & (nzm < 5)).sum() / 4)
f6 = z[z.upd_c != 0].groupby('sub').apply(lambda g: (g.upd_c.abs() < 6).mean())
print('<6 kbd', f6[kb].mean(), sem(f6[kb]), 'mouse', f6[ms].mean(), sem(f6[ms]), stats.mannwhitneyu(f6[kb], f6[ms]).pvalue)
# toward beam
tm = zm[(zm.upd_c != 0)]
for lo, hi in [(0, 1), (1, 3)]:
    q = tm[(tm.upd_c.abs() > lo) & (tm.upd_c.abs() < hi)]
    print('mouse toward beam', lo, hi, (np.sign(q.upd_c) == np.sign(q.pe)).mean(), len(q))
for th in [0, 1, 1.5]:
    f = lambda g: (g.upd_c.abs() <= 0).mean() if th == 0 else (g.upd_c.abs() < th).mean()
    print('pooled P(nomove) th', th, 'kbd', f(zk), 'mouse', f(zm), 'per-sub mean', z.groupby('sub').apply(f)[kb].mean(), z.groupby('sub').apply(f)[ms].mean())
# group table
def slope(g): return np.polyfit(g.pe, g.upd_c, 1)[0]
def slope_raw(g): return np.polyfit(g.pe, g.upd, 1)[0]
G = pd.DataFrame({
    'score': B.groupby('sub').score.mean(),
    'hit': T.groupby('sub').hit.mean(),
    'track': T.groupby('sub').err_mean.apply(lambda x: x.abs().mean()),
    'trackmed': T.groupby('sub').err_mean.apply(lambda x: x.abs().median()),
    'slope': z.groupby('sub').apply(slope),
    'slope_raw': z.groupby('sub').apply(slope_raw),
    'p0': pz, 'f6': f6,
    'plarge': T.groupby('sub').large.mean(),
    'pswitch': T.dropna(subset=['next_large']).groupby('sub').apply(lambda g: (g.next_large != g.large).mean()),
    'dlarge': T.groupby('sub').apply(lambda g: g[g.hi == 1].large.mean() - g[g.hi == 0].large.mean()),
})
E = load_events()
pace_med = {}; pace_mean = {}; sess = {}
for i, s in enumerate(subs):
    st = sorted(E[s]['startBlock']); fi = sorted(E[s]['finishBlock'])
    dur = np.array([f[0] - a[0] for a, f in zip(st, fi)]) / 1000 / 100
    pace_med[i] = np.median(dur); pace_mean[i] = dur.mean()
    sess[i] = (fi[-1][0] - E[s]['startConsent'][0][0]) / 1000 / 1500
G['pace_med'] = pd.Series(pace_med); G['pace_mean'] = pd.Series(pace_mean); G['sess'] = pd.Series(sess)
for c in G:
    a, b_ = G.loc[kb, c], G.loc[ms, c]
    print(f'{c:10s} k {a.mean():.3f}±{sem(a):.3f}  m {b_.mean():.3f}±{sem(b_):.3f}  welch {stats.ttest_ind(a, b_, equal_var=False).pvalue:.3g} mwu {stats.mannwhitneyu(a, b_).pvalue:.3g}')
print('slope mean all', G.slope.mean(), 'raw', G.slope_raw.mean())
import statsmodels.formula.api as smf
G['kbd'] = [1 if i in kb else 0 for i in G.index]
r = smf.ols('track ~ kbd + slope', G).fit(); print('track~kbd+slope', r.params['kbd'], r.pvalues['kbd'])
G.to_csv('/Users/owenjz/Workspace/Docs/966/final/scratch/claude/verify_D/G.csv')
# matched PE
z['ape'] = z.pe.abs(); z['frac'] = z.upd_c * np.sign(z.pe) / z.ape
for lo, hi in [(0, 2.5), (90, 181)]:
    q = z[(z.ape > lo) & (z.ape <= hi)] if lo > 0 else z[z.ape <= hi]
    a = q.groupby('sub').apply(lambda g: (g.upd_c == 0).mean()); m = q.groupby('sub').frac.median()
    print('bin', lo, hi, 'p0 k', a[kb].mean(), 'm', a[ms].mean(), 'medfrac k', m[kb].mean(), 'm', m[ms].mean(), stats.mannwhitneyu(m[kb], m[ms]).pvalue)
