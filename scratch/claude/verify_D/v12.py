import sys; sys.path.insert(0, '/Users/owenjz/Workspace/Docs/966/final/scratch/claude/shared')
from common import *
from scipy import stats
T, B = load(); G = pd.read_csv('/Users/owenjz/Workspace/Docs/966/final/scratch/claude/verify_D/G.csv', index_col=0)
kb = set(G.index[G.kbd == 1]); T['mouse'] = ~T['sub'].isin(kb)
T = T.sort_values(['sub', 'block', 'trial']).reset_index(drop=True)
T['ae'] = T.err_mean.abs()
print('mean |err| t0,t1,t2,10-99', [round(T[T.trial == k].ae.mean(), 1) for k in [0, 1, 2]], round(T[T.trial >= 10].ae.mean(), 1))
g = T[T.ae > 90]; print('>90 total', len(g), 'trial0', (g.trial == 0).sum())
print('trial0 betloc_raw==0', (T[T.trial == 0].betloc_raw == 0).sum(), '|raw|<1e-9', (T[T.trial == 0].betloc_raw.abs() < 1e-9).sum())
# Kalman filter, regime known
kf = np.full(len(T), np.nan)
for (s, b), idx in T.groupby(['sub', 'block']).groups.items():
    g_ = T.loc[idx]; o = g_.obs.values; r = g_.hsd.values ** 2.
    m = o[0]; P = r[0]; pred = [np.nan]
    for t in range(1, 100):
        Pp = P + 225.; pred.append(m)  # prediction for trial t
        K = Pp / (Pp + r[t]); m = (m + K * cdiff(o[t], m)) % 360; P = (1 - K) * Pp
    kf[idx] = cdiff(np.array(pred), g_.hmean.values)
T['kf'] = np.abs(kf)
q3 = T.trial >= 3
print('KF max from t3', T[q3].kf.max(), 'KF>60', (T[q3].kf > 60).sum(), 'KF>90', (T[q3].kf > 90).sum(), 'human>60 t3', (T[q3].ae > 60).sum(), 'KF max t2', T[T.trial == 2].kf.max(), 'KF max t1', T[T.trial == 1].kf.max())
# acquisition
T['acq'] = False; acqt = []
for (s, b), idx in T.groupby(['sub', 'block']).groups.items():
    a = T.loc[idx].ae.values; k = int(np.argmax(a <= 30)); acqt.append(k)
    T.loc[idx[k:], 'acq'] = True
acqt = np.array(acqt); print('acq <=2', (acqt <= 2).mean(), 'max', acqt.max())
post = T[T.acq]; gg = post[post.ae > 90]
print('post-acq >90', len(gg), len(gg) / 45000, '>135', (post.ae > 135).sum(), 'hi share', gg.hi.mean(), 'mouse share', gg.mouse.mean())
print('pre-acq trials', (~T.acq).sum(), (~T.acq).mean())
# episodes
eps = []
T['ep'] = -1
for (s, b), idx in T.groupby(['sub', 'block']).groups.items():
    g_ = T.loc[idx]; f = (g_.acq & (g_.ae > 60)).values; t = 0
    while t < 100:
        if f[t]:
            u = t
            while u + 1 < 100 and f[u + 1]: u += 1
            eps.append((s, b, t, u, g_.ae.values[t:u + 1].max())); T.loc[idx[t:u + 1], 'ep'] = len(eps) - 1; t = u + 1
        else: t += 1
E = pd.DataFrame(eps, columns=['s', 'b', 't0', 't1', 'mx']); E['len'] = E.t1 - E.t0 + 1; E['gross'] = E.mx > 90
print('episodes', len(E), 'trials', E.len.sum(), 'gross', E.gross.sum(), 'gross trials', E[E.gross].len.sum(), E[E.gross].len.sum() / 45000, 'single', (E.len == 1).mean(), 'max len', E.len.max())
# classify on entry trial t0 (t0>=1 since acquisition trial has ae<=30)
Ti = T.set_index(['sub', 'block', 'trial'])
cls = []; mv = []; land = []
for _, e in E.iterrows():
    cur = Ti.loc[(e.s, e.b, e.t0)]; prv = Ti.loc[(e.s, e.b, e.t0 - 1)]
    move = prv.upd_c; d_prev = abs(cdiff(cur.betloc, prv.obs))
    mv.append(move); land.append(d_prev)
    if d_prev <= 30: c = 'followed'
    elif move == 0: c = 'parked'
    elif abs(move) > 45 and d_prev > 45: c = 'jump'
    else: c = 'lagged'
    cls.append(c)
E['cls'] = cls; E['move'] = mv; E['land'] = land; E['mouse'] = E.s.map(lambda s: s not in kb)
print(E.groupby('cls').agg(n=('gross', 'size'), gross=('gross', 'sum'), mouse=('mouse', 'mean')))
# alternative precedence: parked first
cls2 = []
for _, e in E.iterrows():
    if e.move == 0: c = 'parked'
    elif e.land <= 30: c = 'followed'
    elif abs(e.move) > 45 and e.land > 45: c = 'jump'
    else: c = 'lagged'
    cls2.append(c)
print('parked-first', pd.Series(cls2).value_counts().to_dict())
J = E[E.cls == 'jump']; print('jump median move', J.move.abs().median(), 'median land', J.land.median())
# concentration
gt = T[(T.ep >= 0) & T.ep.map(lambda k: k >= 0 and E.gross.iloc[k])]
c = gt['sub'].value_counts(); print('gross-episode trials by sub top6', c.head(6).to_dict(), 'share top6', c.head(6).sum() / c.sum(), 'P14 share', c.get(14, 0) / c.sum(), 'subs with none', 30 - len(c))
print('P14 jumps', (J.s == 14).sum())
# wrong-way
z = T.dropna(subset=['upd_c'])
ww = z[(z.pe.abs() > 10) & (z.upd_c * np.sign(z.pe) < -30)]; print('wrong-way', len(ww), 'P14', (ww['sub'] == 14).sum())
m20 = z[(z.pe.abs() > 20) & (z.upd_c != 0)]; away = (np.sign(m20.upd_c) != np.sign(m20.pe))
print('away rate P21', away[m20['sub'] == 21].mean(), 'pooled', away.mean(), 'pooled excl21', away[m20['sub'] != 21].mean())
import statsmodels.api as sm
p21 = m20[m20['sub'] == 21].copy(); y = away[m20['sub'] == 21].astype(float).values
th = np.deg2rad(p21.betloc.values); X = sm.add_constant(np.c_[np.sin(th), np.cos(th)])
f1 = sm.Logit(y, X).fit(disp=0); f0 = sm.Logit(y, np.ones((len(y), 1))).fit(disp=0); print('P21 LR chi2', 2 * (f1.llf - f0.llf), stats.chi2.sf(2 * (f1.llf - f0.llf), 2), 'n', len(y))
p21['away'] = y; p21['bin'] = (p21.betloc // 45 * 45).astype(int); print(p21.groupby('bin').away.agg(['mean', 'size']).round(2).T)
print('P21 block scores', B[B['sub'] == 21].score.tolist()[:4])
print('after |pe|>=90 toward', (np.sign(z[z.pe.abs() >= 90].upd_c) == np.sign(z[z.pe.abs() >= 90].pe)).mean())
# scores
ps = B.groupby('sub').score.mean(); print('score range', ps.min(), ps.max(), ps.mean(), sem(ps), 'lowest4', ps.sort_values().head(4).round(0).to_dict())
low = ps.sort_values().index[:4]; print('low4 plarge', T.groupby('sub').large.mean()[low].round(3).to_dict(), 'hit', T.groupby('sub').hit.mean()[low].round(3).to_dict())
# strategies on the 450 blocks
rng = np.random.default_rng(0)
def score(loc, obs, w):
    h = np.abs(cdiff(obs, loc)) <= w / 2; return 110 + np.where(h, 10 if w == 60 else 5, -10).sum()
res = {k: [] for k in ['rand_s', 'rand_l', 'zero_s', 'zero_l', 'last_s', 'last_l']}
for (s, b), g_ in T.groupby(['sub', 'block']):
    o = g_.obs.values
    for w, n in [(60, 's'), (120, 'l')]:
        res['rand_' + n].append(score(rng.uniform(0, 360, 100), o, w))
        res['zero_' + n].append(score(np.zeros(100), o, w))
        res['last_' + n].append(score(np.r_[0, o[:-1]], o, w))
print({k: round(np.mean(v), 1) for k, v in res.items()})
# check block score reconstructs
# sequence difficulty
B2 = B.copy(); B2['z'] = B2.groupby('sub').score.transform(lambda x: (x - x.mean()) / x.std(ddof=1))
loo = []
for i, r in B2.iterrows():
    o = B2[(B2.seq == r.seq) & (B2['sub'] != r['sub'])]; loo.append(o.z.mean() if len(o) else np.nan)
B2['loo'] = loo; v = B2.dropna(subset=['loo']); print('n', len(v), 'spearman', stats.spearmanr(v.z, v.loo)[0], 'r2 pearson', stats.pearsonr(v.z, v.loo)[0] ** 2)
hs = T.groupby('seq').hi.mean(); print('z vs hi share', stats.spearmanr(B2.z, B2.seq.map(hs))[0])
print(B2[B2.z < -2.5][['sub', 'block', 'seq', 'z']], 'seq81 mean z', B2[B2.seq == 81].z.mean(), 'viewers', (B2.seq == 81).sum(), 'hi', hs[81])
# squared error shares
se = T.err_mean ** 2; tot = se.sum()
print('worst1%', np.sort(se.values)[-450:].sum() / tot, 't0-2', se[T.trial <= 2].sum() / tot, 'gross ep', se[T.index.isin(gt.index)].sum() / tot, 'P14', se[T['sub'] == 14].sum() / tot, 'max sub', (se.groupby(T['sub']).sum() / tot).max())
# impact table
def stats_rule(mask, lab):
    k = T[~mask]
    hit = k.groupby('sub').hit.mean(); rms = k.groupby('sub').err_mean.apply(lambda x: np.sqrt((x ** 2).mean()))
    kk = k.dropna(subset=['upd_c']); sl = kk.groupby('sub').apply(lambda g: np.polyfit(g.pe, g.upd_c, 1)[0])
    hub = kk.groupby('sub').apply(lambda g: sm.RLM(g.upd_c.values, sm.add_constant(g.pe.values), M=sm.robust.norms.HuberT()).fit().params[1])
    print(f'{lab:25s} drop {mask.mean():.4f} hit {hit.mean():.3f} rms {rms.mean():.1f}±{sem(rms):.2f} ols {sl.mean():.3f} huber {hub.mean():.3f}')
gm = T.index.isin(gt.index)
stats_rule(np.zeros(len(T), bool), 'none'); stats_rule((T.trial <= 2).values, 't0-2'); stats_rule((~T.acq).values, 'pre-acq'); stats_rule(gm, 'gross'); stats_rule((T.trial <= 2).values | gm, 't0-2+gross')
# no-move runs: consecutive trials with upd_c == 0
runs = []
for (s, b), g_ in T.groupby(['sub', 'block']):
    u = g_.upd_c.values; t = 0
    while t < 99:
        if u[t] == 0:
            v_ = t
            while v_ + 1 < 99 and u[v_ + 1] == 0: v_ += 1
            runs.append((s, b, t, v_, v_ - t + 1)); t = v_ + 1
        else: t += 1
R = pd.DataFrame(runs, columns=['s', 'b', 't0', 't1', 'n']); R10 = R[R.n >= 10]
print('runs>=10', len(R10), 'longest', R.sort_values('n').tail(5)[['s', 'n']].values.tolist())
hits = []; me = []; mx = []; wc = []
for _, r in R10.iterrows():
    g_ = Ti.loc[(r.s, r.b)]
    seg = g_.loc[r.t0 + 1:r.t1 + 1]  # trials whose paddle is the unmoved one (positions after each zero update)
    seg2 = g_.loc[r.t0:r.t1 + 1]
    hits.append((seg2.hit.mean(), seg.hit.mean())); me.append(seg2.ae.mean()); mx.append(seg2.ae.max()); wc.append(seg2.large.nunique() > 1)
hits = np.array(hits); print('run hit (incl first, excl first)', hits.mean(0), 'pooled', 'mean|err|', np.mean(me), '>60', (np.array(mx) > 60).sum(), 'width change', np.mean(wc))
# miss runs
mr = T.groupby(['sub', 'block']).hit.apply(lambda h: max((len(list(gr)) for k, gr in __import__('itertools').groupby(h.values) if k == 0), default=0))
print('longest miss run', mr.max(), mr[mr == mr.max()].index.tolist())
# mixture fit
from scipy.optimize import minimize
from scipy.stats import vonmises
lw = []; sd = []
for s, g_ in T[T.trial >= 3].groupby('sub'):
    x = np.deg2rad(g_.err_mean.values)
    def nll(p):
        w = 1 / (1 + np.exp(-p[0])); sg = np.exp(p[1])
        # wrapped normal approx by normal on [-pi,pi) (sd << pi)
        dens = (1 - w) * np.exp(-x ** 2 / (2 * sg ** 2)) / np.sqrt(2 * np.pi * sg ** 2) + w / (2 * np.pi)
        return -np.log(dens).sum()
    r = minimize(nll, [-4, np.log(0.4)], method='Nelder-Mead'); lw.append(1 / (1 + np.exp(-r.x[0]))); sd.append(np.rad2deg(np.exp(r.x[1])))
lw = pd.Series(lw); print('lapse median', lw.median(), 'range', lw.min(), lw.max(), '>2%', (lw > 0.02).sum(), 'top', lw.sort_values().tail(3).round(3).to_dict(), 'median core sd', np.median(sd))
print('pooled rms', np.sqrt((T.err_mean ** 2).mean()))
print('---extra')
print('human>60 t>=3 & acq', (T[q3 & T.acq].ae > 60).sum(), 'strict t>3', (T[T.trial > 3].ae > 60).sum())
res2 = {'stay_obs0_s': [], 'stay_obs0_l': [], 'stay_t0_s': [], 'stay_t0_l': []}
for (s, b), g_ in T.groupby(['sub', 'block']):
    o = g_.obs.values; l0 = g_.betloc.values[0]
    for w, n in [(60, 's'), (120, 'l')]:
        res2['stay_obs0_' + n].append(score(np.full(99, o[0]), o[1:], w) - 0)
        res2['stay_t0_' + n].append(score(np.full(100, l0), o, w))
print({k: round(np.mean(v), 1) for k, v in res2.items()})
f3 = B[B.block <= 2].groupby('sub').score.mean() - B[B.block >= 12].groupby('sub').score.mean(); print('first3-last3 >100', f3[f3 > 100].round(0).to_dict())
# jumps detail
ret = []; opp = []; right = []
for _, e in J.iterrows():
    g_ = Ti.loc[(e.s, e.b)]; prv = g_.loc[e.t0 - 1]; cur = g_.loc[e.t0]
    right.append(np.sign(e.move) == np.sign(cdiff(prv.obs, prv.betloc)))
    opp.append(abs(cdiff(cur.betloc, prv.betloc)) > 135)
    if e.t0 + 1 <= 99: ret.append(abs(cdiff(g_.loc[e.t0 + 1].betloc, prv.betloc)) <= 30)
print('jump right dir', np.mean(right), 'opp(>135 from prev paddle)', np.sum(opp), 'returns<=30', np.sum(ret))
