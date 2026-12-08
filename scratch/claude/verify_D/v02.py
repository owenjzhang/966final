import sys; sys.path.insert(0, '/Users/owenjz/Workspace/Docs/966/final/scratch/claude/shared')
from common import *
from scipy import stats
T, B = load(); E = load_events(); G = pd.read_csv('/Users/owenjz/Workspace/Docs/966/final/scratch/claude/verify_D/G.csv', index_col=0)
subs = pd.read_csv('/Users/owenjz/Workspace/Docs/966/final/data/random-walk-env/subjects.csv').sub_id.tolist()
print('event types', sorted(set(k for s in subs for k in E[s])))
nv = [len(E[s]['viewInstruction']) for s in subs]; nq = [len(E[s]['submitQuizAnswers']) for s in subs]
print('viewInstr per sub min/med/max', min(nv), np.median(nv), max(nv), 'total', sum(nv))
print('quiz subs', min(nq), max(nq), sum(nq), 'P29', nq[29])
print('page idx range', min(v for s in subs for _, v in E[s]['viewInstruction']), max(v for s in subs for _, v in E[s]['viewInstruction']))
print('once', all(len(E[s][k]) == 1 for s in subs for k in ['startConsent', 'didAcceptConsent', 'startInstructions']))
print('15 blocks', all(len(E[s]['startBlock']) == 15 and len(E[s]['finishBlock']) == 15 for s in subs))
# repeats: consecutive viewInstruction same page
rep = 0; gaps = []
for s in subs:
    v = E[s]['viewInstruction']
    for a, b in zip(v[:-1], v[1:]):
        if a[1] == b[1]: rep += 1; gaps.append(b[0] - a[0])
print('repeat same page events', rep, rep / sum(nv), 'median gap ms', np.median(gaps))
# block durations
dur = np.zeros((30, 15)); brk = []; brkinfo = []
for i, s in enumerate(subs):
    st = dict((v, t) for t, v in E[s]['startBlock']); fi = dict((v, t) for t, v in E[s]['finishBlock'])
    assert sorted(st) == list(range(15))
    for b in range(15): dur[i, b] = (fi[b] - st[b]) / 1000
    for b in range(1, 15): brk.append((st[b] - fi[b - 1]) / 1000); brkinfo.append((i, b, (st[b] - fi[b - 1]) / 1000))
    # order
    assert all(st[b] > fi[b - 1] for b in range(1, 15))
pm = dur.mean(1)
print('mean block dur', pm.mean(), sem(pm), 'per trial', pm.mean() / 100, 'median participant', np.median(pm) / 100, 'range', pm.min() / 100, pm.max() / 100, 'median dur', np.median(pm), pm.min(), pm.max())
pace = dur / 100
b0 = pace[:, 0]; r = pace[:, 1:].mean(1)
print('block0 mean', b0.mean(), 'rest', r.mean(), stats.ttest_rel(b0, r))
print('block0 slowest', (pace.argmax(1) == 0).sum())
sl = np.array([np.polyfit(np.arange(1, 15), np.log(pace[i, 1:]), 1)[0] for i in range(30)])
print('log-pace slope blocks1-14 mean', sl.mean(), boot_ci(sl), 'n speedup', (sl < 0).sum())
sl2 = np.array([np.polyfit(np.arange(15), np.log(pace[i]), 1)[0] for i in range(30)]); print('slope all blocks', sl2.mean(), (sl2 < 0).sum())
print('blocks 12-14 vs 0-2', 1 - pace[:, 12:].mean() / pace[:, :3].mean(), 'per-sub mean of ratios', 1 - np.mean(pace[:, 12:].mean(1) / pace[:, :3].mean(1)))
lp = np.log(pace); print('var between', lp.mean(1).var(ddof=1), 'within', (lp - lp.mean(1, keepdims=True)).var(ddof=1, axis=1).mean())
brk = np.array(brk); print('breaks', len(brk), np.median(brk), np.percentile(brk, [25, 75]), brk.max(), '<3s', (brk < 3).sum())
bi = pd.DataFrame(brkinfo, columns=['s', 'b', 'd']); print('subs with break>60', bi[bi.d > 60].s.nunique()); print(bi.sort_values('d').tail(3))
print('P14 durations min', (dur[14] / 60).round(2)); print('longest blocks', np.dstack(np.unravel_index(np.argsort(dur.ravel())[-4:], dur.shape)), np.sort(dur.ravel())[-4:] / 60)
print('shortest block', dur.min(), np.unravel_index(dur.argmin(), dur.shape))
# phases
ph = []
for i, s in enumerate(subs):
    e = E[s]; c0 = e['startConsent'][0][0]; c1 = e['didAcceptConsent'][0][0]; q = e['submitQuizAnswers']
    st = dict((v, t) for t, v in e['startBlock']); fi = dict((v, t) for t, v in e['finishBlock'])
    ph.append(dict(consent=(c1 - c0) / 1000, instr1=(q[0][0] - e['startInstructions'][0][0]) / 60000, instr_all=(q[-1][0] - e['startInstructions'][0][0]) / 60000,
                   post=(st[0] - q[-1][0]) / 1000, sess=fi[14] / 60000, sess2=(fi[14] - c0) / 60000, blockshare=dur[i].sum() / ((fi[14] - c0) / 1000)))
ph = pd.DataFrame(ph); print(ph.describe(percentiles=[.25, .5, .75]).round(2).T)
print('consent>60', (ph.consent > 60).sum(), 'consent 14-23 min', ((ph.consent > 14 * 60)).sum(), ph.consent.sort_values().tail(5).round(0).tolist())
# quiz
key = ['D', 'D', 'A', 'C']
first = [(E[s]['submitQuizAnswers'][0][1]+[None]*4)[:4] for s in subs]; last = [E[s]['submitQuizAnswers'][-1][1] for s in subs]
print('all final == key', all(l == key for l in last), 'first pass', sum(f == key for f in first))
wq = [[f[j] != key[j] for f in first] for j in range(4)]; print('wrong first attempt per Q', [sum(w) for w in wq])
print('Q1 first wrong answers', pd.Series([f[0] for f in first if f[0] != 'D']).value_counts().to_dict())
anyw = [sum(any((a[1]+[None]*4)[j] != key[j] for a in E[s]['submitQuizAnswers']) for s in subs) for j in range(4)]; print('wrong any attempt', anyw)
# after-submission page
fails = 0; ok0 = 0; ok13 = 0; passes = 0
for s in subs:
    v = E[s]['viewInstruction']
    for t, a in E[s]['submitQuizAnswers']:
        nxt = [p for tt, p in v if tt > t]
        if a == key: passes += 1; ok13 += (nxt[:1] == [13])
        else: fails += 1; ok0 += (nxt[:1] == [0])
print('fails', fails, 'followed by p0', ok0, 'passes', passes, 'followed by 13', ok13)
na = pd.Series(nq)
Gm = G.copy(); Gm['pace'] = pace.mean(1); Gm['na'] = nq
for c in ['score', 'hit', 'plarge', 'pace']: print('attempts vs', c, stats.spearmanr(na, Gm[c]))
print('P29 score rank', Gm.score.rank()[29], Gm.score.median(), Gm.score[29])
print('pace vs score', stats.spearmanr(Gm.pace, Gm.score), 'vs track', stats.spearmanr(Gm.pace, Gm.track))
o = Gm.pace.sort_values().index[:-3]; print('w/o 3 slowest', stats.spearmanr(Gm.pace[o], Gm.score[o]))
kb = Gm.index[Gm.kbd == 1]; ms = Gm.index[Gm.kbd == 0]
print('pace k', Gm.pace[kb].mean(), sem(Gm.pace[kb]), 'm', Gm.pace[ms].mean(), sem(Gm.pace[ms]), stats.mannwhitneyu(Gm.pace[kb], Gm.pace[ms]).pvalue)
print('within kbd', stats.spearmanr(Gm.pace[kb], Gm.score[kb]), 'within mouse', stats.spearmanr(Gm.pace[ms], Gm.score[ms]))
print('pace vs instr', stats.spearmanr(Gm.pace, ph.instr_all), stats.spearmanr(Gm.pace, ph.instr1))
# within-participant: block pace vs block measures, profile removed
Tb = T.dropna(subset=['upd_c']).groupby(['sub', 'block']).agg(mupd=('upd_c', lambda x: x.abs().mean()), nomove=('upd_c', lambda x: (x == 0).mean())).reset_index()
Bb = B.merge(Tb, on=['sub', 'block']); Bb['lp'] = np.log(pace[Bb['sub'], Bb['block']])
Bb['plarge'] = T.groupby(['sub', 'block']).large.mean().values
for c in ['lp', 'mupd', 'nomove', 'score', 'plarge']: Bb[c + '_r'] = Bb[c] - Bb.groupby('block')[c].transform('mean')
for c in ['mupd', 'nomove', 'score', 'plarge']:
    rr = Bb.groupby('sub').apply(lambda g: stats.spearmanr(g.lp_r, g[c + '_r'])[0], include_groups=False)
    print('within rho', c, rr.mean(), boot_ci(rr.values), (rr > 0).sum())
