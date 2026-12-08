"""Second-pass checks: like-for-like IO vs ceiling, sequence bootstrap, aggregation choices, practice slope, surprise within regime."""
from core import *
import statsmodels.formula.api as smf
from scipy import stats
IO = pd.read_csv('/Users/owenjz/Workspace/Docs/966/final/scratch/claude/sec04_benchmarks/tables/ideal_observer_by_seq.csv').sort_values(['seq', 'trial'])
ioL = IO.io_loc.to_numpy().reshape(100, 100); ioW = IO.io_large.to_numpy().reshape(100, 100)
out = {}
# ---- 1. IO on the >=7-viewer sequences, same aggregation as consensus_by_k (trials 1-99; block -> participant mean -> participants; rmse = sqrt of mean MSE)
fix = [s for s in SEQS if NSEQ[s] >= 7]
blocks = np.concatenate([BY_SEQ[s] for s in fix])
print('>=7-viewer set: %d sequences, %d blocks, %d participants' % (len(fix), len(blocks), len(np.unique(SUB[blocks]))))
rows = []
for i in blocks:
    s = SEQ_ID[i]
    l, e = L[i, 1:], E[i, 1:]
    u = U[i, 1:99]                       # updates after trials 1..98 (exclude t=0 and the NaN last)
    iu = cdiff(ioL[s][2:], ioL[s][1:99])
    ie = cdiff(ioL[s], HM[i])[1:]
    rows.append(dict(sub=SUB[i], mse_loc=np.mean(cdiff(l, ioL[s][1:]) ** 2),
                     mse_upd=np.mean((u - iu) ** 2), sst_upd=np.var(u), r_upd=corr(u, iu),
                     mse_err=np.mean((e - ie) ** 2), sst_err=np.var(e), r_err=corr(e, ie)))
D = pd.DataFrame(rows).groupby('sub').mean()
io = dict(rmse_loc=np.sqrt(D.mse_loc.mean()), R2_upd=(1 - D.mse_upd / D.sst_upd).mean(), corr2_upd=(D.r_upd ** 2).mean(),
          R2_err=(1 - D.mse_err / D.sst_err).mean(), corr2_err=(D.r_err ** 2).mean())
print('IO on >=7 set:', {k: round(v, 3) for k, v in io.items()})
M = pd.read_csv(f'{HERE}/tables/consensus_by_k_raw.csv')
m1 = M[(M.k == 1) & (M.nseq >= 7)].groupby('sub')[['r_upd', 'r_err']].mean().mean()
m1a = M[M.k == 1].groupby('sub')[['r_upd', 'r_err']].mean().mean()
print('pairwise r1 on >=7 set: upd %.3f err %.3f ; all sequences: upd %.3f err %.3f' % (m1.r_upd, m1.r_err, m1a.r_upd, m1a.r_err))
k6 = M[(M.nseq >= 7) & (M.k == 6)].groupby(['k', 'i']).mean(numeric_only=True).groupby('sub').mean()
print('consensus k=6 on >=7 set: corr2_err %.3f, corr2_upd %.3f' % ((k6.r_err ** 2).mean(), (k6.r_upd ** 2).mean()))
pd.DataFrame([dict(set='nseq>=7', **io, r1_upd=m1.r_upd, r1_err=m1.r_err, r1_upd_all=m1a.r_upd, r1_err_all=m1a.r_err,
                   k6_corr2_err=(k6.r_err ** 2).mean())]).to_csv(f'{HERE}/tables/io_like_for_like.csv', index=False)
# why do the >=7 and all-sequence extrapolations differ? composition: fraction high-variance, sst
print('frac_hi >=7 set %.3f vs all %.3f' % (np.mean([HI[BY_SEQ[s][0]].mean() for s in fix]), HI[:, 0:100].mean()))

# ---- 5. sequence bootstrap SE for pairwise r
P = pd.read_csv(f'{HERE}/tables/pair_stats.csv'); P = P[P.kind == 'same'].copy(); P['seq'] = SEQ_ID[P.i]
rng = np.random.default_rng(0); bs = []
seqs_with_pairs = P.seq.unique()
for _ in range(1000):
    pick = rng.choice(seqs_with_pairs, len(seqs_with_pairs))
    Q = pd.concat([P[P.seq == s] for s in pick])
    long = pd.concat([Q.assign(s_=Q.sub_i), Q.assign(s_=Q.sub_j)])
    g = long.groupby('s_')[['r_err', 'r_upd', 'r_pe']].mean().mean()
    bs.append(g.values)
bs = np.array(bs)
print('sequence-bootstrap SE of participant-averaged pairwise r (err, upd, pe):', bs.std(0).round(4))

# ---- 7. own width vs true regime: two definitions (trials 1-99)
a_blk = [(W[i, 1:] == HI[i, 1:]).mean() for i in range(NB)]
k_blk = [kappa(W[i, 1:], HI[i, 1:]) for i in range(NB)]
ps = pd.DataFrame(dict(sub=SUB, a=a_blk, k=k_blk)).groupby('sub').mean()
kp = [kappa(W[SUB == u, 1:].ravel(), HI[SUB == u, 1:].ravel()) for u in range(30)]
ap = [(W[SUB == u, 1:] == HI[SUB == u, 1:]).mean() for u in range(30)]
print('own vs regime, per-block then per-participant mean: agree %.3f kappa %.3f; pooled within participant: agree %.3f kappa %.3f'
      % (ps.a.mean(), np.nanmean(ps.k), np.mean(ap), np.mean(kp)))

# ---- 8. aggregation: crowd vs IO and vs generative mean, sqrt of mean MSE over sequences (>=3 viewers, trials 1-99)
c_io, i_io, c_hm, i_hm = [], [], [], []
for s in SEQS:
    bl = BY_SEQ[s]
    if len(bl) < 3: continue
    cl = circmean(L[bl], 0)
    c_io.append(np.mean(cdiff(cl, ioL[s])[1:] ** 2)); c_hm.append(np.mean(cdiff(cl, HM[bl[0]])[1:] ** 2))
    i_io.append(np.mean([np.mean(cdiff(L[b], ioL[s])[1:] ** 2) for b in bl])); i_hm.append(np.mean([np.mean(E[b, 1:] ** 2) for b in bl]))
print('sqrt mean MSE over 85 seqs: crowd-IO %.2f, indiv-IO %.2f, crowd-hmean %.2f, indiv-hmean %.2f' %
      tuple(np.sqrt(np.mean(x)) for x in [c_io, i_io, c_hm, i_hm]))
LC = pd.read_csv(f'{HERE}/tables/loo_crowd_vs_individual_per_sub.csv')
print('per participant (LOO crowd, seqs >=4 viewers): own %.1f, crowd %.1f, crowd loc + own width %.1f' % (LC.own.mean(), LC.loo.mean(), LC.loo_loc_ownw.mean()))

# ---- practice slope variants
d = B[['sub', 'seq', 'block', 'score']].copy(); d['sub_f'] = 's' + d['sub'].astype(str); d['seq_f'] = 'q' + d.seq.astype(str)
m_seq = smf.ols('score ~ seq_f', d).fit(); d['adj_seqonly'] = d.score - (m_seq.fittedvalues - d.score.mean())
m_two = smf.ols('score ~ sub_f + seq_f', d).fit()
seq_eff = pd.Series({s: m_two.params.get(f'seq_f[T.q{s}]', 0.0) for s in SEQS}); seq_eff -= seq_eff.mean()
d['adj_two'] = d.score - seq_eff.values[d.seq]
for c in ['adj_seqonly', 'adj_two']:
    sl = d.groupby('sub').apply(lambda q: np.polyfit(q.block, q[c], 1)[0])
    t = stats.ttest_1samp(sl, 0)
    print('per-participant slope of score adjusted by %s: %.2f +- %.2f (t=%.2f, p=%.3f)' % (c, sl.mean(), sem(sl), t.statistic, t.pvalue))

# ---- 9. disagreement vs surprise within regime of the previous trial
SP = same_pairs()
Dl = np.array([np.abs(cdiff(L[i], L[j])) for i, j in SP])
seqp = SEQ_ID[SP[:, 0]]; hi = HI[SP[:, 0]]; obs = OBS[SP[:, 0]]
CL = np.array([circmean(L[BY_SEQ[s]], 0) for s in SEQS])
sur = np.full(Dl.shape, np.nan); sur[:, 1:] = np.abs(cdiff(obs[:, :-1], CL[seqp][:, :-1]))
hprev = np.full(Dl.shape, np.nan); hprev[:, 1:] = hi[:, :-1]
bins = [0, 10, 20, 30, 45, 60, 90, 180]
res = []
for reg in [0, 1]:
    for a, b in zip(bins[:-1], bins[1:]):
        m = (sur >= a) & (sur < b) & (hprev == reg)
        res.append(dict(regime='hi' if reg else 'lo', lo=a, hi_=b, n_trials=int(m.sum()), mean_absdiff=Dl[m].mean() if m.any() else np.nan))
R9 = pd.DataFrame(res); R9.to_csv(f'{HERE}/tables/surprise_within_regime.csv', index=False)
print(R9.round(1).to_string())
