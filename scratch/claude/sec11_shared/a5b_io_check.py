"""Check: distance of individuals to the ideal observer vs to the leave-one-out consensus of others (trials 1-99)."""
from core import *
IO = pd.read_csv('/Users/owenjz/Workspace/Docs/966/final/scratch/claude/sec04_benchmarks/tables/ideal_observer_by_seq.csv').sort_values(['seq', 'trial'])
ioL = IO.io_loc.to_numpy().reshape(100, 100)
rows = []
for s in SEQS:
    bl = BY_SEQ[s]
    for i in bl:
        o = [b for b in bl if b != i]
        if not o: continue
        cl = circmean(L[o], 0)
        rows.append(dict(sub=SUB[i], k=len(o), to_io=np.mean(cdiff(L[i], ioL[s])[1:] ** 2), to_cons=np.mean(cdiff(L[i], cl)[1:] ** 2),
                         cons_to_io=np.mean(cdiff(cl, ioL[s])[1:] ** 2), to_hmean=np.mean(E[i][1:] ** 2),
                         r_err_io=corr(E[i][1:], cdiff(ioL[s], HM[i])[1:])))
D = pd.DataFrame(rows)
for lab, d in [('all', D), ('k>=6', D[D.k >= 6])]:
    g = d.groupby('sub').mean()
    print(lab, 'per-sub RMS: to IO %.1f, to LOO consensus %.1f, consensus to IO %.1f, to hmean %.1f; corr(err, IO err) = %.3f (n=%d)' %
          (np.sqrt(g.to_io).mean(), np.sqrt(g.to_cons).mean(), np.sqrt(g.cons_to_io).mean(), np.sqrt(g.to_hmean).mean(), g.r_err_io.mean(), len(g)))
# R2 of individual err_mean by IO err_mean (unscaled)
num = D.groupby('sub').apply(lambda q: 1 - q.to_io.mean() / q.to_hmean.mean())
print('note: 1 - MSE(to IO)/MSE(to hmean) per sub mean %.3f' % num.mean())
D.to_csv(f'{HERE}/tables/individual_vs_io_vs_consensus.csv', index=False)

# IO update vs human update; IO p(high) vs human width (within-block AUC)
from sklearn.metrics import roc_auc_score
ioW = IO.io_large.to_numpy().reshape(100, 100); ioPH = IO.io_p_high.to_numpy().reshape(100, 100)
rows = []
for i in range(NB):
    s = SEQ_ID[i]
    iu = cdiff(ioL[s][1:], ioL[s][:-1])
    hu = U[i][:-1]
    r = dict(sub=SUB[i], r_upd_io=corr(hu[1:], iu[1:]),
             R2_upd_io_raw=1 - np.nanmean((hu[1:] - iu[1:]) ** 2) / np.nanvar(hu[1:]))
    y = W[i][1:]
    if 0 < y.mean() < 1:
        r['auc_pHigh'] = roc_auc_score(y, ioPH[s][1:])
    r['agree_io_w'] = np.mean(y == ioW[s][1:])
    rows.append(r)
G = pd.DataFrame(rows).groupby('sub').mean()
print('IO update vs human update: r = %.3f ± %.3f (r^2 of mean r = %.3f); unscaled R2 = %.3f; pairwise human r_upd = 0.509 (ceiling)' %
      (G.r_upd_io.mean(), sem(G.r_upd_io), G.r_upd_io.mean() ** 2, G.R2_upd_io_raw.mean()))
print('IO p(high) within-block AUC for human width: %.3f ± %.3f; agreement with IO width %.3f' % (G.auc_pHigh.mean(), sem(G.auc_pHigh), G.agree_io_w.mean()))
G.to_csv(f'{HERE}/tables/io_predicts_individual_per_sub.csv')
