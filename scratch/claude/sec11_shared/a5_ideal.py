"""Is the human consensus closer to the ideal observer (sec04 table) than individuals are?"""
from core import *
from scipy import stats

IO = pd.read_csv('/Users/owenjz/Workspace/Docs/966/final/scratch/claude/sec04_benchmarks/tables/ideal_observer_by_seq.csv')
IO = IO.sort_values(['seq', 'trial'])
ioL = IO.io_loc.to_numpy().reshape(100, 100); ioW = IO.io_large.to_numpy().reshape(100, 100); ioP = IO.io_points.to_numpy().reshape(100, 100)
# sanity: IO points reproduce from obs
chk = [score_paddle(ioL[s], ioW[s], OBS[BY_SEQ[s][0]])[0] for s in SEQS]
assert np.allclose(chk, 110 + ioP.sum(1)), 'IO points mismatch'
tt = slice(1, 100)  # skip trial 0 (no information)
rows = []
for s in SEQS:
    bl = BY_SEQ[s]
    io_sc = 110 + ioP[s].sum()
    ind_d = [np.sqrt(np.mean(cdiff(L[b], ioL[s])[tt] ** 2)) for b in bl]
    ind_w = [np.mean(W[b][tt] == ioW[s][tt]) for b in bl]
    r = dict(seq=s, n=len(bl), io_score=io_sc, indiv_mean=SCORE[bl].mean(), indiv_rms_to_io=np.mean(ind_d), indiv_wagree_io=np.mean(ind_w),
             io_rms_to_hmean=np.sqrt(np.mean(cdiff(ioL[s], HM[bl[0]])[tt] ** 2)))
    if len(bl) >= 3:
        cl = circmean(L[bl], 0); f = W[bl].mean(0); cw = np.where(f >= 0.5, 1.0, 0.0)
        r.update(crowd_rms_to_io=np.sqrt(np.mean(cdiff(cl, ioL[s])[tt] ** 2)), crowd_wagree_io=np.mean(cw[tt] == ioW[s][tt]),
                 crowd_score=score_paddle(cl, cw, OBS[bl[0]])[0],
                 frac_large_corr_io=corr(f[tt], ioW[s][tt]))
    rows.append(r)
R = pd.DataFrame(rows); R.to_csv(f'{HERE}/tables/consensus_vs_ideal_by_seq.csv', index=False)
c = R.dropna(subset=['crowd_rms_to_io'])
print('n seqs with >=3 viewers', len(c))
print(c[['io_score', 'crowd_score', 'indiv_mean', 'indiv_rms_to_io', 'crowd_rms_to_io', 'io_rms_to_hmean', 'indiv_wagree_io', 'crowd_wagree_io', 'frac_large_corr_io']].mean().round(3))
print('IO vs crowd score', stats.ttest_rel(c.io_score, c.crowd_score))
print('corr over seqs: IO score vs indiv mean score r=%.2f; vs crowd score r=%.2f' % (np.corrcoef(R.io_score, R.indiv_mean)[0, 1], np.corrcoef(c.io_score, c.crowd_score)[0, 1]))
print('frac seqs where crowd beats IO: %.2f' % np.mean(c.crowd_score > c.io_score))
print('IO overall mean score over the 100 seqs: %.1f; mean over the 450 blocks: %.1f' % (R.io_score.mean(), np.mean([R.io_score[SEQ_ID[b]] for b in range(NB)])))
