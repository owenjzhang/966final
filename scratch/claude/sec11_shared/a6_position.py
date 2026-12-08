"""Block position at fixed stimulus: does a later viewing of the same sequence look more like the crowd / score better?"""
from core import *
import statsmodels.formula.api as smf
from scipy import stats
rows = []
for s in SEQS:
    bl = BY_SEQ[s]
    for i in bl:
        o = [b for b in bl if b != i]
        if not o: continue
        cl = circmean(L[o], 0)
        rows.append(dict(sub=SUB[i], seq=s, block=BLK[i], rms_cons=np.sqrt(np.mean(cdiff(L[i], cl)[1:] ** 2)),
                         rms_hm=np.sqrt(np.mean(E[i][1:] ** 2)), wagree=np.mean(W[i][1:] == (W[o].mean(0)[1:] >= 0.5)), score=SCORE[i]))
D = pd.DataFrame(rows); D['sub_f'] = 's' + D['sub'].astype(str); D['seq_f'] = 'q' + D.seq.astype(str)
out = []
for y in ['rms_cons', 'rms_hm', 'wagree', 'score']:
    m = smf.ols(f'{y} ~ sub_f + seq_f + block', D).fit()
    out.append(dict(y=y, slope_per_block=m.params['block'], se=m.bse['block'], p=m.pvalues['block']))
    print(f'{y}: {m.params["block"]:.3f} per block (se {m.bse["block"]:.3f}, p={m.pvalues["block"]:.3g})')
pd.DataFrame(out).to_csv(f'{HERE}/tables/block_position_fixed_stimulus.csv', index=False)
# first vs second half of session, per participant, sequence-adjusted via residual from seq FE
m = smf.ols('rms_cons ~ seq_f', D).fit(); D['res'] = m.resid
g = D.assign(late=D.block >= 7).groupby(['sub', 'late']).res.mean().unstack()
print('rms to consensus, seq-adjusted, early(0-6) vs late(7-14) per sub: %.2f vs %.2f deg; paired t' % (g[False].mean(), g[True].mean()), stats.ttest_rel(g[False], g[True]))
