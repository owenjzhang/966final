"""Where in a sequence do people agree? Pairwise disagreement locked to block start, variance switches, surprises."""
from core import *

SP = same_pairs()
Dl = np.array([np.abs(cdiff(L[i], L[j])) for i, j in SP])          # (npairs,100)
Dw = np.array([(W[i] != W[j]).astype(float) for i, j in SP])
seqp = SEQ_ID[SP[:, 0]]
hi = HI[SP[:, 0]]
obs = OBS[SP[:, 0]]; hm = HM[SP[:, 0]]
# crowd (all viewers) circular mean per seq for surprise measure
CL = np.full((100, 100), np.nan)
for s in SEQS:
    CL[s] = circmean(L[BY_SEQ[s]], 0)

def per_sub_mean(vals, mask):
    """vals,mask: (npairs,) -> per-participant mean over pairs that include the participant."""
    out = np.full(30, np.nan)
    for u in range(30):
        m = ((SUB[SP[:, 0]] == u) | (SUB[SP[:, 1]] == u)) & mask & ~np.isnan(vals)
        if m.sum(): out[u] = vals[m].mean()
    return out

res = {}
# 1) by trial index
res['trial'] = dict(x=np.arange(100), l=np.array([per_sub_mean(Dl[:, t], np.ones(len(SP), bool)) for t in range(100)]),
                    w=np.array([per_sub_mean(Dw[:, t], np.ones(len(SP), bool)) for t in range(100)]))
# 2) locked to variance switches (switch at trial t means hsd[t] != hsd[t-1]; paddle at t was set before obs[t])
lags = np.arange(-5, 16)
for kind, frm in [('lo2hi', 0), ('hi2lo', 1)]:
    Lm, Wm = [], []
    for lag in lags:
        vl, vw, msk = np.full(len(SP), np.nan), np.full(len(SP), np.nan), np.zeros(len(SP), bool)
        accl = [[] for _ in range(len(SP))]; accw = [[] for _ in range(len(SP))]
        for p in range(len(SP)):
            sw = np.where((hi[p, 1:] != hi[p, :-1]) & (hi[p, :-1] == frm))[0] + 1
            for t0 in sw:
                t = t0 + lag
                if 0 <= t < 100:
                    accl[p].append(Dl[p, t]); accw[p].append(Dw[p, t])
            if accl[p]:
                vl[p] = np.mean(accl[p]); vw[p] = np.mean(accw[p]); msk[p] = True
        Lm.append(per_sub_mean(vl, msk)); Wm.append(per_sub_mean(vw, msk))
    res[kind] = dict(x=lags, l=np.array(Lm), w=np.array(Wm))
# 3) by surprise of the previous beam relative to the crowd paddle: |obs[t-1] - crowd[t-1]|
sur = np.full(Dl.shape, np.nan)
sur[:, 1:] = np.abs(cdiff(obs[:, :-1], CL[seqp][:, :-1]))
bins = np.array([0, 10, 20, 30, 45, 60, 90, 180])
Ls, Ws = [], []
for a, b in zip(bins[:-1], bins[1:]):
    m = (sur >= a) & (sur < b)
    vl = np.where(m.any(1), np.nanmean(np.where(m, Dl, np.nan), 1), np.nan)
    vw = np.where(m.any(1), np.nanmean(np.where(m, Dw, np.nan), 1), np.nan)
    Ls.append(per_sub_mean(vl, m.any(1))); Ws.append(per_sub_mean(vw, m.any(1)))
res['surprise'] = dict(x=(bins[:-1] + bins[1:]) / 2, edges=bins, l=np.array(Ls), w=np.array(Ws))
# 4) by regime (current trial t, the regime the beam about to land comes from; agents only know past)
for nm, val in [('lo', 0), ('hi', 1)]:
    m = hi == val
    res['regime_' + nm] = dict(l=per_sub_mean(np.nanmean(np.where(m, Dl, np.nan), 1), m.any(1)),
                               w=per_sub_mean(np.nanmean(np.where(m, Dw, np.nan), 1), m.any(1)))
# 5) by size of the latest random-walk step |d_hmean[t-1]| (not visible directly; only via obs)
dh = np.full(Dl.shape, np.nan); dh[:, 2:] = np.abs(cdiff(hm[:, 1:-1], hm[:, :-2]))
bins2 = np.array([0, 5, 10, 15, 20, 30, 60])
Ld = []
for a, b in zip(bins2[:-1], bins2[1:]):
    m = (dh >= a) & (dh < b)
    Ld.append(per_sub_mean(np.where(m.any(1), np.nanmean(np.where(m, Dl, np.nan), 1), np.nan), m.any(1)))
res['step'] = dict(x=(bins2[:-1] + bins2[1:]) / 2, l=np.array(Ld))

np.save(f'{HERE}/tables/trial_resolved.npy', res, allow_pickle=True)
def ms(a): return np.nanmean(a, -1), sem(a, axis=-1)
print('trial 0,1,2,5,10,50,99 median-pair |diff| (per-sub mean):', [round(np.nanmean(res['trial']['l'][t]), 1) for t in [0, 1, 2, 5, 10, 50, 99]])
print('width disagreement trial 0,1,5,50:', [round(np.nanmean(res['trial']['w'][t]), 3) for t in [0, 1, 5, 50]])
print('mean |diff| trials 10-99: %.1f' % np.nanmean(res['trial']['l'][10:]))
for k in ['lo2hi', 'hi2lo']:
    print(k, 'l', np.round(np.nanmean(res[k]['l'], 1), 1), '\n   w', np.round(np.nanmean(res[k]['w'], 1), 3))
print('surprise bins', bins, 'l', np.round(np.nanmean(res['surprise']['l'], 1), 1), 'w', np.round(np.nanmean(res['surprise']['w'], 1), 3))
print('regime lo/hi: |diff| %.1f vs %.1f; width disagreement %.3f vs %.3f' % (np.nanmean(res['regime_lo']['l']), np.nanmean(res['regime_hi']['l']),
      np.nanmean(res['regime_lo']['w']), np.nanmean(res['regime_hi']['w'])))
print('step bins', bins2, np.round(np.nanmean(res['step']['l'], 1), 1))
from scipy import stats
print('regime lo vs hi |diff| paired t', stats.ttest_rel(res['regime_lo']['l'], res['regime_hi']['l']))
# block start: is trial-0 disagreement ~ uniform (people start at random)? where do they start?
t0 = T[T.trial == 0]
print('trial-0 paddle location: circular R of betloc across all blocks %.3f; median |err_mean| at trial 0 = %.1f deg' %
      (circR(t0.betloc.to_numpy()), np.median(np.abs(t0.err_mean))))
print('trial-0 betloc most common values:', t0.betloc.round().value_counts().head(5).to_dict())
