"""Corrections pass: (1) extraction-matched share of complete runs of length 40 under the capped rule;
(2) PREDICTIVE trailing-window regime classifier: on trial t it uses the k beam-to-beam changes ending at
obs[t-1] (the information available before the paddle is set on trial t); truth = regime of trial t."""
from seqlib import *
rng = np.random.default_rng(31)
S, T, B = seqs(); HM, U, H, O = arrays(S)
# (1)
simA = sim_regimes(50000, rng)
comp = np.array([L for h in simA for (_, L, f, l) in runs_of(h) if not l])
print('sim complete-run share ==40: %.4f (n=%d); unconditional (15/16)^35 = %.4f' % ((comp == 40).mean(), len(comp), (15 / 16) ** 35))
# (2)
inc = cdiff(O[:, 1:], O[:, :-1])   # inc[:, j] = obs[j+1]-obs[j]
since = np.full(H.shape, 999)
for i in range(100):
    c = None
    for t in range(NT):
        if t > 0 and H[i, t] != H[i, t - 1]: c = 0
        elif c is not None: c += 1
        since[i, t] = 999 if c is None else c
rows = []
for k in [1, 3, 5, 10, 20]:
    for i in range(100):
        for t in range(k + 1, NT):
            D = inc[i, t - 1 - k:t - 1][None]   # changes obs[t-k]-obs[t-k-1] ... obs[t-1]-obs[t-2]
            l = llr_windows(D, k)[0]
            rows.append(dict(k=k, t=t, since=since[i, t], correct=(l > 0) == (H[i, t] == RHI)))
TW = pd.DataFrame(rows)
acc = TW[TW.since <= 30].groupby(['k', 'since']).correct.mean().unstack(0)
acc.to_csv(f'{SEC}/tables/trailing_window_PREDICTIVE_acc_vs_since_switch.csv')
print(acc.loc[[0, 1, 2, 3, 4, 5, 6, 8, 10, 15, 20]].round(3))
print('overall (t>=21):', TW[TW.t >= 21].groupby('k').correct.mean().round(4).to_dict())
