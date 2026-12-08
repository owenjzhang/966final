"""P(high) by trial index across the 100 sequences vs simulated sets of 100 constrained sequences."""
from seqlib import *
rng = np.random.default_rng(21)
S, T, B = seqs(); HM, U, H, O = arrays(S)
p = (H == RHI).mean(0)
print('P(high) by trial: min %.2f (trial %d) max %.2f (trial %d), SD %.3f' % (p.min(), p.argmin(), p.max(), p.argmax(), p.std()))
sims = []
for _ in range(500):
    q = (sim_regimes(100, rng) == RHI).mean(0); sims.append((q.max() - q.min(), q.std()))
sims = np.array(sims)
print('sim range median %.2f 95%% [%.2f, %.2f]; SD median %.3f' % (np.median(sims[:, 0]), *np.percentile(sims[:, 0], [2.5, 97.5]), np.median(sims[:, 1])))
print('p(sim SD >= obs) %.3f' % (sims[:, 1] >= p.std()).mean())
# pooled over the 450 blocks (what participants actually got)
pb = T.groupby('trial').hi.mean(); print('450-block P(high) by trial: min %.2f max %.2f' % (pb.min(), pb.max()))
