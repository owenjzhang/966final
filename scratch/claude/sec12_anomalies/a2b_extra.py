"""Extra checks: miss-run lengths vs iid shuffle, late-session decline vs sequence difficulty. Appends to work/a2b_log.txt"""
import sys; sys.path.insert(0, '/Users/owenjz/Workspace/Docs/966/final/scratch/claude/shared')
from common import *
T = pd.read_pickle('work/T.pkl'); BL = pd.read_pickle('work/BL.pkl')
rng = np.random.default_rng(0)
def longest(a):
    best = cur = 0
    for v in a:
        cur = cur + 1 if v else 0; best = max(best, cur)
    return best
obs_mx, sim_mx, p = [], [], []
for s, d in T.groupby('sub'):
    miss = [(x.hit.values == 0) for _, x in d.groupby('block')]
    o = max(longest(m) for m in miss)
    sims = np.array([max(longest(rng.permutation(m)) for m in miss) for _ in range(300)])
    obs_mx.append(o); sim_mx.append(np.median(sims)); p.append(np.mean(sims >= o))
R = pd.DataFrame(dict(sub=range(30), obs=obs_mx, shuffle_median=sim_mx, p_ge=p))
print('longest miss run per sub vs within-block shuffle of hit/miss:'); print(R.T.round(2).to_string())
print('subs with p<0.05:', R[R.p_ge < .05]['sub'].tolist(), ' mean obs-shuffle', (R.obs - R.shuffle_median).mean().round(2))
R.to_csv('tables/miss_run_vs_shuffle.csv', index=False)
# sequence-adjusted score: subtract mean score of the same seq among the other participants (raw points)
g = BL.groupby('seq').score
BL['seq_loo_score'] = (g.transform('sum') - BL.score) / (BL.seq_n - 1)
BL['adj'] = BL.score - BL.seq_loo_score
e = BL[BL.block < 3].groupby('sub').adj.mean(); l = BL[BL.block >= 12].groupby('sub').adj.mean()
print('seq-adjusted late-minus-early (pts):', (l - e).round(0)[[18, 19, 26]].to_dict(), 'mean', (l - e).mean().round(1))
print('rho(z_score, seq_loo_z):', BL[['z_score', 'seq_loo_z']].corr(method='spearman').iloc[0, 1].round(3))

