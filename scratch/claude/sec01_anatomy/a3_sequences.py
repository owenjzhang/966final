"""Section 1, part 3: the sequence-reuse design. Builds sequence IDs from the raw JSON, checks them against
shared/rw_blocks.csv, and characterises assignment (viewers per sequence, repeats, block-position structure,
pairwise overlap) against a random-assignment null (each participant draws 15 of 100 without replacement)."""
import sys, os, itertools
import numpy as np, pandas as pd
from scipy import stats
sys.path.insert(0, '/Users/owenjz/Workspace/Docs/966/final/scratch/claude/shared')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import load, cdiff
OUT = os.path.dirname(os.path.abspath(__file__))
R = pd.read_pickle(f'{OUT}/tables/_R.pkl')
rng = np.random.default_rng(1)

# sequence identity from the full generative triple, exact floats
g = R.groupby(['sub', 'block'], sort=True)
trip = g.apply(lambda d: (tuple(d.obs), tuple(d.hmean), tuple(d.hsd)), include_groups=False)
obsk = g.obs.apply(tuple)
print('distinct obs:', obsk.nunique(), ' distinct (obs,hmean,hsd):', trip.nunique(),
      ' distinct hmean:', g.hmean.apply(tuple).nunique(), ' distinct hsd:', g.hsd.apply(tuple).nunique())
ids = {k: i for i, k in enumerate(pd.unique(obsk.values))}     # order of first appearance (sub 0 block 0, ...)
S = obsk.map(ids).rename('seq').reset_index()
_, Bsh = load()
chk = S.merge(Bsh[['sub', 'block', 'seq']], on=['sub', 'block'], suffixes=('', '_shared'))
print('matches shared seq IDs:', (chk.seq == chk.seq_shared).all())
# also check: do distinct sequences share their noise vectors (obs-hmean) or are some rotations of another?
noise = R.assign(n=cdiff(R.obs, R.hmean)).groupby(['sub', 'block']).n.apply(lambda x: tuple(np.round(x, 6)))
print('distinct noise vectors (obs - hmean):', noise.nunique())
first = R[R.trial == 0].merge(S, on=['sub', 'block']).drop_duplicates('seq')
print('distinct hmean[0] values among the 100 sequences:', first.hmean.nunique(), '; hsd[0]=30 fraction', (first.hsd == 30).mean())

M = S.pivot(index='sub', columns='block', values='seq').values      # 30 x 15
np.save(f'{OUT}/tables/assignment_matrix.npy', M)
pd.DataFrame(M).to_csv(f'{OUT}/tables/assignment_matrix.csv')
print('participant 0 sequences:', M[0].tolist(), '(0..14 by construction of first-appearance IDs)')
rep = [15 - len(set(r)) for r in M]
print('within-participant repeats:', sum(rep))
cnt = np.bincount(M.ravel(), minlength=100)
print('viewers per sequence: min', cnt.min(), 'max', cnt.max(), 'mean', cnt.mean(), 'sd', cnt.std(ddof=1).round(3),
      'distribution', dict(zip(*np.unique(cnt, return_counts=True))))

# null: 30 independent draws of 15-of-100 without replacement
def null_draw():
    return np.array([rng.choice(100, 15, replace=False) for _ in range(30)])
NS = 5000
null_sd, null_max, null_min, null_cnt_hist, null_overlap_mean, null_overlap_sd, null_zero_seen = [], [], [], [], [], [], []
def overlaps(A):
    sets = [set(r) for r in A]
    return np.array([len(a & b) for a, b in itertools.combinations(sets, 2)])
for _ in range(NS):
    A = null_draw(); c = np.bincount(A.ravel(), minlength=100)
    null_sd.append(c.std(ddof=1)); null_max.append(c.max()); null_min.append(c.min())
    null_cnt_hist.append(np.bincount(c, minlength=16)[:16])
    if _ < 2000:
        o = overlaps(A); null_overlap_mean.append(o.mean()); null_overlap_sd.append(o.std())
null_sd = np.array(null_sd); null_cnt_hist = np.array(null_cnt_hist)
print(f'SD of viewers/seq: observed {cnt.std(ddof=1):.3f}; null mean {null_sd.mean():.3f} [2.5,97.5]% '
      f'{np.percentile(null_sd, [2.5, 97.5]).round(3)}; one-sided p(null<=obs)={np.mean(null_sd <= cnt.std(ddof=1)):.4f}')
print(f'max viewers: observed {cnt.max()}, null 95% range {np.percentile(null_max, [2.5, 97.5])}; min observed {cnt.min()}, '
      f'null 95% {np.percentile(null_min, [2.5, 97.5])}')
pd.DataFrame({'n_viewers': np.arange(16), 'observed_n_seqs': np.bincount(cnt, minlength=16)[:16],
              'null_expected_n_seqs': null_cnt_hist.mean(0).round(2),
              'binomial_30_0.15_expected': (100 * stats.binom.pmf(np.arange(16), 30, 0.15)).round(2)}).to_csv(
    f'{OUT}/tables/viewers_per_sequence.csv', index=False)
np.save(f'{OUT}/tables/null_cnt_hist.npy', null_cnt_hist.mean(0))

# pairwise overlap
o = overlaps(M)
print(f'pairwise shared sequences over {len(o)} participant pairs: mean {o.mean():.3f} (null expectation 15*15/100 = 2.25; '
      f'null sim mean {np.mean(null_overlap_mean):.3f}), sd {o.std():.3f} (null {np.mean(null_overlap_sd):.3f}), '
      f'range {o.min()}-{o.max()}, distribution {dict(zip(*np.unique(o, return_counts=True)))}')
print('pairs sharing zero sequences:', (o == 0).sum(), f'({(o==0).mean():.1%}); hypergeom P(0)={stats.hypergeom.pmf(0,100,15,15):.3f}')
np.save(f'{OUT}/tables/pair_overlap.npy', o)
hg = stats.hypergeom.pmf(np.arange(16), 100, 15, 15)
pd.DataFrame({'shared': np.arange(10), 'observed_pairs': np.bincount(o, minlength=10)[:10],
              'hypergeom_expected_pairs': (len(o) * hg[:10]).round(1)}).to_csv(f'{OUT}/tables/pair_overlap.csv', index=False)
# chi-square goodness of fit of overlap vs hypergeometric (pairs not independent: descriptive only)

# block-position structure
pos = {s: [] for s in range(100)}
for i in range(30):
    for j in range(15): pos[M[i, j]].append(j)
# 1) same sequence at same block position for different participants?
same_pos_pairs = sum(sum(1 for a, b in itertools.combinations(v, 2) if a == b) for v in pos.values())
all_pairs = sum(len(v) * (len(v) - 1) // 2 for v in pos.values())
print(f'pairs of viewings of the same sequence: {all_pairs}; at the same block position: {same_pos_pairs} '
      f'({same_pos_pairs/all_pairs:.3f}; chance 1/15 = {1/15:.3f})')
# 2) does sequence identity predict block position? permutation test on Kruskal-like stat:
def pos_stat(M):
    df = pd.DataFrame({'seq': M.ravel(), 'pos': np.tile(np.arange(15), 30)})
    gm = df.groupby('seq').pos; return ((gm.mean() - 7) ** 2 * gm.size()).sum()
obs_stat = pos_stat(M)
perm = []
for _ in range(2000):
    P = np.array([rng.permutation(r) for r in M]); perm.append(pos_stat(P))
print(f'block-position dependence (between-seq SS of mean position): obs {obs_stat:.1f}, permutation mean {np.mean(perm):.1f}, '
      f'p = {np.mean(np.array(perm) >= obs_stat):.3f}')
# 3) relation between block position and sequence properties (hi fraction, hmean step SD) — design balance
props = R.merge(S, on=['sub', 'block']).groupby('seq').agg(hi=('hsd', lambda x: (x == 30).mean()),
                                                           h0=('hsd', 'first'))
props = props[~props.index.duplicated()]
seqprop = R.merge(S, on=['sub', 'block']).drop_duplicates(['seq', 'trial']).groupby('seq').hsd.apply(lambda x: (x == 30).mean())
print('fraction of high-variance trials per sequence (100 seqs): mean', seqprop.mean().round(3), 'sd', seqprop.std().round(3),
      'range', seqprop.min().round(2), seqprop.max().round(2))
hiM = seqprop.values[M]
per_sub_hi = hiM.mean(1)
null_per_sub = np.array([seqprop.values[rng.choice(100, 15, replace=False)].mean() for _ in range(20000)])
print(f'per-participant mean hi-fraction over their 15 seqs: sd across participants {per_sub_hi.std(ddof=1):.4f}; '
      f'null sd {null_per_sub.std(ddof=1):.4f} -> no stratification/balancing if similar; range {per_sub_hi.min():.3f}-{per_sub_hi.max():.3f}')
r_pos, p_pos = stats.spearmanr(np.tile(np.arange(15), 30), hiM.ravel())
print(f'spearman(block position, hi-fraction of the sequence) = {r_pos:.3f}, p = {p_pos:.3f} (n=450 blocks)')
# 4) do participants in subjects.csv order show structure (e.g. consecutive participants share more)?
sets = [set(r) for r in M]
adj = np.mean([len(sets[i] & sets[i + 1]) for i in range(29)])
print(f'mean overlap of consecutive participants in subjects.csv order: {adj:.2f} (all-pairs {o.mean():.2f})')
# 5) how many of the 100 sequences were seen by >= k participants
for k in [1, 2, 3, 5, 8]:
    print(f'  sequences seen by >= {k} participants: {(cnt >= k).sum()}')
print('trials covered by sequences seen by >=3 participants:', int(cnt[cnt >= 3].sum() * 100), 'of 45000')
# 6) does every participant share at least one sequence with every other? per-participant number of partners
partners = [sum(1 for j in range(30) if j != i and sets[i] & sets[j]) for i in range(30)]
print('per-participant number of other participants sharing >=1 sequence: min', min(partners), 'median', np.median(partners), 'max', max(partners))
pd.DataFrame({'seq': np.arange(100), 'n_viewers': cnt, 'hi_frac': seqprop.values,
              'positions': [','.join(map(str, sorted(pos[s]))) for s in range(100)]}).to_csv(f'{OUT}/tables/sequences.csv', index=False)
# 7) the response diversity on shared sequences: are two participants' paddle sequences ever identical? (sanity)
print('distinct betloc vectors over 450 blocks:', R.groupby(['sub', 'block']).betloc.apply(tuple).nunique())
S.to_csv(f'{OUT}/tables/seq_ids.csv', index=False)

# 8) is the pool really 100? If each participant drew 15 of N pooled sequences, how likely is it to observe
#    exactly 100 distinct ones (and no sequence unseen... unknowable)? Simulated P(distinct == 100 | N).
print('\nPool-size check: P(observe exactly 100 distinct | pool N), 4000 sims each')
pool = []
for N in [100, 101, 102, 103, 105, 110, 120]:
    d = np.array([len(np.unique(np.concatenate([rng.choice(N, 15, replace=False) for _ in range(30)]))) for _ in range(4000)])
    pool.append(dict(N=N, P_exactly_100=np.mean(d == 100), mean_distinct=d.mean()))
    print(f'  N={N}: P(distinct==100)={np.mean(d==100):.3f}, E[distinct]={d.mean():.2f}')
pd.DataFrame(pool).to_csv(f'{OUT}/tables/pool_size_check.csv', index=False)
