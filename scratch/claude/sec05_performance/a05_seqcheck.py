"""Cross-check of the sequence share of block-score variance: pairs of blocks with the same seq from different participants."""
import sys; sys.path.insert(0, '/Users/owenjz/Workspace/Docs/966/final/scratch/claude/shared')
from common import *
from scipy import stats
OUT = f'{WORK}/sec05_performance'
BM = pd.read_csv(f'{OUT}/tables/block_metrics.csv')
# residualise score on participant mean (and block linear trend) then correlate same-seq pairs
BM['res'] = BM.score - BM.groupby('sub').score.transform('mean')
rng = np.random.default_rng(0)
a, b = [], []
for q, g in BM.groupby('seq'):
    v = g.res.values
    for i in range(len(v)):
        for j in range(i + 1, len(v)):
            a.append(v[i]); b.append(v[j])
a, b = np.array(a), np.array(b)
x = np.r_[a, b]; y = np.r_[b, a]   # symmetric (intraclass) correlation
print('n same-seq pairs', len(a), ' intraclass r of participant-centred block score', np.corrcoef(x, y)[0, 1])
# null: random pairs
perm = []
for k in range(200):
    s = rng.permutation(BM.seq.values); BB = BM.assign(seq=s)
    aa, bb = [], []
    for q, g in BB.groupby('seq'):
        v = g.res.values
        for i in range(len(v)):
            for j in range(i + 1, len(v)): aa.append(v[i]); bb.append(v[j])
    aa, bb = np.array(aa), np.array(bb); perm.append(np.corrcoef(np.r_[aa, bb], np.r_[bb, aa])[0, 1])
print('permutation null r: mean %.3f, 97.5%% %.3f' % (np.mean(perm), np.percentile(perm, 97.5)))
# the best and worst sequences
sq = BM.groupby('seq').agg(res=('res', 'mean'), n=('res', 'size'))
sq2 = sq[sq.n >= 3].sort_values('res')
print('easiest/hardest seqs used >=3 times (participant-centred mean score):'); print(sq2.head(3)); print(sq2.tail(3))
# raw (not participant-centred) block scores
a, b = [], []
for q, g in BM.groupby('seq'):
    v = g.score.values
    for i in range(len(v)):
        for j in range(i + 1, len(v)): a.append(v[i]); b.append(v[j])
a, b = np.array(a), np.array(b)
print('raw block score same-seq intraclass r', np.corrcoef(np.r_[a, b], np.r_[b, a])[0, 1], 'n pairs', len(a))
