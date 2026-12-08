"""Shared arrays for section 11 (same-sequence analyses). Import from the other scripts."""
import sys
sys.path.insert(0, '/Users/owenjz/Workspace/Docs/966/final/scratch/claude/shared')
from common import *  # noqa
from itertools import combinations

HERE = '/Users/owenjz/Workspace/Docs/966/final/scratch/claude/sec11_shared'
T, B = load()
B = B.sort_values(['sub', 'block']).reset_index(drop=True)
T = T.sort_values(['sub', 'block', 'trial']).reset_index(drop=True)
NB = len(B)
assert (T[['sub', 'block']].drop_duplicates().values == B[['sub', 'block']].values).all()

def arr(col):
    return T[col].to_numpy(float).reshape(NB, 100)

L, W, U, E, P = arr('betloc'), arr('large'), arr('upd_c'), arr('err_mean'), arr('pe')
OBS, HM, HI, NOISE = arr('obs'), arr('hmean'), arr('hi'), arr('noise')
SUB, SEQ_ID, BLK = B['sub'].to_numpy(), B['seq'].to_numpy(), B['block'].to_numpy()
SCORE = B['score'].to_numpy(float)
SEQS = np.arange(100)
BY_SEQ = {s: np.where(SEQ_ID == s)[0] for s in SEQS}   # block rows per sequence
NSEQ = np.array([len(BY_SEQ[s]) for s in SEQS])

def circmean(a, axis=0):
    r = np.deg2rad(a)
    return np.rad2deg(np.arctan2(np.nanmean(np.sin(r), axis), np.nanmean(np.cos(r), axis))) % 360

def circR(a, axis=0):
    r = np.deg2rad(a)
    return np.hypot(np.nanmean(np.sin(r), axis), np.nanmean(np.cos(r), axis))

def score_paddle(loc, large, obs):
    """Points for a block given paddle loc/width arrays (100,) and obs."""
    half = np.where(large > 0.5, 60.0, 30.0)
    hit = np.abs(cdiff(obs, loc)) <= half
    pts = np.where(hit, np.where(large > 0.5, 5, 10), -10)
    return 110 + pts.sum(), hit.mean()

def same_pairs():
    out = []
    for s in SEQS:
        for i, j in combinations(BY_SEQ[s], 2):
            out.append((i, j))
    return np.array(out)

def diff_pairs(n, seed=0):
    """Random pairs of blocks from different participants on different sequences."""
    rng = np.random.default_rng(seed)
    out = []
    while len(out) < n:
        i, j = rng.integers(0, NB, 2)
        if SUB[i] != SUB[j] and SEQ_ID[i] != SEQ_ID[j]:
            out.append((i, j))
    return np.array(out)

def corr(a, b):
    m = ~(np.isnan(a) | np.isnan(b))
    if m.sum() < 5:
        return np.nan
    return np.corrcoef(a[m], b[m])[0, 1]

def kappa(a, b):
    po = np.mean(a == b)
    pa, pb = a.mean(), b.mean()
    pe = pa * pb + (1 - pa) * (1 - pb)
    return (po - pe) / (1 - pe) if pe < 1 else np.nan
