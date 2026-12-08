"""Variance decomposition of trial-level width choice and update into participant / block / stimulus-locked / idiosyncratic,
plus within-block AUC of the consensus width predictor."""
from core import *
# exclude trial 0 (paddle placed before any beam was seen: uninformative, often at the 0-deg default)
L, W, U, E, P, HI = L[:, 1:], W[:, 1:], U[:, 1:], E[:, 1:], P[:, 1:], HI[:, 1:]
NT = L.shape[1]
from sklearn.metrics import roc_auc_score

SP = same_pairs()

def decomp(X, name):
    """X: (NB,100). shares of total trial variance."""
    m = ~np.isnan(X)
    tot = np.nanvar(X)
    grand = np.nanmean(X)
    submean = np.array([np.nanmean(X[SUB == s]) for s in range(30)])
    blkmean = np.nanmean(X, 1)
    v_sub = np.nanmean((submean[SUB][:, None] + 0 * X - grand)[m] ** 2)
    v_blk = np.nanmean(((blkmean - submean[SUB])[:, None] + 0 * X)[m] ** 2)
    Xc = X - blkmean[:, None]
    v_within = np.nanmean(Xc[m] ** 2)
    # stimulus-locked share of the within-block variance = mean pairwise covariance / variance (ICC) on same-seq pairs
    cov = [np.nanmean(Xc[i] * Xc[j]) for i, j in SP]
    # variance-share estimator: mean pair covariance / mean within-block variance (arithmetic mean of the two blocks).
    # (The geometric-mean version used earlier inflates the ICC when many blocks have zero within-block variance.)
    var = [0.5 * (np.nanmean(Xc[i] ** 2) + np.nanmean(Xc[j] ** 2)) for i, j in SP]
    icc = np.nanmean(cov) / np.nanmean(var)
    var_g = [np.sqrt(np.nanmean(Xc[i] ** 2) * np.nanmean(Xc[j] ** 2)) for i, j in SP]
    icc_geo = np.nanmean(cov) / np.nanmean(var_g)
    # also the block-mean part: are block means shared across people on the same sequence?
    bm = blkmean - submean[SUB]
    bcov = np.mean([bm[i] * bm[j] for i, j in SP]); bvar = np.mean(bm ** 2)
    out = dict(var=name, total=tot, participant=v_sub / tot, block_within_participant=v_blk / tot,
               block_mean_shared_by_seq=(bcov / bvar) * v_blk / tot,
               within_block=v_within / tot, within_stim_locked=icc * v_within / tot, within_idiosyncratic=(1 - icc) * v_within / tot,
               icc_within=icc, icc_within_geometric=icc_geo, icc_blockmean=bcov / bvar)
    return out

D = pd.DataFrame([decomp(W, 'large'), decomp(U, 'upd_c'), decomp(E, 'err_mean'), decomp(np.abs(E), '|err_mean|')])
D.to_csv(f'{HERE}/tables/trial_variance_decomposition.csv', index=False)
print(D.round(3).T.to_string())

# within-block AUC: does the consensus of others rank the held-out participant's trials (large vs small)?
F = pd.read_csv(f'{HERE}/tables/consensus_full_trials.csv')
rows = []
for (sub, i), d in F.groupby(['sub', 'i']):
    if 0 < d.w.mean() < 1 and d.cw.nunique() > 1:
        rows.append(dict(sub=sub, i=i, auc_cons=roc_auc_score(d.w, d.cw), auc_hi=roc_auc_score(d.w, d.hi) if 0 < d.hi.mean() < 1 else np.nan))
A = pd.DataFrame(rows).groupby('sub').mean()
print('within-block AUC consensus vs regime (per-sub mean ± sem, n=%d):' % len(A), A.auc_cons.mean(), sem(A.auc_cons), A.auc_hi.mean(), sem(A.auc_hi))
from scipy import stats
print(stats.ttest_rel(A.auc_cons, A.auc_hi, nan_policy='omit'))
frac_const = np.mean([(W[i].mean() in (0, 1)) for i in range(NB)])
print('fraction of blocks with a single width throughout:', frac_const)
A.to_csv(f'{HERE}/tables/width_within_block_auc.csv')
# consensus width vs regime: is the crowd's fraction of large more regime-aligned than individuals?
rows = []
for s in SEQS:
    bl = BY_SEQ[s]
    if len(bl) < 4: continue
    cw = W[bl].mean(0); h = HI[bl[0]]
    if 0 < h.mean() < 1:
        rows.append(dict(seq=s, n=len(bl), auc_crowd=roc_auc_score(h, cw),
                         auc_indiv=np.nanmean([roc_auc_score(h, W[b]) if W[b].std() > 0 else np.nan for b in bl])))
C2 = pd.DataFrame(rows); C2.to_csv(f'{HERE}/tables/crowd_width_vs_regime.csv', index=False)
print('regime-discrimination AUC: crowd fraction large vs individual (seqs n>=4):', C2.auc_crowd.mean(), C2.auc_indiv.mean(), len(C2))
