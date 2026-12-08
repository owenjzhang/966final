"""Pairwise agreement between blocks: same sequence vs different sequences."""
from core import *
# exclude trial 0 (paddle placed before any beam was seen: uninformative, often at the 0-deg default)
L, W, U, E, P, HI = L[:, 1:], W[:, 1:], U[:, 1:], E[:, 1:], P[:, 1:], HI[:, 1:]
NT = L.shape[1]

SP = same_pairs()
DP = diff_pairs(4000, seed=1)
print('same-seq pairs', len(SP), 'diff pairs', len(DP))

def pair_stats(pairs, kind):
    rows = []
    for i, j in pairs:
        d = np.abs(cdiff(L[i], L[j]))
        agree = (W[i] == W[j]).mean()
        # base-rate-preserving null for agreement: p_i p_j + (1-p_i)(1-p_j) from the two blocks' own rates
        pi, pj = W[i].mean(), W[j].mean()
        rows.append(dict(kind=kind, i=i, j=j, sub_i=SUB[i], sub_j=SUB[j],
                         med_absdiff=np.median(d), mean_absdiff=d.mean(), rms_diff=np.sqrt((d ** 2).mean()),
                         frac_within30=(d <= 30).mean(),
                         r_err=corr(E[i], E[j]), r_upd=corr(U[i], U[j]), r_pe=corr(P[i], P[j]),
                         w_agree=agree, w_agree_null=pi * pj + (1 - pi) * (1 - pj),
                         w_kappa=kappa(W[i], W[j]),
                         w_kappa_hi=np.nanmean([kappa(W[i], HI[i]), kappa(W[j], HI[j])]),
                         w_agree_hi=np.mean([(W[i] == HI[i]).mean(), (W[j] == HI[j]).mean()])))
    return pd.DataFrame(rows)

S = pair_stats(SP, 'same'); D = pair_stats(DP, 'diff')
A = pd.concat([S, D]); A.to_csv(f'{HERE}/tables/pair_stats.csv', index=False)

# pooled trial-level distribution of |paddle difference|
dsame = np.concatenate([np.abs(cdiff(L[i], L[j])) for i, j in SP])
ddiff = np.concatenate([np.abs(cdiff(L[i], L[j])) for i, j in DP])
np.save(f'{HERE}/tables/absdiff_same.npy', dsame); np.save(f'{HERE}/tables/absdiff_diff.npy', ddiff)

# per-participant averages (participant = unit): average over all pairs involving that participant
def per_sub(df):
    long = pd.concat([df.assign(s=df.sub_i), df.assign(s=df.sub_j)])
    return long.groupby('s').mean(numeric_only=True)

PS, PD = per_sub(S), per_sub(D)
cols = ['med_absdiff', 'mean_absdiff', 'frac_within30', 'r_err', 'r_upd', 'r_pe', 'w_agree', 'w_agree_null', 'w_kappa', 'w_kappa_hi', 'w_agree_hi']
out = []
for c in cols:
    out.append(dict(metric=c, same_mean=PS[c].mean(), same_sem=sem(PS[c]), diff_mean=PD[c].mean(), diff_sem=sem(PD[c]),
                    pooled_same_median=S[c].median(), pooled_diff_median=D[c].median()))
O = pd.DataFrame(out); O.to_csv(f'{HERE}/tables/pair_summary_per_sub.csv', index=False)
print(O.round(3).to_string())
print('pooled trial |diff| median same/diff:', np.median(dsame), np.median(ddiff), ' within 30:', (dsame <= 30).mean(), (ddiff <= 30).mean())
from scipy import stats
print('kappa pair vs kappa hi (per-sub, paired t):', stats.ttest_rel(PS.w_kappa, PS.w_kappa_hi))
print('agree vs base-rate null (per sub):', stats.ttest_rel(PS.w_agree, PS.w_agree_null))
# a regime-preserving null for width: two independent agents each reading the regime
# expected kappa between i and j if both only responded to hi with their own hit/false alarm rates
rows = []
for i, j in SP:
    h = HI[i].astype(bool)
    pi1, pi0 = W[i][h].mean() if h.any() else np.nan, W[i][~h].mean() if (~h).any() else np.nan
    pj1, pj0 = W[j][h].mean() if h.any() else np.nan, W[j][~h].mean() if (~h).any() else np.nan
    fh = h.mean()
    po = fh * (pi1 * pj1 + (1 - pi1) * (1 - pj1)) + (1 - fh) * (pi0 * pj0 + (1 - pi0) * (1 - pj0))
    # conditional-on-regime agreement observed
    rows.append(dict(sub_i=SUB[i], sub_j=SUB[j], agree=(W[i] == W[j]).mean(), agree_regime_null=np.nan_to_num(po, nan=np.nan)))
R = pd.DataFrame(rows).dropna()
RS = per_sub(R)
print('width agreement observed vs regime-only null (per sub):', RS.agree.mean(), RS.agree_regime_null.mean(), stats.ttest_rel(RS.agree, RS.agree_regime_null))
pd.DataFrame(dict(agree=RS.agree, regime_null=RS.agree_regime_null)).to_csv(f'{HERE}/tables/width_regime_null_per_sub.csv')
PS.to_csv(f'{HERE}/tables/pair_same_per_sub.csv'); PD.to_csv(f'{HERE}/tables/pair_diff_per_sub.csv')
