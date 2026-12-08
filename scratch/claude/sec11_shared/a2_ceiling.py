"""Leave-one-participant-out consensus: noise ceilings for location, update, tracking error and width."""
from core import *
# exclude trial 0 (paddle placed before any beam was seen: uninformative, often at the 0-deg default)
L, W, U, E, P, HI = L[:, 1:], W[:, 1:], U[:, 1:], E[:, 1:], P[:, 1:], HI[:, 1:]
NT = L.shape[1]
from itertools import combinations
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression

rng = np.random.default_rng(0)
MAXSUB = 30  # max random subsets of size k per held-out block

def cons(idx):
    """Consensus of blocks idx: circular mean loc, mean update, circular-mean err, mean width."""
    cl = circmean(L[idx], 0)
    cu = np.nanmean(U[idx], 0)
    ce = cdiff(circmean(E[idx] % 360, 0), 0)
    cw = W[idx].mean(0)
    return cl, cu, ce, cw

def metrics(i, idx):
    k = len(idx)
    cl, cu, ce, cw = cons(idx)
    m = ~np.isnan(U[i])
    dl = cdiff(L[i], cl)
    sst_u = np.sum((U[i][m] - U[i][m].mean()) ** 2)
    sst_e = np.sum((E[i] - E[i].mean()) ** 2)
    ps = (k * cw + 0.5) / (k + 1)           # Laplace-shrunk probability of large
    y = W[i]
    acc = np.where(cw == 0.5, 0.5, ((cw > 0.5) == (y > 0.5)).astype(float))
    return dict(k=k, mse_loc=np.mean(dl ** 2), mse_upd=np.mean((U[i][m] - cu[m]) ** 2), sst_upd=sst_u / m.sum(),
                mse_err=np.mean((E[i] - ce) ** 2), sst_err=sst_e / NT,
                r_upd=corr(U[i], cu), r_err=corr(E[i], ce),
                brier=np.mean((y - cw) ** 2), acc=acc.mean(),
                logloss=-np.mean(y * np.log(ps) + (1 - y) * np.log(1 - ps)))

rows = []
for s in SEQS:
    blocks = BY_SEQ[s]
    for i in blocks:
        others = [b for b in blocks if b != i]
        for k in range(1, len(others) + 1):
            combs = list(combinations(others, k))
            if len(combs) > MAXSUB:
                combs = [combs[c] for c in rng.choice(len(combs), MAXSUB, replace=False)]
            for c in combs:
                r = metrics(i, np.array(c)); r.update(i=i, sub=SUB[i], seq=s, nseq=len(blocks)); rows.append(r)
M = pd.DataFrame(rows)
M.to_csv(f'{HERE}/tables/consensus_by_k_raw.csv', index=False)

def summarise(M, label):
    g = M.groupby(['k', 'i']).mean(numeric_only=True).reset_index()      # average subsets
    g = g.groupby(['k', 'sub']).mean(numeric_only=True).reset_index()     # average blocks within participant
    out = []
    for k, d in g.groupby('k'):
        r2u = 1 - d.mse_upd / d.sst_upd; r2e = 1 - d.mse_err / d.sst_err
        out.append(dict(set=label, k=k, nsub=len(d), rmse_loc=np.sqrt(d.mse_loc.mean()), rmse_loc_sem=sem(np.sqrt(d.mse_loc)),
                        mse_loc=d.mse_loc.mean(), mse_upd=d.mse_upd.mean(), sst_upd=d.sst_upd.mean(),
                        R2_upd=r2u.mean(), R2_upd_sem=sem(r2u), r2_upd=(d.r_upd ** 2).mean(),
                        R2_err=r2e.mean(), R2_err_sem=sem(r2e), mse_err=d.mse_err.mean(), sst_err=d.sst_err.mean(),
                        brier=d.brier.mean(), acc=d.acc.mean(), acc_sem=sem(d.acc), logloss=d.logloss.mean()))
    return pd.DataFrame(out)

S_all = summarise(M, 'all')
S_fix = summarise(M[(M.nseq >= 7) & (M.k <= 6)], 'nseq>=7')
S = pd.concat([S_all, S_fix]); S.to_csv(f'{HERE}/tables/consensus_by_k.csv', index=False)
print(S.round(3).to_string())

# ---- extrapolation: MSE_k = a + b/k (exchangeable signal+noise model); fit on the fixed set
ext = []
for lab, Sx in [('all', S_all), ('nseq>=7', S_fix)]:
    Sx = Sx[Sx.nsub >= 10]
    X = np.c_[np.ones(len(Sx)), 1 / Sx.k]
    for col, sst in [('mse_loc', None), ('mse_upd', 'sst_upd'), ('mse_err', 'sst_err'), ('brier', None)]:
        a, b = np.linalg.lstsq(X, Sx[col].to_numpy(), rcond=None)[0]
        d = dict(set=lab, metric=col, a_inf=a, b=b)
        if col == 'mse_loc': d['rmse_inf'] = np.sqrt(a)
        if sst: d['R2_inf'] = 1 - a / Sx[sst].mean()
        ext.append(d)
EXT = pd.DataFrame(ext); EXT.to_csv(f'{HERE}/tables/consensus_extrapolation.csv', index=False)
print(EXT.round(3).to_string())

# ---- Spearman-Brown style check: pairwise correlation r1 is the k->inf limit of corr^2
P1 = M[M.k == 1].groupby('sub')[['r_upd', 'r_err']].mean()
print('pairwise r (k=1) upd/err, per-sub mean:', P1.mean().round(3).to_dict())

# ================= style vs noise (using all other participants, k = n-1) =================
full = []
for s in SEQS:
    blocks = BY_SEQ[s]
    if len(blocks) < 2: continue
    for i in blocks:
        others = np.array([b for b in blocks if b != i])
        cl, cu, ce, cw = cons(others)
        cl_next = np.r_[cl[1:], np.nan]
        tgt = cdiff(cl_next, L[i]); tgt[-1] = np.nan     # where the crowd goes next, relative to my current paddle
        for t in range(NT):
            full.append((i, SUB[i], s, len(others), t, U[i, t], cu[t], tgt[t], P[i, t], E[i, t], ce[t],
                         W[i, t], cw[t], HI[i, t], W[i, t - 1] if t > 0 else np.nan, L[i, t], cl[t]))
F = pd.DataFrame(full, columns=['i', 'sub', 'seq', 'nothers', 't', 'upd', 'cu', 'tgt', 'pe', 'err', 'ce',
                                'w', 'cw', 'hi', 'prevw', 'loc', 'cl'])
F.to_csv(f'{HERE}/tables/consensus_full_trials.csv', index=False)

def cv_by_block(d, fit, pred):
    """leave-one-block-out within participant"""
    out = np.full(len(d), np.nan)
    for b in d.i.unique():
        tr, te = d.i != b, d.i == b
        out[te.values] = pred(fit(d[tr]), d[te])
    return out

def lsq_fit(cols):
    def fit(d):
        d = d.dropna(subset=['upd'] + cols)
        return np.linalg.lstsq(d[cols].to_numpy(), d.upd.to_numpy(), rcond=None)[0]
    def pred(w, d):
        return d[cols].to_numpy() @ w
    return fit, pred

def lsq_fit_y(y, cols, intercept=False):
    def fit(d):
        d = d.dropna(subset=[y] + cols)
        X = d[cols].to_numpy();  X = np.c_[np.ones(len(X)), X] if intercept else X
        return np.linalg.lstsq(X, d[y].to_numpy(), rcond=None)[0]
    def pred(w, d):
        X = d[cols].to_numpy();  X = np.c_[np.ones(len(X)), X] if intercept else X
        return X @ w
    return fit, pred

res = []
for sub, d in F.groupby('sub'):
    d = d.reset_index(drop=True)
    du = d.dropna(subset=['upd', 'tgt', 'pe'])
    sst = np.mean((du.upd - du.upd.mean()) ** 2)
    def r2(pr, y=du.upd): return 1 - np.nanmean((y - pr) ** 2) / np.nanmean((y - np.nanmean(y)) ** 2)
    r = dict(sub=sub, nblocks=d.i.nunique())
    r['upd_cons_raw'] = r2(du.cu.to_numpy())
    r['upd_cons_scaled'] = r2(cv_by_block(du, *lsq_fit(['cu'])))
    r['upd_target_scaled'] = r2(cv_by_block(du, *lsq_fit(['tgt'])))
    r['upd_own_delta'] = r2(cv_by_block(du, *lsq_fit(['pe'])))
    r['upd_delta_plus_target'] = r2(cv_by_block(du, *lsq_fit(['pe', 'tgt'])))
    r['upd_gain_cons'] = np.linalg.lstsq(du[['cu']].to_numpy(), du.upd.to_numpy(), rcond=None)[0][0]
    # tracking error
    de = d.dropna(subset=['err', 'ce'])
    r['err_cons_raw'] = r2(de.ce.to_numpy(), de.err)
    r['err_cons_scaled'] = r2(cv_by_block(de, *lsq_fit_y('err', ['ce'], True)), de.err)
    # width
    y = d.w.to_numpy()
    def wmet(p, tag, mask=None):
        mk = np.ones(len(y), bool) if mask is None else mask
        pp = np.clip(p[mk], 1e-3, 1 - 1e-3); yy = y[mk]
        r[f'w_{tag}_acc'] = np.mean((pp > 0.5) == (yy > 0.5))
        r[f'w_{tag}_ll'] = -np.mean(yy * np.log(pp) + (1 - yy) * np.log(1 - pp))
        r[f'w_{tag}_auc'] = roc_auc_score(yy, pp) if 0 < yy.mean() < 1 else np.nan
    k = d.nothers.to_numpy()
    wmet((k * d.cw.to_numpy() + 0.5) / (k + 1), 'cons')
    # base rate only (own other blocks)
    br = cv_by_block(d, lambda q: q.w.mean(), lambda w, q: np.full(len(q), w))
    wmet(br, 'base')
    # own base rate + consensus (logistic on logit consensus)
    d['lc'] = np.log(((k * d.cw + 0.5) / (k + 1)) / (1 - (k * d.cw + 0.5) / (k + 1)))
    def lfit(cols):
        def fit(q):
            if q.w.nunique() < 2: return ('const', q.w.mean())
            return ('lr', LogisticRegression(C=1e4).fit(q[cols].to_numpy(), q.w.to_numpy()))
        def pred(m, q):
            return np.full(len(q), m[1]) if m[0] == 'const' else m[1].predict_proba(q[cols].to_numpy())[:, 1]
        return fit, pred
    wmet(cv_by_block(d, *lfit(['lc'])), 'base_cons')
    wmet(cv_by_block(d, *lfit(['hi'])), 'base_regime')
    dd = d.copy(); dd['prevw'] = dd.prevw.fillna(dd.w.mean())
    wmet(cv_by_block(dd, *lfit(['lc', 'prevw'])), 'base_cons_prev')
    r['w_rate'] = y.mean()
    res.append(r)
R = pd.DataFrame(res); R.to_csv(f'{HERE}/tables/style_vs_noise_per_sub.csv', index=False)
summ = pd.DataFrame(dict(mean=R.mean(numeric_only=True), sem=R.apply(lambda c: sem(c) if c.dtype != object else np.nan),
                         median=R.median(numeric_only=True), min=R.min(numeric_only=True), max=R.max(numeric_only=True)))
summ.to_csv(f'{HERE}/tables/style_vs_noise_summary.csv')
print(summ.round(3).to_string())
