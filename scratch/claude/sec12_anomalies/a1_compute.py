"""Section 12 — anomalies, lapses, outliers. Step 1: enrich the trial table, find episodes, runs, blocks.
Writes work/T.pkl, work/E.pkl (episodes), tables/*.csv.  Run: python3 a1_compute.py"""
import sys, os
sys.path.insert(0, '/Users/owenjz/Workspace/Docs/966/final/scratch/claude/shared')
from common import *

HERE = os.path.dirname(os.path.abspath(__file__))
os.makedirs(f'{HERE}/work', exist_ok=True); os.makedirs(f'{HERE}/tables', exist_ok=True)
T, B = load()
T = T.sort_values(['sub', 'block', 'trial']).reset_index(drop=True)
grp = T.groupby(['sub', 'block'])
T['abserr'] = T.err_mean.abs()
T['abspe'] = T.pe.abs()
T['kb'] = T['sub'].map(T.groupby('sub').on_grid.mean() > 0.5).astype(int)
T['nomove'] = (T.upd_c.abs() < 0.01).astype(float).where(T.upd_c.notna())
T['upd_in'] = grp.upd_c.shift(1)               # move that brought the paddle to its trial-t position
T['nomove_in'] = (T.upd_in.abs() < 0.01).astype(float).where(T.upd_in.notna())
T['prev_obs'] = grp.obs.shift(1)
T['prev_noise'] = grp.noise.shift(1).abs()
T['dist_prevobs'] = np.abs(cdiff(T.betloc, T.prev_obs))   # paddle(t) vs beam(t-1)
T['next_betloc'] = grp.betloc.shift(-1)
T['next_raw'] = grp.betloc_raw.shift(-1)

# ---------- known-regime steady-state-free Kalman filter benchmark (q=15^2, r=hsd^2), mean of next beam ----------
def kf_block(o, hsd):
    mu = np.full(100, np.nan); m = o[0]; P = hsd[0] ** 2
    for t in range(1, 100):
        P = P + 15.0 ** 2; mu[t] = m
        K = P / (P + hsd[t] ** 2); m = (m + K * cdiff(o[t], m)) % 360; P = (1 - K) * P
    return mu
T['kf'] = np.concatenate([kf_block(d.obs.values, d.hsd.values) for _, d in T.groupby(['sub', 'block'])])
T['kf_abserr'] = np.abs(cdiff(T.kf, T.hmean))

# ---------- acquisition: first trial of the block with |err_mean| <= 30 ----------
acq = T.assign(ok=T.abserr <= 30).groupby(['sub', 'block']).ok.apply(lambda x: int(np.argmax(x.values)) if x.any() else 100)
T = T.merge(acq.rename('acq').reset_index(), on=['sub', 'block'])
T['preacq'] = (T.trial < T.acq).astype(int)

# ---------- mid-block error episodes: maximal runs of |err_mean| > 60 after acquisition ----------
T['g60'] = (T.abserr > 60) & (T.preacq == 0)
eps = []
for (s, b), d in T.groupby(['sub', 'block']):
    g = d.g60.values; i = 0
    while i < 100:
        if not g[i]: i += 1; continue
        j = i
        while j < 100 and g[j]: j += 1
        r0 = d.iloc[i]; seg = d.iloc[i:j]
        before = d.iloc[i - 1] if i > 0 else None
        # did the paddle come back next to its pre-episode position right after a one-trial excursion?
        back = np.nan
        if j < 100 and i > 0:
            back = abs(cdiff(d.betloc.values[j], d.betloc.values[i - 1]))
        eps.append(dict(sub=s, block=b, seq=r0.seq, start=i, len=j - i, end=j - 1,
                        maxerr=seg.abserr.max(), meanerr=seg.abserr.mean(),
                        upd_in=r0.upd_in, dist_prevobs=r0.dist_prevobs, prev_noise=r0.prev_noise,
                        n_nomove_in=int((seg.upd_in.abs() < 0.01).sum()),
                        hi_frac=seg.hi.mean(), hmean_drift=abs(cdiff(seg.hmean.values[-1], before.hmean)) if before is not None else np.nan,
                        prev_abserr=before.abserr if before is not None else np.nan,
                        back_dist=back, censored=int(j == 100), kb=r0.kb,
                        n_miss=int((seg.hit == 0).sum())))
        i = j
E = pd.DataFrame(eps)

def classify(e):
    # order matters
    if e.dist_prevobs <= 30:
        return 'chase'          # paddle went to (near) the last beam, which was an outlier -> big error vs mean
    if abs(e.upd_in) < 0.01:
        return 'parked'         # paddle did not move into the episode; mean / beams moved away
    if abs(e.upd_in) > 45 and e.dist_prevobs > 45:
        return 'jump'           # big move that did not go to the last beam
    return 'lag'                # partial / under-update, paddle behind a moving mean
E['cls'] = E.apply(classify, axis=1)
E['slip'] = ((E.cls == 'jump') & (E.len == 1) & (E.back_dist <= 20)).astype(int)   # jump away and straight back
E['opposite'] = (E.maxerr > 135).astype(int)
E['gross'] = (E.maxerr > 90).astype(int)
E['ep_id'] = np.arange(len(E))
# tag trials with their episode
T['ep_id'] = -1
for e in E.itertuples():
    m = (T['sub'] == e.sub) & (T.block == e.block) & (T.trial >= e.start) & (T.trial <= e.end)
    T.loc[m, 'ep_id'] = e.ep_id
T = T.merge(E[['ep_id', 'cls', 'gross']].rename(columns={'cls': 'ep_cls', 'gross': 'ep_gross'}), on='ep_id', how='left')
T['in_gross_ep'] = (T.ep_gross == 1).astype(int)

# ---------- runs of no-move updates and of misses ----------
def runs(mask):
    """list of (start, length) of True runs in a boolean array"""
    out = []; i = 0; n = len(mask)
    while i < n:
        if not mask[i]: i += 1; continue
        j = i
        while j < n and mask[j]: j += 1
        out.append((i, j - i)); i = j
    return out
R = []
for (s, b), d in T.groupby(['sub', 'block']):
    nm = (d.upd_c.abs() < 0.01).values[:99]          # update after trial t is zero (t = 0..98)
    for st, L in runs(nm):
        seg = d.iloc[st:st + L + 1]                  # L zero updates -> L+1 trials at the same position
        R.append(dict(kind='nomove', sub=s, block=b, seq=d.seq.iloc[0], start=st, len=L, n_trials=L + 1,
                      hits=seg.hit.mean(), mean_abserr=seg.abserr.mean(), max_abserr=seg.abserr.max(),
                      hmean_range=np.ptp(np.unwrap(np.deg2rad(seg.hmean.values))) * 180 / np.pi,
                      width_changes=int((np.diff(seg.betwid.values) != 0).sum()), large=seg.large.mean(),
                      hi=seg.hi.mean(), kb=d.kb.iloc[0]))
    ms = (d.hit == 0).values
    for st, L in runs(ms):
        seg = d.iloc[st:st + L]
        R.append(dict(kind='miss', sub=s, block=b, seq=d.seq.iloc[0], start=st, len=L, n_trials=L,
                      hits=0.0, mean_abserr=seg.abserr.mean(), max_abserr=seg.abserr.max(),
                      hmean_range=np.nan, width_changes=int((np.diff(seg.betwid.values) != 0).sum()),
                      large=seg.large.mean(), hi=seg.hi.mean(), kb=d.kb.iloc[0],
                      nomove_frac=np.nanmean((seg.upd_c.abs() < 0.01).values[:max(L - 1, 1)])))
R = pd.DataFrame(R)

# ---------- raw-coordinate 360-degree differences ----------
x = T[(T.upd - T.upd_c).abs() > 1].copy()
s_ = x.betloc_raw + x.upd_c
x['wrap_artefact'] = ((s_.abs() >= 360) & (np.abs(np.fmod(s_, 360) - x.next_raw) < 1e-6)).astype(int)
T['raw360'] = 0
T.loc[x.index, 'raw360'] = np.where(x.wrap_artefact == 1, 1, 2)    # 1 = fmod wrap artefact, 2 = paddle went the long way round

T.to_pickle(f'{HERE}/work/T.pkl'); E.to_pickle(f'{HERE}/work/E.pkl'); R.to_pickle(f'{HERE}/work/R.pkl')
print('episodes', len(E), E.cls.value_counts().to_dict(), 'gross', E.gross.sum())
print(E[E.gross == 1].cls.value_counts().to_dict())
print('slips', E.slip.sum(), 'opposite', E.opposite.sum())
