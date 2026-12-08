"""Section 12 — step 2: all numbers. Prints a log (work/a2_log.txt) and writes tables/*.csv.
Run after a1_compute.py:  python3 a2_analyse.py | tee work/a2_log.txt"""
import sys, os
sys.path.insert(0, '/Users/owenjz/Workspace/Docs/966/final/scratch/claude/shared')
from common import *
import statsmodels.api as sm
from scipy import stats, optimize

HERE = os.path.dirname(os.path.abspath(__file__))
T = pd.read_pickle(f'{HERE}/work/T.pkl'); E = pd.read_pickle(f'{HERE}/work/E.pkl'); R = pd.read_pickle(f'{HERE}/work/R.pkl')
_, B = load()
N = len(T)
def P(*a): print(*a)
def H(s): print('\n==========', s)

# --------------------------------------------------------------------------------------------
H('1. tail of tracking error |err_mean| and |pe|')
for th in [60, 90, 135]:
    m = T.abserr > th
    P(f'|err|>{th}: {m.sum()} ({100*m.mean():.2f}%) | trial0: {(m&(T.trial==0)).sum()} trial1-2: {(m&T.trial.between(1,2)).sum()} '
      f'| pre-acquisition: {(m&(T.preacq==1)).sum()} | mid-block (after acq): {(m&(T.preacq==0)).sum()} '
      f'| mid & trial>=3: {(m&(T.preacq==0)&(T.trial>=3)).sum()} | KF benchmark trial>=1: {((T.kf_abserr>th)&(T.trial>=1)).sum()} trial>=3: {((T.kf_abserr>th)&(T.trial>=3)).sum()} '
      f'| |pe|>{th}: {(T.abspe>th).sum()}')
P('trial-0 |err| mean', T[T.trial==0].abserr.mean().round(1), '(uniform guess expects 90)')
P('mean |err| by trial 0..6:', T[T.trial<7].groupby('trial').abserr.mean().round(1).to_dict(), ' trials 10-99:', T[T.trial>=10].abserr.mean().round(1))
P('acquisition trial (first |err|<=30): ', T.groupby(['sub','block']).acq.first().value_counts().sort_index().to_dict())
P('KF max |err| at trial>=3:', T[T.trial>=3].kf_abserr.max().round(1), ' human 99.9th pct (trial>=3):', np.percentile(T[T.trial>=3].abserr, 99.9).round(1))
mid90 = T[(T.abserr > 90) & (T.preacq == 0)]
ps = mid90.groupby('sub').size().reindex(range(30), fill_value=0)
P('mid-block |err|>90 trials per participant: median', ps.median(), 'range', ps.min(), ps.max(), ' top5:', ps.sort_values().tail(5).to_dict())
P('share of mid-block |err|>90 trials from top-3 participants:', round(ps.sort_values().tail(3).sum() / ps.sum(), 3))
P('mid-block |err|>90 by input: kb', mid90.kb.sum(), 'mouse', (1-mid90.kb).sum(), '; participants kb', T.groupby('sub').kb.first().sum())
P('mid-block |err|>90 in hi regime frac:', mid90.hi.mean().round(3), 'overall hi frac', T.hi.mean().round(3))

# --------------------------------------------------------------------------------------------
H('2. mid-block episodes (runs of |err|>60 after acquisition)')
E['slip'] = ((E.cls == 'jump') & (E.len == 1) & (E.back_dist <= 30)).astype(int)
P('episodes', len(E), 'trials in episodes', E.len.sum(), '; gross (max>90):', E.gross.sum(), 'trials', E[E.gross==1].len.sum())
P('len distribution', E.len.value_counts().sort_index().to_dict())
P(pd.crosstab(E.cls, E.gross, margins=True))
P('len by class (mean, max):', E.groupby('cls').len.agg(['mean', 'max']).round(2).to_dict())
P('gross by class & len>=2:', E[(E.gross==1)].groupby('cls').apply(lambda x: (x.len>=2).sum()).to_dict())
P('jump episodes: slips (len1, back within 30 deg of pre-jump position):', E.slip.sum(), 'of', (E.cls=='jump').sum())
P('jump |upd_in| median', E[E.cls=='jump'].upd_in.abs().median().round(1), '; dist to last beam median', E[E.cls=='jump'].dist_prevobs.median().round(1))
j = E[E.cls == 'jump']
P('jump per sub:', j.groupby('sub').size().sort_values(ascending=False).head(8).to_dict(), ' mouse share', round(1-j.kb.mean(), 3))
P('opposite side (max>135):', E.opposite.sum(), E[E.opposite==1].cls.value_counts().to_dict())
P('episodes by class & input (mouse share):', E.groupby('cls').kb.apply(lambda x: round(1-x.mean(), 2)).to_dict(), '; mouse participants', 30 - T.groupby('sub').kb.first().sum())
P('miss share within episodes:', round(E.n_miss.sum()/E.len.sum(), 3))
P('lost-track (lag/parked, gross) lengths:', E[(E.cls.isin(['lag','parked']))&(E.gross==1)].len.describe().round(2).to_dict())

# --------------------------------------------------------------------------------------------
H('3. huge / strange updates')
u = T[T.upd_c.notna()].copy()
u['toward'] = np.sign(u.upd_c) == np.sign(u.pe)
u['land_beam'] = np.abs(cdiff(u.next_betloc, u.obs))
u['land_mean'] = np.abs(cdiff(u.next_betloc, u.hmean))
n_u = len(u)
big = u[u.upd_c.abs() > 90]
P(f'updates |upd_c|>90: {len(big)} of {n_u} ({100*len(big)/n_u:.2f}%) ; toward beam: {big.toward.sum()} ; landing within 30 of beam: {(big.land_beam<=30).sum()}')
P('  of these at trial 0-2:', (big.trial <= 2).sum(), '; by input mouse share', round(1-big.kb.mean(), 2))
ww = u[(u.abspe > 10) & (~u.toward) & (u.upd_c.abs() > 30)]
P(f'wrong-way updates (|pe|>10, |upd_c|>30, opposite sign to pe): {len(ww)} ({100*len(ww)/n_u:.2f}%); landing within 30 of hmean: {(ww.land_mean<=30).sum()}')
P('  wrong-way per sub top:', ww.groupby('sub').size().sort_values(ascending=False).head(6).to_dict())
# what fraction of wrong-way are "returns" after a jump (the paddle was far from the mean and came back)
P('  wrong-way where paddle was >60 from mean before (return from excursion):', (ww.abserr > 60).sum())
far = u[(u.upd_c.abs() > 60) & (u.land_beam > 60)]
P(f'updates >60 landing >60 from the beam just seen: {len(far)}; of which landing >60 from hmean: {(far.land_mean>60).sum()}')
P('raw-coordinate 360 differences: total', (T.raw360 > 0).sum(), ' fmod wrap artefacts', (T.raw360 == 1).sum(), ' long-way-round moves', (T.raw360 == 2).sum())
lw = T[T.raw360 == 2]
P('  long-way: mouse share', round(1 - lw.kb.mean(), 2), ' per sub top', lw.groupby('sub').size().sort_values(ascending=False).head(5).to_dict(),
  ' |upd| raw median', lw.upd.abs().median().round(1), ' |upd|>360:', (lw.upd.abs() > 360).sum())

# --------------------------------------------------------------------------------------------
H('4. no-move runs and miss runs')
nm = R[R.kind == 'nomove']; ms = R[R.kind == 'miss']
mx = nm.groupby('sub').len.max().reindex(range(30), fill_value=0)
P('longest no-move run (number of consecutive zero updates) per sub: median', mx.median(), 'range', mx.min(), mx.max())
P(mx.sort_values(ascending=False).head(8).to_dict())
P('no-move runs >=10 updates:', (nm.len >= 10).sum(), ' >=20:', (nm.len >= 20).sum(), ' in subs', sorted(nm[nm.len >= 20]['sub'].unique()))
lr = nm[nm.len >= 10]
P('  long runs: hit rate', lr.hits.mean().round(3), 'mean|err|', lr.mean_abserr.mean().round(1), 'max|err| median', lr.max_abserr.median().round(1),
  'hmean range median', lr.hmean_range.median().round(1), 'width changes>0 frac', (lr.width_changes > 0).mean().round(2), 'large frac', lr.large.mean().round(2))
P('  long runs with max|err|>60 (drifted away while parked):', (lr.max_abserr > 60).sum(), 'of', len(lr))
P('  long runs with hit rate <0.5:', (lr.hits < 0.5).sum())
mm = ms.groupby('sub').len.max().reindex(range(30), fill_value=0)
P('longest miss run per sub: median', mm.median(), 'range', mm.min(), mm.max(), mm.sort_values(ascending=False).head(6).to_dict())
P('miss runs >=5:', (ms.len >= 5).sum(), ' >=7:', (ms.len >= 7).sum())
P(ms[ms.len >= 6][['sub', 'block', 'start', 'len', 'mean_abserr', 'large', 'hi', 'nomove_frac']].round(2).to_string())
# chance for miss runs given hit prob
P('nomove frac per sub (updates):', T.groupby('sub').nomove.mean().round(2).describe().round(2).to_dict())

# --------------------------------------------------------------------------------------------
H('5. block-level outliers')
ev = load_events()
dur = []
for sid, e in ev.items():
    st = dict((v, t) for t, v in e['startBlock']); fi = dict((v, t) for t, v in e['finishBlock'])
    for k in st:
        dur.append(dict(sub_id=sid, block=int(k), dur_s=(fi.get(k, np.nan) - st[k]) / 1000))
dur = pd.DataFrame(dur)
BL = T.groupby(['sub', 'block']).agg(sub_id=('sub_id', 'first'), seq=('seq', 'first'), score=('points', 'sum'), hit=('hit', 'mean'),
                                     nomove=('nomove', 'mean'), large=('large', 'mean'), abserr=('abserr', 'mean'),
                                     rmserr=('err_mean', lambda x: np.sqrt(np.mean(x**2))),
                                     n_gross=('in_gross_ep', 'sum'), n_err90=('abserr', lambda x: (x > 90).sum()),
                                     wchg=('large', lambda x: (np.diff(x.values) != 0).sum()), kb=('kb', 'first')).reset_index()
BL['score'] += 110
assert np.allclose(BL.sort_values(['sub', 'block']).score.values, B.sort_values(['sub', 'block']).score.values)
BL = BL.merge(dur, on=['sub_id', 'block'], how='left')
for c in ['score', 'hit', 'nomove', 'large', 'abserr', 'dur_s']:
    BL['z_' + c] = BL.groupby('sub')[c].transform(lambda x: (x - x.mean()) / x.std(ddof=1))
# sequence difficulty: mean z_score over the participants who saw that seq, excluding the block itself (leave-one-out)
g = BL.groupby('seq').z_score
BL['seq_n'] = g.transform('count')
BL['seq_loo_z'] = ((g.transform('sum') - BL.z_score) / (BL.seq_n - 1)).where(BL.seq_n >= 2)
P('r^2 of within-sub block z-score on leave-one-out seq mean z (blocks with seq_n>=2):', round(BL[['z_score','seq_loo_z']].dropna().corr().iloc[0,1]**2, 3), ' spearman', round(BL[['z_score','seq_loo_z']].dropna().corr(method='spearman').iloc[0,1], 3))
P('blocks per seq: ', BL.seq_n.value_counts().sort_index().to_dict())
P('block duration s: median', BL.dur_s.median().round(1), 'min', BL.dur_s.min().round(1), 'max', BL.dur_s.max().round(1))
P('  blocks shorter than 75 s (<0.75 s/trial):', (BL.dur_s < 75).sum(), ' longer than 600 s:', (BL.dur_s > 600).sum())
P(BL.sort_values('dur_s').head(5)[['sub', 'block', 'dur_s', 'score', 'hit', 'nomove']].round(2).to_string())
P(BL.sort_values('dur_s').tail(5)[['sub', 'block', 'dur_s', 'score', 'hit', 'nomove']].round(2).to_string())
P('corr(z_dur, z_score) over blocks:', stats.spearmanr(BL.z_dur_s, BL.z_score, nan_policy='omit'))
# seq difficulty test: one-way ANOVA of z_score by seq (only seqs seen >=3 times)
k = BL[BL.seq_n >= 3]
P('seq effect on within-sub z_score (Kruskal, seqs seen>=3x):', stats.kruskal(*[x.z_score.values for _, x in k.groupby('seq')]))
# Also: does the generative content of the seq predict score? mean |d_hmean| and hi frac per seq
sq = T.groupby('seq').agg(hi=('hi', 'mean'), step=('d_hmean', lambda x: np.nanmean(np.abs(x))))
BL = BL.merge(sq, left_on='seq', right_index=True)
P('z_score ~ seq hi-fraction spearman:', stats.spearmanr(BL.hi, BL.z_score))
P('z_score ~ seq mean |step| spearman:', stats.spearmanr(BL.step, BL.z_score))
# flags
fl = []
for r in BL.itertuples():
    why = []
    if r.z_score < -2.5: why.append(f'score z={r.z_score:.1f} within participant')
    if r.score < 200: why.append(f'score {r.score}<200')
    if r.nomove > 0.8: why.append(f'no-move {r.nomove:.2f}')
    if r.z_nomove > 3: why.append(f'no-move z={r.z_nomove:.1f}')
    if r.n_gross >= 5: why.append(f'{r.n_gross} trials in gross-error episodes')
    if abs(r.z_large) > 3: why.append(f'large-paddle frac {r.large:.2f} (z={r.z_large:.1f})')
    if r.dur_s < 75: why.append(f'fast block {r.dur_s:.0f}s')
    if why: fl.append(dict(sub=r.sub, sub_id=r.sub_id, block=r.block, seq=r.seq, score=r.score, hit=round(r.hit, 3), nomove=round(r.nomove, 3),
                           large=round(r.large, 3), dur_s=round(r.dur_s, 1), z_score=round(r.z_score, 2), seq_loo_z=round(r.seq_loo_z, 2),
                           seq_n=r.seq_n, reasons='; '.join(why)))
FL = pd.DataFrame(fl)
FL.to_csv(f'{HERE}/tables/flagged_blocks.csv', index=False)
P('flagged blocks:', len(FL)); P(FL.drop(columns='sub_id').to_string())
BL.to_csv(f'{HERE}/tables/block_metrics.csv', index=False)
P('lowest 8 block scores overall:'); P(BL.nsmallest(8, 'score')[['sub', 'block', 'seq', 'score', 'hit', 'large', 'nomove', 'z_score', 'seq_loo_z']].round(2).to_string())
P('blocks with negative score change (<110):', (BL.score < 110).sum())
# width usage: participants who use one width in most blocks
P('blocks with a single width throughout:', (BL.wchg == 0).sum(), BL[BL.wchg == 0].groupby('sub').size().to_dict())

# --------------------------------------------------------------------------------------------
H('6. participant-level + no-brain strategies')
PS = T.groupby('sub').agg(sub_id=('sub_id', 'first'), hit=('hit', 'mean'), large=('large', 'mean'), nomove=('nomove', 'mean'),
                          abserr=('abserr', 'mean'), kb=('kb', 'first'), n_gross=('in_gross_ep', 'sum')).reset_index()
PS['score'] = BL.groupby('sub').score.mean().values
PS['wchg_per_block'] = BL.groupby('sub').wchg.mean().values
# hi/lo large-paddle difference (variance tracking)
lh = T.groupby(['sub', 'hi']).large.mean().unstack()
PS['large_hi_minus_lo'] = (lh[1] - lh[0]).values
# learning rate slope of upd_c on pe (trial>=3, |pe|<90)
def slope(d):
    d = d[(d.upd_c.notna())]
    return np.polyfit(d.pe, d.upd_c, 1)[0]
PS['lr_slope'] = [slope(d[(d.trial >= 3) & (d.abspe < 90)]) for _, d in T.groupby('sub')]
# strategies simulated on each participant's own 15 sequences
rng = np.random.default_rng(0)
def strat_scores(d):
    o = d.obs.values; hm = d.hmean.values; out = {}
    for w in [60, 120]:
        hit_pts = 10 if w == 60 else 5
        sc = lambda hits: 110 + np.sum(np.where(hits, hit_pts, -10))
        out[f'fixed_{w}'] = sc(np.abs(cdiff(o, 0.0)) <= w / 2)                                # never move: paddle left at the 0-deg default
        out[f'random_{w}'] = sc(np.abs(cdiff(o, rng.uniform(0, 360, 100))) <= w / 2)           # random paddle every trial
        lb = np.r_[rng.uniform(0, 360), o[:-1]]
        out[f'lastbeam_{w}'] = sc(np.abs(cdiff(o, lb)) <= w / 2)                               # paddle on the last beam
        out[f'oracle_mean_{w}'] = sc(np.abs(cdiff(o, hm)) <= w / 2)
    kf = d.kf.values.copy(); kf[0] = rng.uniform(0, 360)
    out['kf_120'] = 110 + np.sum(np.where(np.abs(cdiff(o, kf)) <= 60, 5, -10))
    return pd.Series(out)
SS = pd.concat([strat_scores(d).rename((s, b)) for (s, b), d in T.groupby(['sub', 'block'])], axis=1).T
SSm = SS.mean()
P('strategy mean block score (pooled over the 450 actual sequences):'); P(SSm.round(1).to_string())
P('analytic: random paddle small: 110+100*(1/6*10-5/6*10)=', 110 + 100 * (10 / 6 - 50 / 6), ' large:', 110 + 100 * (5 / 3 - 20 / 3))
P('participant block score: mean', PS.score.mean().round(1), 'sem', sem(PS.score).round(1), 'min', PS.score.min().round(1), 'max', PS.score.max().round(1))
P('participant hit: min', PS.hit.min().round(3), ' lowest 4 by score:'); P(PS.nsmallest(4, 'score').round(3).drop(columns='sub_id').to_string())
P('participants with constant width (large frac <0.02 or >0.98):', PS[(PS.large < .02) | (PS.large > .98)]['sub'].tolist())
P('large-paddle frac range', PS.large.min().round(3), PS.large.max().round(3), '; hi-lo difference range', PS.large_hi_minus_lo.min().round(3), PS.large_hi_minus_lo.max().round(3))
P('lr slope range', PS.lr_slope.min().round(2), PS.lr_slope.max().round(2))
P('nomove frac range', PS.nomove.min().round(2), PS.nomove.max().round(2))
# trend within session: first 3 vs last 3 blocks z-score per sub (fatigue / disengagement late)
early = BL[BL.block < 3].groupby('sub').score.mean(); late = BL[BL.block >= 12].groupby('sub').score.mean()
P('late-minus-early score per sub: mean', (late - early).mean().round(1), 'min', (late - early).min().round(1), 'subs dropping >100:', (late - early)[(late - early) < -100].round(0).to_dict())
PS.to_csv(f'{HERE}/tables/participant_metrics.csv', index=False)

# lapse mixture per participant on err_mean (trial>=3): Normal(0, s) + uniform circle
def lapse_fit(x):
    x = np.asarray(x)
    def nll(p):
        s, e = np.exp(p[0]), 1 / (1 + np.exp(-p[1]))
        lik = (1 - e) * stats.norm.pdf(x, 0, s) + e / 360
        return -np.sum(np.log(lik))
    r = optimize.minimize(nll, [np.log(20), -4], method='Nelder-Mead')
    return np.exp(r.x[0]), 1 / (1 + np.exp(-r.x[1]))
lf = np.array([lapse_fit(d[d.trial >= 3].err_mean) for _, d in T.groupby('sub')])
PS['mix_sd'], PS['lapse'] = lf[:, 0], lf[:, 1]
P('lapse mixture on err_mean (trial>=3): lapse weight median', np.median(lf[:, 1]).round(4), 'range', lf[:, 1].min().round(4), lf[:, 1].max().round(4), ' core sd median', np.median(lf[:, 0]).round(1))
P('  expected lapse trials (sum eps*n):', int(np.sum(lf[:, 1] * 1455)))
lfp = np.array([lapse_fit(d[d.trial >= 3].pe) for _, d in T.groupby('sub')])
P('lapse mixture on pe (trial>=3): lapse weight median', np.median(lfp[:, 1]).round(4), 'range', lfp[:, 1].min().round(4), lfp[:, 1].max().round(4))
PS['lapse_pe'] = lfp[:, 1]
PS.to_csv(f'{HERE}/tables/participant_metrics.csv', index=False)

# --------------------------------------------------------------------------------------------
H('7. impact analysis')
se = T.err_mean ** 2; sp = T.pe ** 2
def share(mask, s): return round(float(s[mask].sum() / s.sum()), 3)
top1 = T.abserr >= np.percentile(T.abserr, 99); top1p = T.abspe >= np.percentile(T.abspe, 99)
P('share of total squared tracking error from worst 1% trials:', share(top1, se), '| from trials 0-2:', share(T.trial <= 2, se),
  '| pre-acq:', share(T.preacq == 1, se), '| gross episodes:', share(T.in_gross_ep == 1, se))
ws = se.groupby(T['sub']).sum().idxmax()
P('  worst participant', ws, 'share', share(T['sub'] == ws, se), '(1/30 =0.033)')
P('share of total squared prediction error from worst 1%:', share(top1p, sp), '| trials 0-2:', share(T.trial <= 2, sp), '| worst sub:', share(T['sub'] == sp.groupby(T['sub']).sum().idxmax(), sp))
# headline stats under exclusions, per participant then mean +- sem
masks = {'all trials': np.ones(N, bool), 'drop trials 0-2': (T.trial >= 3).values,
         'drop pre-acquisition': (T.preacq == 0).values,
         'drop gross episodes': (T.in_gross_ep == 0).values,
         'drop 0-2 + gross episodes': ((T.trial >= 3) & (T.in_gross_ep == 0)).values}
rows = []
for name, m in masks.items():
    d = T[m]
    per = d.groupby('sub')[['hit','err_mean','abserr','pe','upd_c']].apply(lambda x: pd.Series(dict(
        hit=x.hit.mean(), track_rms=np.sqrt(np.mean(x.err_mean ** 2)), track_mad=np.median(x.abserr),
        lr=np.polyfit(x[x.upd_c.notna()].pe, x[x.upd_c.notna()].upd_c, 1)[0],
        lr_rlm=sm.RLM(x[x.upd_c.notna()].upd_c.values, sm.add_constant(x[x.upd_c.notna()].pe.values), M=sm.robust.norms.HuberT()).fit().params[1])))
    rows.append(dict(rule=name, n_trials=int(m.sum()), pct_dropped=round(100 * (1 - m.mean()), 2),
                     **{f'{c}_mean': per[c].mean() for c in per}, **{f'{c}_sem': sem(per[c]) for c in per}))
IM = pd.DataFrame(rows)
IM.to_csv(f'{HERE}/tables/impact_exclusions.csv', index=False)
P(IM.round(3).to_string())
# huge-pe influence on OLS learning rate: pooled slope with |pe| bins
P('OLS slope upd_c~pe by |pe| band (pooled, trial>=3):')
for lo, hi_ in [(0, 30), (30, 60), (60, 90), (90, 180)]:
    d = T[(T.trial >= 3) & (T.abspe >= lo) & (T.abspe < hi_) & T.upd_c.notna()]
    P(f'  |pe| {lo}-{hi_}: n={len(d)} slope={np.polyfit(d.pe, d.upd_c, 1)[0]:.3f} mean upd/pe={np.median(d.upd_c/d.pe):.3f}')
d = T[(T.trial >= 3) & (T.abspe >= 90) & T.upd_c.notna()]
P('  |pe|>=90 updates: toward beam frac', round((np.sign(d.upd_c) == np.sign(d.pe)).mean(), 3), ' nomove frac', round((d.upd_c.abs() < .01).mean(), 3),
  ' |pe|>=90 trials in gross episodes frac', round(d.in_gross_ep.mean(), 3))
# trial-0 non-response
H('8. artefacts')
t0 = T[T.trial == 0]
P('trial-0 paddle exactly at raw 0.0:', (t0.betloc_raw == 0).sum(), 'of 450; subs with >=10 such blocks:', t0[t0.betloc_raw == 0].groupby('sub').size()[lambda x: x >= 10].to_dict())
P('trial-0 paddle within +-45 of 0:', (np.abs(cdiff(t0.betloc, 0)) <= 45).sum(), '; hit rate trial 0:', t0.hit.mean().round(3), 'trial 0 at 0.0 hit rate', t0[t0.betloc_raw == 0].hit.mean().round(3))
P('trial-0 width large frac', t0.large.mean().round(3), '; at-0.0 large frac', t0[t0.betloc_raw == 0].large.mean().round(3))
P('trial-0 paddle == previous block last paddle:', None)
lst = T[T.trial == 99][['sub', 'block', 'betloc']].assign(block=lambda x: x.block + 1)
mm_ = t0.merge(lst, on=['sub', 'block'], suffixes=('', '_prev'))
P('   ', int((np.abs(cdiff(mm_.betloc, mm_.betloc_prev)) < 0.01).sum()), 'of', len(mm_))
P('any other raw value repeated as trial-0 position >=5 times:', t0.betloc_raw.round(3).value_counts()[lambda x: x >= 5].to_dict())
P('betloc == 360.0 after %360 (float -1e-14 raw):', (T.betloc >= 360).sum(), ' raw values', T[T.betloc >= 360].betloc_raw.abs().max())
P('widths present:', sorted(T.betwid.unique()), ' hsd:', sorted(T.hsd.unique()), ' obs range', T.obs.min().round(3), T.obs.max().round(3),
  ' hmean integer:', bool((T.hmean == T.hmean.round()).all()), ' raw |betloc|<360:', bool((T.betloc_raw.abs() < 360).all()))
P('NaNs:', T[['obs', 'hmean', 'hsd', 'betloc_raw', 'betwid']].isna().sum().sum())
# identical trajectories across participants on the same seq
dup = 0; pairs = []
traj = {(s, b): d.betloc.round(3).values for (s, b), d in T.groupby(['sub', 'block'])}
seqmap = {k: list(zip(x['sub'], x.block)) for k, x in BL.groupby('seq')}
for sq_, lst_ in seqmap.items():
    for i in range(len(lst_)):
        for k_ in range(i + 1, len(lst_)):
            a, b_ = traj[lst_[i]], traj[lst_[k_]]
            same = np.mean(np.abs(cdiff(a, b_)) < 0.01)
            pairs.append(same)
            if same > 0.5: dup += 1
P('same-seq block pairs:', len(pairs), ' max fraction of identical paddle positions in a pair:', round(max(pairs), 3), ' pairs >50% identical:', dup)
# identical trajectories within participant (any two blocks)
same_within = 0
for s in range(30):
    ks = [k for k in traj if k[0] == s]
    for i in range(len(ks)):
        for k_ in range(i + 1, len(ks)):
            if np.mean(np.abs(cdiff(traj[ks[i]], traj[ks[k_]])) < 0.01) > 0.5: same_within += 1
P('within-participant block pairs >50% identical positions:', same_within)
P('seq seen twice by same participant:', int((BL.groupby('sub').seq.nunique() < 15).sum()))
# per-seq consistency of generative columns
cons = T.groupby(['seq', 'trial'])[['obs', 'hmean', 'hsd']].nunique().max()
P('max distinct obs/hmean/hsd values per (seq, trial):', cons.to_dict())
# block order of seqs
P('seq id vs block: seq of block 0 for each sub:', BL[BL.block == 0].seq.tolist())
# keyboard positions off-grid
kbT = T[T.kb == 1]
P('keyboard users off-grid positions:', int((kbT.on_grid == 0).sum()), ' in subs', kbT[kbT.on_grid == 0].groupby('sub').size().to_dict())
P('mouse users on-grid positions frac:', round(T[T.kb == 0].on_grid.mean(), 3))
P('exact duplicate rows (sub, block, trial):', int(T.duplicated(['sub', 'block', 'trial']).sum()))

# --------------------------------------------------------------------------------------------
# flagged trial / episode tables
E.to_csv(f'{HERE}/tables/flagged_episodes.csv', index=False)
ft = T[(T.abserr > 90) | (T.upd_c.abs() > 90) | (T.raw360 == 2) | (T.in_gross_ep == 1)].copy()
def reasons(r):
    w = []
    if r.abserr > 90: w.append('|err_mean|>90' + (' (pre-acquisition)' if r.preacq else ' (mid-block)'))
    if r.in_gross_ep: w.append(f'in gross episode #{int(r.ep_id)} ({r.ep_cls})')
    if abs(r.upd_c) > 90: w.append('|upd_c|>90' + (' toward beam' if np.sign(r.upd_c) == np.sign(r.pe) else ' AWAY from beam'))
    if r.raw360 == 2: w.append('raw path went the long way round')
    return '; '.join(w)
ft['reasons'] = ft.apply(reasons, axis=1)
ft[['sub', 'sub_id', 'block', 'trial', 'seq', 'obs', 'hmean', 'hsd', 'betloc', 'betloc_raw', 'betwid', 'pe', 'err_mean', 'upd_c', 'upd',
    'hit', 'acq', 'preacq', 'ep_id', 'ep_cls', 'kb', 'reasons']].round(3).to_csv(f'{HERE}/tables/flagged_trials.csv', index=False)
P('flagged trials rows:', len(ft))
R.to_csv(f'{HERE}/tables/flagged_runs.csv', index=False)  # all no-move and miss runs (filter len)
R[((R.kind == 'nomove') & (R.len >= 10)) | ((R.kind == 'miss') & (R.len >= 5))].to_csv(f'{HERE}/tables/flagged_runs.csv', index=False)
PS.to_csv(f'{HERE}/tables/participant_metrics.csv', index=False)
BL.to_pickle(f'{HERE}/work/BL.pkl'); PS.to_pickle(f'{HERE}/work/PS.pkl'); SS.to_pickle(f'{HERE}/work/SS.pkl'); E.to_pickle(f'{HERE}/work/E2.pkl')
