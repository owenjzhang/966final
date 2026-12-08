"""Section 1, part 2: integrity checks from the raw JSON: rewards, hit-rule boundary, timing convention,
betloc encoding, block-start paddle. Prints a log; writes tables/."""
import sys, os
import numpy as np, pandas as pd
sys.path.insert(0, '/Users/owenjz/Workspace/Docs/966/final/scratch/claude/shared')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import cdiff, sem, load
from rawload import raw
OUT = os.path.dirname(os.path.abspath(__file__))

R, BL, M = raw()
print('rows', len(R), 'subs', R['sub'].nunique(), 'blocks/sub', R.groupby('sub').block.nunique().unique(),
      'trials/block', R.groupby(['sub', 'block']).size().unique())
print('duplicate (sub,block,trial) rows:', R.duplicated(['sub', 'block', 'trial']).sum(), '; NaN cells:', int(R.isna().sum().sum()))

# ---------------- reward bookkeeping ----------------
R['bl'] = R.betloc % 360
R['pe'] = cdiff(R.obs, R.bl)
for name, w in [('raw width (59.999..)', R.betwid), ('rounded width (60/120)', R.betwid.round())]:
    for op in ['<=', '<']:
        hit = (R.pe.abs() <= w / 2) if op == '<=' else (R.pe.abs() < w / 2)
        pts = np.where(hit, np.where(R.betwid.round() == 120, 5, 10), -10)
        s = pd.Series(pts).groupby([R['sub'], R.block]).sum() + 110
        ok = (s.values == BL.set_index(['sub', 'block']).loc[s.index].score.values).mean()
        print(f'score = 110 + sum(points) with {name}, |pe| {op} w/2: fraction of 450 blocks matching = {ok:.4f}')
R['large'] = (R.betwid.round() == 120).astype(int)
R['hit'] = (R.pe.abs() <= R.betwid.round() / 2).astype(int)
R['points'] = np.where(R.hit == 1, np.where(R.large == 1, 5, 10), -10)
bs = R.groupby(['sub', 'block']).points.sum().add(110).rename('score_re').reset_index()
BL = BL.merge(bs, on=['sub', 'block'])
print('max |score - score_re|', (BL.score - BL.score_re).abs().max())
print('pounds == 0.0005*score: max abs diff', (BL.pounds - 0.0005 * BL.score).abs().max())
ts = BL.groupby('sub').agg(sumScore=('score', 'sum'), sumPounds=('pounds', 'sum')).reset_index().merge(M, on='sub')
print('totalScore == sum block scores:', (ts.totalScore == ts.sumScore).all(),
      '; totalPounds - sum pounds max abs', (ts.totalPounds - ts.sumPounds).abs().max(),
      '; totalPounds - 0.0005*totalScore max abs', (ts.totalPounds - 0.0005 * ts.totalScore).abs().max())
# running score inside a block: can it go below 0? (is there a floor?)
R['run'] = 110 + R.groupby(['sub', 'block']).points.cumsum()
print('min running score within any block', R.run.min(), '; blocks whose running score ever < 110:',
      (R.groupby(['sub', 'block']).run.min() < 110).sum(), '; ever <= 0:', (R.groupby(['sub', 'block']).run.min() <= 0).sum())

# outcome split
R['outcome'] = np.where(R.hit == 0, 'miss (-10)', np.where(R.large == 1, 'large hit (+5)', 'small hit (+10)'))
pooled = R.outcome.value_counts(normalize=True)
per = R.groupby('sub').outcome.value_counts(normalize=True).unstack()
tab = pd.DataFrame({'pooled %': 100 * pooled, 'per-participant mean %': 100 * per.mean(), 's.e.m.': 100 * per.apply(sem),
                    'min %': 100 * per.min(), 'max %': 100 * per.max()}).round(1)
print(tab.to_string()); tab.to_csv(f'{OUT}/tables/outcome_split.csv')
# small vs large hit rate
hr = R.groupby(['sub', 'large']).hit.mean().unstack()
print('hit rate small paddle (per-participant mean ± sem)', hr[0].mean().round(3), round(float(sem(hr[0])),3),
      '; large', round(float(np.nanmean(hr[1])),3), round(float(sem(hr[1])),3))
ms = lambda x: (round(float(np.mean(x)), 4), round(float(sem(x)), 4))
print('per-participant hit rate mean, sem', ms(R.groupby('sub').hit.mean()), '; large-paddle fraction', ms(R.groupby('sub').large.mean()))

# score distributions
ps = BL.groupby('sub').score.mean()
print('\nblock score: pooled min/median/max', BL.score.min(), BL.score.median(), BL.score.max(),
      '; per-participant mean of means', ps.mean().round(1), '± sem', sem(ps).round(1), 'range', ps.min().round(1), ps.max().round(1))
print('max possible per block = 110 + 100*10 =', 110 + 1000, '; best block reaches', BL.score.max(), f'({BL.score.max()/1110:.1%})')
print('fraction of blocks with score < 110 (net loss):', (BL.score < 110).mean())
print('totalScore range', ts.totalScore.min(), ts.totalScore.max(), 'mean', ts.totalScore.mean().round(1),
      '; bonus £ range', ts.totalPounds.min(), ts.totalPounds.max(), 'mean', ts.totalPounds.mean().round(3),
      'sum over participants', ts.totalPounds.sum().round(3))
print('max possible total = 15*1110 =', 15 * 1110, '-> £', 15 * 1110 * 0.0005, '(paper says bonus "up to £4.20")')
print('total implied by "£4.20": points =', 4.20 / 0.0005, '; per block', 4.20 / 0.0005 / 15)
# within-participant SD of block scores vs between-participant SD
print('SD of block scores within participant (mean over subs)', BL.groupby('sub').score.std().mean().round(1),
      '; SD of participant mean scores', ps.std().round(1))
# block scores are multiples of 5? and parity check
print('block scores all multiples of 5:', (BL.score % 5 == 0).all())
ts[['sub', 'sub_id', 'totalScore', 'totalPounds']].to_csv(f'{OUT}/tables/totals_by_participant.csv', index=False)
BL.to_csv(f'{OUT}/tables/block_scores.csv', index=False)

# ---------------- hit-rule boundary ----------------
R['margin'] = R.pe.abs() - R.betwid.round() / 2       # <0 inside, >0 outside
am = R.margin.abs()
print('\nclosest call: min | |pe| - w/2 | =', am.min(), 'deg')
for thr in [1e-6, 0.01, 0.1, 0.5, 1.0]:
    print(f'  trials with | |pe| - w/2 | < {thr}: {(am < thr).sum()}')
# would ±0.5 deg mis-registration of the paddle change totals much?
for eps in [0.1, 0.5, 1.0]:
    flips = ((R.pe.abs() <= R.betwid.round() / 2 + eps) != (R.pe.abs() <= R.betwid.round() / 2 - eps)).sum()
    print(f'  trials whose hit status depends on a ±{eps} deg change of the edge: {flips} ({flips/len(R):.3%})')
# margins near the edge, density: expected count of |margin|<1 given smooth density
R[['sub', 'block', 'trial', 'pe', 'betwid', 'margin']].loc[am.nsmallest(10).index].to_csv(f'{OUT}/tables/closest_calls.csv', index=False)
print(R[['sub', 'block', 'trial', 'pe', 'betwid', 'margin']].loc[am.nsmallest(5).index].to_string())

# ---------------- timing convention: obs centred on hmean[t]? ----------------
print('\nTiming: SD of cdiff(obs[t], hmean[t+lag]) by regime of hsd[t] (pooled within blocks)')
g = R.groupby(['sub', 'block'])
lagrows = []
for lag in [-3, -2, -1, 0, 1, 2, 3]:
    hm = g.hmean.shift(-lag); hs = g.hsd.shift(-lag)
    e = cdiff(R.obs, hm)
    for lab, mask in [('low (hsd[t]=10)', R.hsd == 10), ('high (hsd[t]=30)', R.hsd == 30)]:
        m = mask & hm.notna()
        lagrows.append(dict(lag=lag, regime=lab, n=int(m.sum()), sd=np.sqrt(np.mean(e[m] ** 2)), mean=np.mean(e[m])))
LG = pd.DataFrame(lagrows); print(LG.round(3).to_string()); LG.to_csv(f'{OUT}/tables/timing_obs_hmean_lag.csv', index=False)
# hsd alignment: |noise| SD of trials with hsd[t]=30 vs hsd[t-1]=30 near switches
R['noise'] = cdiff(R.obs, R.hmean)
R['hsd_prev'] = g.hsd.shift(1); R['hsd_next'] = g.hsd.shift(-1)
sw = R[(R.hsd != R.hsd_prev) & R.hsd_prev.notna()]
print('switch trials (hsd[t] != hsd[t-1]):', len(sw))
for lab, col in [('hsd[t]', 'hsd'), ('hsd[t-1]', 'hsd_prev')]:
    for v in [10, 30]:
        x = sw.noise[sw[col] == v]
        print(f'  on switch trials, RMS noise when {lab}={v}: {np.sqrt(np.mean(x**2)):.2f} (n={len(x)})')
# trial before a switch: RMS noise when hsd[t+1] differs
pre = R[(R.hsd != R.hsd_next) & R.hsd_next.notna()]
for v in [10, 30]:
    x = pre.noise[pre.hsd == v]; print(f'  on the trial before a switch, RMS noise when hsd[t]={v}: {np.sqrt(np.mean(x**2)):.2f} (n={len(x)})')
# noise normality-ish: fraction within ±1 sd and ±2 sd
for v in [10, 30]:
    z = R.noise[R.hsd == v] / v
    print(f'  hsd={v}: mean noise {R.noise[R.hsd==v].mean():.3f}, RMS {np.sqrt(np.mean(R.noise[R.hsd==v]**2)):.3f},'
          f' frac |z|<1 {np.mean(np.abs(z)<1):.4f}, <2 {np.mean(np.abs(z)<2):.4f}, max |noise| {np.abs(R.noise[R.hsd==v]).max():.1f}')

# ---------------- timing convention: betloc[t] set before obs[t] ----------------
print('\nPaddle vs observations: per-participant median |cdiff(betloc[t], obs[t+k])| (trials 3..96)')
krows = []
for k in [-3, -2, -1, 0, 1]:
    o = g.obs.shift(-k)
    d = np.abs(cdiff(R.bl, o))
    m = (R.trial >= 3) & (R.trial <= 96)
    per = pd.Series(d[m]).groupby(R['sub'][m].values).median()
    # circular-linear association: correlation of paddle step with obs step
    krows.append(dict(k=k, label=f'obs[t{k:+d}]' if k else 'obs[t]', med_per_sub_mean=per.mean(), sem=sem(per), pooled_median=np.median(d[m])))
KK = pd.DataFrame(krows); print(KK.round(2).to_string()); KK.to_csv(f'{OUT}/tables/timing_paddle_obs_lag.csv', index=False)
# also: does the update after t correlate with pe[t] (should) and with pe[t+1] (should not, beyond autocorr)
R['upd'] = cdiff(g.bl.shift(-1), R.bl)
R['pe_next'] = g.pe.shift(-1)
m = R.upd.notna() & R.pe_next.notna()
cc = R[m].groupby('sub').apply(lambda d: pd.Series({'r_upd_pe_t': np.corrcoef(d.upd, d.pe)[0, 1],
                                                       'r_upd_pe_t+1': np.corrcoef(d.upd, d.pe_next)[0, 1]}), include_groups=False)
print('per-participant corr(update betloc[t+1]-betloc[t], pe[t]) mean', cc['r_upd_pe_t'].mean().round(3), 'min', cc['r_upd_pe_t'].min().round(3),
      '; with pe[t+1]', cc['r_upd_pe_t+1'].mean().round(3))
# exact-hit test: is betloc ever exactly obs[t] (would indicate post-hoc recording)?
print('trials with |betloc[t]-obs[t]| < 0.01:', (np.abs(R.pe) < 0.01).sum(), '; with |betloc[t]-obs[t-1]| < 0.01:',
      (np.abs(cdiff(R.bl, g.obs.shift(1))) < 0.01).sum())

# ---------------- betloc encoding ----------------
print('\nbetloc raw range', R.betloc.min(), R.betloc.max(), '; never |betloc| >= 360:', (R.betloc.abs() < 360).all())
R['prev_raw'] = g.betloc.shift(1)
R['draw'] = R.betloc - R.prev_raw
R['dc'] = cdiff(R.betloc, R.prev_raw)
R['k'] = np.round((R.draw - R.dc) / 360)
T, _ = load(); dev = (T.groupby('sub').on_grid.mean() > 0.5).rename('kbd')
R = R.merge(dev, left_on='sub', right_index=True)
v = R.dropna(subset=['prev_raw'])
print('within-block transitions', len(v), '; raw step != shortest-path step (differ by ±360):', int((v.k != 0).sum()),
      f'({(v.k != 0).mean():.2%})', '; by device (kbd True/False):', v.groupby('kbd').k.apply(lambda x: int((x != 0).sum())).to_dict())
wk = v[(v.k != 0) & v.kbd]
print('  keyboard users: on those transitions the shortest-path move is |dc| median', wk.dc.abs().median().round(1),
      'deg while the raw step |draw| median', wk.draw.abs().median().round(1),
      '(raw step would need', (wk.draw.abs().median() / 1.5).round(0), 'key presses of 1.5 deg)')
print('  negative betloc fraction overall', (R.betloc < 0).mean().round(3), '; per participant range',
      R.groupby('sub').betloc.apply(lambda x: (x < 0).mean()).agg(['min', 'max']).round(2).to_dict())
print('  exact-integer betloc fraction', (R.betloc == np.round(R.betloc)).mean().round(4))

# ---------------- betloc at trial 0 ----------------
print('\nbetloc at trial 0 of each block (450 blocks)')
f0 = R[R.trial == 0].copy()
last = R[R.trial == 99][['sub', 'block', 'betloc', 'bl', 'obs', 'hmean']].copy(); last['block'] += 1
f0 = f0.merge(last, on=['sub', 'block'], how='left', suffixes=('', '_prevlast'))
print('  exactly 0.0:', int((f0.betloc == 0).sum()))
nb = f0.dropna(subset=['betloc_prevlast'])
print('  blocks with a previous block:', len(nb), '; betloc[0] == previous block last betloc (raw, |d|<1e-6):',
      int((np.abs(nb.betloc - nb.betloc_prevlast) < 1e-6).sum()), '; mod 360:', int((np.abs(cdiff(nb.bl, nb.bl_prevlast)) < 1e-6).sum()))
for lab, ref in [('0 deg', 0 * nb.bl), ('prev-block last paddle', nb.bl_prevlast), ('prev-block last obs', nb.obs_prevlast),
                 ('prev-block last hmean', nb.hmean_prevlast), ('this block hmean[0]', nb.hmean), ('this block obs[0]', nb.obs)]:
    d = np.abs(cdiff(nb.bl, ref))
    print(f'  median |betloc[0] - {lab}| = {np.median(d):.1f} deg; frac < 15 deg = {np.mean(d < 15):.3f}')
d0 = np.abs(cdiff(f0.bl, 0))
print('  all 450 blocks: median |betloc[0] - 0| =', np.median(d0).round(1), '; frac within 30 deg of 0:', np.mean(d0 < 30).round(3),
      '; frac within 60:', np.mean(d0 < 60).round(3), '; uniform expectation within 30:', 60 / 360)
print('  block 0 only: frac betloc[0]==0', (f0[f0.block == 0].betloc == 0).mean(), '; blocks>0 frac ==0', (f0[f0.block > 0].betloc == 0).mean())
print('  per-participant: frac of blocks with betloc[0]==0:', f0.groupby('sub').betloc.apply(lambda x: (x == 0).mean()).round(2).values)
print('  betloc[0]==0 by device:', f0.groupby('kbd').betloc.apply(lambda x: (x == 0).mean()).round(3).to_dict())
print('  betwid at trial 0: frac large', f0.large.mean().round(3), '; vs previous block last trial large',
      R[R.trial == 99].large.mean().round(3))
# betwid at trial 0 vs previous block's last width
lw = R[R.trial == 99][['sub', 'block', 'large']].copy(); lw['block'] += 1
w0 = f0[['sub', 'block', 'large']].merge(lw, on=['sub', 'block'], suffixes=('', '_prev'))
print('  width[0] == previous block last width:', (w0.large == w0.large_prev).mean().round(3), 'n', len(w0))
print('  width[0] large by block==0:', f0[f0.block == 0].large.mean(), ' block>0:', f0[f0.block > 0].large.mean().round(3))
f0[['sub', 'block', 'betloc', 'betwid', 'betloc_prevlast', 'obs_prevlast', 'hmean']].to_csv(f'{OUT}/tables/block_start_paddle.csv', index=False)
R.to_pickle(f'{OUT}/tables/_R.pkl')
