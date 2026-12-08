"""Block starts: default paddle state, first-trial behaviour, carry-over from the previous block."""
from seqlib import *
H = pd.read_pickle(f'{SEC}/cache/human.pkl'); K = pd.read_pickle(f'{SEC}/cache/kalman.pkl')
lines = []
f = H[H.trial == 0].copy()
lines.append(f'trial 0: P(betloc exactly 0) = {(f.betloc == 0).mean():.3f} ({(f.betloc==0).sum()} of {len(f)} blocks); per subject: '
             + fmt(summ(f.groupby("sub").apply(lambda z: (z.betloc == 0).mean(), include_groups=False), 'P(trial-0 paddle at 0)')))
lines.append(f'trial 0: P(|betloc| within 30 deg of 0) = {(np.abs(cdiff(f.betloc, 0)) <= 30).mean():.3f}; within 90: {(np.abs(cdiff(f.betloc, 0)) <= 90).mean():.3f}')
lines.append(f'trial 0 betloc_raw==betloc for {(f.betloc_raw == f.betloc).mean():.3f}; raw<0 for {(f.betloc_raw < 0).mean():.3f}')
lines.append(f'trial 0 large: {f.large.mean():.3f}; by whether paddle left at 0: at0 {f[f.betloc==0].large.mean():.3f}, moved {f[f.betloc!=0].large.mean():.3f}')
# carry-over from previous block end
l = H[H.trial == 99][['sub', 'block', 'betloc', 'obs', 'large']].copy(); l['block'] += 1
m = f.merge(l, on=['sub', 'block'], suffixes=('', '_prev'))
lines.append(f'trial-0 paddle == previous block last paddle (±0.01): {(np.abs(cdiff(m.betloc, m.betloc_prev)) < 0.01).mean():.3f}; '
             f'median |trial-0 paddle - prev last paddle| {np.median(np.abs(cdiff(m.betloc, m.betloc_prev))):.1f} deg; '
             f'median |trial-0 paddle - prev last beam| {np.median(np.abs(cdiff(m.betloc, m.obs_prev))):.1f}')
mm = m[m.betloc != 0]
lines.append(f'  among moved trial-0 paddles (n={len(mm)}): median |.-prev last paddle| {np.median(np.abs(cdiff(mm.betloc, mm.betloc_prev))):.1f}, '
             f'|.-prev last beam| {np.median(np.abs(cdiff(mm.betloc, mm.obs_prev))):.1f} (uniform expectation 90)')
# width carry-over: P(trial-0 width == prev block last width) vs P(same) expected from marginal rates
same = (m.large == m.large_prev).groupby(m['sub']).mean()
exp = m.groupby('sub').apply(lambda z: z.large.mean() * z.large_prev.mean() + (1 - z.large.mean()) * (1 - z.large_prev.mean()), include_groups=False)
lines.append(fmt(summ(same - exp, 'P(trial-0 width == prev block final width) minus independence expectation')))
# P(large) by trial in block 0..9, human vs prev regime-free; and first-trial gain
rows = []
for name, X in [('human', H), ('kalman', K)]:
    X = X[X.upd_c.notna() & (X.trial < 10)].copy(); X['gain'] = X.upd_c / X.pe
    X = X[X.pe.abs() > 5]
    g = X.groupby(['sub', 'trial']).agg(gain=('gain', 'median'), onto=('gain', lambda v: v.between(0.9, 1.1).mean()),
                                         large=('large', 'mean')).reset_index()
    g['agent'] = name; rows.append(g)
G = pd.concat(rows); G.to_csv(f'{SEC}/tables/block_start.csv', index=False)
s = G.groupby(['agent', 'trial'])[['gain', 'onto', 'large']].agg(['mean', sem]).round(3)
lines.append('first 10 trials (|pe|>5): per-subject median gain, P(gain in [0.9,1.1]), P(large):\n' + s.to_string())
# trial-0 gain vs block index (learning that the first beam is informative?)
f0 = H[(H.trial == 0) & (H.pe.abs() > 5)].copy(); f0['gain'] = f0.upd_c / f0.pe
r = f0.groupby('sub').apply(lambda z: stats.spearmanr(z.block, z.gain.clip(-1, 2)).statistic, include_groups=False)
lines.append(fmt(summ(r, 'per-subject Spearman(block index, trial-0 gain)')))
lines.append(f'trial-0 gain per block (mean of subject values): ' + ' '.join(f'{v:.2f}' for v in f0.groupby(["block", "sub"]).gain.median().groupby("block").mean()))
# early-block width vs previous block's end regime? (does block start with the width used at end of previous block)
open(f'{SEC}/tables/a08_blockstart.txt', 'w').write('\n'.join(lines)); print('\n'.join(lines))
