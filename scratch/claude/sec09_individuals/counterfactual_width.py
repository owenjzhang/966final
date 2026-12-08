"""Per-participant counterfactual: same paddle placements, but width fixed at small or large for every trial.
Score per block = 110 + sum(points)? -> check the convention against B.score first."""
import sys; sys.path.insert(0, '/Users/owenjz/Workspace/Docs/966/final/scratch/claude/shared')
from common import *
D = '/Users/owenjz/Workspace/Docs/966/final/scratch/claude/sec09_individuals'
T, B = load()
chk = T.groupby(['sub', 'block']).points.sum().reset_index().merge(B, on=['sub', 'block'])
off = (chk.score - chk.points).unique(); print('score - sum(points) offsets:', off)
a = np.abs(T.pe)
T['pts_small'] = np.where(a <= 30, 10, -10); T['pts_large'] = np.where(a <= 60, 5, -10)
g = T.groupby('sub')[['points', 'pts_small', 'pts_large']].sum() / 15 + off[0]
g.columns = ['actual', 'cf_all_small', 'cf_all_large']
g['best_fixed'] = g[['cf_all_small', 'cf_all_large']].max(1)
g['gain_vs_best_fixed'] = g.actual - g.best_fixed
M = pd.read_csv(f'{D}/tables/participant_metrics.csv').set_index('sub')
g['p_large'] = M.p_large; g['width_sens'] = M.width_sens
g.round(1).to_csv(f'{D}/tables/width_counterfactual.csv')
print(g.sort_values('actual', ascending=False).round(1).to_string())
print('n with actual > best fixed:', (g.gain_vs_best_fixed > 0).sum(), ' mean gain', g.gain_vs_best_fixed.mean().round(1),
      ' median', g.gain_vs_best_fixed.median().round(1))
print('n where all-large beats all-small:', (g.cf_all_large > g.cf_all_small).sum())
from scipy import stats
print('gain vs width_sens rho', stats.spearmanr(g.gain_vs_best_fixed, g.width_sens))
