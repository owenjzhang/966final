"""Scoreboard: paper summary reproduction, 2x2 outcome table, counterfactual width policies."""
import sys; sys.path.insert(0, '/Users/owenjz/Workspace/Docs/966/final/scratch/claude/shared')
from common import *
from scipy import stats
OUT = f'{WORK}/sec05_performance'
T, B = load()
ap = abs(T.pe)

def ms(x):
    x = np.asarray(x, float); return f'{x.mean():.3f} ± {sem(x):.3f}'

print('=== Paper summary reproduction (mean ± sem over 30 participants) ===')
ps = T.groupby('sub').agg(hit=('hit', 'mean'), large=('large', 'mean'))
ps['score'] = B.groupby('sub').score.mean()
ps['pts_trials'] = T.groupby(['sub', 'block']).points.sum().groupby('sub').mean()
print('hit rate %', ms(100 * ps.hit))
print('small %', ms(100 * (1 - ps.large)), ' large %', ms(100 * ps.large))
print('score/block incl 110 start', ms(ps.score))
print('points earned in trials/block (excl 110)', ms(ps.pts_trials))
print('block score min/max', B.score.min(), B.score.max(), ' n blocks with score<110:', (B.score < 110).sum())
print('median, IQR of per-sub score', ps.score.median(), ps.score.quantile([.25, .75]).values)
ps.to_csv(f'{OUT}/tables/per_sub_basic.csv')
# check totalScore consistency
tot = B.groupby('sub').agg(ts=('totalScore', 'first'), s=('score', 'sum'))
print('totalScore == sum block scores?', (tot.ts == tot.s).all(), (tot.ts - tot.s).describe()[['min', 'max']].values)
print('pounds per point check', (B.totalPounds / B.totalScore).describe()[['min', 'max']].values)

print('\n=== 2x2 outcome table ===')
rows = []
for hi in (0, 1):
    for lg in (0, 1):
        m = (T.hi == hi) & (T.large == lg)
        g = T[m].groupby('sub')
        # per-participant quantities
        share = m.groupby(T['sub']).mean()                              # share of all trials
        nsub = T.groupby('sub').size()
        hit = g.hit.mean().reindex(range(30))                            # NaN if participant never used this cell
        ppt = g.points.mean().reindex(range(30))
        contrib = g.points.sum().reindex(range(30)).fillna(0) / 15     # points per block from this cell
        miss_loss = (g.hit.apply(lambda h: (1 - h).sum()) * 10 / 15).reindex(range(30)).fillna(0)
        rows.append(dict(regime='high' if hi else 'low', width='large' if lg else 'small',
                         n_pooled=int(m.sum()), share_pooled=m.mean(), hit_pooled=T.hit[m].mean(),
                         ppt_pooled=T.points[m].mean(), pts_pooled_per_block=T.points[m].sum() / 450,
                         share_sub=share.mean(), share_sub_sem=sem(share),
                         hit_sub=np.nanmean(hit), hit_sub_sem=sem(hit), n_sub_used=int(hit.notna().sum()),
                         ppt_sub=np.nanmean(ppt), contrib_sub=contrib.mean(), contrib_sub_sem=sem(contrib),
                         misslosspb_sub=miss_loss.mean()))
O = pd.DataFrame(rows)
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 30)
print(O.round(3))
O.to_csv(f'{OUT}/tables/outcome_2x2.csv', index=False)
print('regime share pooled', T.hi.mean(), ' P(large|low), P(large|high) pooled', T.groupby('hi').large.mean().values)
pl = T.groupby(['sub', 'hi']).large.mean().unstack()
print('per-sub P(large|low)', ms(pl[0]), 'P(large|high)', ms(pl[1]), 'diff', ms(pl[1] - pl[0]),
      stats.wilcoxon(pl[1] - pl[0]))
hr = T.groupby(['sub', 'hi']).hit.mean().unstack()
print('per-sub hit low', ms(hr[0]), 'hit high', ms(hr[1]))
pp = T.groupby(['sub', 'hi']).points.mean().unstack()
print('per-sub pts/trial low', ms(pp[0]), ' high', ms(pp[1]))
# hit rate by width (any regime)
hw = T.groupby(['sub', 'large']).hit.mean().unstack()
print('hit small', ms(hw[0]), 'hit large', ms(hw[1]))
# losses: total points lost to misses per block by cell
print('pooled points lost to misses per block by cell:')
print((T[T.hit == 0].groupby(['hi', 'large']).size() * 10 / 450).round(2))
print('pooled points gained (hits) per block by cell:')
print((T[T.hit == 1].groupby(['hi', 'large']).points.sum() / 450).round(2))

print('\n=== counterfactual width policies, participants own paddle locations ===')
cf = pd.DataFrame({'sub': T['sub'], 'block': T.block, 'hi': T.hi})
cf['actual'] = T.points
cf['always_small'] = np.where(ap <= 30, 10, -10)
cf['always_large'] = np.where(ap <= 60, 5, -10)
cf['regime_rule'] = np.where(T.hi == 1, cf.always_large, cf.always_small)   # small in low, large in high (oracle regime)
cf['regime_rule_rev'] = np.where(T.hi == 1, cf.always_small, cf.always_large)
cf['oracle_width'] = np.maximum(cf.always_small, cf.always_large)          # knows the beam (upper bound for width only)
cf['shuffled_width'] = np.nan
rng = np.random.default_rng(1)
# keep each participant's width choices but permute them within block (break link with pe)
sh = []
for (s, b), g in T.groupby(['sub', 'block']):
    lg = rng.permutation(g.large.values)
    a = abs(g.pe.values)
    sh.append(np.where(lg == 1, np.where(a <= 60, 5, -10), np.where(a <= 30, 10, -10)))
cf['shuffled_width'] = np.concatenate(sh)  # groupby sorted order == T order? check
assert (T[['sub', 'block']].values == T.sort_values(['sub', 'block', 'trial'])[['sub', 'block']].values).all()
pols = ['actual', 'always_small', 'always_large', 'regime_rule', 'regime_rule_rev', 'shuffled_width', 'oracle_width']
pb = cf.groupby(['sub', 'block'])[pols].sum().groupby('sub').mean() + 110
res = pd.DataFrame({'mean': pb.mean(), 'sem': pb.apply(sem), 'min': pb.min(), 'max': pb.max(),
                    'n_sub_beats_actual': (pb.gt(pb.actual, axis=0)).sum()})
for p in pols[1:]:
    d = pb[p] - pb.actual
    res.loc[p, 'diff_vs_actual'] = d.mean(); res.loc[p, 'diff_sem'] = sem(d)
    res.loc[p, 'p_wilcoxon'] = stats.wilcoxon(d).pvalue
print(res.round(3))
res.to_csv(f'{OUT}/tables/counterfactual_policies.csv')
pb.to_csv(f'{OUT}/tables/counterfactual_per_sub.csv')
# by regime: per-trial points of each policy in each regime
print(cf.groupby('hi')[pols].mean().round(3))
print('best single-width per participant: n with always_small > always_large', (pb.always_small > pb.always_large).sum())
