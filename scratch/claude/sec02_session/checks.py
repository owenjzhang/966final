"""Robustness checks: within-participant speed-accuracy (rank-based), long blocks, duplicates, page re-log structure."""
import sys; sys.path.insert(0, '/Users/owenjz/Workspace/Docs/966/final/scratch/claude/shared')
from common import *
from scipy import stats
OUT = f'{WORK}/sec02_session'
BL = pd.read_csv(f'{OUT}/tables/blocks_timing_behaviour.csv')
E = load_events(); T, B = load(); sid2sub = T.drop_duplicates('sub').set_index('sub_id')['sub'].to_dict()
# duplicate-time event
for s, e in E.items():
    ts = [t for t, _ in e['viewInstruction']]
    d = [x for x in ts if ts.count(x) > 1]
    if d: print('dup time sub', sid2sub[s], [(t, p) for t, p in e['viewInstruction'] if t in d])
# long blocks relative to participant median
BL['rel'] = BL.dur / BL.groupby('sub').dur.transform('median')
print('blocks > 1.5x own median:', (BL.rel > 1.5).sum(), 'of which block 1:', ((BL.rel > 1.5) & (BL.block == 0)).sum())
print(BL[BL.rel > 1.5][['sub', 'block', 'dur', 'rel', 'score']].round(2).to_string())
print('blocks > 2x own median (excluding block 1):', ((BL.rel > 2) & (BL.block > 0)).sum())
# within-participant, rank-based: residualise on group block profile, per-participant spearman
BL['lspt'] = np.log(BL.spt)
for excl1 in [False, True]:
    D = BL[BL.block > 0] if excl1 else BL
    out = {}
    for y in ['score', 'hit', 'large', 'still', 'absupd', 'abserr']:
        r = []
        for s, d in D.groupby('sub'):
            # remove the group-average block profile, then the participant's mean
            yr = d[y] - d.block.map(D.groupby('block')[y].mean())
            xr = d.lspt - d.block.map(D.groupby('block').lspt.mean())
            r.append(stats.spearmanr(xr, yr).statistic)
        r = np.array(r); out[y] = r
        print(f'excl block1={excl1} {y}: mean within-sub rho(pace,y)= {r.mean():.3f} CI {np.round(boot_ci(r),3)} wilcoxon p={stats.wilcoxon(r).pvalue:.3f} n<0 {np.sum(r<0)}')
    if excl1: pd.DataFrame(out, index=sorted(BL['sub'].unique())).to_csv(f'{OUT}/tables/within_sub_pace_rho_excl_block1.csv')
    else: pd.DataFrame(out, index=sorted(BL['sub'].unique())).to_csv(f'{OUT}/tables/within_sub_pace_rho.csv')
# check page 6/7 log structure
PG = pd.read_csv(f'{OUT}/tables/instruction_page_visits.csv')
PG['visit'] = (~PG.rep).cumsum()
v = PG.groupby(['sub', 'visit']).agg(page=('page', 'first'), n=('page', 'size'))
print('logs per visit by page (min/median/max):\n', v.groupby('page').n.agg(['min', 'median', 'max']).T)
# pages visited only after passing
print('page 13/14 visits per participant:', PG[PG.page >= 13].groupby('sub').size().value_counts().to_dict())
# does the page sequence after a failure always restart at 0?
for s, e in E.items():
    v_ = [(t, p) for t, p in e['viewInstruction']]
    for tq, _ in e['submitQuizAnswers'][:-1]:
        nxt = [p for t, p in v_ if t > tq][:1]
        if nxt != [0]: print('fail not followed by page 0', sid2sub[s], nxt)
    tq = e['submitQuizAnswers'][-1][0]; nxt = [p for t, p in v_ if t > tq][:1]
    if nxt != [13]: print('pass not followed by 13', sid2sub[s], nxt)
# per-block median s/trial
print('median s/trial by block:', BL.groupby('block').spt.median().round(3).tolist())
# within-block 13 of sub 14
print(BL[BL['sub'] == 14][['block', 'dur', 'score', 'brk_before']].round(1).to_string())
# second check of paper pace: per-participant mean block duration (mean, sem)
m = BL.groupby('sub').dur.mean(); print('paper check: %.1f +- %.2f s (sem); median-based per participant %.1f' % (m.mean(), sem(m), BL.groupby('sub').dur.median().mean()))
# pace vs score between participants without slowest outliers
SP = pd.read_csv(f'{OUT}/tables/participant_summary.csv', index_col=0)
keep = SP.spt < SP.spt.quantile(.9)
print('pace-score spearman excluding slowest 3: rho=%.2f p=%.3f' % stats.spearmanr(SP.spt[keep], SP.score[keep]))
for g, d in SP.groupby('kbd'):
    print('device', g, 'pace-score rho=%.2f p=%.3f' % stats.spearmanr(d.spt, d.score))
# use block-median pace (robust to pauses)
med = BL.groupby('sub').spt.median()
print('median-pace vs score rho=%.2f p=%.4f' % stats.spearmanr(med, SP.score))
