import sys; sys.path.insert(0, '/Users/owenjz/Workspace/Docs/966/final/scratch/claude/shared')
from common import *
OUT = f'{WORK}/sec02_session'
P = pd.read_csv(f'{OUT}/tables/participant_timeline.csv'); BL = pd.read_csv(f'{OUT}/tables/blocks_timing_behaviour.csv')
print('consent >60s:', (P.consent > 60).sum(), 'top:', P.nlargest(4, 'consent')[['sub', 'consent']].round(0).values.tolist())
print('participants with any break >60 s:', (P.break_max > 60).sum(), '; >120:', (P.break_max > 120).sum())
print('review time per failed attempt (s): median', ((P.instr_total - P.instr_first) / (P.n_quiz - 1)).dropna().median().round(1))
print('block-1 s/trial median %.2f; blocks 2-15 participant-median s/trial median %.2f' % (BL[BL.block == 0].spt.median(), BL[BL.block > 0].groupby('sub').spt.median().median()))
print('share of session in task (median): %.2f' % (P.task_time / P.session).median())
print('break total min median %.1f' % (P.break_total.median() / 60))
print('sub 29 consent/instr min', P.set_index('sub').loc[29, ['consent', 'instr_first', 'instr_total']].astype(float).div(60).round(1).to_dict())
print('fastest participant mean s/trial', BL.groupby('sub').spt.mean().nsmallest(3).round(3).to_dict(), 'slowest', BL.groupby('sub').spt.mean().nlargest(3).round(3).to_dict())
