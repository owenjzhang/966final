import sys; sys.path.insert(0, '/Users/owenjz/Workspace/Docs/966/final/scratch/claude/shared')
from common import *
OUT = f'{WORK}/sec02_session'
BL = pd.read_csv(f'{OUT}/tables/blocks_timing_behaviour.csv'); P = pd.read_csv(f'{OUT}/tables/participant_timeline.csv')
QA = pd.read_csv(f'{OUT}/tables/quiz_attempts.csv').fillna('')
piv = BL.pivot(index='sub', columns='block', values='spt')
sl = np.array([np.polyfit(np.arange(1, 15), np.log(piv.loc[s, 1:].values), 1)[0] for s in piv.index])
ci = boot_ci(sl)
print('blocks1-14 slope %.2f%%/block CI %.2f..%.2f n neg %d' % (100*(np.exp(sl.mean())-1), 100*(np.exp(ci[0])-1), 100*(np.exp(ci[1])-1), (sl < 0).sum()))
inblock = BL.groupby('sub').dur.sum()
print('in-block share median %.3f; span share median %.3f' % ((inblock / P.set_index('sub').session).median(), (P.task_time / P.session).median()))
print('P2 block0 min %.2f' % (BL[(BL['sub'] == 2) & (BL.block == 0)].dur.iloc[0] / 60))
f = QA[QA.attempt == 1]; print('Q1 first-attempt wrong answers', f[f.q1 != 'D'].q1.value_counts().to_dict())
print('median-block s/trial kbd/mouse', BL.groupby('sub').spt.median().groupby(BL.groupby('sub').kbd.first()).mean().round(2).to_dict())
