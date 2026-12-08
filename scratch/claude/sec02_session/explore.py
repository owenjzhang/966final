import sys; sys.path.insert(0, '/Users/owenjz/Workspace/Docs/966/final/scratch/claude/shared')
from common import *
from collections import Counter
E = load_events(); T,B = load()
subs = pd.read_csv(f'{ROOT}/data/random-walk-env/subjects.csv'); print(subs.head(2)); 
order = T.drop_duplicates('sub')[['sub','sub_id']].set_index('sub_id')['sub']
keys=Counter(); 
for s,e in E.items(): keys.update({k:len(v) for k,v in e.items()})
print(keys)
for s,e in E.items():
    print(order[s], {k:len(v) for k,v in e.items()}, 'quiz:', [v for t,v in e['submitQuizAnswers']], 'pages:', [v for t,v in e['viewInstruction']])
# value types
for k in keys:
    vals=[v for e in E.values() for t,v in e.get(k,[])]
    print(k, Counter(type(v).__name__ for v in vals), Counter(map(str,vals)).most_common(5))
# all times sorted check
allev=[]
for s,e in E.items():
    ev=sorted([(t,k,str(v)) for k,vv in e.items() for t,v in vv])
    for k,vv in e.items():
        ts=[t for t,v in vv]
        if ts!=sorted(ts): print('unsorted',s,k)
    sb=e['startBlock']; fb=e['finishBlock']
    if [v for t,v in sb]!=list(range(15)) or [v for t,v in fb]!=list(range(15)): print('block idx odd',s)
    for i in range(15):
        if not sb[i][0]<fb[i][0]: print('neg',s,i)
        if i and sb[i][0]<fb[i-1][0]: print('overlap',s,i)
    # sequence of event types
    seqk=[k for t,k,v in ev]
    # compress
    comp=[]
    for k in seqk:
        if comp and comp[-1][0]==k: comp[-1][1]+=1
        else: comp.append([k,1])
    print(order[s], ' '.join(f'{k[:6]}x{n}' if n>1 else k[:6] for k,n in comp))
# fractional ms
fr=[t%1 for e in E.values() for vv in e.values() for t,v in vv]
print('frac nonzero', np.mean(np.array(fr)>1e-9), sorted(Counter(np.round(np.array(fr),3)).items())[:15])
