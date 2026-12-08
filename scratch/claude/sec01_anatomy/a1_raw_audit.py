"""Section 1, part 1: raw-file audit straight from the JSON (does not rely on shared tables).
Writes tables/*.csv and prints a log (saved as logs/a1_raw_audit.txt by run_all)."""
import json, os, glob, re, sys
import numpy as np, pandas as pd
sys.path.insert(0, '/Users/owenjz/Workspace/Docs/966/final/scratch/claude/shared')
from common import cdiff, ROOT
D = f'{ROOT}/data/random-walk-env'
OUT = f'{ROOT}/scratch/claude/sec01_anatomy'
os.makedirs(f'{OUT}/tables', exist_ok=True)

subs = pd.read_csv(f'{D}/subjects.csv')
print('subjects.csv rows', len(subs), 'cols', list(subs.columns), 'unique ids', subs.sub_id.nunique())
print('ID format: lengths', subs.sub_id.str.len().unique(), 'all lowercase hex:',
      subs.sub_id.str.fullmatch(r'[0-9a-f]{24}').all())
dirs = sorted(glob.glob(f'{D}/sub-*'))
print('sub folders', len(dirs), 'match subjects.csv:', set(os.path.basename(d)[4:] for d in dirs) == set(subs.sub_id))
print('subjects.csv sorted by id?', list(subs.sub_id) == sorted(subs.sub_id))

# ---------------- files on disk ----------------
frows = []
for d in dirs:
    for f in sorted(os.listdir(d)):
        kind = 'main' if 'sub-data' in f else 'events' if 'exp-events' in f else 'block' if '_block-' in f else 'other'
        frows.append(dict(sub=os.path.basename(d)[4:], file=f, kind=kind, bytes=os.path.getsize(f'{d}/{f}')))
F = pd.DataFrame(frows)
print('\nFiles per participant:', F.groupby('sub').size().unique(), '; kinds per participant:',
      F.groupby(['sub', 'kind']).size().unstack().drop_duplicates().to_dict('records'))
fs = F.groupby('kind').bytes.agg(['count', 'min', 'median', 'max', 'sum'])
print(fs.to_string()); fs.to_csv(f'{OUT}/tables/file_sizes.csv')
print('total bytes', F.bytes.sum(), 'other top-level files', os.listdir(D))
for f in sorted(os.listdir(D)):
    if os.path.isfile(f'{D}/{f}'): print('  top-level', f, os.path.getsize(f'{D}/{f}'))

# ---------------- main files ----------------
mains, blocks, evs = {}, [], {}
missing_refs = []
for _, r in subs.iterrows():
    sid = r.sub_id
    m = json.load(open(f'{ROOT}/{r.data_file}')); mains[sid] = m
    sdir = os.path.dirname(f'{ROOT}/{r.data_file}')
    for k in m['blockDataFiles'] + [m['expEventDataFile']] + m['blockEventDataFiles']:
        if not os.path.exists(f'{sdir}/{k}'): missing_refs.append((sid, k))
    for i, bf in enumerate(m['blockDataFiles']):
        b = json.load(open(f'{sdir}/{bf}')); b['_file'] = bf; b['_fileidx'] = int(re.search(r'block-(\d+)\.json', bf).group(1))
        b['_listpos'] = i; blocks.append(b)
    evs[sid] = json.load(open(f'{sdir}/{m["expEventDataFile"]}'))
print('\nMain-file keys:', sorted(set(tuple(sorted(m)) for m in mains.values())))
print('version values', set(m['version'] for m in mains.values()))
print('subjectId == folder id for all:', all(m['subjectId'] == s for s, m in mains.items()))
print('len blockDataFiles', set(len(m['blockDataFiles']) for m in mains.values()),
      'len blockEventDataFiles', set(len(m['blockEventDataFiles']) for m in mains.values()))
print('referenced but missing files:', len(missing_refs), 'all are block-events:',
      all('block-events' in k for _, k in missing_refs))
print('example missing:', missing_refs[0][1])
print('event-file top keys', set(tuple(e.keys()) for e in evs.values()))
print('event names', sorted(set(k for e in evs.values() for k in e['events'])))

# ---------------- block files ----------------
print('\nBlock-file keys:', set(tuple(sorted(k for k in b if not k.startswith('_'))) for b in blocks))
print('n block files', len(blocks))
print('blockIdx == fileidx-1:', all(b['blockIdx'] == b['_fileidx'] - 1 for b in blocks),
      '; list order == blockIdx:', all(b['blockIdx'] == b['_listpos'] for b in blocks))
print('subjectId matches:', all(b['subjectId'] in b['_file'] for b in blocks), 'version', set(b['version'] for b in blocks))
print('nTrials', set(b['nTrials'] for b in blocks), 'array lengths',
      set(len(b[k]) for b in blocks for k in ['obs', 'hmean', 'hsd', 'trialIdx', 'betloc', 'betwid']))
print('trialIdx == 0..99:', all(b['trialIdx'] == list(range(100)) for b in blocks))
print('per sub blockIdx sets complete:', all(sorted(b['blockIdx'] for b in blocks if b['subjectId'] == s) == list(range(15)) for s in mains))

def arr(k): return np.concatenate([np.asarray(b[k], float) for b in blocks])
obs, hm, hsd, bl, bw = arr('obs'), arr('hmean'), arr('hsd'), arr('betloc'), arr('betwid')
types = {k: set(type(x).__name__ for b in blocks for x in b[k]) for k in ['obs', 'hmean', 'hsd', 'betloc', 'betwid', 'trialIdx']}
print('JSON value types', types)
print('any NaN/None:', {k: int(np.isnan(arr(k)).sum()) for k in ['obs', 'hmean', 'hsd', 'betloc', 'betwid']})
dd = []
def rng(name, x, note=''):
    dd.append(dict(field=name, min=np.min(x), max=np.max(x), n_unique=len(np.unique(x)), note=note)); return dd[-1]
print(rng('obs', obs)); print(rng('hmean', hm)); print(rng('hsd', hsd)); print(rng('betloc', bl)); print(rng('betwid', bw))
print('obs in [0,360):', ((obs >= 0) & (obs < 360)).all(), 'obs integer-valued frac', np.mean(obs == np.round(obs)))
print('hmean integer:', np.all(hm == np.round(hm)), 'in [0,360):', ((hm >= 0) & (hm < 360)).all(), 'count ==0', (hm == 0).sum(), '==360', (hm == 360).sum())
print('hsd values', np.unique(hsd, return_counts=True))
print('betwid exact values', [repr(v) for v in np.unique(bw)], np.unique(bw, return_counts=True)[1])
print('betloc in [0,360) frac', np.mean((bl >= 0) & (bl < 360)), 'negative frac', np.mean(bl < 0), '>=360 frac', np.mean(bl >= 360))
print('betloc turns (floor(betloc/360)) counts', dict(zip(*np.unique(np.floor(bl / 360), return_counts=True))))
# is betloc unwrapped, i.e. continuous within a block (no jumps near 360)?
jumps = []
for b in blocks:
    x = np.asarray(b['betloc']); d = np.diff(x); jumps.append(np.abs(d).max())
jumps = np.array(jumps)
print('max |betloc[t+1]-betloc[t]| per block: median', np.median(jumps), 'max', jumps.max(),
      '; blocks with any raw step >180:', (jumps > 180).sum())
# integer / grid structure in betloc
fr15 = np.isclose((bl / 1.5) % 1, 0, atol=1e-6) | np.isclose((bl / 1.5) % 1, 1, atol=1e-6)
print('betloc on 1.5 grid frac', fr15.mean())
# betloc at trial 0 of each block
b0 = np.array([b['betloc'][0] for b in blocks])
print('betloc trial0 unique values (first 10)', np.unique(np.round(b0, 6))[:10], 'n unique', len(np.unique(np.round(b0, 6))))
# score / pounds
print('\nblock score type', set(type(b['score']).__name__ for b in blocks), 'pounds type', set(type(b['pounds']).__name__ for b in blocks))
pd.DataFrame(dd).to_csv(f'{OUT}/tables/raw_field_ranges.csv', index=False)

# ---------------- duplicates ----------------
keys = [tuple(np.round(b['obs'], 9)) for b in blocks]
print('\ndistinct obs sequences', len(set(keys)))
print('distinct (obs,hmean,hsd) triples', len(set((tuple(np.round(b['obs'], 9)), tuple(b['hmean']), tuple(b['hsd'])) for b in blocks)))
print('distinct hmean seqs', len(set(tuple(b['hmean']) for b in blocks)), 'distinct hsd seqs', len(set(tuple(b['hsd']) for b in blocks)))
print('obs bit-identical across reuse (exact float equality):', len(set(tuple(b['obs']) for b in blocks)))
print('distinct betloc sequences', len(set(tuple(b['betloc']) for b in blocks)), '(450 = no duplicated responses)')
print('main files: distinct', len(set(json.dumps(m, sort_keys=True) for m in mains.values())))
json.dump({b['subjectId'] + f"_{b['blockIdx']}": dict(score=b['score'], pounds=b['pounds']) for b in blocks},
          open(f'{OUT}/tables/raw_block_scores.json', 'w'))
