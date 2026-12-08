"""Numbers quoted in the commentary (eye-observations checked with code). Output -> tables/checks.txt"""
from gallib import *
import io, contextlib

T, B = load()
T = T.sort_values(['sub', 'block', 'trial']).reset_index(drop=True)
out = io.StringIO()
with contextlib.redirect_stdout(out):
    # 1. reused sequences replay identical beams, not just the same mean
    x = T.groupby(['seq', 'trial'])[['obs', 'hmean', 'hsd']].nunique().max()
    print('max distinct (obs,hmean,hsd) per (seq,trial) across participants:', dict(x))

    # 2. start-of-block paddle
    t0 = T[T.trial == 0]
    a = pd.Series(np.abs(cdiff(t0.betloc, 0)), index=t0.index)
    print(f'trial-0 paddle exactly at 0 deg: {np.mean(a == 0):.3f} of 450 blocks; within 45 deg of 0: {np.mean(a <= 45):.3f}')
    print('per-participant share of blocks starting at exactly 0:',
          np.round(np.sort((a == 0).groupby(t0['sub']).mean().to_numpy()), 2))
    e0 = np.abs(t0.err_mean); e_rest = np.abs(T[T.trial >= 10].err_mean)
    print(f'|paddle-mean| trial 0 median {e0.median():.1f} deg vs trials>=10 median {e_rest.median():.1f} (pooled)')
    print(f'hit rate trial 0 {t0.hit.mean():.3f}, trials 1-4 {T[T.trial.between(1,4)].hit.mean():.3f}, trials>=10 {T[T.trial>=10].hit.mean():.3f} (pooled)')
    # trial-0 width = last width of previous block?
    last = T[T.trial == 99][['sub', 'block', 'large']].assign(block=lambda d: d.block + 1)
    j = t0[['sub', 'block', 'large']].merge(last, on=['sub', 'block'], suffixes=('_0', '_prev99'))
    print(f'trial-0 width equals the previous block\'s last width: {np.mean(j.large_0 == j.large_prev99):.3f} (n={len(j)} block pairs)')
    print(f'block-0 trial-0 large share: {t0[t0.block==0].large.mean():.3f} (n=30)')

    # 3. wrong-direction updates (moved away from the beam), per participant
    m = (np.abs(T.pe) > 20) & T.upd_c.notna() & (np.abs(T.upd_c) > 0.01)
    wd = (np.sign(T.upd_c[m]) != np.sign(T.pe[m])).groupby(T['sub'][m]).mean()
    print('share of moves (|upd_c|>0.01) after |pe|>20 that go AWAY from the beam, per participant: median %.3f, max %.3f (P%02d)'
          % (wd.median(), wd.max(), wd.idxmax()))
    blk = (np.sign(T.upd_c[m]) != np.sign(T.pe[m])).groupby([T['sub'][m], T['block'][m]]).mean()
    print('worst blocks by wrong-direction share:', blk.sort_values().tail(5).round(2).to_dict())

    # 4. off-trajectory single-trial placements ("lapses"): |paddle - mean| > 90 with neighbours < 45
    T['ae'] = np.abs(T.err_mean)
    nb_prev = T.groupby(['sub', 'block'])['ae'].shift(1); nb_next = T.groupby(['sub', 'block'])['ae'].shift(-1)
    iso = (T.ae > 90) & (nb_prev < 45) & (nb_next < 45)
    print(f'isolated off-track placements (|err|>90, both neighbours <45): pooled {iso.sum()} trials; per participant counts:',
          iso.groupby(T['sub']).sum().sort_values(ascending=False).head(6).to_dict())

    # 5. same-sequence spread in score
    g = B.groupby('seq')['score']
    big = B.groupby('seq').size().sort_values(ascending=False).index[:2]
    for sq in big:
        print(f'seq {sq}: n={g.size()[sq]}, scores min {g.min()[sq]} median {g.median()[sq]} max {g.max()[sq]}')
    # 6. strategy switch of P13
    print('P13 per-block P(large):', T[T['sub'] == 13].groupby('block')['large'].mean().round(2).tolist())
    # 7. blocks that are entirely one width
    bl = T.groupby(['sub', 'block'])['large'].mean()
    print(f'blocks with a single width throughout: {np.mean((bl == 0) | (bl == 1)):.3f} of 450 (all-small {np.mean(bl==0):.3f}, all-large {np.mean(bl==1):.3f})')
    # 8. sequence difficulty vs score
    one = T[T.groupby('seq')['sub'].transform('min') == T['sub']]
    fh = one.groupby('seq')['hi'].mean(); ms = B.groupby('seq')['score'].mean()
    print(f'corr(seq fraction SD30, seq mean score) over 100 sequences: r = {np.corrcoef(fh, ms)[0,1]:.2f}')
    # 9. no-move streaks: longest run of identical paddle position (|upd_c|<0.01) per participant
    def longest(v):
        best = cur = 0
        for z in v:
            cur = cur + 1 if z else 0; best = max(best, cur)
        return best
    nm = T.assign(z=np.abs(T.upd_c) < 0.01).groupby(['sub', 'block'])['z'].apply(lambda s: longest(s.to_numpy()))
    print('longest no-move streak (trials) per participant, top 5:', nm.groupby('sub').max().sort_values().tail(5).to_dict())
print(out.getvalue())
open(f'{SEC}/tables/checks.txt', 'w').write(out.getvalue())

# 10. on the two most-shared sequences: do participants differ more in tracking or in width?
with contextlib.redirect_stdout(out):
    BS = pd.read_csv(f'{SEC}/tables/block_stats.csv')
    for sq in [30, 7]:
        x = BS[BS.seq == sq].sort_values('score')
        print(f'seq {sq}: per-block (score, median |err| deg, P(large), hit):',
              list(zip(x.score, x.abserr_med.round(1), x.large.round(2), x.hit.round(2))))
    # 11. P21's early blocks: wrong-direction moves
    print('P21 per-block share of moves away from the beam (|pe|>20):', blk.loc[21].round(2).tolist())
print(out.getvalue().split('# 10')[-1] if False else '')
open(f'{SEC}/tables/checks.txt', 'w').write(out.getvalue())

# 12. width no-change share among regime switches with >= 20 trials left in the block
with contextlib.redirect_stdout(out):
    import episodes as _e
    for dr in ['lo->hi', 'hi->lo']:
        x = _e.SW[(_e.SW.dir == dr) & (_e.SW.t <= 80)]
        print(f'{dr}: {len(x)} switches with >=20 trials of room; no width change within 20 trials: {x.lag.isna().sum()} ({100*x.lag.isna().mean():.0f}%)')
open(f'{SEC}/tables/checks.txt', 'w').write(out.getvalue())
