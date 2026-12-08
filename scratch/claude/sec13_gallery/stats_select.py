"""Per-participant / per-block / per-sequence statistics used to pick gallery examples by rule.
Writes tables/sub_stats.csv, tables/block_stats.csv, tables/seq_stats.csv."""
from gallib import *

T, B = load()
T = T.sort_values(['sub', 'block', 'trial']).reset_index(drop=True)

# next-trial paddle position vs current beam (does the paddle jump onto the last beam?)
T['next_betloc'] = T.groupby(['sub', 'block'])['betloc'].shift(-1)
T['d_next_obs'] = cdiff(T['next_betloc'], T['obs'])           # NaN on last trial
T['jump'] = (np.abs(T['d_next_obs']) < 3).astype(float).where(T['next_betloc'].notna())
T['nomove'] = (np.abs(T['upd_c']) < 0.01).astype(float).where(T['upd_c'].notna())
T['lr'] = (T['upd_c'] / T['pe']).where(np.abs(T['pe']) > 5)
T['wswitch'] = (T['next_large'] != T['large']).astype(float).where(T['next_large'].notna())
T['abserr'] = np.abs(T['err_mean'])

g = T.groupby('sub')
S = pd.DataFrame(dict(
    score=B.groupby('sub')['score'].mean(),
    hit=g['hit'].mean(), large=g['large'].mean(),
    large_hi=T[T.hi == 1].groupby('sub')['large'].mean(), large_lo=T[T.hi == 0].groupby('sub')['large'].mean(),
    on_grid=g['on_grid'].mean(), jump=g['jump'].mean(), nomove=g['nomove'].mean(),
    lr_med=g['lr'].median(), wswitch=g['wswitch'].mean(),
    lapse=(T['abserr'] > 90).groupby(T['sub']).mean(),
    abserr_med=g['abserr'].median()))
S['adapt'] = S['large_hi'] - S['large_lo']
S.to_csv(f'{SEC}/tables/sub_stats.csv', float_format='%.4f')

gb = T.groupby(['sub', 'block'])
BS = B.set_index(['sub', 'block'])[['seq', 'score']].join(pd.DataFrame(dict(
    hit=gb['hit'].mean(), large=gb['large'].mean(), abserr_med=gb['abserr'].median(),
    frac_hi=gb['hi'].mean(), nomove=gb['nomove'].mean(), jump=gb['jump'].mean())))
BS.to_csv(f'{SEC}/tables/block_stats.csv', float_format='%.4f')

# sequence difficulty
def seq_drift(d):
    hm = d.sort_values('trial')['hmean'].to_numpy(float)
    u = hm[0] + np.cumsum(np.r_[0, cdiff(hm[1:], hm[:-1])])
    return np.mean(np.abs(np.diff(u)))
one = T[T.groupby('seq')['sub'].transform('min') == T['sub']]
SQ = pd.DataFrame(dict(frac_hi=one.groupby('seq')['hi'].mean(),
                       drift=one.groupby('seq').apply(seq_drift, include_groups=False),
                       n_sub=B.groupby('seq').size(), mean_score=B.groupby('seq')['score'].mean()))
SQ.to_csv(f'{SEC}/tables/seq_stats.csv', float_format='%.4f')

if __name__ == '__main__':
    pd.set_option('display.width', 200)
    print(S.round(3).sort_values('score'))
    print(SQ.sort_values('frac_hi').head(5)); print(SQ.sort_values('frac_hi').tail(5))
    print('corr seq frac_hi vs mean score', SQ[['frac_hi', 'drift', 'mean_score']].corr().round(2))
    print(BS.sort_values('score').head(3)); print(BS.sort_values('score').tail(3))
