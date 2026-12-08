"""Per-participant metric table + split-half / early-late / per-block versions.
Outputs (tables/):
  participant_metrics.csv     one row per sub, all metrics on all 15 blocks
  metrics_odd.csv, metrics_even.csv   same metrics on odd / even blocks (reliability)
  metrics_early.csv, metrics_late.csv blocks 0-4 / 10-14
  metrics_perblock.csv        metrics per sub x block (stability)
  device_by_block.csv         mean on_grid per sub x block
"""
import sys; sys.path.insert(0, '/Users/owenjz/Workspace/Docs/966/final/scratch/claude/shared')
from common import *

OUT = '/Users/owenjz/Workspace/Docs/966/final/scratch/claude/sec09_individuals/tables'
T, B = load()
E = load_events()

# block durations (s) from events
dur = []
for sid, ev in E.items():
    st = {v: t for t, v in ev['startBlock']}
    fi = {v: t for t, v in ev['finishBlock']}
    for b in st:
        if b in fi:
            dur.append(dict(sub_id=sid, block=int(b), dur_s=(fi[b] - st[b]) / 1000.0))
DUR = pd.DataFrame(dur)
B = B.merge(DUR, on=['sub_id', 'block'], how='left')


def slope(x, y):
    x = np.asarray(x, float); y = np.asarray(y, float)
    m = ~(np.isnan(x) | np.isnan(y))
    x, y = x[m], y[m]
    if len(x) < 5 or np.var(x) == 0:
        return np.nan
    return np.cov(x, y, ddof=0)[0, 1] / np.var(x)


def metrics(d, b):
    """d: trial rows of one participant (subset of blocks); b: matching block rows."""
    r = {}
    r['score'] = b['score'].mean()
    r['score_sd'] = b['score'].std(ddof=1) if len(b) > 1 else np.nan
    r['score_slope'] = slope(b['block'], b['score']) if len(b) > 2 else np.nan
    r['hit'] = d['hit'].mean()
    r['hit_small'] = d.loc[d.large == 0, 'hit'].mean()
    r['hit_large'] = d.loc[d.large == 1, 'hit'].mean()
    lo, hi = d[d.hi == 0], d[d.hi == 1]
    r['hit_lo'] = lo['hit'].mean(); r['hit_hi'] = hi['hit'].mean()
    r['p_large'] = d['large'].mean()
    r['p_large_lo'] = lo['large'].mean(); r['p_large_hi'] = hi['large'].mean()
    r['width_sens'] = r['p_large_hi'] - r['p_large_lo']
    # width switches: within-block changes of paddle size, per 100 transitions
    sw = d['large'].values != d['prev_large'].values
    valid = ~np.isnan(d['prev_large'].values)
    r['width_switch_100'] = 100 * sw[valid].mean()
    # reactive width: P(large | previous trial missed) - P(large | previous hit)
    r['large_after_miss'] = d.loc[d.prev_hit == 0, 'large'].mean() - d.loc[d.prev_hit == 1, 'large'].mean()
    # tracking error
    r['track_sd'] = d['err_mean'].std(ddof=1)
    r['track_sd_lo'] = lo['err_mean'].std(ddof=1); r['track_sd_hi'] = hi['err_mean'].std(ddof=1)
    r['abs_pe_lo'] = lo['pe'].abs().mean(); r['abs_pe_hi'] = hi['pe'].abs().mean()
    # updates (rows with a next trial)
    u = d[~d.upd_c.isna()]
    ul, uh = u[u.hi == 0], u[u.hi == 1]
    r['lr'] = slope(u.pe, u.upd_c)
    r['lr_lo'] = slope(ul.pe, ul.upd_c); r['lr_hi'] = slope(uh.pe, uh.upd_c)
    r['lr_diff'] = r['lr_lo'] - r['lr_hi']
    big = u[u.pe.abs() > 10]
    ratio = big.upd_c / big.pe
    r['lr_median_ratio'] = ratio.median()
    r['no_move'] = (u.upd_c.abs() < 0.01).mean()
    r['no_move_hit'] = (u[u.hit == 1].upd_c.abs() < 0.01).mean()    # win-stay: no move after a captured beam
    r['no_move_miss'] = (u[u.hit == 0].upd_c.abs() < 0.01).mean()
    r['full_upd'] = ((ratio >= 0.9) & (ratio <= 1.1)).mean()
    r['partial_upd'] = ((ratio > 0.1) & (ratio < 0.9)).mean()
    r['over_upd'] = (ratio > 1.1).mean()
    r['wrong_dir'] = (ratio < -0.1).mean()
    # update noise: SD of residual of upd_c around the per-person linear fit on pe (with intercept)
    if len(u) > 5:
        bcoef = np.polyfit(u.pe, u.upd_c, 1)
        res = u.upd_c - np.polyval(bcoef, u.pe)
        r['upd_resid_sd'] = res.std(ddof=2)
        r['upd_r2'] = 1 - res.var() / u.upd_c.var()
        r['upd_resid_mad'] = 1.4826 * np.median(np.abs(res - np.median(res)))  # robust version
    mv = u[u.upd_c.abs() >= 0.01]
    r['med_abs_upd_move'] = mv.upd_c.abs().median()
    # per-update device signature: nonzero raw updates that are exact multiples of 1.5 deg (keyboard steps)
    q = mv.upd.values / 1.5
    r['kbd_step_frac'] = np.mean(np.abs(q - np.round(q)) < 1e-6)
    r['on_grid'] = d['on_grid'].mean()
    r['secs_trial'] = (b['dur_s'] / 100).median()
    return r


def table(blocks=None):
    rows = []
    for s, d in T.groupby('sub'):
        b = B[B['sub'] == s]
        if blocks is not None:
            d = d[d.block.isin(blocks)]; b = b[b.block.isin(blocks)]
        r = metrics(d, b); r['sub'] = s; r['sub_id'] = d.sub_id.iloc[0]
        rows.append(r)
    M = pd.DataFrame(rows)
    return M[['sub', 'sub_id'] + [c for c in M.columns if c not in ('sub', 'sub_id')]]


if __name__ == '__main__':
    M = table()
    M['keyboard'] = (M.on_grid > 0.5).astype(int)
    M['score_rank'] = M.score.rank(ascending=False).astype(int)
    M.to_csv(f'{OUT}/participant_metrics.csv', index=False)
    table(range(1, 15, 2)).to_csv(f'{OUT}/metrics_odd.csv', index=False)
    table(range(0, 15, 2)).to_csv(f'{OUT}/metrics_even.csv', index=False)
    table(range(0, 5)).to_csv(f'{OUT}/metrics_early.csv', index=False)
    table(range(10, 15)).to_csv(f'{OUT}/metrics_late.csv', index=False)
    pb = []
    for blk in range(15):
        m = table([blk]); m['block'] = blk; pb.append(m)
    pd.concat(pb).to_csv(f'{OUT}/metrics_perblock.csv', index=False)
    T.groupby(['sub', 'block']).on_grid.mean().unstack().to_csv(f'{OUT}/device_by_block.csv')
    print(M.describe().T.round(3).to_string())
