"""LaTeX tables for section.tex: 30-row participant table and the metric-definition table."""
import pandas as pd
D = '/Users/owenjz/Workspace/Docs/966/final/scratch/claude/sec09_individuals'
M = pd.read_csv(f'{D}/tables/participant_metrics.csv').sort_values('score', ascending=False)
IO = pd.read_csv(f'{D}/../sec04_benchmarks/tables/human_vs_yardsticks_by_sub.csv').set_index('sub')
W = pd.read_csv(f'{D}/tables/width_counterfactual.csv').set_index('sub')
R = pd.read_csv(f'{D}/tables/metric_reliability.csv').set_index('metric')
f = lambda x, n=2: f'{x:.{n}f}'.replace('-', '$-$')
rows = []
for _, r in M.iterrows():
    s = int(r['sub'])
    rows.append(' & '.join([f'\\sub{{{s}}}', 'K' if r.keyboard else 'M', f'{r.score:.0f}', f(IO.loc[s, 'frac_of_io_earned']),
                            f(r.hit), f'{f(r.p_large_lo)}/{f(r.p_large_hi)}', f(r.width_switch_100, 1), f(r.track_sd, 1),
                            f(r.lr), f(r.upd_resid_sd, 1), f(r.no_move_hit), f(r.secs_trial), f'{W.loc[s, "gain_vs_best_fixed"]:+.0f}'.replace('-', '$-$')]) + r' \\')
open(f'{D}/tables/participant_table_rows.tex', 'w').write('\n'.join(rows) + '\n')

defs = [('score', 'Score', 'mean block score (110 + points)'),
        ('hit', 'Hit', 'fraction of beams captured'),
        ('p_large', 'P(L)', 'fraction of trials with the large paddle'),
        ('width_sens', 'Width sens.', 'P(L $|$ high) $-$ P(L $|$ low variance)'),
        ('width_switch_100', 'Switches', 'width changes per 100 within-block transitions'),
        ('track_sd', 'Track SD', 'SD of tracking error (deg)'),
        ('lr', 'LR', 'OLS slope of update on PE, with intercept'),
        ('lr_diff', 'LR diff.', 'LR low $-$ LR high variance'),
        ('upd_resid_sd', 'Update noise', 'residual SD of that fit (deg)'),
        ('no_move', 'No-move', 'fraction of updates with $|$update$|<0.01\\deg$'),
        ('no_move_hit', 'Win-stay', 'P(no move $|$ hit)'),
        ('over_upd', 'Over-update', 'update/PE $>1.1$, among $|\\pe|>10\\deg$'),
        ('secs_trial', 's/trial', 'median block duration / 100 (s)'),
        ('score_slope', 'Score slope', 'OLS slope of block score on block (points/block)')]
out = []
for m, nm, de in defs:
    x = R.loc[m]
    dg = 0 if m in ('score', 'score_slope') else (1 if m in ('track_sd', 'upd_resid_sd', 'width_switch_100') else 2)
    out.append(f'{nm} & {de} & {f(x["min"], dg)} to {f(x["max"], dg)} & {x.rel_SB:.2f} \\\\')
open(f'{D}/tables/metric_defs_rows.tex', 'w').write('\n'.join(out) + '\n')
print('\n'.join(out)); print(rows[0])
