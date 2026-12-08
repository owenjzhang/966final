"""Writes the compact 30-row participant table (markdown) used in findings.md."""
import pandas as pd
D = '/Users/owenjz/Workspace/Docs/966/final/scratch/claude/sec09_individuals'
M = pd.read_csv(f'{D}/tables/participant_metrics.csv').sort_values('score', ascending=False)
W = pd.read_csv(f'{D}/tables/width_counterfactual.csv').set_index('sub')
rows = ['| sub | dev | score | hit | P(L) lo / hi | track SD | LR | upd noise | win-stay | s/trial | vs best fixed width |',
        '| --: | :-: | --: | --: | :-: | --: | --: | --: | --: | --: | --: |']
for _, r in M.iterrows():
    s = int(r['sub'])
    rows.append(f"| {s} | {'K' if r.keyboard else 'M'} | {r.score:.0f} | {r.hit:.2f} | {r.p_large_lo:.2f} / {r.p_large_hi:.2f} | "
                f"{r.track_sd:.1f} | {r.lr:.2f} | {r.upd_resid_sd:.1f} | {r.no_move_hit:.2f} | {r.secs_trial:.2f} | {W.loc[s, 'gain_vs_best_fixed']:+.0f} |")
open(f'{D}/tables/participant_table.md', 'w').write('\n'.join(rows) + '\n')
print('\n'.join(rows))
