"""Render the weak-penalty sensitivity table from the fit summaries."""
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent

def signed(v):return f'{v:+.6f}'.replace('-','−')

def interval(vals):return '['+', '.join(signed(v) for v in vals)+']'

def main():
    r=json.loads((HERE/'results.json').read_text());rows=[]
    for tag,sd in [('one','1'),('half','½'),('two','2')]:
        free,blind='free_'+tag,'blind_'+tag
        for a,b,title in [(free,blind,'Independent A/B over common C'),(free,'neutral','Independent A/B over unity'),
                          (blind,'neutral','Common C over unity'),(free,'unpenalized_free','Regularized A/B over unpenalized A/B')]:
            rec=r['contrasts'][a+'_over_'+b]
            rows.append(f"| {sd} | {title} | {signed(rec['mean'])} | {interval(rec['ci95'])} | {rec['better']} / {rec['tied']} / {rec['worse']} |")
    p=r['parameter_summaries']['one'];d=r['diagnostics'];q=p['quartiles'];primary=r['contrasts']['free_one_over_blind_one'];neutral=r['contrasts']['free_one_over_neutral'];mle=r['contrasts']['free_one_over_unpenalized_free']
    lines=['# Do weak penalties reveal a predictive individual A/B difference?', '',
    f"The individually fitted two-weight model scored **{abs(primary['mean']):.6f} nats per choice lower** than the similarly regularized common-weight model (95% participant-paired CI {interval(primary['ci95'])}, p = {primary['p']:.3f}). Its signed gain over ordinary unit weighting was {signed(neutral['mean'])} {interval(neutral['ci95'])}. Regularization improved the independent model's predictive score by {signed(mle['mean'])} {interval(mle['ci95'])} relative to its own unpenalized fit.",'',
    f"The participant-level median fitted A after overshooting was **{q['A'][1]:.3f}** (IQR {q['A'][0]:.3f}–{q['A'][2]:.3f}). The median B after undershooting was **{q['B'][1]:.3f}** ({q['B'][0]:.3f}–{q['B'][2]:.3f}). The median within-fold ratio A/B was {q['ratio'][1]:.3f} ({q['ratio'][0]:.3f}–{q['ratio'][2]:.3f}). Comparing marginal participant medians, {p['A_gt_B']} of 30 showed A > B, {p['strict']} showed A > 1 > B, {p['reverse_strict']} showed B > 1 > A, {p['both_high']} had both weights above one and {p['both_low']} had both below one. {p['strict_atleast3']} participants had the hypothesized strict ordering simultaneously in at least three folds.",'',
    '## Held-out prediction','',
    '| Fixed SD in octaves | Comparison | Gain (nats/choice) | Paired 95% CI | Better / tied / worse |',
    '| ---: | --- | ---: | --- | ---: |',*rows,'',
    '| Fixed SD in octaves | Independent A/B held-out NLL | Common C held-out NLL | Unity held-out NLL |',
    '| ---: | ---: | ---: | ---: |',
    *[f"| {sd} | {r['losses']['free_'+tag]:.6f} | {r['losses']['blind_'+tag]:.6f} | {r['losses']['neutral']:.6f} |" for tag,sd in [('one','1'),('half','½'),('two','2')]],'',
    '## What the penalty does','',
    'Fit x = log₂ A and y = log₂ B as two continuous, independently variable parameters. The level is g = (x + y)/2 and signed contrast is z = (x − y)/2. Subtract (g² + z²)/(2τ²) from training log likelihood. At x = y = log₂ C, the contrast is zero and both model families pay exactly g²/(2τ²). The fixed one-octave SD applies to g and z. The implied marginal SD for either x or y is √2 octaves. The same analysis is reported at fixed τ = ½ and 2. Every participant and fold optimizes its own coefficients against its own twelve training blocks. The penalty is absent from all held-out scores. One fold contained no training overshoot and its regularized A therefore equaled one. That fold was excluded from estimates of overshoot-weight variation.','',
    'The analysis uses the original observer and motor parameters trained within each fold. The error tag is computed from the previous movement and the beam that exposed its miss, and changes the weight of the following beam. Other beams receive unit likelihood power. The posterior is normalized and carried forward. A multistart exact-likelihood simplex search is followed by continuous one-dimensional profile fits and a fine local search. Additional starting values use the unpenalized fit on the same training data. Each τ is reported separately.','',
    f"All {d['n_responses']:,} held-out scores in each model replayed exactly. The public core filter independently matched {d['independent_core_targets']:,} target locations. The largest reconstructed training-objective discrepancy was {d['max_objective_replay_error']:.2g} nats. Numbers of fitted A, B and C within 0.1 octaves of the wide numerical limits were {d['folds_near_bounds']['one']['A']}, {d['folds_near_bounds']['one']['B']} and {d['folds_near_bounds']['one']['C']}, respectively, at the primary regularization strength.",'',
    'Run `python3 -B evaluate.py`, `python3 -B report.py` and `python3 -B write_report.py`. `participant_estimates.csv` gives each person’s medians and IQRs for each of the three priors. `results.json` includes individual fold coefficients, penalties, unpenalized training and test scores, and all participant-paired comparisons. `heldout.npz` contains the block-aligned trial log densities and `subjects` IDs. Primary keys are `free_one`, `blind_one` and `neutral`.']
    (HERE/'README.md').write_text('\n'.join(lines)+'\n')

if __name__=='__main__':main()
