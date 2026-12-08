"""Write lab/results/ideas_3_5.md from the saved results of ideas 3 and 5.

Run from scratch/claude:  python3 -m lab.ideas.surprise_history_report
(after surprise_tests, surprise_learner, history_tests and history_controls).
Every number in the tables is read from lab/results/; nothing is refitted here.
"""

import json

import numpy as np

from lab import protocol

R = protocol.RESULTS
B = protocol.baselines()


def losses(label):
    return np.array(json.loads((R / f"{label}.json").read_text())["losses"])


def record(label):
    return json.loads((R / f"{label}.json").read_text())


def p_text(p):
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def cells(a, b):
    """Paired change of loss vector a from b: text for change, better/worse, p-values."""
    c = protocol.compare(a, b)
    return f"{c['mean']:+.4f} ± {c['se']:.4f}", f"{c['better']} / {c['worse']}", f"{p_text(c['t_p'])} / {p_text(c['wilcoxon_p'])}"


def table(rows, base, base_name):
    """rows: (plain sentence, label or loss vector). One markdown table against one baseline."""
    out = [f"| Variant | Fitted numbers | Held-out log loss | Change from {base_name} | Better / worse | p (t-test / Wilcoxon) |",
           "| :-- | :-: | :-: | :-: | :-: | :-: |"]
    for text, label in rows:
        rec = record(label)
        a = np.array(rec["losses"])
        change, bw, p = cells(a, base)
        out.append(f"| {text} | {rec['n_params']} | {a.mean():.4f} | {change} | {bw} | {p} |")
    return "\n".join(out)


def pair(a, b):
    change, bw, p = cells(a, b)
    wilcoxon = p.split(' / ')[1]
    return f"{change} ({bw.replace(' / ', ' better, ')} worse; p {'< 0.001' if wilcoxon.startswith('<') else '= ' + wilcoxon})"


d = protocol.data()
wide_share = (d.width > 90).mean(axis=(1, 2))
both = (wide_share >= 0.2) & (wide_share <= 0.8)
pos, pos_refit, paper_refit = B["position"], B["position_refit"], B["paper_refit"]
z3 = np.load(R / "idea3_losses.npz")
z5 = np.load(R / "idea5_losses.npz")
zc = np.load(R / "idea5_control_losses.npz")


def subset(a, mask):
    c = protocol.compare(a[mask], pos[mask])
    return f"{c['mean']:+.4f} ± {c['se']:.4f} ({c['worse']} of {int(mask.sum())} worse)"


swap_rows = [
    ("**Position** (the baseline): error ÷ half the paddle's width", "idea3_check_position", "r"),
    ("Error from the paddle's centre in degrees, ignoring the paddle's width", "idea3_degrees_for_r", "e"),
    ("Distance of the beam from where the learner expected it ÷ half the paddle's width", "idea3_zh_for_r", "zh"),
    ("Distance of the beam from where the learner expected it ÷ the learner's own spread", "idea3_absz_for_r", "abs_z"),
    ("**The learner's surprise** (minus log probability of the beam). *Primary test*", "idea3_surprise_for_r", "surprise"),
]
swap = ["| What stands in for position, on caught beams | Held-out log loss | Change from position | Better / worse | p (t-test / Wilcoxon) | Among the 21 who used both paddles | Among the 9 who mostly used one |",
        "| :-- | :-: | :-: | :-: | :-: | :-: | :-: |"]
for text, label, key in swap_rows:
    a = losses(label)
    change, bw, p = cells(a, pos)
    if key == "r":
        swap.append(f"| {text} | {a.mean():.4f} | | | | | |")
    else:
        swap.append(f"| {text} | {a.mean():.4f} | {change} | {bw} | {p} | {subset(a, both)} | {subset(a, ~both)} |")

s_ev = record("idea3_evidence_by_surprise")
h_fit = {k: record(f"idea5_{k}") for k in ("reward_fitted_half_life", "movement_fitted_half_life", "movement_reward_fitted_half_lives")}
mr4, m4w = record("idea5_movement_reward_h4"), record("idea5_movement_h4")
catch = record("idea5_control_catch_rate")
ev5 = record("idea5_evidence_reward_h4")

text = f"""# Ideas 3 and 5: the learner's surprise, and reward history

These are exploratory tests run in the lab harness (`scratch/claude/lab/`), not engine results. They use the same participants, folds and score as `bayes/results.md`: 30 participants, 5 folds over blocks, held-out log loss of the next paddle location, lower is better. The learner is held at each participant's `constant_noise` fit unless a row says the noise SD was refitted.

The baseline throughout is the current best formula for the chance of moving the paddle, called **position** here (`response_by_position` in the engine, 3.4295):

- after a caught beam, log odds of moving = floor + slope × *r* + a weight if the paddle moved on the previous response, where *r* is the error as a fraction of half the paddle's width;
- after a missed beam, one constant.

"Fitted numbers" counts everything fitted per participant except the learner's noise SD when it is held fixed (so the baseline has 5: four weights and the scatter of a move). Differences smaller than about 0.003 are not findings. Every variant that was run is listed.

## Idea 3: does behaviour follow the learner's surprise, or the visible outcome?

**Verdict.** For whether people move, position on the paddle wins outright and surprise adds nothing to it. For how far the belief shifts, surprise does have a modest effect: surprising beams are weighted more.

### The head-to-head: one measure at a time in place of position

Each row keeps the baseline formula and swaps only the term in *r*. The four alternatives differ from position in two ways: where "off" is measured from (the paddle's centre, or where the learner expected the beam), and in what units (half the paddle's width, degrees, or the learner's own spread).

{chr(10).join(swap)}

- **Surprise loses by 0.054**, and is worse for 27 of 30 participants. That gives back nearly all of what the position formula gained: the surprise version scores {losses('idea3_surprise_for_r').mean():.4f}, and the paper's own formula scores {B['paper'].mean():.4f}.
- **The reference point matters most.** Measuring from where the learner expected the beam, even in units of the paddle's width, costs 0.042. People react to where the beam landed on their own paddle, not to how far it was from a statistical expectation.
- **The paddle's width matters too.** Measuring from the paddle's centre but in plain degrees costs 0.017. This is the closest thing to a surprise the participant could feel (the paddle is where they expected the beam), and it still loses.
- **It does not hinge on paddle width alone.** The gaps are larger among the 21 participants who used both paddles, where position and surprise come apart most, but surprise also loses among the 9 who mostly used one paddle (0.024, worse for 7 of 9). For those 9, degrees and position are nearly the same thing, and they score the same.
- On caught beams position and surprise are only loosely related (within-participant correlation 0.46 at the median), because the paddle is often not where the learner would have put it.

### Together, after misses, and with no caught/missed split

{table([
    ("Position and surprise together, on caught beams", "idea3_position_plus_surprise"),
    ("Position and distance from the learner's expectation (in spread units) together", "idea3_position_plus_absz"),
    ("Baseline plus a slope on surprise after missed beams", "idea3_surprise_after_miss"),
    ("Baseline plus a slope on distance from the learner's expectation after missed beams", "idea3_absz_after_miss"),
    ("Baseline plus a slope on position (how far outside the paddle) after missed beams", "idea3_position_after_miss"),
    ("No caught/missed split: floor + slope × position (capped at the edge) + previous response", "idea3_pure_position"),
    ("No caught/missed split: floor + slope × distance from the learner's expectation + previous response", "idea3_pure_absz"),
    ("No caught/missed split: floor + slope × surprise + previous response", "idea3_pure_surprise"),
], pos, "position")}

- **Surprise adds nothing to position** (−0.0009 ± 0.0006), and its fitted weight has no consistent sign (positive for 14 participants, negative for 16). Position added to surprise recovers the whole gap: {pair(z3['r+surprise'], z3['surprise'])}.
- **After a miss nothing helps.** Neither surprise nor how far outside the paddle the beam landed improves on a single constant. People move about 95% of the time after any miss.
- **A formula that ignores the paddle entirely does badly.** With no caught/missed split, surprise scores 3.526, worse than the paper's formula. Position without the split loses only 0.009, because position already says most of what "caught or missed" says.

### Surprise inside the learner

Here the chance of moving is left alone and surprise changes the belief update instead: each beam's evidence is multiplied by exp(*k* × surprise), with the noise SD refitted. *k* above 0 means surprising beams move the belief more. These rows use a fast bell-curve version of the learner, which matched the engine exactly for evidence multipliers in the harness's own checks, and are compared with baselines whose noise SD was refitted the same way.

{table([
    ("Evidence scaled by surprise; position formula for moving. *Primary test*", "idea3_evidence_by_surprise"),
    ("Evidence scaled by distance from the learner's expectation (spread units); position formula", "idea3_evidence_by_absz"),
], pos_refit, "position with noise SD refitted (3.4294)")}

{table([
    ("Evidence scaled by surprise; the paper's formula for moving", "idea3_evidence_by_surprise_paper"),
    ("Evidence scaled by distance from the learner's expectation; the paper's formula", "idea3_evidence_by_absz_paper"),
], paper_refit, "the paper's formula with noise SD refitted (3.4853)")}

- **A real but modest gain: 0.009**, the same under either formula for moving, so it adds to the move-probability improvements instead of overlapping with them.
- **Direction:** *k* is positive for {s_ev['k_positive_participants']} participants and negative for {s_ev['k_negative_participants']} (median {s_ev['k_median']:+.2f}). Most people shift their belief more after an improbable beam than the plain learner does, which is what a belief in occasional jumps looks like.
- **It is concentrated.** The median participant gains 0.003 and the top three supply 56% of the total; 11 gain more than 0.005 and 2 lose more than 0.005.
- **It is the near-miss finding again.** `evidence_mult_near_miss` in the engine weights far misses more than near ones; its per-participant gains correlate 0.81 with these. With the paper's formula, the near-miss model is 0.003 ± 0.002 ahead of the surprise rule, using two more fitted numbers; the two cannot be told apart.

### Where this could mislead

- **Surprise comes from one fixed learner.** It is computed from the `constant_noise` learner with each participant's fitted noise SD. A participant whose own expectations differ from that learner's would look unsurprised by it. The "degrees from the paddle's centre" row is the check on this, since it uses the participant's own paddle as the expectation, and position still wins.
- **The learner-side gain is uneven.** On a six-participant trial run it came out slightly negative; it depends on a minority with large gains.
- **Not the engine.** The learner-side rows use the bell-curve learner and three starting points per fit.

## Idea 5: reward history

**Verdict.** Recent reward has a small effect on moving that only shows once recent movement is accounted for, and it goes the opposite way to the idea: people move more after doing well, not after doing badly. Recent movement matters more and over a longer span. Recent reward does not change how fast people learn.

Two running averages are used, both built only from what came before the current trial and restarted each block: **recent points** (in tens: +1 narrow catch, +0.5 wide catch, −1 miss) and **recent movement** (1 if the paddle moved on that response). "Half-life *h*" means a trial *h* steps back counts half as much as the latest one. All history terms act on caught beams only, like the baseline's own previous-response term, unless a row says otherwise.

### Added to the baseline

{table(
    [(f"Recent points, half-life {h}" + (". *Primary test*" if h == 4 else ""), f"idea5_reward_h{h}") for h in (2, 4, 8, 16)]
    + [("Recent points, half-life fitted per participant", "idea5_reward_fitted_half_life")]
    + [(f"Recent movement, half-life {h}", f"idea5_movement_h{h}") for h in (2, 4, 8, 16)]
    + [("Recent movement, half-life fitted per participant", "idea5_movement_fitted_half_life")]
    + [(f"Recent movement and recent points, both half-life {h}" + (". *Primary test*" if h == 4 else ""), f"idea5_movement_reward_h{h}") for h in (2, 4, 8, 16)]
    + [("Recent movement and recent points, each with its own fitted half-life", "idea5_movement_reward_fitted_half_lives")],
    pos, "position")}

What recent points add once recent movement of the same span is already in the formula:

| Half-life | Recent points on top of recent movement | Recent movement on top of recent points |
| :-: | :-: | :-: |
{chr(10).join(f"| {h} | {pair(z5[f'MR_{h}'], z5[f'M_{h}'])} | {pair(z5[f'MR_{h}'], z5[f'R_{h}'])} |" for h in (2, 4, 8, 16))}
| fitted | {pair(z5['fit_MR'], z5['fit_M'])} | |

- **On its own, recent reward is not a finding:** −0.0016 ± 0.0010 at half-life 4, better for 15 and worse for 15.
- **On top of recent movement it adds about 0.004** (half-lives 2 and 4), which is just over the line for a finding. The two histories pull against each other, because misses cause moves: within a participant, recent points and recent movement correlate −0.21. Leaving movement out hides part of the reward effect.
- **The direction is the opposite of the idea.** The weight on recent points is positive for {mr4['participants_positive_negative']['w_R_4'][0]} of 30 participants (median {mr4['median_theta']['w_R_4']:+.2f} in log odds per ten points). After a good stretch people are more likely to adjust the paddle following a catch; after a bad stretch, less.
- **Recent movement matters more:** 0.005 to 0.006 on its own beyond the single previous response, for 23 or 24 of 30 participants, and about 0.008 on top of recent points.
- **Spans differ.** The reward effect is short: strongest at half-lives 2 to 4 and fading by 16; the fitted half-life has a median of {h_fit['movement_reward_fitted_half_lives']['half_life_median']['R']:.1f} trials but is poorly pinned down (middle half {h_fit['movement_reward_fitted_half_lives']['half_life_quartiles']['R'][0]:.1f} to {h_fit['movement_reward_fitted_half_lives']['half_life_quartiles']['R'][1]:.1f}). Movement memory is longer: equally good from 4 to 16, fitted median {h_fit['movement_fitted_half_life']['half_life_median']['M']:.1f} responses. Fitting the half-lives per participant does not beat fixing them.
- **Best of these:** recent movement plus recent points at half-life 4 scores {losses('idea5_movement_reward_h4').mean():.4f}, which is {pair(z5['MR_4'], pos)} against the baseline. The gain is fairly broad: 15 participants gain more than 0.005, none loses that much, and the top three supply 41%.

### In place of the previous-response term

Is what looked like persistence really reward history? Here the baseline's "moved on the previous response" term is removed and something else put in its place.

{table([
    ("No history at all (the baseline without its previous-response term)", "idea5_no_history"),
    ("Recent points (half-life 4) in place of the previous-response term", "idea5_reward_h4_for_moved_last"),
    ("Recent movement (half-life 4) in place of the previous-response term", "idea5_movement_h4_for_moved_last"),
], pos, "position")}

- **Persistence is not reward history.** Recent points in place of the previous response loses 0.015, almost as much as having no history at all (0.016).
- **Persistence is movement history.** A four-response movement memory replaces the previous-response term with no loss. Keeping both is slightly better still: {pair(z5['M_4'], z5['M_for_moved'])}.

### Acting on every response, missed beams included

{table([
    ("Recent points (half-life 4) on every response", "idea5_reward_h4_every_response"),
    ("Recent movement (half-life 4) on every response", "idea5_movement_h4_every_response"),
    ("Recent movement and recent points (half-life 4) on every response", "idea5_movement_reward_h4_every_response"),
], pos, "position")}

Letting the history terms act after missed beams as well helps a little more (3.4183 against 3.4198 for the pair), consistent with the earlier observation that people who had just stayed are less likely to move even after a miss. Recent points still add the same amount on top of recent movement: {pair(z5['MR_all'], z5['M_all'])}.

### Is it really reward? Controls

Recent points could stand in for the paddle in use (a narrow-paddle catch pays twice a wide one) or for the current noise level (low noise means more catches). Each control is added to the baseline plus recent movement (half-life 4).

{table([
    ("Recent movement only (the base for this table)", "idea5_movement_h4"),
    ("+ recent points", "idea5_control_points"),
    ("+ recent catch rate (+1 catch, −1 miss, ignoring points)", "idea5_control_catch_rate"),
    ("+ whether the current paddle is the wide one", "idea5_control_wide"),
    ("+ whether the true noise level is currently low", "idea5_control_low_noise"),
    ("+ wide-paddle indicator + recent points", "idea5_control_wide_points"),
    ("+ low-noise indicator + recent points", "idea5_control_low_noise_points"),
    ("+ both indicators", "idea5_control_wide_low_noise"),
    ("+ both indicators + recent points", "idea5_control_wide_low_noise_points"),
], pos, "position")}

| What recent points add | Change |
| :-- | :-: |
| On top of recent movement | {pair(zc['M+R'], zc['M'])} |
| Recent catch rate instead of points, on top of recent movement | {pair(zc['M+catch'], zc['M'])} |
| On top of recent movement and the wide-paddle indicator | {pair(zc['M+wide+R'], zc['M+wide'])} |
| On top of recent movement and the low-noise indicator | {pair(zc['M+low+R'], zc['M+low'])} |
| On top of recent movement and both indicators | {pair(zc['M+wide+low+R'], zc['M+wide+low'])} |

- **It is about catching, not points.** A plain catch rate does at least as well as points (weight positive for {catch['participants_positive_negative']['w_catch_4'][0]} participants), so the 10-versus-5 payoff is not what carries the effect.
- **It mostly survives the controls,** shrinking from 0.004 to 0.003 with both indicators in, which is at the edge of what counts. The indicators themselves add little (0.002 together).

### Reward history inside the learner

Do people learn faster after doing badly? Each beam's evidence is multiplied by exp(−*k* × recent points), so *k* above 0 means recent losses raise the weight on new evidence. The noise SD is refitted.

{table([(f"Evidence scaled by recent points, half-life {h}; position formula" + (". *Primary test*" if h == 4 else ""), f"idea5_evidence_reward_h{h}") for h in (2, 4, 8, 16)],
       pos_refit, "position with noise SD refitted (3.4294)")}

{table([("Evidence scaled by recent points, half-life 4; the paper's formula", "idea5_evidence_reward_h4_paper")],
       paper_refit, "the paper's formula with noise SD refitted (3.4853)")}

**No.** Nothing here reaches 0.003, and the fitted *k* has no direction: positive for {ev5['k_positive_participants']} participants and negative for {ev5['k_negative_participants']} at half-life 4.

### Where this could mislead

- **Reward and movement histories are tangled.** A miss almost always produces a move, so a stretch of misses is also a stretch of moves. The reward effect only appears with movement in the formula, and its size depends on the movement term being right.
- **The positive sign may be engagement, not reward.** Stretches in which a participant is tracking closely would produce both more catches and more small adjustments. The data cannot separate "doing well makes people adjust" from "people who are paying attention do both". The controls rule out paddle choice and noise level as the whole story, not this.
- **Effect sizes are small.** The reward effect (0.003 to 0.005) is at the limit of what the harness can resolve; the movement-memory effect (0.006) and the pair together (0.010) are clearer.
- **Not the engine.** The learner is held at the `constant_noise` fit in all the move-probability rows.

## Files

Scripts are in `lab/ideas/`: `surprise_tests.py`, `surprise_learner.py`, `history_tests.py`, `history_controls.py`, and `surprise_history_report.py`, which wrote this file. Per-variant results, with per-participant losses, are the `idea3_*.json` and `idea5_*.json` files in `lab/results/`.
"""

import re
text = re.sub(r"(?<![\w.−-])-(?=\d)", "−", text)      # a proper minus sign on negative numbers
(R / "ideas_3_5.md").write_text(text)
print(f"wrote {R / 'ideas_3_5.md'} ({len(text.splitlines())} lines)")
