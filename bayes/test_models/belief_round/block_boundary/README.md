# Does the last beam attract the first report of the next block?

Participants in the random-walk experiment showed little attraction toward the unpredictable direction of the previous block's final beam. Participants in the change-point experiment initially appeared to aim away from it. **The interface’s fixed 0° starting position produced a larger apparent repulsion by itself.** Once that known direction was subtracted, neither cohort showed reliable directional carryover. In both cohorts the same noise-direction test detected attraction over the last two trials *within* a block.

| Signed sine moment | Random walk, mean [participant 95% CI] | Sequence reflection p | Change point, mean [participant 95% CI] | Sequence reflection p |
|---|---:|---:|---:|---:|
| **Primary, first paddle of next block** | +.024 [−.037, +.085] | .694 | −.131 [−.196, −.065] | .039 |
| Preceding paddle, committed before the final beam | +.048 [+.015, +.081] | .219 | −.020 [−.047, +.007] | .340 |
| True starting source of new block, initially unseen | −.008 [−.077, +.061] | .835 | +.006 [−.068, +.079] | .866 |
| Fixed reset at 0° on every trial | +.067 [+.011, +.122] | .406 | −.161 [−.232, −.091] | .036 |
| **First paddle minus fixed reset contribution** | −.043 [−.110, +.024] | .215 | +.031 [−.010, +.071] | .208 |
| First paddle measured around preceding paddle | +.050 [−.014, +.115] | .393 | −.147 [−.208, −.086] | .014 |
| Within block, penultimate beam predicting last paddle | +.149 [+.119, +.180] | .000005 | +.070 [+.041, +.099] | .000080 |

Each statistic is computed separately in each cohort, using every recorded block transition. The correlation with the initial angle of the interface is a concrete failure of the repulsion interpretation. Re-centering the response about the previous paddle still allows the fixed reset to generate a directional association. Subtracting the reset's projected sine on each of the 420 transitions sets the expected signal from an unadjusted reset to zero. It retains participants who chose 0° and gives them an adjustment of zero. The results leave room for smaller directional effects, for longer-lived effects disappearing at reset, and for carryover through width, response time, or some other outcome.

## Timing and statistic

For each adjacent pair of blocks, take the shortest signed angular difference between the last beam and the actual hidden source mean which generated it. Multiply its sign by the sine of the next block's first paddle angle relative to that old mean. A positive sine score indicates a tendency to locate the new paddle on the side of the old source to which the old beam fluctuated. The sine produces a bounded, unitless score and gives small values to near-antipodal reports. Conditioning on the absolute error means no assumed learning rate, estimated belief or subtraction of evidence predicted by a participant model is needed. The analyst uses the hidden source to isolate observation noise. A participant only sees the beam and its categorical outcome.

The exp-events logs give 15 start/finish pairs in increasing order for every participant; each finish precedes the next start. All 900 stored blocks matched the corresponding generated source, noise SD and beam arrays exactly. The task shows the beam for 666 milliseconds after the final paddle is committed, then displays a score summary. At the next block it initializes the paddle to 0° at the narrow width before the participant can position it. The instructions mention optional breaks. They do not establish which participants expected the source to reset. The sequence generator independently draws each source path; the browser samples 15 paths without replacement from a bank of 100 for each environment. The next source is a newly selected path, with small finite-bank dependencies from sampling without replacement.

| Leverage | Random walk | Change point |
|---|---:|---:|
| Participants × transitions | 30 × 14 | 30 × 14 |
| Unique terminal exposures among 420 transitions | 100 | 99 |
| Times each exposure was used, median [range] | 4 [1–10] | 4 [1–9] |
| Median magnitude of terminal beam noise | 11.61° | 9.91° |
| First paddle exactly at 0° | 125/420 | 197/420 |
| First paddle within 3° of 0° | 130/420 | 215/420 |
| Median distance from 0° among nonzero reports | 36.0° | 31.5° |
| First paddle at default on all 14 scored starts | 2/30 | 3/30 |
| Time from preceding finish to next start, median [IQR] | 6.44 s [3.52, 13.86] | 4.43 s [2.62, 11.97] |

Each participant contributes one mean over 14 transitions to the t interval. Sign-reflection p values instead account for sampling the same generated beam on multiple participants: every occurrence of an identical stimulus sequence receives the same independent ± sign in a draw, holding the absolute noise, source and observed response fixed. The observation distribution in the generator is a wrapped normal centered on the hidden source. Absolute terminal standardized errors are unique within each bank's exposures. We use 200,000 Monte Carlo draws and the plus-one, two-sided p value. This tests a sharp no-effect null with respect to symmetric simulated noise, conditional on stimulus geometry and assignment. The task presented a pre-generated bank, so the actual experiment did not independently flip a noise sign at every occurrence. A participant interval and a sequence-reflection test can disagree because participants repeat the same realizations. The cohorts used different participants and task rules. The banks share a generator seed, and one terminal absolute standardized fluctuation matches across cohorts at eight decimals. No pooled p value is reported.

A positive cross-block test could reflect memory of the beam, reward, a movement policy or a belief in environmental continuity. Detecting a task-irrelevant influence across reinitialization would not by itself establish which process carried it. The within-block positive control checks that appreciable directional sensitivity is detectable in the same participants.

## Reproduction

Run `python3 -B evaluate.py` from this directory. The script reads each environment's behavioral files and event logs, and matches sequences against the original banks when the downloaded task checkout is present. Each environment's NPZ contains subject IDs, block pairs, both sequence signatures, exposure and comparison angles, break times and all seven signed moments. `results.json` stores participant means, intervals, Monte Carlo p values with Monte Carlo SEs, and leverage checks. The design was recorded before scoring in [the project thread](../../../../comms/block_boundary.md). The task source defines chronology and defaults in [infer-pred-task.js](../../../../../../codex/infer-pred-download/source/tasks/infer-pred-task.js) and [taskParams.js](../../../../../../codex/infer-pred-download/source/tasks/taskParams.js).
