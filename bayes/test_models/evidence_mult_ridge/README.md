# `evidence_mult` with a ridge penalty on the miss multiplier

A missed beam's likelihood is raised to `miss_evidence_mult`, exactly as in [`evidence_mult`](../../models/evidence_mult/). What changes is how each participant-fold's setting is chosen: by the training log likelihood minus λ · (ln `miss_evidence_mult`)². This shrinks the log multiplier toward 0, a multiplier of 1, which is the constant-noise model. It is a Gaussian prior on ln m with SD τ, λ = 1/(2τ²), applied once per fold (about 1,190 training responses). `noise_sd` and the three response parameters are not penalised. Data, folds, seeds (`constant_noise`'s fit with m = 1), the continuous search and held-out scoring are unchanged.

The main setting is **λ = 2 (τ = 0.5)**. At that strength a multiplier of 2 or ½ costs 0.96 nats of training likelihood, and one of 4 or ¼ costs 3.8 nats.

## Scores

| λ (τ) | Held-out | Minus `evidence_mult` | Better / worse | Minus `constant_noise` | Better / worse | Range of typical multiplier |
| :-- | :-: | :-: | :-: | :-: | :-: | :-: |
| 0 | 3.48151 | 0 (reproduced exactly) | | −0.0039 ± 0.0014 | 20 / 10 | 0.25 – 3.59 |
| 0.5 (1.0) | 3.48148 | −0.00003 ± 0.00002 | 10 / 5 | −0.0039 ± 0.0014 | 20 / 10 | 0.30 – 2.98 |
| **2 (0.5)** | **3.48149** | **−0.00002 ± 0.00006** | **11 / 10** | **−0.0039 ± 0.0014** | **20 / 10** | **0.41 – 2.44** |
| 8 (0.25) | 3.48165 | +0.00014 ± 0.00013 | 9 / 19 | −0.0037 ± 0.0013 | 20 / 10 | 0.51 – 2.17 |
| 32 (0.125) | 3.48217 | +0.00066 ± 0.00032 | 10 / 20 | −0.0032 ± 0.0012 | 23 / 7 | 0.65 – 1.66 |

Lower is better. Differences are paired over the 30 participants (mean ± SE). Participants not counted as better or worse tied. The typical multiplier is each participant's geometric mean over the five folds. No fold ends on a search bound at any λ.

- **The penalty does not change the held-out score.** Up to λ = 2 it is a wash. Stronger penalties begin to cost, so the unpenalised extremes were not overfitting.
- **It mainly tames the outliers.** At λ = 2, 67c87f25… drops from 3.59 to 2.05; this includes its 5.66 fold. 5bd2a079… rises from 0.25 to 0.41, and 672f246d…'s two 0.62 folds become 0.92. Everyone else moves by a few hundredths.
- **The split by person survives.** Above 1 for 16, below 1 for 14, median 1.02, the same as before.

## Exponents per participant at λ = 2

| Participant | Folds 1–5 | Typical | Unpenalised typical | Noise SD | Minus `constant_noise` | Minus `evidence_mult` |
| :-- | :-- | :-: | :-: | :-: | :-: | :-: |
| 6773d45d… | 2.54 2.75 2.23 2.00 2.80 | **2.44** | 2.51 | 14.6 | −0.0240 | −0.0003 |
| 67c87f25… | 2.04 2.39 2.00 2.02 1.85 | **2.05** | 3.59 | 8.4 | −0.0025 | +0.0001 |
| 5d8a29c0… | 2.04 1.88 1.90 1.67 1.72 | **1.84** | 1.87 | 41.6 | −0.0219 | −0.0001 |
| 66ed3470… | 1.90 1.49 1.71 1.90 1.92 | **1.78** | 1.96 | 18.2 | −0.0062 | −0.0006 |
| 5dd3fd76… | 1.66 1.64 1.66 1.53 1.43 | **1.58** | 1.60 | 18.5 | −0.0117 | +0.0001 |
| 67d3f4de… | 1.33 1.43 1.61 1.17 1.61 | **1.42** | 1.60 | 12.9 | −0.0001 | −0.0004 |
| 66144351… | 1.31 1.47 1.37 1.39 1.21 | **1.35** | 1.38 | 17.3 | −0.0028 | −0.0003 |
| 570157c6… | 1.29 1.43 1.37 1.10 1.24 | **1.28** | 1.28 | 19.2 | +0.0007 | 0.0000 |
| 5ef877bb… | 0.96 1.31 1.29 1.27 1.61 | **1.27** | 1.36 | 11.0 | +0.0020 | −0.0004 |
| 60f43127… | 1.22 1.15 1.22 1.15 1.22 | **1.19** | 1.19 | 21.1 | −0.0025 | 0.0000 |
| 5c702ac4… | 1.43 1.01 1.21 1.03 1.22 | **1.17** | 1.21 | 14.9 | +0.0008 | −0.0005 |
| 66b78226… | 1.10 1.06 1.10 1.14 1.05 | **1.09** | 1.09 | 20.3 | −0.0015 | 0.0000 |
| 65f9ad90… | 1.06 1.01 1.10 1.08 1.00 | **1.05** | 1.06 | 11.7 | −0.0008 | −0.0001 |
| 665af670… | 0.96 1.00 1.18 1.21 0.89 | **1.04** | 1.04 | 18.9 | +0.0026 | 0.0000 |
| 5f06eefa… | 0.97 1.17 0.99 1.00 0.99 | **1.02** | 1.02 | 20.4 | +0.0013 | 0.0000 |
| 6575c7da… | 0.99 1.04 0.98 0.94 1.13 | **1.01** | 1.01 | 18.6 | +0.0040 | 0.0000 |
| 66b0d065… | 0.99 0.90 1.03 0.97 0.94 | **0.96** | 0.96 | 20.1 | +0.0008 | 0.0000 |
| 672f246d… | 1.00 0.92 0.92 0.92 1.00 | **0.95** | 0.80 | 3.4 | −0.0001 | 0.0000 |
| 6672ee65… | 0.81 0.95 0.98 1.01 0.89 | **0.93** | 0.93 | 17.5 | +0.0038 | 0.0000 |
| 67d95e6c… | 0.93 0.87 0.87 0.90 0.89 | **0.89** | 0.89 | 14.4 | −0.0003 | 0.0000 |
| 67e2a624… | 0.79 0.77 0.77 0.84 0.87 | **0.81** | 0.81 | 22.7 | −0.0011 | 0.0000 |
| 5d0c90dc… | 0.74 0.92 0.75 0.82 0.80 | **0.81** | 0.80 | 18.8 | +0.0001 | −0.0003 |
| 67d18c20… | 0.91 0.73 0.73 0.74 0.85 | **0.79** | 0.73 | 10.1 | 0.0000 | +0.0001 |
| 5c437f6a… | 0.84 0.80 0.69 0.77 0.77 | **0.77** | 0.72 | 7.6 | −0.0004 | +0.0002 |
| 67d01f81… | 0.67 0.72 0.62 0.62 0.67 | **0.66** | 0.62 | 6.7 | −0.0018 | −0.0001 |
| 67cdc3c7… | 0.61 0.63 0.72 0.63 0.63 | **0.64** | 0.62 | 22.6 | −0.0047 | +0.0003 |
| 5d12ce95… | 0.62 0.62 0.56 0.54 0.68 | **0.60** | 0.59 | 26.0 | −0.0122 | +0.0009 |
| 5f4538b6… | 0.48 0.46 0.50 0.46 0.60 | **0.50** | 0.48 | 10.8 | −0.0145 | −0.0005 |
| 67856abf… | 0.43 0.45 0.44 0.44 0.50 | **0.45** | 0.43 | 17.7 | −0.0198 | +0.0007 |
| 5bd2a079… | 0.33 0.45 0.44 0.44 0.39 | **0.41** | 0.25 | 16.4 | −0.0040 | +0.0005 |

The noise SD is the geometric mean over folds, in degrees. Loss differences are held-out nats per response; negative means the ridge fit predicts better.

## Files

- `evaluate.py` runs all five strengths in about 8 seconds on 8 threads. It reuses `core.continuous.search` unchanged, with the penalty subtracted from the training scores the search sees.
- `results.json` has the summary for every λ, the per-fold fits at λ = 2 (with both plain and penalised training likelihood), and each participant's fold multipliers at every λ.

**Check.** λ = 0 reproduces the archived `evidence_mult` exactly: every participant's held-out loss and every fold's multiplier.
