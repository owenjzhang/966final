# Does the miss exponent move toward 1 over the session?

**No, not on average.** Each person's exponent does change over the session, but it doesn't settle toward 1. About as many people move away from 1 as toward it.

## Model

The model is [`evidence_mult_ridge`](../evidence_mult_ridge/) (λ = 2) with one miss multiplier for each third of the session, by play order: blocks 1–5 (early), 6–10 (middle) and 11–15 (late). Caught beams are left alone, and one noise SD is shared by the whole session. Each third's multiplier gets the same ridge penalty, λ · (ln m)². Every fold holds out one block from each third, so each third has four training blocks in every fold.

The seeds are the one-multiplier ridge fit and `constant_noise`, so the training fit is never worse than either. λ = 0 is run as a check, because the penalty shrinks a third harder when it has fewer misses, and misses become rarer later (a mean of 122, 112 and 106 per third).

## Results (λ = 2; λ = 0 in brackets)

| | Early | Middle | Late |
| :-- | :-: | :-: | :-: |
| Median multiplier | 1.07 (1.12) | 0.99 (0.98) | 1.06 (1.01) |
| Median distance from 1, \|ln m\| | 0.29 (0.39) | 0.24 (0.32) | 0.31 (0.31) |
| Participants above 1 | 17 (18) | 14 (15) | 17 (16) |

- **Late minus early distance from 1:** −0.06 ± 0.08 in ln units [−0.09 ± 0.13]. 15 people moved closer and 15 farther [17 / 13]; the sign test gives p = 1.0 [0.58].
- **Consistency across folds:** 8 moved closer to 1 in all five folds, and 8 moved farther in all five [10 / 8].
- **Per person, the drift is real but not toward 1.** The correlation of ln m between adjacent thirds is 0.30 (early–middle) and 0.64 (middle–late) [0.44, 0.44], but between early and late it is −0.06 [0.04]. A person's exponent wanders over the session, so the early value says almost nothing about the late one.
- **Prediction:** three multipliers are 0.0011 ± 0.0015 better on held-out blocks than one [0.0006 ± 0.0015], with 13 better and 17 worse. Splitting by time doesn't predict better.

An estimate of the size the test could detect: the SE of the late-minus-early distance is about 0.08 ln units. So a shift of about 0.17 toward 1, for example 2.0 → 1.7, would most likely have shown up, and anything smaller would not.

## Per participant (λ = 2)

Sorted by the one-multiplier ridge fit. "Change" is \|ln m_late\| − \|ln m_early\|; negative means closer to 1 late. "Folds" says whether that sign holds in all five folds.

| Participant | Whole session | Early | Middle | Late | Change | Folds | Held-out vs one multiplier | Misses (E / M / L) |
| :-- | :-: | :-: | :-: | :-: | :-: | :-- | :-: | :-: |
| 6773d45d… | 2.44 | 1.74 | 2.81 | 2.23 | +0.24 | farther | +0.0042 | 87 / 101 / 97 |
| 67c87f25… | 2.05 | 1.36 | 1.25 | 1.63 | +0.18 | mixed | +0.0027 | 128 / 97 / 106 |
| 5d8a29c0… | 1.84 | 2.34 | 1.41 | 1.77 | −0.28 | closer | +0.0000 | 100 / 72 / 98 |
| 66ed3470… | 1.78 | 1.62 | 2.00 | 1.71 | +0.05 | mixed | +0.0064 | 148 / 170 / 185 |
| 5dd3fd76… | 1.58 | 2.26 | 1.20 | 1.47 | −0.43 | closer | −0.0014 | 79 / 75 / 62 |
| 67d3f4de… | 1.42 | 0.99 | 2.59 | 0.95 | +0.05 | farther | −0.0017 | 207 / 173 / 126 |
| 66144351… | 1.35 | 1.08 | 1.58 | 1.37 | +0.24 | farther | +0.0047 | 102 / 99 / 107 |
| 570157c6… | 1.28 | 1.20 | 1.29 | 1.35 | +0.12 | mixed | +0.0028 | 112 / 95 / 87 |
| 5ef877bb… | 1.27 | 3.01 | 0.98 | 0.61 | −0.61 | closer | +0.0016 | 167 / 76 / 65 |
| 60f43127… | 1.19 | 1.24 | 1.29 | 0.95 | −0.16 | mixed | +0.0051 | 135 / 144 / 80 |
| 5c702ac4… | 1.17 | 1.64 | 1.24 | 0.65 | −0.07 | mixed | −0.0023 | 81 / 112 / 110 |
| 66b78226… | 1.09 | 1.16 | 1.01 | 1.10 | −0.06 | mixed | +0.0033 | 93 / 119 / 110 |
| 65f9ad90… | 1.05 | 1.31 | 0.93 | 1.02 | −0.25 | mixed | +0.0105 | 91 / 127 / 113 |
| 665af670… | 1.04 | 1.06 | 1.14 | 0.93 | +0.02 | mixed | +0.0046 | 120 / 122 / 124 |
| 5f06eefa… | 1.02 | 0.92 | 0.96 | 1.21 | +0.10 | mixed | +0.0060 | 117 / 78 / 93 |
| 6575c7da… | 1.01 | 0.72 | 1.31 | 1.09 | −0.25 | closer | +0.0073 | 74 / 79 / 79 |
| 66b0d065… | 0.96 | 1.04 | 0.93 | 0.93 | +0.03 | mixed | +0.0060 | 94 / 86 / 84 |
| 672f246d… | 0.95 | 0.81 | 0.82 | 1.33 | +0.07 | mixed | −0.0002 | 101 / 94 / 111 |
| 6672ee65… | 0.93 | 0.60 | 1.06 | 1.43 | −0.16 | mixed | −0.0190 | 131 / 111 / 124 |
| 67d95e6c… | 0.89 | 1.50 | 0.76 | 0.61 | +0.09 | farther | −0.0068 | 109 / 111 / 99 |
| 67e2a624… | 0.81 | 0.69 | 0.86 | 1.00 | −0.36 | closer | +0.0001 | 91 / 65 / 50 |
| 5d0c90dc… | 0.81 | 0.82 | 0.69 | 1.07 | −0.13 | mixed | −0.0004 | 173 / 160 / 161 |
| 67d18c20… | 0.79 | 0.89 | 0.75 | 1.05 | −0.07 | mixed | +0.0015 | 205 / 220 / 184 |
| 5c437f6a… | 0.77 | 1.51 | 0.93 | 0.36 | +0.61 | farther | −0.0120 | 142 / 133 / 121 |
| 67d01f81… | 0.66 | 0.73 | 0.59 | 0.98 | −0.29 | closer | +0.0023 | 176 / 192 / 173 |
| 67cdc3c7… | 0.64 | 1.30 | 0.60 | 0.39 | +0.69 | farther | −0.0086 | 125 / 61 / 73 |
| 5d12ce95… | 0.60 | 0.37 | 0.79 | 1.07 | −0.93 | closer | −0.0172 | 102 / 81 / 82 |
| 5f4538b6… | 0.50 | 0.81 | 0.40 | 0.45 | +0.59 | farther | −0.0037 | 77 / 75 / 62 |
| 67856abf… | 0.45 | 0.78 | 0.42 | 0.34 | +0.82 | farther | −0.0039 | 75 / 36 / 53 |
| 5bd2a079… | 0.41 | 0.15 | 1.00 | 1.44 | −1.52 | closer | −0.0243 | 231 / 193 / 173 |

## Caveats

- **The fold-to-fold spread understates the uncertainty.** Within one third, a participant's folds share three of their four training blocks, so the median fold SD of ln m (0.11–0.13) is a lower bound on how noisy each third's estimate is. The same applies to the stability reported for `evidence_mult` across folds.
- **Use of the wide paddle rises over the session,** from 40% of trials in block 1 to 52% in block 15. With the wide paddle, misses are rarer and further out, so part of any change across thirds could come from the paddle rather than from learning.
- **Thirds are coarse.** A change confined to the first block or two would be diluted. The engine allows at most 8 condition codes, so the finest split possible with catch/miss is quarters, and quarters don't line up with the folds.

## Files

- `evaluate.py` fits λ = 2 and λ = 0 in about 25 s on 8 threads.
- `results.json` has, for each λ, the summary and the per-participant, per-fold fits.
