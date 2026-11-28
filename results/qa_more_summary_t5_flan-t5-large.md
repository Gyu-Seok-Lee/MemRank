# Answer quality on LongMemEval and PerLTQA (flan-t5-large, 250-word memory budget)

## perltqa (500 questions)

| condition   |     F1 |   words |   evidence_in_context |   sec_per_answer |
|:------------|-------:|--------:|----------------------:|-----------------:|
| No memory   | 0.1066 |   0     |                 0     |           0.7082 |
| BM25        | 0.3497 | 250.71  |                 0.798 |           1.8361 |
| Hybrid      | 0.3543 | 250.522 |                 0.848 |           1.9675 |
| Oracle      | 0.3819 | 168.188 |                 1     |           1.5425 |

F1 by question category (questions: dialogue 140, event 283, profile 25, relationship 52)

| condition   |   dialogue |   event |   profile |   relationship |
|:------------|-----------:|--------:|----------:|---------------:|
| No memory   |     0.1136 |  0.0974 |    0.1227 |         0.1302 |
| BM25        |     0.2922 |  0.3954 |    0.3156 |         0.272  |
| Hybrid      |     0.2816 |  0.3999 |    0.3309 |         0.3131 |
| Oracle      |     0.3065 |  0.4345 |    0.3309 |         0.323  |

Paired permutation tests (10,000 sign flips)

| comparison           |   mean F1 diff |          p |
|:---------------------|---------------:|-----------:|
| BM25 vs. No memory   |         0.2431 | 9.999e-05  |
| Hybrid vs. No memory |         0.2477 | 9.999e-05  |
| Hybrid vs. BM25      |         0.0046 | 0.475052   |
| Oracle vs. Hybrid    |         0.0276 | 0.00219978 |

## longmemeval (470 questions)

| condition   |     F1 |   words |   evidence_in_context |   sec_per_answer |
|:------------|-------:|--------:|----------------------:|-----------------:|
| No memory   | 0.1535 |   0     |                0      |           0.5498 |
| BM25        | 0.3505 | 250.813 |                0.6298 |           1.3132 |
| Hybrid      | 0.3743 | 250.83  |                0.6809 |           1.3085 |
| Oracle      | 0.4582 | 115.496 |                1      |           0.8506 |

F1 by question category (questions: knowledge-update 72, multi-session 121, single-session-assistant 56, single-session-preference 30, single-session-user 64, temporal-reasoning 127)

| condition   |   knowledge-update |   multi-session |   single-session-assistant |   single-session-preference |   single-session-user |   temporal-reasoning |
|:------------|-------------------:|----------------:|---------------------------:|----------------------------:|----------------------:|---------------------:|
| No memory   |             0.1118 |          0.1068 |                     0.0935 |                      0.0444 |                0.1327 |               0.2842 |
| BM25        |             0.4267 |          0.1094 |                     0.5981 |                      0.0873 |                0.7691 |               0.2789 |
| Hybrid      |             0.4599 |          0.1371 |                     0.624  |                      0.0857 |                0.8266 |               0.282  |
| Oracle      |             0.609  |          0.17   |                     0.6985 |                      0.1194 |                0.8734 |               0.412  |

Paired permutation tests (10,000 sign flips)

| comparison           |   mean F1 diff |         p |
|:---------------------|---------------:|----------:|
| BM25 vs. No memory   |         0.197  | 9.999e-05 |
| Hybrid vs. No memory |         0.2209 | 9.999e-05 |
| Hybrid vs. BM25      |         0.0238 | 0.0257974 |
| Oracle vs. Hybrid    |         0.0838 | 9.999e-05 |
