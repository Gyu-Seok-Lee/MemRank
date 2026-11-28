# Memory granularity for the QA consumer (flan-t5-large, 1536 questions)

Every retrieved condition gets the same number of words per question as the top-5 hybrid turns. `evidence_covered` counts an evidence turn as covered when a unit built from it is in the context; a summary covers every turn of its session, so its value is an upper bound.

## Answer F1

| condition                                      |     F1 |   utility |   helped |   hurt |    words |   evidence_covered |
|:-----------------------------------------------|-------:|----------:|---------:|-------:|---------:|-------------------:|
| No memory                                      | 0.1018 |    0      |   0      | 0      |   0      |             0      |
| Top-5 Hybrid linear a=0.5 (BM25 + minilm)      | 0.3841 |    0.2823 |   0.5456 | 0.0924 | 151.773  |             0.5861 |
| Same budget: fact hybrid                       | 0.4072 |    0.3054 |   0.5723 | 0.0892 | 150.51   |             0.6351 |
| Same budget: summary hybrid                    | 0.2844 |    0.1826 |   0.4154 | 0.1178 | 152.43   |             0.595  |
| Same budget: mixed hybrid                      | 0.4344 |    0.3326 |   0.6126 | 0.0788 | 151.665  |             0.7421 |
| Same budget: turn+fact hybrid                  | 0.4379 |    0.3361 |   0.6074 | 0.0801 | 151.193  |             0.6939 |
| Same budget: turn hybrid + profile (CV on 1-4) | 0.3887 |    0.2869 |   0.5566 | 0.0872 | 151.617  |             0.6047 |
| Oracle evidence                                | 0.5445 |    0.4427 |   0.7181 | 0.0469 |  59.4382 |             1      |

## F1 by question category

| condition                                      |   1 multi-hop |   2 temporal |   3 open-domain |   4 single-hop |
|:-----------------------------------------------|--------------:|-------------:|----------------:|---------------:|
| No memory                                      |        0.0991 |       0.0508 |          0.2096 |         0.1104 |
| Top-5 Hybrid linear a=0.5 (BM25 + minilm)      |        0.2502 |       0.2245 |          0.239  |         0.5059 |
| Same budget: fact hybrid                       |        0.3122 |       0.2996 |          0.2137 |         0.5013 |
| Same budget: summary hybrid                    |        0.1817 |       0.3151 |          0.2279 |         0.3132 |
| Same budget: mixed hybrid                      |        0.2861 |       0.2488 |          0.2344 |         0.5768 |
| Same budget: turn+fact hybrid                  |        0.292  |       0.247  |          0.2216 |         0.5833 |
| Same budget: turn hybrid + profile (CV on 1-4) |        0.254  |       0.2252 |          0.2432 |         0.5122 |
| Oracle evidence                                |        0.4441 |       0.2881 |          0.3424 |         0.6982 |

## Paired permutation tests on F1 vs. top-5 hybrid turns (10,000 sign flips)

| condition                                      |   mean F1 diff vs turns |         p |
|:-----------------------------------------------|------------------------:|----------:|
| No memory                                      |                 -0.2823 | 9.999e-05 |
| Same budget: fact hybrid                       |                  0.0231 | 0.0247975 |
| Same budget: summary hybrid                    |                 -0.0998 | 9.999e-05 |
| Same budget: mixed hybrid                      |                  0.0502 | 9.999e-05 |
| Same budget: turn+fact hybrid                  |                  0.0537 | 9.999e-05 |
| Same budget: turn hybrid + profile (CV on 1-4) |                  0.0046 | 0.216478  |
| Oracle evidence                                |                  0.1604 | 9.999e-05 |
