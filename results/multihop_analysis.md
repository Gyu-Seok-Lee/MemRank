# Multi-evidence analysis (BM25 + RM3, text + captions)

Questions with 2+ evidence turns: 427.

## Easiest vs. hardest evidence turn per question

Rank = position in the BM25 + RM3 ranking; overlap = share of question terms that appear in the turn.

| category      |   n |   median_best_rank |   median_worst_rank |   overlap_best |   overlap_worst |   mean_sessions |
|:--------------|----:|-------------------:|--------------------:|---------------:|----------------:|----------------:|
| 1 multi-hop   | 277 |                6   |               171   |          0.561 |           0.343 |           2.708 |
| 2 temporal    |  40 |                4.5 |                42.5 |          0.541 |           0.34  |           1.8   |
| 3 open-domain |  50 |               16   |               306   |          0.369 |           0.238 |           2.4   |
| 4 single-hop  |  46 |                2   |                17   |          0.635 |           0.376 |           1.022 |
| 5 adversarial |  14 |                2.5 |                 9.5 |          0.536 |           0.265 |           1     |

## Slate selection and two-hop bridging: all-evidence recall

### k = 5

| method                                  |   single-evidence |   multi-evidence |   R@k (all) |   p (multi vs top-k) |
|:----------------------------------------|------------------:|-----------------:|------------:|---------------------:|
| MMR lambda=0.7                          |            0.6502 |           0.1101 |      0.5717 |               0.1265 |
| MMR lambda=0.85                         |            0.6508 |           0.1194 |      0.5723 |               1      |
| Session cap 1                           |            0.4592 |           0.0445 |      0.4049 |               0.0001 |
| Session cap 2                           |            0.5723 |           0.0773 |      0.5042 |               0.0001 |
| Two-hop (seed = best gold turn, oracle) |            0.8315 |           0.1171 |      0.7404 |               1      |
| Two-hop (seed = top-1 turn)             |            0.6186 |           0.0867 |      0.5418 |               0.014  |
| top-k (BM25 + RM3)                      |            0.6527 |           0.1194 |      0.5746 |             nan      |

### k = 10

| method                                  |   single-evidence |   multi-evidence |   R@k (all) |   p (multi vs top-k) |
|:----------------------------------------|------------------:|-----------------:|------------:|---------------------:|
| MMR lambda=0.7                          |            0.7331 |           0.1686 |      0.6558 |               0.0544 |
| MMR lambda=0.85                         |            0.7428 |           0.178  |      0.6655 |               0.2209 |
| Session cap 1                           |            0.4752 |           0.0609 |      0.4248 |               0.0001 |
| Session cap 2                           |            0.6019 |           0.1124 |      0.5422 |               0.0001 |
| Two-hop (seed = best gold turn, oracle) |            0.9132 |           0.2014 |      0.8255 |               0.3329 |
| Two-hop (seed = top-1 turn)             |            0.7145 |           0.1639 |      0.6378 |               0.0673 |
| top-k (BM25 + RM3)                      |            0.7395 |           0.1874 |      0.6639 |             nan      |

The oracle two-hop row seeds the second query with a gold turn, so its single-evidence column is not meaningful (the seed is the answer); read only its multi-evidence column, which is a ceiling for lexical bridging.
