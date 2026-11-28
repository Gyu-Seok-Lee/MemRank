# Efficiency on one machine (Intel(R) Xeon(R) Processor @ 2.10GHz, 4 cores, 15.7 GiB RAM, no GPU, single process)

Per-user build time and index size, and per-query latency (mean and 95th percentile). Hybrids need both indexes, so their build time and size are the sum of their parts.

## LoCoMo (turns)

| method                                    |   build s / user |   users |   memories / user |   queries |   index MB / user |   ms / query |   ms / query (p95) |
|:------------------------------------------|-----------------:|--------:|------------------:|----------:|------------------:|-------------:|-------------------:|
| TF-IDF space fit (once)                   |            0.07  |     nan |               nan |       nan |           nan     |       nan    |             nan    |
| LSA space fit (once, SVD)                 |            6.27  |     nan |               nan |       nan |           nan     |       nan    |             nan    |
| BM25                                      |            0.01  |      10 |               588 |      1536 |             0.154 |         0.29 |               0.5  |
| BM25 + RM3                                |            0.009 |      10 |               588 |      1536 |             0.154 |         1.04 |               1.51 |
| QL Dirichlet                              |            0.009 |      10 |               588 |      1536 |             0.154 |         0.3  |               0.51 |
| TF-IDF cosine                             |            0.02  |      10 |               588 |      1536 |            12.404 |         0.23 |               0.28 |
| LSA                                       |            0.024 |      10 |               588 |      1536 |             0.898 |         0.12 |               0.16 |
| Dense (minilm)                            |            3.524 |      10 |               588 |      1536 |             0.862 |         2.09 |               2.95 |
| Dense (glove)                             |            0.013 |      10 |               588 |      1536 |             0.673 |         0.05 |               0.07 |
| Hybrid RRF (BM25 + LSA)                   |            0.033 |      10 |               588 |      1536 |             1.051 |         0.49 |               0.75 |
| Hybrid linear a=0.5 (BM25 + LSA)          |            0.033 |      10 |               588 |      1536 |             1.051 |         0.43 |               0.68 |
| Hybrid RRF (BM25 + minilm)                |            3.534 |      10 |               588 |      1536 |             1.015 |         2.46 |               3.5  |
| Hybrid linear a=0.5 (BM25 + minilm)       |            3.534 |      10 |               588 |      1536 |             1.015 |         2.4  |               3.44 |
| Reader: Flan-T5-large, top-5 hybrid turns |          nan     |     nan |               nan |        20 |           nan     |      1043    |            1465    |

## LongMemEval (turns)

| method                                         |   build s / user |   users |   memories / user |   queries |   index MB / user |   ms / query |   ms / query (p95) |
|:-----------------------------------------------|-----------------:|--------:|------------------:|----------:|------------------:|-------------:|-------------------:|
| TF-IDF space fit (once)                        |            0.44  |     nan |               nan |       nan |           nan     |       nan    |             nan    |
| LSA space fit (once, SVD)                      |           34.99  |     nan |               nan |       nan |           nan     |       nan    |             nan    |
| BM25                                           |            0.05  |      20 |               489 |        20 |             0.703 |         0.75 |               1.37 |
| BM25 + RM3                                     |            0.048 |      20 |               489 |        20 |             0.703 |         1.98 |               3.24 |
| QL Dirichlet                                   |            0.045 |      20 |               489 |        20 |             0.703 |         0.74 |               1.39 |
| TF-IDF cosine                                  |            0.082 |      20 |               489 |        20 |            45.491 |         1.27 |               1.57 |
| LSA                                            |            0.107 |      20 |               489 |        20 |             0.746 |         0.49 |               0.7  |
| Dense (minilm)                                 |           10.082 |      20 |               489 |        20 |             0.716 |         3.77 |               5.23 |
| Dense (glove)                                  |            0.045 |      20 |               489 |        20 |             0.56  |         0.14 |               0.17 |
| Hybrid RRF (BM25 + LSA)                        |            0.156 |      20 |               489 |        20 |             1.449 |         1.37 |               2.18 |
| Hybrid linear a=0.5 (BM25 + LSA)               |            0.156 |      20 |               489 |        20 |             1.449 |         1.27 |               2.05 |
| Hybrid RRF (BM25 + minilm)                     |           10.132 |      20 |               489 |        20 |             1.419 |         4.59 |               6.65 |
| Hybrid linear a=0.5 (BM25 + minilm)            |           10.132 |      20 |               489 |        20 |             1.419 |         4.55 |               6.59 |
| Reader: Flan-T5-large, 250-word hybrid context |          nan     |     nan |               nan |        20 |           nan     |      1394    |            2227    |

## LongMemEval (sessions)

| method                              |   build s / user |   users |   memories / user |   queries |   index MB / user |   ms / query |   ms / query (p95) |
|:------------------------------------|-----------------:|--------:|------------------:|----------:|------------------:|-------------:|-------------------:|
| TF-IDF space fit (once)             |            0.72  |     nan |               nan |       nan |           nan     |       nan    |             nan    |
| LSA space fit (once, SVD)           |            3.54  |     nan |               nan |       nan |           nan     |       nan    |             nan    |
| BM25                                |            0.043 |      20 |                47 |        20 |             0.609 |         0.23 |               0.39 |
| BM25 + RM3                          |            0.042 |      20 |                47 |        20 |             0.609 |         1.46 |               1.75 |
| QL Dirichlet                        |            0.042 |      20 |                47 |        20 |             0.609 |         0.23 |               0.34 |
| TF-IDF cosine                       |            0.047 |      20 |                47 |        20 |             5.122 |         0.67 |               0.8  |
| LSA                                 |            0.049 |      20 |                47 |        20 |             0.072 |         0.62 |               0.85 |
| Dense (minilm)                      |            0.919 |      20 |                47 |        20 |             0.069 |         3.72 |               5.37 |
| Dense (glove)                       |            0.042 |      20 |                47 |        20 |             0.054 |         0.1  |               0.13 |
| Hybrid RRF (BM25 + LSA)             |            0.092 |      20 |                47 |        20 |             0.681 |         0.91 |               1.13 |
| Hybrid linear a=0.5 (BM25 + LSA)    |            0.092 |      20 |                47 |        20 |             0.681 |         0.87 |               1.07 |
| Hybrid RRF (BM25 + minilm)          |            0.963 |      20 |                47 |        20 |             0.678 |         3.98 |               5.6  |
| Hybrid linear a=0.5 (BM25 + minilm) |            0.963 |      20 |                47 |        20 |             0.678 |         3.97 |               5.59 |

## PerLTQA (items)

| method                                         |   build s / user |   users |   memories / user |   queries |   index MB / user |   ms / query |   ms / query (p95) |
|:-----------------------------------------------|-----------------:|--------:|------------------:|----------:|------------------:|-------------:|-------------------:|
| TF-IDF space fit (once)                        |            0.14  |     nan |               nan |       nan |           nan     |       nan    |             nan    |
| LSA space fit (once, SVD)                      |            3.57  |     nan |               nan |       nan |           nan     |       nan    |             nan    |
| BM25                                           |            0.005 |      32 |                66 |      1590 |             0.087 |         0.08 |               0.14 |
| BM25 + RM3                                     |            0.005 |      32 |                66 |      1590 |             0.087 |         0.37 |               0.56 |
| QL Dirichlet                                   |            0.005 |      32 |                66 |      1590 |             0.087 |         0.07 |               0.12 |
| TF-IDF cosine                                  |            0.007 |      32 |                66 |      1590 |             2.656 |         0.15 |               0.21 |
| LSA                                            |            0.01  |      32 |                66 |      1590 |             0.101 |         0.15 |               0.2  |
| Dense (minilm)                                 |            1.346 |      32 |                66 |      1590 |             0.097 |         1.95 |               2.71 |
| Dense (glove)                                  |            0.005 |      32 |                66 |      1590 |             0.076 |         0.03 |               0.06 |
| Hybrid RRF (BM25 + LSA)                        |            0.016 |      32 |                66 |      1590 |             0.188 |         0.24 |               0.35 |
| Hybrid linear a=0.5 (BM25 + LSA)               |            0.016 |      32 |                66 |      1590 |             0.188 |         0.23 |               0.33 |
| Hybrid RRF (BM25 + minilm)                     |            1.352 |      32 |                66 |      1590 |             0.184 |         2.05 |               2.87 |
| Hybrid linear a=0.5 (BM25 + minilm)            |            1.352 |      32 |                66 |      1590 |             0.184 |         2.04 |               2.86 |
| Reader: Flan-T5-large, 250-word hybrid context |          nan     |     nan |               nan |        20 |           nan     |      1529    |            2073    |
