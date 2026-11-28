# Experiment 8: answer quality across readers (500 LoCoMo questions, categories 1-4)

Same questions, prompts and word budget for every reader; greedy decoding. F1 and EM are token F1 and exact match after normalization; judge is the share of answers Llama-3.2-3B-Instruct accepts as correct (see judge_checks.md for its limits).

## F1

|                          |   No memory |   BM25 turns |   Hybrid turns |   Mixed memory |   Gold evidence |
|:-------------------------|------------:|-------------:|---------------:|---------------:|----------------:|
| flan-t5-large            |       0.112 |        0.39  |          0.408 |          0.457 |           0.574 |
| Llama-3.2-1B-Instruct    |       0.103 |        0.334 |          0.349 |          0.393 |           0.459 |
| Llama-3.2-3B-Instruct    |       0.115 |        0.381 |          0.408 |          0.453 |           0.568 |
| Meta-Llama-3-8B-Instruct |       0.107 |        0.38  |          0.411 |          0.457 |           0.588 |
| Qwen2.5-7B-Instruct      |       0.112 |        0.37  |          0.399 |          0.457 |           0.585 |

## EM

|                          |   No memory |   BM25 turns |   Hybrid turns |   Mixed memory |   Gold evidence |
|:-------------------------|------------:|-------------:|---------------:|---------------:|----------------:|
| flan-t5-large            |       0.03  |        0.208 |          0.226 |          0.244 |           0.328 |
| Llama-3.2-1B-Instruct    |       0.026 |        0.14  |          0.158 |          0.166 |           0.192 |
| Llama-3.2-3B-Instruct    |       0.022 |        0.188 |          0.204 |          0.228 |           0.314 |
| Meta-Llama-3-8B-Instruct |       0.036 |        0.202 |          0.22  |          0.254 |           0.348 |
| Qwen2.5-7B-Instruct      |       0.024 |        0.208 |          0.214 |          0.25  |           0.31  |

## judge

|                          |   No memory |   BM25 turns |   Hybrid turns |   Mixed memory |   Gold evidence |
|:-------------------------|------------:|-------------:|---------------:|---------------:|----------------:|
| flan-t5-large            |       0.092 |        0.38  |          0.386 |          0.47  |           0.558 |
| Llama-3.2-1B-Instruct    |       0.092 |        0.314 |          0.302 |          0.386 |           0.422 |
| Llama-3.2-3B-Instruct    |       0.144 |        0.412 |          0.4   |          0.492 |           0.582 |
| Meta-Llama-3-8B-Instruct |       0.108 |        0.402 |          0.396 |          0.498 |           0.596 |
| Qwen2.5-7B-Instruct      |       0.108 |        0.376 |          0.41  |          0.488 |           0.61  |

## Paired permutation tests (10,000 sign flips, same questions)

p is the raw two-sided p (smallest possible 1/10,001); Holm is p adjusted with Holm's method over all 60 tests in this table. Read a difference as significant only when Holm < 0.05.

| reader | comparison | diff F1 | p | Holm | diff EM | p | Holm | diff judge | p | Holm |
|---|---|---|---|---|---|---|---|---|---|---|
| flan-t5-large | BM25 turns vs No memory | +0.278 | < 0.001 | 0.006 | +0.178 | < 0.001 | 0.006 | +0.288 | < 0.001 | 0.006 |
| flan-t5-large | Hybrid turns vs BM25 turns | +0.019 | 0.092 | 1.000 | +0.018 | 0.079 | 1.000 | +0.006 | 0.771 | 1.000 |
| flan-t5-large | Mixed memory vs Hybrid turns | +0.049 | < 0.001 | 0.021 | +0.018 | 0.215 | 1.000 | +0.084 | < 0.001 | 0.006 |
| flan-t5-large | Gold evidence vs Mixed memory | +0.117 | < 0.001 | 0.006 | +0.084 | < 0.001 | 0.006 | +0.088 | < 0.001 | 0.006 |
| Llama-3.2-1B-Instruct | BM25 turns vs No memory | +0.231 | < 0.001 | 0.006 | +0.114 | < 0.001 | 0.006 | +0.222 | < 0.001 | 0.006 |
| Llama-3.2-1B-Instruct | Hybrid turns vs BM25 turns | +0.015 | 0.245 | 1.000 | +0.018 | 0.146 | 1.000 | -0.012 | 0.555 | 1.000 |
| Llama-3.2-1B-Instruct | Mixed memory vs Hybrid turns | +0.044 | 0.002 | 0.040 | +0.008 | 0.665 | 1.000 | +0.084 | < 0.001 | 0.006 |
| Llama-3.2-1B-Instruct | Gold evidence vs Mixed memory | +0.066 | < 0.001 | 0.006 | +0.026 | 0.101 | 1.000 | +0.036 | 0.133 | 1.000 |
| Llama-3.2-3B-Instruct | BM25 turns vs No memory | +0.266 | < 0.001 | 0.006 | +0.166 | < 0.001 | 0.006 | +0.268 | < 0.001 | 0.006 |
| Llama-3.2-3B-Instruct | Hybrid turns vs BM25 turns | +0.028 | 0.017 | 0.340 | +0.016 | 0.172 | 1.000 | -0.012 | 0.532 | 1.000 |
| Llama-3.2-3B-Instruct | Mixed memory vs Hybrid turns | +0.045 | 0.003 | 0.079 | +0.024 | 0.135 | 1.000 | +0.092 | < 0.001 | 0.006 |
| Llama-3.2-3B-Instruct | Gold evidence vs Mixed memory | +0.115 | < 0.001 | 0.006 | +0.086 | < 0.001 | 0.006 | +0.090 | < 0.001 | 0.006 |
| Meta-Llama-3-8B-Instruct | BM25 turns vs No memory | +0.272 | < 0.001 | 0.006 | +0.166 | < 0.001 | 0.006 | +0.294 | < 0.001 | 0.006 |
| Meta-Llama-3-8B-Instruct | Hybrid turns vs BM25 turns | +0.031 | 0.010 | 0.231 | +0.018 | 0.115 | 1.000 | -0.006 | 0.796 | 1.000 |
| Meta-Llama-3-8B-Instruct | Mixed memory vs Hybrid turns | +0.046 | 0.003 | 0.079 | +0.034 | 0.042 | 0.749 | +0.102 | < 0.001 | 0.006 |
| Meta-Llama-3-8B-Instruct | Gold evidence vs Mixed memory | +0.131 | < 0.001 | 0.006 | +0.094 | < 0.001 | 0.006 | +0.098 | < 0.001 | 0.006 |
| Qwen2.5-7B-Instruct | BM25 turns vs No memory | +0.258 | < 0.001 | 0.006 | +0.184 | < 0.001 | 0.006 | +0.268 | < 0.001 | 0.006 |
| Qwen2.5-7B-Instruct | Hybrid turns vs BM25 turns | +0.029 | 0.017 | 0.340 | +0.006 | 0.706 | 1.000 | +0.034 | 0.055 | 0.928 |
| Qwen2.5-7B-Instruct | Mixed memory vs Hybrid turns | +0.058 | < 0.001 | 0.011 | +0.036 | 0.014 | 0.302 | +0.078 | < 0.001 | 0.013 |
| Qwen2.5-7B-Instruct | Gold evidence vs Mixed memory | +0.128 | < 0.001 | 0.006 | +0.060 | < 0.001 | 0.009 | +0.122 | < 0.001 | 0.006 |

## judge by question category

|                                         |   1 multi-hop |   2 temporal |   3 open-domain |   4 single-hop |
|:----------------------------------------|--------------:|-------------:|----------------:|---------------:|
| flan-t5-large: No memory                |         0.076 |        0.058 |           0.367 |          0.08  |
| flan-t5-large: BM25 turns               |         0.12  |        0.163 |           0.367 |          0.551 |
| flan-t5-large: Hybrid turns             |         0.109 |        0.154 |           0.333 |          0.573 |
| flan-t5-large: Mixed memory             |         0.174 |        0.192 |           0.3   |          0.693 |
| flan-t5-large: Gold evidence            |         0.25  |        0.26  |           0.5   |          0.781 |
| Llama-3.2-1B-Instruct: No memory        |         0.054 |        0.029 |           0.233 |          0.113 |
| Llama-3.2-1B-Instruct: BM25 turns       |         0.152 |        0.154 |           0.233 |          0.438 |
| Llama-3.2-1B-Instruct: Hybrid turns     |         0.174 |        0.125 |           0.167 |          0.427 |
| Llama-3.2-1B-Instruct: Mixed memory     |         0.217 |        0.25  |           0.2   |          0.515 |
| Llama-3.2-1B-Instruct: Gold evidence    |         0.293 |        0.269 |           0.233 |          0.544 |
| Llama-3.2-3B-Instruct: No memory        |         0.098 |        0.067 |           0.333 |          0.168 |
| Llama-3.2-3B-Instruct: BM25 turns       |         0.196 |        0.221 |           0.3   |          0.569 |
| Llama-3.2-3B-Instruct: Hybrid turns     |         0.185 |        0.192 |           0.4   |          0.551 |
| Llama-3.2-3B-Instruct: Mixed memory     |         0.261 |        0.269 |           0.3   |          0.675 |
| Llama-3.2-3B-Instruct: Gold evidence    |         0.522 |        0.288 |           0.467 |          0.726 |
| Meta-Llama-3-8B-Instruct: No memory     |         0.054 |        0.067 |           0.3   |          0.12  |
| Meta-Llama-3-8B-Instruct: BM25 turns    |         0.196 |        0.231 |           0.367 |          0.54  |
| Meta-Llama-3-8B-Instruct: Hybrid turns  |         0.217 |        0.25  |           0.333 |          0.518 |
| Meta-Llama-3-8B-Instruct: Mixed memory  |         0.283 |        0.298 |           0.3   |          0.668 |
| Meta-Llama-3-8B-Instruct: Gold evidence |         0.533 |        0.308 |           0.533 |          0.734 |
| Qwen2.5-7B-Instruct: No memory          |         0.043 |        0.048 |           0.2   |          0.142 |
| Qwen2.5-7B-Instruct: BM25 turns         |         0.163 |        0.221 |           0.133 |          0.533 |
| Qwen2.5-7B-Instruct: Hybrid turns       |         0.185 |        0.231 |           0.267 |          0.569 |
| Qwen2.5-7B-Instruct: Mixed memory       |         0.228 |        0.212 |           0.267 |          0.704 |
| Qwen2.5-7B-Instruct: Gold evidence      |         0.522 |        0.25  |           0.533 |          0.785 |
