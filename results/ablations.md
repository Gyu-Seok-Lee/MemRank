# Ablations: one part removed or swapped at a time

Ranking rows: LoCoMo evidence ranking (1,982 questions; signal rows on the 1,536 answerable ones, weights chosen by leave-one-conversation-out CV). Answer rows: Flan-T5-large answer F1, same word budget, 1,536 questions. p: paired permutation test, 10,000 sign flips.

|    | group   | ablation                                      | metric   |   reference |   ablated |   change |      p | where   |
|---:|:--------|:----------------------------------------------|:---------|------------:|----------:|---------:|-------:|:--------|
|  1 | ranking | Hybrid without its dense half (BM25 only)     | R@10     |      0.6775 |    0.6337 |  -0.0438 | 0.0001 | Exp. 1  |
|  2 | ranking | Hybrid without its BM25 half (MiniLM only)    | R@10     |      0.6775 |    0.4552 |  -0.2223 | 0.0001 | Exp. 1  |
|  3 | ranking | Linear fusion replaced by rank fusion (RRF)   | R@10     |      0.6775 |    0.5897 |  -0.0878 | 0.0001 | Exp. 1  |
|  4 | ranking | Image captions removed from turns             | R@10     |      0.6775 |    0.6748 |  -0.0026 | 0.5338 | Exp. 1  |
|  5 | ranking | Profile signal removed (turns, answerable)    | NDCG@10  |      0.5426 |    0.5144 |  -0.0282 | 0.0001 | Exp. 3  |
|  6 | ranking | Recency signal added (turns, answerable)      | NDCG@10  |      0.5144 |    0.5131 |  -0.0013 | 0.0503 | Exp. 3  |
|  7 | answers | No memory at all                              | F1       |      0.3841 |    0.1018 |  -0.2823 | 0.0001 | Exp. 2  |
|  8 | answers | Mixed index reduced to turns only             | F1       |      0.4344 |    0.3841 |  -0.0502 | 0.0001 | Exp. 4  |
|  9 | answers | Mixed index reduced to facts only             | F1       |      0.4344 |    0.4072 |  -0.0271 | 0.0007 | Exp. 4  |
| 10 | answers | Summaries removed from the mixed index        | F1       |      0.4344 |    0.4379 |   0.0035 | 0.4054 | Exp. 4  |
| 11 | answers | Profile signal removed before reading (turns) | F1       |      0.3887 |    0.3841 |  -0.0046 | 0.2123 | Exp. 4  |
