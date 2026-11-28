# perltqa: NDCG@10 by question category (questions per category: item: dialogue 2833, event 4501, profile 357, relationship 897)

|                                                 |   dialogue |   event |   profile |   relationship |
|:------------------------------------------------|-----------:|--------:|----------:|---------------:|
| ('item', 'BM25')                                |     0.8113 |  0.8537 |    0.8225 |         0.6507 |
| ('item', 'Dense (minilm)')                      |     0.4158 |  0.5253 |    0.7406 |         0.7154 |
| ('item', 'Hybrid linear a=0.5 (BM25 + minilm)') |     0.7671 |  0.8345 |    0.8967 |         0.8531 |
