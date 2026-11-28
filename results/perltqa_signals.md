# perltqa: profile signal on the BM25 + MiniLM hybrid (weight by cross-validation)

|                                           | signal   |   hybrid |   + signal (CV) |   diff |   p |   weights picked |
|:------------------------------------------|:---------|---------:|----------------:|-------:|----:|-----------------:|
| ('item', 'NDCG@10')                       | profile  |   0.8168 |          0.8168 |      0 |   1 |                0 |
| ('item', 'R@10')                          | profile  |   0.9669 |          0.9669 |      0 |   1 |                0 |
| ('item', 'MRR')                           | profile  |   0.7682 |          0.7682 |      0 |   1 |                0 |
| ('item', 'NDCG@10 [dialogue, n=2833]')    | profile  |   0.7671 |          0.7671 |      0 |   1 |                  |
| ('item', 'NDCG@10 [event, n=4501]')       | profile  |   0.8345 |          0.8345 |      0 |   1 |                  |
| ('item', 'NDCG@10 [profile, n=357]')      | profile  |   0.8967 |          0.8967 |      0 |   1 |                  |
| ('item', 'NDCG@10 [relationship, n=897]') | profile  |   0.8531 |          0.8531 |      0 |   1 |                  |
