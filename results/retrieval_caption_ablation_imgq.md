# Recall@10 on the 861 queries whose evidence includes an image-sharing turn

| method                              |   text+caption |   text-only |   delta |
|:------------------------------------|---------------:|------------:|--------:|
| BM25                                |         0.608  |      0.5954 |  0.0126 |
| BM25 + RM3                          |         0.6231 |      0.6216 |  0.0015 |
| QL Dirichlet                        |         0.6018 |      0.5894 |  0.0124 |
| TF-IDF cosine                       |         0.5309 |      0.5488 | -0.0179 |
| LSA                                 |         0.3063 |      0.3138 | -0.0075 |
| Dense (minilm)                      |         0.4356 |      0.4209 |  0.0147 |
| Dense (glove)                       |         0.4766 |      0.495  | -0.0184 |
| Hybrid RRF (BM25 + LSA)             |         0.3995 |      0.4204 | -0.0209 |
| Hybrid linear a=0.5 (BM25 + LSA)    |         0.5527 |      0.5565 | -0.0038 |
| Hybrid RRF (BM25 + minilm)          |         0.5575 |      0.5553 |  0.0022 |
| Hybrid linear a=0.5 (BM25 + minilm) |         0.6527 |      0.6404 |  0.0123 |
