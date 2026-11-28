# Recall@10 vs. all-evidence recall@10 by category

|                                                          |   R@10 |   AllR@10 |    gap |
|:---------------------------------------------------------|-------:|----------:|-------:|
| ('BM25', '1 multi-hop')                                  | 0.3475 |    0.156  | 0.1915 |
| ('BM25', '2 temporal')                                   | 0.7069 |    0.6729 | 0.034  |
| ('BM25', '3 open-domain')                                | 0.299  |    0.1957 | 0.1034 |
| ('BM25', '4 single-hop')                                 | 0.6986 |    0.6837 | 0.0149 |
| ('BM25', '5 adversarial')                                | 0.7085 |    0.7018 | 0.0067 |
| ('BM25 + RM3', '1 multi-hop')                            | 0.3516 |    0.156  | 0.1956 |
| ('BM25 + RM3', '2 temporal')                             | 0.7168 |    0.6854 | 0.0314 |
| ('BM25 + RM3', '3 open-domain')                          | 0.3054 |    0.2174 | 0.088  |
| ('BM25 + RM3', '4 single-hop')                           | 0.742  |    0.7301 | 0.0119 |
| ('BM25 + RM3', '5 adversarial')                          | 0.75   |    0.7444 | 0.0056 |
| ('QL Dirichlet', '1 multi-hop')                          | 0.3467 |    0.1596 | 0.1872 |
| ('QL Dirichlet', '2 temporal')                           | 0.7043 |    0.6667 | 0.0376 |
| ('QL Dirichlet', '3 open-domain')                        | 0.2914 |    0.1957 | 0.0957 |
| ('QL Dirichlet', '4 single-hop')                         | 0.701  |    0.6861 | 0.0149 |
| ('QL Dirichlet', '5 adversarial')                        | 0.7063 |    0.6996 | 0.0067 |
| ('TF-IDF cosine', '1 multi-hop')                         | 0.3111 |    0.1383 | 0.1728 |
| ('TF-IDF cosine', '2 temporal')                          | 0.6612 |    0.6262 | 0.035  |
| ('TF-IDF cosine', '3 open-domain')                       | 0.2677 |    0.1848 | 0.0829 |
| ('TF-IDF cosine', '4 single-hop')                        | 0.6425 |    0.629  | 0.0135 |
| ('TF-IDF cosine', '5 adversarial')                       | 0.6289 |    0.6211 | 0.0078 |
| ('LSA', '1 multi-hop')                                   | 0.1819 |    0.0461 | 0.1358 |
| ('LSA', '2 temporal')                                    | 0.3463 |    0.3178 | 0.0286 |
| ('LSA', '3 open-domain')                                 | 0.1467 |    0.0978 | 0.0489 |
| ('LSA', '4 single-hop')                                  | 0.4693 |    0.4602 | 0.0091 |
| ('LSA', '5 adversarial')                                 | 0.3105 |    0.3049 | 0.0056 |
| ('Dense (minilm)', '1 multi-hop')                        | 0.2989 |    0.0993 | 0.1996 |
| ('Dense (minilm)', '2 temporal')                         | 0.533  |    0.5047 | 0.0283 |
| ('Dense (minilm)', '3 open-domain')                      | 0.2606 |    0.1739 | 0.0867 |
| ('Dense (minilm)', '4 single-hop')                       | 0.5545 |    0.5446 | 0.0099 |
| ('Dense (minilm)', '5 adversarial')                      | 0.3509 |    0.3453 | 0.0056 |
| ('Dense (glove)', '1 multi-hop')                         | 0.322  |    0.1135 | 0.2085 |
| ('Dense (glove)', '2 temporal')                          | 0.5974 |    0.5763 | 0.021  |
| ('Dense (glove)', '3 open-domain')                       | 0.2775 |    0.1739 | 0.1036 |
| ('Dense (glove)', '4 single-hop')                        | 0.5331 |    0.522  | 0.0111 |
| ('Dense (glove)', '5 adversarial')                       | 0.5022 |    0.4933 | 0.009  |
| ('Hybrid RRF (BM25 + LSA)', '1 multi-hop')               | 0.244  |    0.078  | 0.166  |
| ('Hybrid RRF (BM25 + LSA)', '2 temporal')                | 0.4894 |    0.4611 | 0.0283 |
| ('Hybrid RRF (BM25 + LSA)', '3 open-domain')             | 0.2029 |    0.1304 | 0.0725 |
| ('Hybrid RRF (BM25 + LSA)', '4 single-hop')              | 0.5694 |    0.5589 | 0.0105 |
| ('Hybrid RRF (BM25 + LSA)', '5 adversarial')             | 0.4372 |    0.4327 | 0.0045 |
| ('Hybrid linear a=0.5 (BM25 + LSA)', '1 multi-hop')      | 0.3224 |    0.1206 | 0.2018 |
| ('Hybrid linear a=0.5 (BM25 + LSA)', '2 temporal')       | 0.6737 |    0.6417 | 0.0319 |
| ('Hybrid linear a=0.5 (BM25 + LSA)', '3 open-domain')    | 0.2826 |    0.1848 | 0.0978 |
| ('Hybrid linear a=0.5 (BM25 + LSA)', '4 single-hop')     | 0.6813 |    0.6671 | 0.0143 |
| ('Hybrid linear a=0.5 (BM25 + LSA)', '5 adversarial')    | 0.6244 |    0.6188 | 0.0056 |
| ('Hybrid RRF (BM25 + minilm)', '1 multi-hop')            | 0.3605 |    0.1525 | 0.208  |
| ('Hybrid RRF (BM25 + minilm)', '2 temporal')             | 0.7002 |    0.6698 | 0.0304 |
| ('Hybrid RRF (BM25 + minilm)', '3 open-domain')          | 0.2969 |    0.2065 | 0.0904 |
| ('Hybrid RRF (BM25 + minilm)', '4 single-hop')           | 0.676  |    0.6599 | 0.0161 |
| ('Hybrid RRF (BM25 + minilm)', '5 adversarial')          | 0.5527 |    0.5471 | 0.0056 |
| ('Hybrid linear a=0.5 (BM25 + minilm)', '1 multi-hop')   | 0.4057 |    0.1773 | 0.2284 |
| ('Hybrid linear a=0.5 (BM25 + minilm)', '2 temporal')    | 0.7349 |    0.7009 | 0.034  |
| ('Hybrid linear a=0.5 (BM25 + minilm)', '3 open-domain') | 0.3467 |    0.2391 | 0.1075 |
| ('Hybrid linear a=0.5 (BM25 + minilm)', '4 single-hop')  | 0.7509 |    0.736  | 0.0149 |
| ('Hybrid linear a=0.5 (BM25 + minilm)', '5 adversarial') | 0.7377 |    0.7287 | 0.009  |
