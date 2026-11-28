# Paired permutation tests vs BM25 (text + caption, 10,000 sign flips)

| method | metric | mean diff | p-value |
|---|---|---|---|
| BM25 + RM3 | NDCG@10 | +0.0057 | 0.0338 |
| BM25 + RM3 | R@10 | +0.0302 | 0.0001 |
| QL Dirichlet | NDCG@10 | +0.0087 | 0.0001 |
| QL Dirichlet | R@10 | -0.0004 | 0.8977 |
| TF-IDF cosine | NDCG@10 | -0.0761 | 0.0001 |
| TF-IDF cosine | R@10 | -0.0557 | 0.0001 |
| LSA | NDCG@10 | -0.2611 | 0.0001 |
| LSA | R@10 | -0.2759 | 0.0001 |
| Dense (minilm) | NDCG@10 | -0.1886 | 0.0001 |
| Dense (minilm) | R@10 | -0.1785 | 0.0001 |
| Dense (glove) | NDCG@10 | -0.1343 | 0.0001 |
| Dense (glove) | R@10 | -0.1390 | 0.0001 |
| Hybrid RRF (BM25 + LSA) | NDCG@10 | -0.1727 | 0.0001 |
| Hybrid RRF (BM25 + LSA) | R@10 | -0.1703 | 0.0001 |
| Hybrid linear a=0.5 (BM25 + LSA) | NDCG@10 | -0.0379 | 0.0001 |
| Hybrid linear a=0.5 (BM25 + LSA) | R@10 | -0.0359 | 0.0001 |
| Hybrid RRF (BM25 + minilm) | NDCG@10 | -0.0772 | 0.0001 |
| Hybrid RRF (BM25 + minilm) | R@10 | -0.0440 | 0.0001 |
| Hybrid linear a=0.5 (BM25 + minilm) | NDCG@10 | +0.0241 | 0.0001 |
| Hybrid linear a=0.5 (BM25 + minilm) | R@10 | +0.0438 | 0.0001 |
