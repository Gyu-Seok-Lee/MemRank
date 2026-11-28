# Hybrid vs. its strongest competitor

Hybrid = Linear (BM25, MiniLM), alpha 0.5, untuned BM25 inside. Paired sign-flip permutation test over questions (10,000 flips, seed 0). 'Runner-up' = the best other ranker with default settings in that column; CV-tuned rows exist for LoCoMo only.

| Dataset | Metric | Hybrid | Compared with | Its value | Diff | p |
|---|---|---|---|---|---|---|
| LoCoMo | R@10 | 0.6775 | BM25 + RM3 (runner-up) | 0.6639 | +0.0136 | 0.0291 |
| LoCoMo | R@10 | 0.6775 | BM25 + RM3, CV-tuned | 0.6844 | -0.0069 | 0.2716 |
| LoCoMo | R@10 | 0.6775 | BM25, CV-tuned | 0.6563 | +0.0212 | 0.0005 |
| LoCoMo | R@10 | 0.6775 | Linear (tuned BM25, MiniLM) | 0.6923 | -0.0149 | 0.0001 |
| LoCoMo | NDCG@10 | 0.5187 | QL (Dirichlet) (runner-up) | 0.5033 | +0.0154 | 0.0001 |
| LoCoMo | NDCG@10 | 0.5187 | BM25 + RM3, CV-tuned | 0.5158 | +0.0029 | 0.4697 |
| LoCoMo | NDCG@10 | 0.5187 | BM25, CV-tuned | 0.5160 | +0.0027 | 0.4760 |
| LoCoMo | NDCG@10 | 0.5187 | Linear (tuned BM25, MiniLM) | 0.5421 | -0.0234 | 0.0001 |
| LongMemEval | R@10 | 0.8424 | TF-IDF (runner-up) | 0.8323 | +0.0101 | 0.3513 |
| LongMemEval | NDCG@10 | 0.6698 | TF-IDF (runner-up) | 0.6684 | +0.0014 | 0.8792 |
| PerLTQA | R@10 | 0.9669 | BM25 (runner-up) | 0.9707 | -0.0037 | 0.0225 |
| PerLTQA | NDCG@10 | 0.8168 | BM25 (runner-up) | 0.8172 | -0.0004 | 0.8381 |

## LoCoMo, user level (10 users)

Users improved = users whose mean over their own questions is higher for the hybrid. p (users) flips whole users together, so it does not treat ~200 questions of one user as independent.

| Metric | Hybrid vs. | Mean diff | Users improved | p (questions) | p (users, exact) |
|---|---|---|---|---|---|
| R@10 | BM25 | +0.0438 | 10 of 10 | 0.0001 | 0.0020 |
| R@10 | BM25 + RM3 | +0.0136 | 7 of 10 | 0.0291 | 0.1211 |
| R@10 | BM25 + RM3, CV-tuned | -0.0069 | 4 of 10 | 0.2716 | 0.3047 |
| NDCG@10 | BM25 | +0.0241 | 10 of 10 | 0.0001 | 0.0020 |
| NDCG@10 | BM25 + RM3 | +0.0184 | 8 of 10 | 0.0001 | 0.0137 |
| NDCG@10 | BM25 + RM3, CV-tuned | +0.0029 | 7 of 10 | 0.4697 | 0.5957 |

## Tuned hybrid vs. tuned RM3 (LoCoMo, both with CV-tuned lexical settings)

| Metric | Linear (tuned BM25, MiniLM) | BM25 + RM3, CV-tuned | Diff | p (questions) | Users improved | p (users) |
|---|---|---|---|---|---|---|
| R@10 | 0.6923 | 0.6844 | +0.0080 | 0.2209 | 6 of 10 | 0.2305 |
| NDCG@10 | 0.5421 | 0.5158 | +0.0263 | 0.0001 | 9 of 10 | 0.0059 |

## CV-tuned runs on LoCoMo (means over 1,982 questions)

| method | R@10 | NDCG@10 | MRR | AllR@10 |
|---|---|---|---|---|
| BM25 (CV-tuned) | 0.6563 | 0.5160 | 0.4990 | 0.6100 |
| BM25 + RM3 (CV-tuned) | 0.6844 | 0.5158 | 0.4880 | 0.6403 |
| Hybrid (tuned BM25 + MiniLM) | 0.6923 | 0.5421 | 0.5250 | 0.6413 |

