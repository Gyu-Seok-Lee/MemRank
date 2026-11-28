# Hyperparameter sensitivity on LoCoMo turns (1,982 questions)

Default = the setting used in every other table, fixed in advance. Best = the best single setting on all questions (optimistic, tuned on the test questions). CV = leave-one-conversation-out: the setting is picked on nine conversations and scored on the tenth.

| Ranker | Default | NDCG@10 default | Best setting | NDCG@10 best | NDCG@10 CV | R@10 default | R@10 CV |
|---|---|---|---|---|---|---|---|
| BM25 | k1=1.2, b=0.75 | 0.4946 | k1=0.3, b=0.1 | 0.5160 | 0.5160 | 0.6337 | 0.6563 |
| BM25 + RM3 | fb_docs=5, n_terms=10, orig_weight=0.6 | 0.5004 | fb_docs=3, n_terms=40, orig_weight=0.4 | 0.5158 | 0.5158 | 0.6639 | 0.6844 |
| QL Dirichlet | mu=50 | 0.5033 | mu=100 | 0.5054 | 0.5054 | 0.6333 | 0.6403 |
| LSA | lsa_dim=200 | 0.2336 | lsa_dim=1200 | 0.4185 | 0.4185 | 0.3578 | 0.5801 |
