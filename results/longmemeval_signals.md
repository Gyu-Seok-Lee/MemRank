# longmemeval: recency signal on the BM25 + MiniLM hybrid (weight by cross-validation)

|                                                          | signal   |   hybrid |   + signal (CV) |    diff |      p |   weights picked |
|:---------------------------------------------------------|:---------|---------:|----------------:|--------:|-------:|-----------------:|
| ('turn', 'NDCG@10')                                      | recency  |   0.6698 |          0.671  |  0.0012 | 0.6606 |              0.1 |
| ('turn', 'R@10')                                         | recency  |   0.8424 |          0.8407 | -0.0017 | 0.6802 |              0.1 |
| ('turn', 'MRR')                                          | recency  |   0.6642 |          0.6668 |  0.0026 | 0.5757 |              0.1 |
| ('turn', 'NDCG@10 [knowledge-update, n=72]')             | recency  |   0.7321 |          0.7274 | -0.0047 | 0.5812 |                  |
| ('turn', 'NDCG@10 [multi-session, n=121]')               | recency  |   0.5657 |          0.5715 |  0.0058 | 0.2343 |                  |
| ('turn', 'NDCG@10 [single-session-assistant, n=56]')     | recency  |   0.832  |          0.832  |  0      | 1      |                  |
| ('turn', 'NDCG@10 [single-session-preference, n=30]')    | recency  |   0.4329 |          0.456  |  0.023  | 0.2779 |                  |
| ('turn', 'NDCG@10 [single-session-user, n=64]')          | recency  |   0.8281 |          0.8287 |  0.0007 | 1      |                  |
| ('turn', 'NDCG@10 [temporal-reasoning, n=127]')          | recency  |   0.6383 |          0.6341 | -0.0042 | 0.4882 |                  |
| ('session', 'NDCG@10')                                   | recency  |   0.9231 |          0.9298 |  0.0068 | 0.0264 |              0.2 |
| ('session', 'R@10')                                      | recency  |   0.9804 |          0.9782 | -0.0022 | 0.3786 |              0.2 |
| ('session', 'MRR')                                       | recency  |   0.9205 |          0.9347 |  0.0142 | 0.0028 |              0.2 |
| ('session', 'NDCG@10 [knowledge-update, n=72]')          | recency  |   0.9694 |          0.9691 | -0.0003 | 1      |                  |
| ('session', 'NDCG@10 [multi-session, n=121]')            | recency  |   0.9366 |          0.9316 | -0.005  | 0.3862 |                  |
| ('session', 'NDCG@10 [single-session-assistant, n=56]')  | recency  |   1      |          1      |  0      | 1      |                  |
| ('session', 'NDCG@10 [single-session-preference, n=30]') | recency  |   0.7916 |          0.811  |  0.0194 | 0.2487 |                  |
| ('session', 'NDCG@10 [single-session-user, n=64]')       | recency  |   0.9334 |          0.9456 |  0.0122 | 0.2525 |                  |
| ('session', 'NDCG@10 [temporal-reasoning, n=127]')       | recency  |   0.8759 |          0.8951 |  0.0193 | 0.0099 |                  |
