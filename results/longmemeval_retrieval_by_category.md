# longmemeval: NDCG@10 by question category (questions per category: session: knowledge-update 72, multi-session 121, single-session-assistant 56, single-session-preference 30, single-session-user 64, temporal-reasoning 127; turn: knowledge-update 72, multi-session 121, single-session-assistant 56, single-session-preference 30, single-session-user 64, temporal-reasoning 127)

|                                                    |   knowledge-update |   multi-session |   single-session-assistant |   single-session-preference |   single-session-user |   temporal-reasoning |
|:---------------------------------------------------|-------------------:|----------------:|---------------------------:|----------------------------:|----------------------:|---------------------:|
| ('session', 'BM25')                                |             0.9858 |          0.8939 |                     1      |                      0.6793 |                0.9737 |               0.8582 |
| ('session', 'Dense (minilm)')                      |             0.8412 |          0.8717 |                     0.9821 |                      0.7314 |                0.7091 |               0.8024 |
| ('session', 'Hybrid linear a=0.5 (BM25 + minilm)') |             0.9694 |          0.9366 |                     1      |                      0.7916 |                0.9334 |               0.8759 |
| ('turn', 'BM25')                                   |             0.7348 |          0.5231 |                     0.817  |                      0.2831 |                0.8062 |               0.622  |
| ('turn', 'Dense (minilm)')                         |             0.5744 |          0.462  |                     0.7028 |                      0.51   |                0.6736 |               0.4577 |
| ('turn', 'Hybrid linear a=0.5 (BM25 + minilm)')    |             0.7321 |          0.5657 |                     0.832  |                      0.4329 |                0.8281 |               0.6383 |
