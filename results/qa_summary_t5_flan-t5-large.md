# QA consumer experiment (flan-t5-large, 1536 questions, top-5)

## Answer F1 and utility vs. no memory

| condition                                 |     F1 |   utility |   evidence_recall |   helped |   hurt |
|:------------------------------------------|-------:|----------:|------------------:|---------:|-------:|
| No memory                                 | 0.1018 |    0      |            0      |   0      | 0      |
| Top-5 BM25                                | 0.3639 |    0.2621 |            0.5387 |   0.5228 | 0.097  |
| Top-5 BM25 + RM3                          | 0.3727 |    0.2709 |            0.5507 |   0.5273 | 0.0918 |
| Top-5 Dense (minilm)                      | 0.2873 |    0.1854 |            0.3865 |   0.4382 | 0.1126 |
| Top-5 Hybrid linear a=0.5 (BM25 + minilm) | 0.3841 |    0.2823 |            0.5861 |   0.5456 | 0.0924 |
| Oracle evidence                           | 0.5445 |    0.4427 |            1      |   0.7181 | 0.0469 |

## F1 by question category

| condition                                 |   1 multi-hop |   2 temporal |   3 open-domain |   4 single-hop |
|:------------------------------------------|--------------:|-------------:|----------------:|---------------:|
| No memory                                 |        0.0991 |       0.0508 |          0.2096 |         0.1104 |
| Top-5 BM25                                |        0.2279 |       0.2236 |          0.2108 |         0.4798 |
| Top-5 BM25 + RM3                          |        0.2207 |       0.2336 |          0.2048 |         0.4951 |
| Top-5 Dense (minilm)                      |        0.2012 |       0.2162 |          0.1888 |         0.354  |
| Top-5 Hybrid linear a=0.5 (BM25 + minilm) |        0.2502 |       0.2245 |          0.239  |         0.5059 |
| Oracle evidence                           |        0.4441 |       0.2881 |          0.3424 |         0.6982 |

## Utility when the retrieved context does / does not contain gold evidence

|                                                      |   mean |   count |
|:-----------------------------------------------------|-------:|--------:|
| ('Top-5 BM25', False)                                | 0.0398 |     619 |
| ('Top-5 BM25', True)                                 | 0.4121 |     917 |
| ('Top-5 BM25 + RM3', False)                          | 0.0385 |     600 |
| ('Top-5 BM25 + RM3', True)                           | 0.4198 |     936 |
| ('Top-5 Dense (minilm)', False)                      | 0.0182 |     855 |
| ('Top-5 Dense (minilm)', True)                       | 0.3954 |     681 |
| ('Top-5 Hybrid linear a=0.5 (BM25 + minilm)', False) | 0.037  |     527 |
| ('Top-5 Hybrid linear a=0.5 (BM25 + minilm)', True)  | 0.4105 |    1009 |

## Pearson correlation between evidence recall in context and utility

| condition                                 |      r |
|:------------------------------------------|-------:|
| Top-5 BM25                                | 0.4877 |
| Top-5 BM25 + RM3                          | 0.4882 |
| Top-5 Dense (minilm)                      | 0.5313 |
| Top-5 Hybrid linear a=0.5 (BM25 + minilm) | 0.4781 |

## Multi-evidence questions: answer F1 by evidence coverage of the retrieved context

| coverage   |     F1 |   utility |   count |
|:-----------|-------:|----------:|--------:|
| none       | 0.1262 |    0.014  |     833 |
| partial    | 0.3149 |    0.1815 |     663 |
| all        | 0.4739 |    0.3615 |     156 |

Oracle evidence on the same multi-evidence questions: F1 0.4230.

## Multi-evidence questions: which retrieval measure tracks answer F1

| condition                                 |   questions |   r(F1, recall in context) |   r(F1, all evidence in context) |
|:------------------------------------------|------------:|---------------------------:|---------------------------------:|
| Top-5 BM25                                |         413 |                     0.3437 |                           0.2334 |
| Top-5 BM25 + RM3                          |         413 |                     0.3569 |                           0.2445 |
| Top-5 Dense (minilm)                      |         413 |                     0.3895 |                           0.2149 |
| Top-5 Hybrid linear a=0.5 (BM25 + minilm) |         413 |                     0.3747 |                           0.2691 |

## Paired permutation tests on answer F1 (10,000 sign flips)

| condition                                 |   mean F1 diff vs Top-5 BM25 |          p |
|:------------------------------------------|-----------------------------:|-----------:|
| No memory                                 |                      -0.2621 | 9.999e-05  |
| Top-5 BM25 + RM3                          |                       0.0088 | 0.069793   |
| Top-5 Dense (minilm)                      |                      -0.0766 | 9.999e-05  |
| Top-5 Hybrid linear a=0.5 (BM25 + minilm) |                       0.0203 | 0.00079992 |
| Oracle evidence                           |                       0.1807 | 9.999e-05  |
