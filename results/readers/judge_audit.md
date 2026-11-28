# Blind check of the answer scores (experiment 8)

Labeling rule and how each set was drawn: scripts/audit_judge.py. 100 answers give a rough estimate (about +-6 points at 95% for an agreement near 90%).

## Held-out set (quote this one)

100 answers drawn after judge v2 was frozen; 30 labeled correct.

| score          | agrees with labels   |   accepts |   wrongly accepts |   wrongly rejects |
|:---------------|:---------------------|----------:|------------------:|------------------:|
| LLM judge (v2) | 90/100               |        34 |                 7 |                 3 |
| Exact match    | 83/100               |        13 |                 0 |                17 |
| F1 >= 0.5      | 84/100               |        34 |                10 |                 6 |

- Judge v2 vs Exact match: the judge alone is right on 14, Exact match alone on 7 (exact McNemar p = 0.19).
- Judge v2 vs F1 >= 0.5: the judge alone is right on 11, F1 >= 0.5 alone on 5 (exact McNemar p = 0.21).
- Judge v2 wrong accepts by reader: Llama-3.2-1B-Instruct 3/32, Llama-3.2-3B-Instruct 3/36, flan-t5-large 1/32.

## Development set (used to fix the judge, so optimistic for v2)

100 answers; 27 labeled correct. v1 used P(Yes) >= 0.5 and the prompt without the abstention rule.

| score          | agrees with labels   |   accepts |   wrongly accepts |   wrongly rejects |
|:---------------|:---------------------|----------:|------------------:|------------------:|
| LLM judge (v1) | 83/100               |        44 |                17 |                 0 |
| LLM judge (v2) | 93/100               |        28 |                 4 |                 3 |
| Exact match    | 87/100               |        14 |                 0 |                13 |
| F1 >= 0.5      | 93/100               |        26 |                 3 |                 4 |

- Judge v2 vs Exact match: the judge alone is right on 10, Exact match alone on 4 (exact McNemar p = 0.18).
- Judge v2 vs F1 >= 0.5: the judge alone is right on 3, F1 >= 0.5 alone on 3 (exact McNemar p = 1.00).
- Judge v2 wrong accepts by reader: Llama-3.2-1B-Instruct 1/42, Llama-3.2-3B-Instruct 3/31, flan-t5-large 0/27.
