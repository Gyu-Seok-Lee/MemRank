# Full-ranking check

Top 20 of this script vs. the saved top 20 (identical lists / queries):

- BM25: 1982 / 1982
- BM25 + RM3: 1982 / 1982
- QL Dirichlet: 1982 / 1982
- MiniLM: 1982 / 1982
- Hybrid: 1982 / 1982
- turn-level memory hybrid (run_memory.py): 1982 / 1982

## conv-41-q40

```json
{
 "qid": "conv-41-q40",
 "question": "What are the names of John's children?",
 "evidence": [
  "D22:7",
  "D8:4"
 ],
 "n_turns": 663,
 "n_sessions": 32,
 "turns_by_speaker": {
  "John": 335,
  "Maria": 328
 },
 "ranks": {
  "BM25": {
   "D22:7": 417,
   "D8:4": 3
  },
  "BM25 + RM3": {
   "D22:7": 56,
   "D8:4": 1
  },
  "QL Dirichlet": {
   "D22:7": 456,
   "D8:4": 3
  },
  "MiniLM": {
   "D22:7": 158,
   "D8:4": 13
  },
  "Hybrid": {
   "D22:7": 162,
   "D8:4": 3
  }
 },
 "minilm_cosine": {
  "D22:7": 0.2764,
  "D8:4": 0.4042
 },
 "minilm_cosine_rank": {
  "D22:7": 158,
  "D8:4": 13
 }
}
```
