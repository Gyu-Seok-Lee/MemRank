# MemRank presentation outline

Title: **MemRank: Personalized Memory Retrieval for Conversational Assistants** (the proposal title).
Deck: `slides/MemRank_slides.pptx` (and `.pdf`). Script to read while recording: `slides/speaker_script.md` (the same text is in the speaker notes).
Figures: `slides/figures/` holds every figure and table as SVG, PDF and PNG.
Numbers: every number on a slide, in the notes and in a figure is listed in `slides/numbers.csv` with the results file and row it comes from; `python3 scripts/check_numbers.py` re-reads every source and fails on any mismatch.
This deck is the project presentation. The required course video is the usage tutorial in `slides/tutorial_script.md`.


**Title**
1. **MemRank: Personalized Memory Retrieval for Conversational Assistants.** Title, course and author.

**Motivation**
2. **Background: Long-term memory of each user.** Why assistants keep a long-term memory of each user, with a LoCoMo memory figure.
3. **Motivation: An example.** The running LoCoMo example (John's children): the hybrid's ranked list; Sara's turn is far down, so the reader misses her.
4. **Motivation: Why it is hard.** Three cards: scattered evidence, different words, limited context.

**Problem setup**
5. **Problem setup: Memory recall as ranking.** The problem and goal: given one user's history and a question, rank the memories so the evidence is in the reader's budget B and the answer is right; the reader is fixed.

**Method**
6. **Method: MemRank.** We build MemRank, a three-stage memory retrieval pipeline (mixed memory, hybrid ranking, budget packing), and evaluate it on 3 datasets with 5 readers.
7. **MemRank Stage 1: Mixed memory.** What mixed memory is (turn, fact, summary, each with an Evan example), then turns only versus mixed memory at the same budget (LoCoMo, the car question).
8. **MemRank Stage 2: Hybrid ranking.** BM25 and MiniLM explained in one line each; a PerLTQA relationship question where BM25's top pick is about the wrong person and the hybrid puts the evidence first.
9. **MemRank Stage 3: Budget packing.** Memories in rank order until the word budget B is used; the same B for every system; a frozen reader.

**Experiments**
10. **Experiments: Datasets and metrics.** The three datasets, then ranker metrics (Recall@k, NDCG@10) and reader metrics (token F1 with the Kyle example, LLM judge).
11. **Experiments: Baselines, readers and implementation.** Baseline rankers, the systems compared on answers, the five reader LLMs, and implementation details.
12. **Result 1: Retrieval performance comparison.** Retrieval table for the default rankers on all three datasets.
13. **Result 2: Recall at different cutoffs.** Recall@k on LoCoMo at each cutoff k, with what each axis means.
14. **Result 3: Answer quality across readers.** Five readers on the LoCoMo reader set: no memory, BM25 turns, hybrid turns, MemRank, gold evidence.
15. **Result 4: Does memory help on other datasets?.** Flan-T5-large token F1 on LongMemEval and PerLTQA.
16. **Result 5: Ablation study.** One table: ranking without each half of the hybrid, and answers with turns only, facts only or no memory.
17. **Result 6: Efficiency.** Milliseconds per question for BM25, MiniLM and the hybrid on one CPU, and the reader for reference.

**Conclusion**
18. **Conclusion.** The problem, what MemRank is, three findings with one number each, and multi-hop questions as the limitation.

**Thank you**
19. **Thank you.** Closing slide.
