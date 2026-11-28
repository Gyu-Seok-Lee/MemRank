# Results and findings

Part of the [MemRank README](../README.md). Every number here is checked against `results/` by `python3 scripts/check_numbers.py --readme`.

## Results

All numbers below are saved in `results/` and reproduced by `run_all.sh`: experiments 1 and 3 by
`bash run_all.sh`, experiments 2 and 4 with `QA=t5`, experiments 5 to 7 and the case study with `MORE=1`
(the answers in experiment 5 and the reader column of experiment 6 need `QA=t5 MORE=1`), and experiment 8
with `READERS=1` ([Reproducing](reproduce.md)). The section starts with answer quality, the score a user of the assistant
sees, then the ablations, then the retrieval experiments behind them.

### Main result: answer quality with five readers (experiment 8)

Does better memory give better answers, and does that depend on the LLM that reads it? `scripts/run_readers.py`
gives five readers of four model families the same 500 LoCoMo questions under five memory conditions, with the
same prompt and the same memory budget (about 150 words of memory text; with the dates and tags each line
carries, the prompts hold on average 180 words for BM25 turns, 183 for hybrid turns and 193 for mixed memory,
so mixed memory gets about 6% more prompt text). The 500 questions are a fixed sample, stratified by
category (seed 0); all 1,536 would take about 4.5 more CPU hours of generation for the two Llama-3.2 readers.
Readers: Flan-T5-large (780M, encoder-decoder), Llama-3.2-1B-Instruct and Llama-3.2-3B-Instruct, run on the
project's CPU, and two larger chat models, **Llama-3-8B-Instruct** (`meta-llama/Meta-Llama-3-8B-Instruct`; Llama 3,
not 3.1, because access to 3.1 was still pending) and **Qwen2.5-7B-Instruct**, run once on one NVIDIA A100 GPU in
fp16 (Python 3.10, torch 2.14.1, transformers 5.20.2; `scripts/run_readers_gpu.sh`). Llama 3 has an 8K-token
context, and no prompt was cut. All readers use greedy decoding and at most 32 new tokens. Each answer is scored
three ways ([Methods](data_and_methods.md#methods)): token F1, exact match (EM), and the share of answers the Llama-3.2-3B judge accepts as
correct. Tables and tests: `results/readers/summary.md` and `tests.csv`; every answer with its scores:
`results/readers/answers_*.csv`.

| Reader | Score | No memory | BM25 turns | Hybrid turns | Mixed memory | Gold evidence |
|---|---|---|---|---|---|---|
| Flan-T5-large | Judge accuracy | 0.092 | 0.380 | 0.386 | **0.470** | 0.558 |
| | F1 | 0.112 | 0.390 | 0.408 | **0.457** | 0.574 |
| | EM | 0.030 | 0.208 | 0.226 | **0.244** | 0.328 |
| Llama-3.2-1B-Instruct | Judge accuracy | 0.092 | 0.314 | 0.302 | **0.386** | 0.422 |
| | F1 | 0.103 | 0.334 | 0.349 | **0.393** | 0.459 |
| | EM | 0.026 | 0.140 | 0.158 | **0.166** | 0.192 |
| Llama-3.2-3B-Instruct | Judge accuracy | 0.144 | 0.412 | 0.400 | **0.492** | 0.582 |
| | F1 | 0.115 | 0.381 | 0.408 | **0.453** | 0.568 |
| | EM | 0.022 | 0.188 | 0.204 | **0.228** | 0.314 |
| Llama-3-8B-Instruct (GPU) | Judge accuracy | 0.108 | 0.402 | 0.396 | **0.498** | 0.596 |
| | F1 | 0.107 | 0.380 | 0.411 | **0.457** | 0.588 |
| | EM | 0.036 | 0.202 | 0.220 | **0.254** | 0.348 |
| Qwen2.5-7B-Instruct (GPU) | Judge accuracy | 0.108 | 0.376 | 0.410 | **0.488** | 0.610 |
| | F1 | 0.112 | 0.370 | 0.399 | **0.457** | 0.585 |
| | EM | 0.024 | 0.208 | 0.214 | **0.250** | 0.310 |

"Turns" are the top-5 turns of each ranker; "mixed memory" is the hybrid ranking of turns, facts and session
summaries in one index, cut to the same word budget; "gold evidence" is the labeled evidence turns (an upper
bound for retrieval). Bold: best condition a system can reach without the labels. Significance: paired
permutation tests with Holm's correction over all 60 tests in `tests.csv` (4 comparisons × 3 scores × 5
readers). Adding the two GPU readers made the family larger, so every Holm value is larger than in the
three-reader version of this table (raw differences and raw p values did not change).

- **Memory is what makes the answers.** Without memory the readers answer 9% to 14% of the questions correctly
  (judge); five retrieved turns raise that to 30% to 41%.
- **Mixed memory beats the hybrid's top-5 turns on judged accuracy for all five readers**, by 0.078 to 0.102
  (Holm p 0.006 to 0.013). On F1 the gain is 0.044 to 0.058, significant after Holm for Flan-T5-large,
  Llama-3.2-1B and Qwen2.5-7B (Holm p 0.011 to 0.040) but not for Llama-3.2-3B or Llama-3-8B (Holm p 0.079,
  raw p 0.003 for both). EM rises less (+0.008 to +0.036) and is never significant after Holm, because EM only
  counts answers that copy the gold text.
- **On 500 questions the better ranker's answer gain is small and not significant after Holm.** On turns, the
  hybrid beats BM25 by 0.015 to 0.031 F1 (raw p 0.010 to 0.245; none significant after Holm), and judge accuracy
  does not move significantly (−0.012 to +0.034, raw p ≥ 0.055). On all 1,536 answerable questions (Flan-T5) the
  same swap gives +0.020 F1, p = 0.0016 (experiment 2). The hybrid's retrieval gain (experiment 1) is real but
  small next to the gain from changing the memory unit.
- **The order holds across readers.** No memory < either ranking of turns < mixed memory < gold evidence for all
  five readers on all three scores, so the conclusions do not rest on one reader or one model size. We do not
  rank the readers on the judge, because the judge is the 3B model: it accepts 1.2 points more 3B answers than
  F1 ≥ 0.5 does, and 1.1 and 2.7 points fewer for Flan-T5 and the 1B.

**How far to trust the judge.** After the judge was frozen we drew 100 more answers at random (seed 1, from all
readers and conditions, `python scripts/audit_judge.py --draw`) and labeled them without seeing any score (rule in
`scripts/audit_judge.py`, labels in `results/readers/judge_audit_heldout.csv`). The judge agrees with the labels on
90 of them (it wrongly accepts 7 and wrongly rejects 3), F1 ≥ 0.5 on 84 and exact match on 83 (EM rejects 17
correct answers). On 100 answers these differences are not significant (exact McNemar test, p = 0.19 against EM
and 0.21 against F1 ≥ 0.5), and the judge's 7 wrong accepts are spread over the readers (3B 3, 1B 3, Flan-T5 1).
It accepts the gold answer for all 500 questions and "I don't know" for none (`results/readers/judge_checks.md`).
An earlier set of 100 answers was used to fix the judge, so its numbers are optimistic and we only report them
in `results/readers/judge_audit.md`: there the first version of the judge accepted 44 answers when 27 were correct,
mostly "I don't have that information" or a wrong item of the right kind (agreement 83), and the version reported
here adds one rule to the prompt, computes the Yes/No logits in fp32 and requires P(Yes) > 0.5
(`scripts/judge_answers.py` lists the changes). The labels come from one labeler following a written rule, and
100 answers give a rough estimate (about ±6 points at 95%), so the judge numbers support the comparisons above
but are not exact accuracies. The audit covers the three CPU readers only (the 100 answers were drawn before the GPU run); the
judge's scores for Llama-3-8B and Qwen2.5-7B were not checked against hand labels.

### Ablations at a glance

Each row removes or swaps one part of the full system and reports what changes. Rows 1 to 6 score
evidence ranking on LoCoMo (1,982 questions; rows 5 and 6 on the 1,536 answerable ones), rows 7 to 11 score
Flan-T5-large answers at the same word budget (1,536 questions). p: paired permutation test, 10,000 sign
flips. `scripts/ablations.py` recomputes the table from the per-question results that experiments 1 to 4
write (`run_all.sh` runs them first; the script stops if one is missing) (`results/ablations.md`); details are in the experiment named in the last column.

| # | Ablation | Reference | Ablated | Change | p | Where |
|---|---|---|---|---|---|---|
| 1 | Hybrid without its dense half (BM25 only) | R@10 0.677 | 0.634 | −0.044 | < 0.001 | Exp. 1 |
| 2 | Hybrid without its BM25 half (MiniLM only) | R@10 0.677 | 0.455 | −0.222 | < 0.001 | Exp. 1 |
| 3 | Linear fusion replaced by rank fusion (RRF) | R@10 0.677 | 0.590 | −0.088 | < 0.001 | Exp. 1 |
| 4 | Image captions removed from turns | R@10 0.677 | 0.675 | −0.003 | 0.53 | Exp. 1 |
| 5 | Speaker signal removed (turns) | NDCG@10 0.543 | 0.514 | −0.028 | < 0.001 | Exp. 3 |
| 6 | Recency signal added (turns) | NDCG@10 0.514 | 0.513 | −0.001 | 0.05 | Exp. 3 |
| 7 | No memory at all | F1 0.384 (turns) | 0.102 | −0.282 | < 0.001 | Exp. 2 |
| 8 | Mixed index reduced to turns only | F1 0.434 | 0.384 | −0.050 | < 0.001 | Exp. 4 |
| 9 | Mixed index reduced to facts only | F1 0.434 | 0.407 | −0.027 | < 0.001 | Exp. 4 |
| 10 | Summaries removed from the mixed index | F1 0.434 | 0.438 | +0.004 | 0.41 | Exp. 4 |
| 11 | Speaker signal removed before reading (turns) | F1 0.389 | 0.384 | −0.005 | 0.21 | Exp. 4 |

What it says: both halves of the fusion matter, and replacing the linear fusion with RRF costs more than
dropping the dense half, though far less than dropping BM25 (rows 1 to 3); the unit of memory changes answers more (row 8, 0.050 F1) than swapping BM25 for the hybrid
does (0.020 F1, experiment 2); summaries are not what makes the mixed index work (row 10), although on their own they are the
best context for temporal questions (experiment 4); and the speaker signal improves ranking more than it
improves answers (rows 5 and 11).

### Experiment 1: evidence-turn retrieval (text + image captions)

| Method | R@1 | R@5 | R@10 | R@20 | AllR@10 | NDCG@10 | MRR |
|---|---|---|---|---|---|---|---|
| BM25 | 0.336 | 0.558 | 0.634 | 0.699 | 0.588 | 0.495 | 0.477 |
| BM25 + RM3 | 0.320 | 0.575 | 0.664 | 0.742 | 0.621 | 0.500 | 0.474 |
| QL Dirichlet | **0.353** | 0.560 | 0.633 | 0.696 | 0.588 | 0.503 | 0.490 |
| TF-IDF cosine | 0.247 | 0.495 | 0.578 | 0.660 | 0.536 | 0.419 | 0.394 |
| LSA (200 dims) | 0.121 | 0.270 | 0.358 | 0.473 | 0.326 | 0.234 | 0.222 |
| Dense (MiniLM) | 0.159 | 0.358 | 0.455 | 0.548 | 0.413 | 0.306 | 0.289 |
| Dense (GloVe average) | 0.220 | 0.409 | 0.495 | 0.585 | 0.450 | 0.360 | 0.348 |
| Hybrid RRF (BM25 + LSA) | 0.183 | 0.370 | 0.463 | 0.589 | 0.426 | 0.322 | 0.308 |
| Hybrid linear α = 0.5 (BM25 + LSA) | 0.302 | 0.516 | 0.598 | 0.685 | 0.552 | 0.457 | 0.442 |
| Hybrid RRF (BM25 + MiniLM) | 0.234 | 0.481 | 0.590 | 0.694 | 0.543 | 0.418 | 0.398 |
| Hybrid linear α = 0.5 (BM25 + MiniLM) | 0.336 | **0.597** | **0.677** | **0.751** | **0.626** | **0.519** | **0.497** |

1,982 queries per row; bold marks the best value in each column. Versus BM25: the linear BM25 + MiniLM hybrid improves Recall@10 by +0.044 and
NDCG@10 by +0.024 (both p = 0.0001); RM3 Recall@10 +0.030 (p = 0.0001) and NDCG@10 +0.006 (p = 0.03);
QL NDCG@10 +0.009 (p = 0.0001) with the same Recall@10 (p = 0.90). Every other method is significantly
worse (p = 0.0001), including both dense retrievers on their own (MiniLM Recall@10 −0.179). Full tables: `results/retrieval_main.md`, `results/retrieval_significance.md`.

![Recall@k](../results/figures/recall_at_k.png)

**By question category (Recall@10).** Lexical models find single-hop, temporal and adversarial
evidence about 70% of the time, but only about 35% of multi-hop and 30% of open-domain evidence.
Those questions need turns that do not share words with the question. MiniLM alone is weaker than
BM25 in every category, but the BM25 + MiniLM hybrid gains most where BM25 is weakest: multi-hop
0.348 to 0.406 and open-domain 0.299 to 0.347 (`results/retrieval_by_category.md`).

![Recall@10 by category](../results/figures/recall10_by_category.png)

### Multi-hop questions

All-evidence recall shows how often the retrieved context holds **every** turn a question needs.
For single-hop questions it is almost the same as recall; for multi-hop questions it collapses, for
lexical, dense and hybrid retrieval alike.

| Category | Questions | BM25 + RM3 R@10 | AllR@10 | Gap | Hybrid (BM25 + MiniLM) R@10 | AllR@10 | Gap |
|---|---|---|---|---|---|---|---|
| multi-hop | 282 | 0.352 | 0.156 | 0.196 | 0.406 | 0.177 | 0.228 |
| open-domain | 92 | 0.305 | 0.217 | 0.088 | 0.347 | 0.239 | 0.108 |
| temporal | 321 | 0.717 | 0.685 | 0.031 | 0.735 | 0.701 | 0.034 |
| single-hop | 841 | 0.742 | 0.730 | 0.012 | 0.751 | 0.736 | 0.015 |
| adversarial | 446 | 0.750 | 0.744 | 0.006 | 0.738 | 0.729 | 0.009 |

The hybrid finds more multi-hop evidence (+0.054 Recall@10) but completes only 2 more points of
multi-hop questions, so the gap widens. MiniLM alone shows the same pattern (multi-hop Recall@10
0.299, all-evidence recall@10 0.099). Better ranking of single pieces does not assemble the set.

For BM25 + RM3, even with 20 turns all-evidence recall for multi-hop stays at 0.209. By number of evidence
turns, its all-evidence recall@10 falls from 0.740 (1 turn) to 0.292 (2), 0.086 (3) and 0.019 (4 or more);
the hybrid gives 0.748, 0.280, 0.086 and 0.029.
Tables: `results/retrieval_all_evidence_by_category.md`, `results/retrieval_recall_gap_by_category.md`,
`results/retrieval_all_evidence_by_n_evidence.md`.

![All-evidence gap](../results/figures/all_evidence_gap.png)

**Why the second piece is missed** (`scripts/analyze_multihop.py`, `results/multihop_analysis.md`).
For the 277 multi-hop questions with two or more evidence turns, the best-ranked evidence turn sits
at median rank 6, but the worst-ranked one sits at median rank 171. The missing turn shares fewer
question terms (34% vs. 56%) and the evidence spreads over 2.7 sessions on average.

**Cheap fixes do not close the gap.** Treating the top-10 as a slate rather than a ranking does
not help multi-evidence questions: MMR diversification (λ = 0.85) gives 0.178 vs. 0.187 for plain
top-10 (p = 0.22), and capping turns per session hurts (0.061 to 0.112, p < 0.001). Two-hop lexical
bridging (re-query with the question plus the top-1 turn, fuse with RRF) gives 0.164 (p = 0.07);
even seeding it with the best gold turn reaches only 0.201 (p = 0.33). The second evidence turn is
not lexically reachable from the question or from the first turn, so multi-hop memory recall needs
semantic or reasoning-based retrieval (query decomposition, dense or LLM-guided retrieval).

**Fusion.** Fusion helps only with the right partner. BM25 + LSA is worse than BM25 alone under both
RRF and linear fusion. BM25 + MiniLM helps under linear fusion: Recall@10 rises from 0.634 (α = 0) to a
peak of 0.679 at α = 0.4 and falls to 0.455 at α = 1 (`results/retrieval_alpha_sweep.md`); the table
reports α = 0.5, fixed before the sweep. RRF gives the weaker ranker an equal vote and hurts even with
MiniLM (0.590). The two rankers are complementary: BM25 matches names and rare nouns, MiniLM matches
paraphrases.

![Fusion sweep](../results/figures/fusion_alpha_sweep.png)

**Image captions (multimodal memory).** On the 861 questions whose evidence includes an
image-sharing turn, adding BLIP-2 captions to the memory text raises BM25 Recall@10 from 0.595
to 0.608 (+0.013) and QL from 0.589 to 0.602, but slightly lowers TF-IDF and LSA
(`results/retrieval_caption_ablation_imgq.md`). Captions help when the question names the
object in the photo. Example: "When did Melanie paint a sunrise?" is answered by a turn whose text
is only "By the way, take a look at this" plus a photo captioned "a photo of a painting of a sunset over a lake";
with the caption, BM25 moves that turn from rank 167 to rank 30.

### Experiment 2: does better retrieval help an LLM answer? (consumer utility)

`scripts/run_qa.py` gives an LLM reader each question with (a) no memory, (b) the top-5 turns from
each retriever, and (c) the gold evidence turns (oracle). It scores answers with token F1 (as in the
LoCoMo paper) and measures each memory set's **utility** = F1(with memory) − F1(no memory). It also
reports whether utility tracks retrieval relevance: mean utility when the top-5 does or does not
contain evidence, the correlation between evidence recall and utility, and, for multi-evidence
questions, answer F1 when the context holds none, part or all of the evidence.

**Reader.** Flan-T5-large (780M parameters, instruction-tuned; Chung et al., 2022), greedy decoding,
up to 32 new tokens, run on CPU. Its weights come from Google's official T5X checkpoint bucket and are
converted to a transformers model by `scripts/download_flan_t5.sh` (the planned Qwen2.5-1.5B-Instruct is
only on Hugging Face, which was unreachable here; `--backend hf` still runs it). All 1,536 questions of
categories 1 to 4 that have at least one valid evidence turn (4 open-domain questions have none), 6 conditions each, 9,216 answers. Summary:
`results/qa_summary_t5_flan-t5-large.md`; every answer: `results/qa_per_question_t5_flan-t5-large.csv`.

| Context given to the reader | Answer F1 | Utility | Evidence recall in context | Helped | Hurt |
|---|---|---|---|---|---|
| No memory | 0.102 | 0 | 0 | | |
| Top-5 BM25 | 0.364 | 0.262 | 0.539 | 52.3% | 9.7% |
| Top-5 BM25 + RM3 | 0.373 | 0.271 | 0.551 | 52.7% | 9.2% |
| Top-5 Dense (MiniLM) | 0.287 | 0.185 | 0.387 | 43.8% | 11.3% |
| **Top-5 Hybrid linear α = 0.5 (BM25 + MiniLM)** | **0.384** | **0.282** | **0.586** | **54.6%** | 9.2% |
| Oracle evidence turns | 0.544 | 0.443 | 1 | 71.8% | 4.7% |

Helped / hurt: share of questions whose F1 is higher / lower than with no memory. Versus top-5 BM25
(paired permutation test on F1): the hybrid +0.020 (p = 0.0008; a second run of the same test with the
questions in another order gives p = 0.0016, the value the README and slides quote), RM3 +0.009 (p = 0.07), MiniLM −0.077
(p = 0.0001), oracle +0.181 (p = 0.0001).

![QA F1](../results/figures/qa_f1.png)

**Retrieval quality carries over to answers.** The order of the retrievers by evidence recall in the top 5
is the order by answer F1. When the top-5 contains at least one evidence turn, BM25 memory raises F1 by
0.412 on average; when it contains none, by 0.040. The correlation between evidence recall in context and
utility is 0.48 to 0.53 across retrievers. Even the best retriever leaves a third of the oracle's gain
unused (0.282 vs. 0.443).

**By category (F1).** Retrieval helps single-hop most (no memory 0.110, BM25 0.480, hybrid 0.506, oracle 0.698).
On multi-hop, the hybrid reaches 0.250 against 0.444 with oracle evidence, the largest gap to the oracle.
Open-domain questions barely gain from retrieved memory (0.210 → 0.239), and temporal questions stay low
even with oracle evidence (0.288), because the reader has to compute dates from session timestamps.

**Multi-evidence questions: how much evidence does the reader need?** For the 413 questions with two or
more evidence turns, pooled over the four retrievers (1,652 contexts):

| Evidence in the top-5 | Contexts | Answer F1 | Utility |
|---|---|---|---|
| none | 833 | 0.126 | 0.014 |
| part | 663 | 0.315 | 0.182 |
| all | 156 | 0.474 | 0.362 |

Answers improve with every extra evidence turn found, so the multi-hop all-evidence gap of experiment 1
costs answer quality. But partial evidence already gives half the utility of complete evidence, and the
fraction of evidence found tracks F1 better (r = 0.34 to 0.39) than the all-or-nothing indicator
(r = 0.21 to 0.27). All-evidence recall is a useful diagnostic, not a better predictor of answer quality
than recall.

### Experiment 3: memory granularity, recency and the speaker signal

`scripts/run_memory.py` builds each user's corpus three ways (and all three mixed in one index, plus turns
and facts without summaries as an ablation), ranks it
with BM25, MiniLM and their hybrid for the same 1,982 questions, and scores it against the evidence turns
(a fact is relevant if it was extracted from an evidence turn, a summary if its session contains one).

| Memory units | Units per user | Questions scored | Relevant units per question | Hybrid R@10 | NDCG@10 | MRR |
|---|---|---|---|---|---|---|
| Turns | about 600 | 1,982 | 1.42 | 0.677 | 0.519 | 0.497 |
| Facts | about 260 | 1,676 | 1.50 | 0.760 | 0.639 | 0.646 |
| Session summaries | about 28 | 1,982 | 1.29 | 0.871 | 0.704 | 0.675 |
| Mixed (all three) | about 890 | 1,982 | 3.98 | 0.547 | 0.481 | 0.621 |
| Ablation: turns + facts | about 860 | 1,982 | 2.69 | 0.613 | 0.519 | 0.591 |

**These rows are not a ranking of the unit types.** Each row is a different retrieval task. A user has
only about 28 summaries, so finding the right session is much easier than finding the right turn among
600, but a 100-word summary may not contain the detail the question asks for. 306 questions have no
relevant fact (facts cover 75% of evidence turns) and are left out of the fact row. Mixed memory has
about four relevant units per question, so its recall is lower by construction. Experiment 4 compares
the unit types fairly, by what they do for an answer at the same context size.

What the table does show: the hybrid is the best of the three rankers on every granularity
(`results/memory_granularity.md`), and the dense model is much closer to BM25 on facts and summaries
than on turns. MiniLM reaches Recall@10 0.631 on facts (BM25 0.702) but only 0.455 on turns (BM25 0.634):
clean, self-contained sentences suit a sentence-embedding model better than chatty dialogue turns.

**Signals.** On top of the hybrid score `s`, MemRank ranks by
`minmax(s) + λ · recency + β · speaker`, where recency is the session's position in the history
(0 to 1) and speaker is 1 when the memory is about the person the question names (a turn's speaker, a
fact's owner; summaries cover both people). λ and β are picked from {0, 0.05, 0.1, 0.2, 0.3, 0.5} by
leave-one-conversation-out cross-validation on NDCG@10, so no weight is tuned on the user it is scored on.
The table uses the 1,536 answerable questions with valid evidence (categories 1 to 4); see below for the adversarial ones.

| Memory units | Hybrid | + recency | + speaker | + both | Weights CV picks for + both |
|---|---|---|---|---|---|
| Turns | 0.514 | 0.513 | **0.543** | 0.543 | β = 0.3, λ = 0 |
| Facts | 0.638 | 0.638 | 0.641 | 0.641 | β = 0.1 or 0.3, λ = 0 |
| Session summaries | 0.690 | 0.690 | 0.690 | 0.690 | λ = 0 or 0.05, β = 0 |
| Mixed | 0.478 | 0.478 | **0.497** | 0.497 | β = 0.3 or 0.5, λ = 0 |

NDCG@10. Paired permutation tests against the hybrid: speaker signal on turns +0.028 (p = 0.0001; Recall@10
0.660 to 0.678), on mixed memory +0.019 (p = 0.0001), on facts +0.003 (p = 0.17). Recency is never
significantly better (turns −0.001, p = 0.05). Tables: `results/memory_signals_answerable.md`,
`results/memory_signals_by_category_answerable.md`, `results/memory_significance.md`.

- **Recency does not help on LoCoMo.** Cross-validation almost always turns it off. The evidence is
  spread evenly over each history (its session position has quartiles 0.23, 0.50 and 0.77), because
  LoCoMo asks about the whole relationship, not mostly about recent events. Recency would matter for
  preferences that change over time, which LoCoMo does not test.
- **The speaker signal helps turns in every answerable category** (NDCG@10 multi-hop 0.316 to 0.347,
  temporal 0.604 to 0.629, open-domain 0.246 to 0.274, single-hop 0.576 to 0.605). Facts gain little
  because their text already names the person ("John's one-year-old son is named Kyle"), so BM25 matches
  the name anyway; summaries cover both people, so the signal is the same for all of them.
- **Adversarial questions ask about the wrong person on purpose.** "What did Caroline realize after her
  charity race?" is answered by a turn of Melanie's. On these questions the speaker signal pushes the
  wrong person's memories up: even the small weights CV picks when tuning on all questions lower turn
  NDCG@10 from 0.534 to 0.490, and over all 1,982 questions the gain disappears (+0.0001, p = 0.96; `results/memory_signals.md`). A real assistant that
  uses a speaker signal needs to handle questions that mix people up.

### Experiment 4: which memory units help the reader most, at the same context size?

`scripts/run_qa_memory.py` gives the Flan-T5-large reader of experiment 2 the same 1,536 questions. For
each question, every memory condition gets **the same number of words** as the top-5 hybrid turns hold
for that question (about 150), filled from the top of that granularity's hybrid ranking (a unit that does
not fit is cut). This removes the advantage of simply showing the reader more text. 7,680 new answers
(the no-memory, turns and oracle answers are reused from experiment 2). Summary:
`results/qa_memory_summary_t5_flan-t5-large.md`; every answer: `results/qa_memory_per_question_t5_flan-t5-large.csv`.

| Context given to the reader (same word budget) | Answer F1 | Utility | Helped | Hurt | Evidence covered |
|---|---|---|---|---|---|
| No memory | 0.102 | 0 | | | 0 |
| Turns (top-5 hybrid, experiment 2) | 0.384 | 0.282 | 54.6% | 9.2% | 0.586 |
| Turns + speaker signal | 0.389 | 0.287 | 55.7% | 8.7% | 0.605 |
| Extracted facts | 0.407 | 0.305 | 57.2% | 8.9% | 0.635 |
| Session summaries | 0.284 | 0.183 | 41.5% | 11.8% | 0.595 |
| Mixed (turns + facts + summaries) | 0.434 | 0.333 | **61.3%** | **7.9%** | **0.742** |
| Ablation: mixed without summaries (turns + facts) | **0.438** | **0.336** | 60.7% | 8.0% | 0.694 |
| Oracle evidence turns (about 59 words) | 0.544 | 0.443 | 71.8% | 4.7% | 1 |

Evidence covered: share of a question's evidence turns that have a unit built from them in the context
(for a summary, every turn of its session counts, so its value is an upper bound). Versus turns (paired
permutation test on F1): mixed +0.050 (p = 0.0001), turns + facts +0.054 (p = 0.0001), facts +0.023
(p = 0.025), turns + speaker signal +0.005 (p = 0.22 here; `results/ablations.md` #11 reruns the same test with another random draw and gets 0.21, the value on the slides), summaries −0.100 (p = 0.0001). Mixed vs. turns + facts:
−0.004 (p = 0.41).

| F1 by category | multi-hop | temporal | open-domain | single-hop |
|---|---|---|---|---|
| Turns | 0.250 | 0.225 | 0.239 | 0.506 |
| Facts | **0.312** | 0.300 | 0.214 | 0.501 |
| Summaries | 0.182 | **0.315** | 0.228 | 0.313 |
| Mixed | 0.286 | 0.249 | 0.234 | 0.577 |
| Turns + facts (no summaries) | 0.292 | 0.247 | 0.222 | **0.583** |
| Oracle evidence | 0.444 | 0.288 | 0.342 | 0.698 |

![Memory granularity](../results/figures/memory_granularity.png)

- **Facts pack more evidence into the same space.** A fact is about 15 words against 27 for a turn, so the
  budget holds about 10 facts instead of 5 turns, and they cover more evidence (0.635 vs. 0.586). The gain
  is largest on multi-hop questions (0.250 to 0.312), where the reader needs several pieces at once.
- **Mixing facts with turns is best overall.** Its context holds on average 3.4 facts, 2.2 turns and 0.5 summaries:
  facts bring compact evidence and turns keep the exact wording that single-hop answers copy (single-hop
  F1 0.577 with summaries and 0.583 without, the best of all conditions). The mixed index covers the most
  evidence (0.742) and hurts the fewest answers.
- **Summaries are good for when, bad for what.** They are the best context for temporal questions (0.315,
  above even the oracle turns, 0.288) because a summary states the session date next to the events, but
  they drop the details most questions ask for (single-hop 0.313).
- **Inside the mixed index, summaries add nothing on average.** Taking them out (the ablation row) leaves F1
  unchanged (0.438 vs. 0.434, p = 0.41; no category differs significantly), because the budget rarely
  holds one (0.5 per context). Their value is as a context of their own for "when" questions, so MemRank
  keeps all three unit types: the demo can search summaries alone, and a temporal question is the case
  where that is the better choice.
- **The speaker signal's retrieval gain is real but small for answers** (+0.005, p = 0.21 to 0.22, see above): it mostly moves
  evidence up within the top 5 that the reader already sees.

### Experiment 5: the same rankers and signals on LongMemEval and PerLTQA

`scripts/run_more_datasets.py` runs all eleven rankers of experiment 1 on every LongMemEval-S question
(turns and whole sessions) and every PerLTQA question (memory items), each user searching only their
own memory, and then tests the signal each dataset is built for, with weights chosen by cross-validation
over users (5 folds for LongMemEval, leave one person out for PerLTQA). Nothing is subsampled for
retrieval. TF-IDF and LSA are fit once on 5,000 units sampled with seed 0, because LongMemEval holds
180,653 distinct turn texts. Tables: `results/longmemeval_*.md`, `results/perltqa_*.md`; tests against BM25:
`results/more_significance.md`.

| NDCG@10 (Recall@10) | LoCoMo turns | LongMemEval turns | LongMemEval sessions | PerLTQA items |
|---|---|---|---|---|
| Questions | 1,982 | 470 | 470 | 8,588 |
| Units per user | about 600 | about 493 | about 48 | about 66 |
| BM25 | 0.495 (0.634) | 0.641 (0.794) | 0.908 (0.957) | **0.817** (**0.971**) |
| BM25 + RM3 | 0.500 (0.664) | 0.635 (0.796) | 0.920 (0.969) | 0.817 (0.970) |
| QL Dirichlet | 0.503 (0.633) | 0.668 (0.829) | 0.809 (0.887) | 0.805 (0.946) |
| TF-IDF cosine | 0.419 (0.578) | 0.668 (0.832) | 0.907 (0.957) | 0.585 (0.766) |
| LSA | 0.234 (0.358) | 0.410 (0.587) | 0.840 (0.942) | 0.604 (0.817) |
| Dense (MiniLM) | 0.306 (0.455) | 0.539 (0.734) | 0.830 (0.928) | 0.518 (0.699) |
| Dense (GloVe) | 0.360 (0.495) | 0.537 (0.684) | 0.671 (0.811) | 0.465 (0.641) |
| Hybrid RRF (BM25 + MiniLM) | 0.418 (0.590) | 0.631 (0.829) | 0.905 (0.971) | 0.714 (0.926) |
| **Hybrid linear (BM25 + MiniLM)** | **0.519** (**0.677**) | **0.670** (**0.842**) | **0.923** (**0.980**) | 0.817 (0.967) |

The other two hybrids (BM25 + LSA) are in the per-dataset tables. Versus BM25 (paired permutation test):
the linear hybrid gains +0.029 NDCG@10 and +0.049 Recall@10 on LongMemEval turns (both p = 0.0001) and
+0.015 NDCG@10 on sessions (p = 0.007), and ties BM25 on PerLTQA (−0.0004, p = 0.84).

- **The hybrid is never significantly worse on NDCG@10, but it does not lead everywhere.** On LongMemEval it
  ties TF-IDF, the runner-up there (Recall@10 0.842 vs. 0.832, p = 0.35; NDCG@10 0.670 vs. 0.668,
  p = 0.88; `results/baseline_tests.md`), and on PerLTQA its Recall@10 is 0.004 below BM25 (p = 0.02). It
  gains most where BM25 and the dense model miss different questions.
- **Where the dense half helps depends on how the question is worded.** On LongMemEval preference questions
  ("Can you recommend a show or movie for me to watch tonight?") the question shares few words with the message that states the
  preference, and the hybrid raises turn NDCG@10 from 0.283 (BM25) to 0.433. On PerLTQA relationship
  questions it rises from 0.651 to 0.853. On PerLTQA dialogue and event questions, which copy names and
  nouns from one long item, BM25 is better (0.811 vs. 0.767 on dialogues): MiniLM reads only the first
  256 tokens of a long item.
- **Whole sessions are easy to find, the right message is not.** With about 48 sessions per user the hybrid
  reaches Recall@10 0.980 for answer sessions, but 0.842 for the evidence messages among about 493 turns. Multi-session questions are among the hardest at the turn level (NDCG@10 0.566, after preference questions), as multi-hop
  questions were on LoCoMo.

| Signal (CV weight) | Data | Hybrid NDCG@10 | + signal | diff | p |
|---|---|---|---|---|---|
| Recency (λ = 0.1) | LongMemEval turns | 0.670 | 0.671 | +0.001 | 0.66 |
| Recency (λ = 0.2) | LongMemEval sessions | 0.923 | **0.930** | +0.007 | 0.026 |
| Recency, temporal-reasoning questions | LongMemEval sessions | 0.876 | **0.895** | +0.019 | 0.010 |
| Recency, knowledge-update questions | LongMemEval sessions | 0.969 | 0.969 | −0.000 | 1.0 |
| Speaker / person (β = 0 in every fold) | PerLTQA items | 0.817 | 0.817 | 0 | 1.0 |

- **Recency helps a little when questions are about recent or dated events.** Unlike LoCoMo, LongMemEval
  asks about the latest state and about time, and cross-validation keeps a recency weight on every fold.
  It improves session ranking (MRR 0.921 to 0.935, p = 0.003), mostly on temporal-reasoning questions.
  Knowledge-update questions do not gain because the hybrid already finds their session (0.969).
- **The speaker signal adds nothing on PerLTQA.** Most questions name the person they are about, and BM25
  already matches the name, so cross-validation sets β = 0 everywhere. This matches facts on LoCoMo
  (experiment 3): a speaker signal helps only when the memory text does not name its owner.

**Does the better ranking give better answers here too?** `scripts/run_qa_more.py` gives Flan-T5-large the
same 250-word memory budget from BM25, from the hybrid, or from the labeled evidence (oracle), on all 470
LongMemEval questions and a fixed sample of 500 PerLTQA questions (seed 0; all 8,588 would take about
10 hours on our CPU). Table: `results/qa_more_summary_t5_flan-t5-large.md`.

| Answer F1 | No memory | BM25 | Hybrid | Oracle evidence | Hybrid vs. BM25 |
|---|---|---|---|---|---|
| LongMemEval (470, turns) | 0.154 | 0.351 | **0.374** | 0.458 | +0.024, p = 0.026 |
| PerLTQA (500, items) | 0.107 | 0.350 | **0.354** | 0.382 | +0.005, p = 0.48 |

- **The answer gains follow the ranking gains.** On LongMemEval the hybrid puts more evidence into the
  context (68% vs. 63% of questions) and answers better, most on knowledge-update (0.427 to 0.460) and
  single-session-user questions (0.769 to 0.827). On PerLTQA, where the two rankers tie, the answers tie
  too; only relationship questions, where the hybrid ranks better, gain (0.272 to 0.313).
- **The oracle gap is larger on LongMemEval** (0.084 vs. 0.028 on PerLTQA): with about 493 messages per
  user, the retriever still misses evidence that the reader could use. Multi-session questions stay hard
  even with the evidence (oracle 0.170), and preference questions score low for every context because
  their gold answers are long descriptions that token F1 cannot match.

### Experiment 6: what does each ranker cost?

`scripts/run_efficiency.py --reader` times every ranker on one machine (Intel Xeon @ 2.10GHz, 4 cores,
15.7 GiB RAM, no GPU, one process; [Reproducing](reproduce.md)), building each user's index exactly as experiments 1 and 5 do: all LoCoMo users and answerable
questions, 20 LongMemEval users (seed 0), and all 32 PerLTQA people with up to 50 questions each. Build
time and index size are per user; query time covers scoring and sorting all of the user's memories,
including encoding the question. Full table, all rankers: `results/efficiency.md`.

| Per user | Memories | BM25 build / size / query | MiniLM build | BM25 + MiniLM build / size / query (p95) | Flan-T5 reader, per answer |
|---|---|---|---|---|---|
| LoCoMo turns | 588 | 0.01 s / 0.15 MB / 0.3 ms | 3.5 s | 3.5 s / 1.0 MB / 2.4 ms (3.4) | 1.0 s |
| LongMemEval turns | 489 | 0.05 s / 0.70 MB / 0.8 ms | 10.1 s | 10.1 s / 1.4 MB / 4.6 ms (6.6) | 1.4 s |
| LongMemEval sessions | 47 | 0.04 s / 0.61 MB / 0.2 ms | 0.9 s | 1.0 s / 0.68 MB / 4.0 ms (5.6) | |
| PerLTQA items | 66 | 0.005 s / 0.09 MB / 0.1 ms | 1.3 s | 1.4 s / 0.18 MB / 2.0 ms (2.9) | 1.5 s |

- **Search is cheap; reading is not.** The hybrid answers a query in 2 to 5 ms, hundreds of times less
  than one Flan-T5 answer (1.0 to 1.5 s). Choosing better memory units costs nothing at query time.
- **The dense half costs at build time.** Embedding a user's memory with MiniLM takes 1 to 10 s (LongMemEval
  messages are long), against hundredths of a second for BM25. It is a one-off per user, and a new memory
  is embedded once when it arrives.
- **Indexes stay small.** About 1 MB per user for the hybrid. The TF-IDF rows in `results/efficiency.md` are
  larger (2.7 to 45 MB) only because this implementation stores dense vectors over the whole vocabulary.

### Experiment 7: hyperparameter sensitivity (are the defaults fair?)

Every other table uses standard settings fixed before any run. `scripts/run_sweeps.py` sweeps the lexical
and LSA settings on all 1,982 LoCoMo questions and reports an honest tuned number: leave-one-conversation-out
cross-validation picks the setting on nine users and scores it on the tenth. Every setting:
`results/sweep_*.csv`; summary: `results/hyperparameter_sweeps.md`. The fusion weight α is swept in
`results/retrieval_alpha_sweep.md`.

| Ranker | Default (NDCG@10, R@10) | Setting CV picks | CV NDCG@10 | CV R@10 |
|---|---|---|---|---|
| BM25 | k1 = 1.2, b = 0.75 (0.495, 0.634) | k1 = 0.3, b = 0.1 | 0.516 | 0.656 |
| BM25 + RM3 | 5 docs, 10 terms, weight 0.6 (0.500, 0.664) | 3 docs, 40 terms, weight 0.4 | 0.516 | 0.684 |
| QL Dirichlet | μ = 50 (0.503, 0.633) | μ = 100 | 0.505 | 0.640 |
| LSA | 200 dimensions (0.234, 0.358) | 1,200 dimensions | 0.419 | 0.580 |
| Hybrid linear (BM25 + MiniLM), untuned | α = 0.5 (0.519, 0.677) | | | |

- **Tuning moves the lexical rankers by about 0.02 NDCG@10.** Tuned BM25 and RM3 (0.516) come close to
  the untuned hybrid (0.519) on NDCG@10, and tuned RM3 passes it on Recall@10 (0.684 vs. 0.677). So the
  order among the lexical rankers does not depend on the defaults, but part of the hybrid's lead over
  BM25 in experiment 1 is a defaults gap. The sweep covers LoCoMo only; experiment 5 uses the defaults.
- **Dialogue turns want almost no length normalization.** BM25 is best with small k1 and b: turns are short
  and similar in length, so penalizing longer turns throws away signal. Both best values sit at the edge of
  the grid, so slightly smaller values may be a little better still.
- **LSA is the one ranker the default undersells.** With 200 dimensions it keeps too little of a
  conversation's vocabulary; at 1,200 dimensions NDCG@10 rises from 0.234 to 0.419, still far below BM25.
- **α between 0.3 and 0.6 gives nearly the same hybrid** (NDCG@10 0.511 to 0.520), so α = 0.5 is not a lucky pick.

### Case study

`scripts/case_study.py` picks each case by a fixed rule from the saved results (the shortest question that
fits), so the examples are not hand-picked. Full rankings and answers: `results/case_study.md`.

| Case | Question | What happens |
|---|---|---|
| A. LoCoMo, hybrid vs. BM25 (success) | "Where does James get his ideas from?" | The evidence turn ("books, movies, and even dreams") shares few words with the question. BM25 misses it; the hybrid ranks it first, and the reader's F1 goes from 0 to 1. 18 questions fit this rule. |
| B. LoCoMo, mixed memory vs. turns (success) | "What kind of car does Evan drive?" | Turns put one weak evidence turn fifth and the reader says "A truck". In the mixed index the fact "Evan ... went for a long drive ... in a Prius" ranks first and the reader answers "A Prius". 28 questions fit. |
| C. LoCoMo, speaker signal (failure) | "How is Jon's store doing?" (adversarial) | The answer was said by Gina, not Jon. The speaker signal boosts Jon's 185 turns and pushes Gina's evidence turn out of the top 5. 111 adversarial questions fit. |
| D. LongMemEval, hybrid (failure) | "What is the total number of siblings I have?" | The evidence says "a family with 3 sisters" in one session and a brother in another. Neither ranker gets either message into its top 10; both readers answer "2", the oracle "4". 7 questions fit. |
| E. LongMemEval, hybrid vs. BM25 (success) | "Where did I attend the religious activity last week?" | The answer (Episcopal Church) sits in a message about volunteering at a food bank. Only the hybrid ranks it in the top 5, and only its reader answers correctly. 2 questions fit. |

The failures match the findings: multi-session counting needs every piece of evidence (as multi-hop does on
LoCoMo), and a personal signal hurts when the question names the wrong person.

## Findings

1. **Lexical retrieval is a strong baseline for conversational memory.** Questions reuse the names
   and nouns of the turns they ask about, and turns are short (23 words of text, 27 with the speaker name
   and image caption), so BM25 and QL beat a
   small neural dense retriever on its own.
2. **Feedback helps recall, smoothing helps precision.** RM3 adds 3 points of Recall@10 by pulling in
   co-occurring words; QL Dirichlet puts the first relevant turn highest.
3. **Fusion helps only with a complementary, competitive partner.** BM25 + MiniLM (linear) is the best
   method at default settings in both experiments, but on LoCoMo it only ties BM25 + RM3 once RM3's settings
   are cross-validated (Recall@10 0.677 vs. 0.684, p = 0.27; `results/baseline_tests.md`). On LoCoMo, BM25 + LSA and rank fusion (RRF) with either partner are worse
   than BM25 (on LongMemEval turns, RRF with MiniLM does beat BM25 on Recall@10).
4. **Multi-hop recall is incomplete, not absent.** One evidence turn is usually near the top, but
   all evidence is in the top-10 for only 15.6% (BM25 + RM3) to 17.7% (hybrid) of multi-hop questions.
   Recall@k hides this gap; all-evidence recall exposes it. Diversification, lexical two-hop bridging
   and dense retrieval do not fix it.
5. **Better retrieval gives better answers, but evidence is not enough.** Answer F1 follows evidence
   recall across retrievers, and each additional evidence turn helps multi-evidence questions. Yet the
   reader with oracle evidence still answers temporal questions poorly (F1 0.288), so memory systems need
   reasoning over what is retrieved, not only retrieval.
6. **Image captions are cheap multimodal memory** and help lexical retrieval a little on image questions.
7. **Among good rankers, the unit of memory matters more than the ranker.** Ranking facts or a mixed
   index instead of raw turns raises answer F1 at the same context size (0.384 to 0.407 and 0.434; 0.438
   with the summaries left out of the mixed index, which ties the full mixed index, p = 0.41), more
   than switching between the two best rankers in experiment 2 (+0.020 for the hybrid over BM25 on all
   1,536 questions; on the 500-question reader set of experiment 8 it is not significant for any reader after the Holm correction). A weak
   ranker still costs more (MiniLM alone is 0.097 below the hybrid). Summaries help temporal questions but lose details.
8. **Personal signals need care.** A speaker signal (memories about the person asked about) improves
   ranking on answerable questions, but hurts when a question names the wrong person, as LoCoMo's
   adversarial questions do; over all questions, adversarial ones included, its gain is +0.0001 NDCG@10
   on turns (p = 0.96) and +0.0047 on the mixed index (p = 0.0011). Recency does not help when questions cover the whole history.
9. **The ranking results mostly hold on two more datasets.** BM25 + MiniLM ties TF-IDF on LongMemEval and is
   slightly below BM25 in Recall@10 on PerLTQA (0.004, p = 0.02). The dense half matters when a question is worded differently from the
   memory it needs (LongMemEval preferences, PerLTQA relationships); BM25 alone is enough when questions
   copy the memory's names and nouns (PerLTQA dialogues and events).
10. **Whether a personal signal helps depends on what the questions ask and what the text already says.**
    Recency helps LongMemEval sessions a little (NDCG@10 0.923 to 0.930), and the gain comes from
    temporal-reasoning questions (+0.019, p = 0.010), not knowledge-update ones (−0.0003, p = 1.0); it does
    not help LoCoMo; the speaker signal helps
    LoCoMo turns, which do not name their subject, and adds nothing on PerLTQA, whose items do.
11. **Better memory costs little at query time.** The BM25 + MiniLM hybrid searches a user's memory in
    2 to 5 ms on a 4-core CPU, while one reader answer takes about a second; its real cost is a
    one-off embedding of each memory (1 to 10 s per user).
12. **The answer results hold for all five readers we tested.** Flan-T5-large, Llama-3.2-1B, Llama-3.2-3B,
    Llama-3-8B and Qwen2.5-7B order the memory conditions the same way on F1, exact match and the LLM judge
    (no memory, then either kind of turns, then the mixed index, then gold evidence). The mixed index beats the
    hybrid's turns on judged accuracy for all five after a Holm correction over all 60 tests, on F1 for three
    (Flan-T5-large, Llama-3.2-1B, Qwen2.5-7B) and on exact match for none; the hybrid's retrieval gain over
    BM25 is not significant on answers for any reader after the correction. A small judge is usable when it is checked: on 100
    held-out answers of the CPU readers it agrees with blind labels on 90, against 84 for F1 ≥ 0.5 and 83
    for exact match (not significantly different on 100 answers). The 7-8B readers' answers were not audited.
