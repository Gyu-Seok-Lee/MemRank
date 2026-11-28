# MemRank: Personalized Memory Retrieval for Conversational Assistants

CS 410 Text Information Systems (UIUC, Fall 2026) final project · Gyuseok Lee

**Links.** Proposal and progress report: [TextData post](https://textdata.org/submissions/6acae3b6a8567d79c2f71174) ·
Code: [github.com/Gyu-Seok-Lee/MemRank](https://github.com/Gyu-Seok-Lee/MemRank) · Tutorial video: [youtu.be/XacBVk6NX9Y](https://youtu.be/XacBVk6NX9Y)

People who talk to an AI assistant for weeks keep repeating their preferences, plans and past decisions.
**MemRank** finds the pieces of one user's past conversations that matter for the current question. It treats
memory recall as a ranking problem that can be inspected and measured with standard IR metrics: each user's
history becomes turns, facts and session summaries in one index, BM25 and a MiniLM dense retriever rank them,
optional speaker and recency signals can be added, and the top memories fill a fixed word budget for a reader LLM.

![MemRank: a mixed memory of turns, facts and summaries in one index per user, hybrid BM25 + MiniLM ranking, and budget packing for a frozen reader LLM](slides/memrank_overview.png)

## Quick start

Python 3.10+ on a CPU; no GPU and no API key.

```bash
pip install -r requirements.txt
bash scripts/download_data.sh                                    # LoCoMo -> data/locomo10.json (2.8 MB)
bash scripts/download_models.sh                                  # MiniLM + GloVe, about 0.5 GB (optional)
python3 scripts/demo.py --conv conv-41 --qid 40 --speaker 0.3    # rank one user's memories for a benchmark question
```

Without `download_models.sh` the demo still runs, and the hybrid falls back to BM25.
`python3 scripts/demo.py --web` opens the same search at http://localhost:8000, and `--list` shows the users.
The demo options, the other two datasets and the Python API (`MemorySearcher`) are in [docs/usage.md](docs/usage.md).

**Test and reproduce.**

```bash
python3 -m pytest -q tests                  # 28 unit tests, a few seconds, no download needed
bash run_all.sh                             # experiments 1 and 3, ablations, figures (9 to 11 min on 4 CPU cores)
python3 scripts/check_numbers.py --readme   # every number in the slides, figures, scripts and docs against results/
```

Answers from the reader LLMs are cached in `results/`, so `QA=t5 READERS=1 bash run_all.sh` rebuilds every answer
table as well, which adds only seconds to `run_all.sh` and needs no PyTorch. All options, the hardware and the time per stage are in [docs/reproduce.md](docs/reproduce.md).

## Main results

- **The unit of memory matters more than the ranker.** At the same budget of about 150 words, a mixed index of
  turns, facts and summaries beats the hybrid's top-5 turns for all five readers on 500 LoCoMo questions: the LLM
  judge accepts 38.6% to 49.8% of the answers, against 30% to 41% with turns and 9% to 14% with no memory
  (Holm correction over 60 tests: significant on the judge for all five readers, on F1 for three). With
  Flan-T5-large on all 1,536 answerable questions, F1 is 0.102 with no memory, 0.384 with turns and 0.434 mixed;
  turns + facts (0.438) ties the mixed index (p = 0.41), so the summaries add nothing; gold evidence reaches 0.544.
- **The hybrid ranks as well as a tuned classic baseline.** BM25 + MiniLM reaches Recall@10 0.677 on LoCoMo (BM25
  0.634, p < 0.001) and ties BM25 + RM3 with cross-validated settings (0.684, p = 0.27). Its answer gain over BM25
  is small: +0.020 F1 on the 1,536 questions (p = 0.0016), not significant on the 500-question reader set. It
  ties TF-IDF on LongMemEval and is 0.004 below BM25 in Recall@10 on PerLTQA (p = 0.02).
- **Personal signals give small gains.** On turns, the speaker signal raises NDCG@10 from 0.514 to 0.543 on
  answerable questions (p < 0.001) but changes nothing over all questions (+0.0001, p = 0.96). On the mixed index it
  gives a small gain over all questions (+0.0047, p = 0.0011). Recency does not help on LoCoMo.
- **Multi-hop questions are the hard case.** For only 17.7% of the 282 multi-hop questions does the hybrid's top 10
  hold all of their evidence (top 5: 12% of the 277 that have two or more evidence turns; the other 5 have one).

## Documentation

| Page | What is in it |
|---|---|
| [Usage](docs/usage.md) | installation, the demo and its options, the other datasets, the Python API |
| [Task, data and methods](docs/data_and_methods.md) | LoCoMo, LongMemEval and PerLTQA, memory units, rankers, signals, related work |
| [Results and findings](docs/results.md) | experiments 1 to 8, the ablation table, the case study, findings |
| [Reproducing the experiments](docs/reproduce.md) | `run_all.sh`, every script, the number checks, hardware and time per stage |
| [Implementation](docs/implementation.md) | repository layout and how a search works |
| [Limitations](docs/limitations.md) | what the results do and do not show |
| `slides/` | the talk (`MemRank_slides.pptx` and `.pdf`), speaker and tutorial scripts, every figure |


## Proposal and progress report checklist

Every item of the proposal and of the progress report posted on TextData, and where it is in this repository.

| Planned | Status | Where |
|---|---|---|
| Split each user's history into memory units: turns, session summaries, extracted facts | Done; facts and summaries are the ones LoCoMo supplies, not extracted by MemRank | `memrank/memory.py`; experiment 3 |
| Map LoCoMo's evidence annotations to the memory units (the challenge named in the progress report) | Done: a fact is relevant if built from an evidence turn, a summary if its session holds one; malformed evidence ids are cleaned | [Data](docs/data_and_methods.md#task-and-data), `memrank/data.py`, `memrank/memory.py`, tests |
| Data preprocessing | Done for all three datasets | `memrank/data.py`, `memrank/corpora.py` |
| BM25, dense and hybrid retrieval, compared | Done, plus RM3, query likelihood, TF-IDF, LSA, GloVe and RRF | experiments 1 and 5 |
| Recency weighting and a user-profile signal (the speaker signal), with ablations | Done, with weights by cross-validation and significance tests | experiments 3 and 5 |
| Ablations over granularity and each signal | Done, for ranking and for answers at the same context size, collected in one table | "Ablations at a glance" ([Results](docs/results.md#results)), experiments 3 and 4 |
| Metrics NDCG@K, MRR, Recall@K | Done, plus all-evidence recall@K and answer F1, EM and LLM-judge accuracy | every results table |
| Datasets LoCoMo and MSC | LoCoMo done; MSC replaced by LongMemEval and PerLTQA (MSC has no evidence labels and was not downloadable here) | [Data](docs/data_and_methods.md#task-and-data), experiment 5, [Limitations](docs/limitations.md) |
| Simple interface that shows the retrieved memories | Done: command-line and web demo with unit type, score, session and date | `scripts/demo.py`, [Usage](docs/usage.md) |
| Demo, documentation and presentation video | Done: demo, documentation and [presentation video](https://youtu.be/XacBVk6NX9Y) | `slides/tutorial_script.md` |
| Beyond the plan | Efficiency (experiment 6), hyperparameter sensitivity (experiment 7), case study, answer-quality test with five readers and an LLM judge (experiment 8), hardware and time per stage | [Results](docs/results.md#results) and [Reproducing](docs/reproduce.md) |

## References

- Maharana et al. Evaluating Very Long-Term Conversational Memory of LLM Agents. ACL 2024.
- Chhikara et al. Mem0: Building Production-Ready AI Agents with Scalable Long-Term Memory. arXiv:2504.19413, 2025.
- Wu et al. LongMemEval: Benchmarking Chat Assistants on Long-Term Interactive Memory. ICLR 2025.
- Pan et al. SeCom: On Memory Construction and Retrieval for Personalized Conversational Agents. ICLR 2025.
- Du et al. PerLTQA: A Personal Long-Term Memory Dataset for Memory Classification, Retrieval, and Fusion in Question Answering. SIGHAN 2024.
- Xu, Szlam and Weston. Beyond Goldfish Memory: Long-Term Open-Domain Conversation. ACL 2022 (MSC).
- Robertson and Zaragoza. The Probabilistic Relevance Framework: BM25 and Beyond. 2009.
- Lavrenko and Croft. Relevance-Based Language Models. SIGIR 2001.
- Zhai and Lafferty. A Study of Smoothing Methods for Language Models Applied to Ad Hoc Information Retrieval. SIGIR 2001.
- Deerwester et al. Indexing by Latent Semantic Analysis. JASIS 1990.
- Carbonell and Goldstein. The Use of MMR, Diversity-Based Reranking for Reordering Documents and Producing Summaries. SIGIR 1998.
- Reimers and Gurevych. Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks. EMNLP 2019.
- Wang et al. MiniLM: Deep Self-Attention Distillation for Task-Agnostic Compression of Pre-Trained Transformers. NeurIPS 2020.
- Pennington, Socher and Manning. GloVe: Global Vectors for Word Representation. EMNLP 2014.
- Chung et al. Scaling Instruction-Finetuned Language Models. arXiv:2210.11416, 2022 (Flan-T5).
- Grattafiori et al. The Llama 3 Herd of Models. arXiv:2407.21783, 2024 (Llama 3 and Llama 3.2 readers, judge).
- Qwen Team (Yang et al.). Qwen2.5 Technical Report. arXiv:2412.15115, 2024.
- Cormack, Clarke and Büttcher. Reciprocal Rank Fusion Outperforms Condorcet and Individual Rank Learning Methods. SIGIR 2009.

Code: MIT license. Data (downloaded by script, not redistributed): LoCoMo, CC BY-NC 4.0; LongMemEval, MIT;
PerLTQA, CC BY-NC 4.0; each © its authors. Models (downloaded by script, not redistributed): Flan-T5-large,
Apache 2.0; Llama-3.2-1B/3B-Instruct, Llama 3.2 Community License (its license and use policy are downloaded
next to the weights); Meta-Llama-3-8B-Instruct, Meta Llama 3 Community License; Qwen2.5-7B-Instruct, Apache 2.0
(the answers of all readers are shipped in `results/`, not the weights); all-MiniLM-L6-v2, Apache 2.0. Icons in the figures: Fluent Emoji Flat by Microsoft, MIT License
(`slides/make_deck/icons/LICENSE-fluentui-emoji.txt`).
