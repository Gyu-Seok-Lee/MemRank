# Implementation and repository layout

Part of the [MemRank README](../README.md). Every number here is checked against `results/` by `python3 scripts/check_numbers.py --readme`.

## Implementation and repository layout

```
memrank/
  data.py          LoCoMo loader, turns, evidence cleaning
  corpora.py       LongMemEval and PerLTQA loaders into the same memory units, recency and person signals
  memory.py        personal memory: turn / fact / summary units, evidence mapping, recency and speaker signals (the speaker signal is `profile` in the code)
  search.py        MemorySearcher: index one user's memory, search by granularity, method and signal weights
  retrievers.py    BM25, BM25+RM3, QL Dirichlet, TF-IDF, LSA, dense (MiniLM ONNX, GloVe, sentence-transformers),
                   RRF and linear fusion
  metrics.py       Recall@k, all-evidence recall@k, NDCG@k, MRR, permutation test, token F1
  llm.py           LLM readers for the QA experiments (t5 / hf / openai / anthropic)
scripts/
  demo.py          command-line and web demo
  download_data.sh, download_models.sh, download_flan_t5.sh, convert_flan_t5.py
  run_retrieval.py (exp. 1), run_qa.py (exp. 2), run_memory.py (exp. 3), run_qa_memory.py (exp. 4),
  download_more_data.sh, run_more_datasets.py, significance_more.py, corpus_stats.py, run_qa_more.py (exp. 5),
  run_efficiency.py (exp. 6), run_sweeps.py (exp. 7), case_study.py, analyze_multihop.py, make_figures.py,
  ablations.py (the ablation table), download_readers.sh, run_readers.py, judge_answers.py, audit_judge.py,
  summarize_readers.py (exp. 8), run_readers_gpu.sh (exp. 8 with the 7-8B readers on a GPU),
  check_numbers.py (every number in the presentation against results/),
  baseline_tests.py (CV-tuned BM25 / RM3 baselines and the extra tests of the main table),
  full_rankings.py (full ranks of every evidence turn, beyond the saved top 20),
  slide_data.py, tsne_minilm.py, slide_numbers.py, slide_tables.py and signal_ci.py (data, numbers, intervals and
  LaTeX tables for the slides)
results/           CSV + Markdown tables, top-20 rankings, QA answers and summaries, figures/, readers/ (exp. 8),
                   tables/ (LaTeX tables and the extra significance tests behind the slides)
slides/            tutorial_script.md (video script), MemRank_slides.pptx and .pdf (19 slides), speaker_script.md,
                   outline.md, memrank_overview.* (method figure), memrank_intro.* (intro figure), figures/ (every
                   figure and table of the talk as SVG, PDF and PNG), numbers.csv (where each number comes from), make_deck/ (code that builds all of them from
                   results/)
tests/             23 unit tests (+5 slide-number checks that need slides/make_deck/): metrics, the permutation test, BM25, RM3, QL, TF-IDF/LSA, RRF and linear
                   fusion, evidence cleaning, memory units, signals, MemorySearcher, the LongMemEval /
                   PerLTQA loaders, the experiment 8 sample, Holm and McNemar code (tiny synthetic data,
                   no download needed), and test_numbers.py (the number checks of [Reproducing](reproduce.md), README included)
docs/              usage, data and methods, results, reproducing, implementation, limitations (this page)
run_all.sh         reproduces everything
requirements.txt   core dependencies; requirements-qa.txt adds the reader LLMs and the judge
```

How a search works (`memrank/search.py`): the user's units of the chosen granularity are turned into
text exactly as in the experiments (LoCoMo: `(date) [fact] ...`; LongMemEval and PerLTQA: the unit
text), indexed once with BM25 and, when a dense or hybrid search needs it, MiniLM; a query is scored by both,
the two score vectors are min-max normalized and averaged (α = 0.5), the signals are added with their
weights, and the top k units are returned with their scores.
