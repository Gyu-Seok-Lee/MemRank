# Reproducing the experiments

Part of the [MemRank README](../README.md). Every number here is checked against `results/` by `python3 scripts/check_numbers.py --readme`.

## Reproducing the experiments

After the quick start ([Usage](usage.md)):

```bash
bash run_all.sh        # unit tests, experiments 1 and 3, multi-hop analysis, figures (9 to 11 min on 4 CPU cores)
QA=t5 bash run_all.sh  # also experiments 2 and 4 from the cached Flan-T5 answers (no PyTorch, no download)
MORE=1 bash run_all.sh # also experiments 5 to 7 and the case study (LongMemEval and PerLTQA, 1.5 to 2 h;
                       #   their answers and reader timings need QA=t5 MORE=1)
QA=t5 MORE=1 bash run_all.sh   # everything except experiment 8
READERS=1 bash run_all.sh      # also experiment 8: all five readers and the LLM judge, from the cached answers
python3 scripts/check_numbers.py --readme   # checks every number in the slides, figures, scripts and docs (below)
```

`results/qa_cache_t5_flan-t5-large.jsonl` holds every Flan-T5 answer behind the README numbers
(16,896 answers: 1,536 questions × 11 conditions), so `QA=t5` only re-scores them, in seconds, without PyTorch or the model.
To regenerate the answers from scratch, install CPU PyTorch and `requirements-qa.txt` (see [Usage](usage.md)) and
delete that file first; `run_all.sh` then downloads Flan-T5-large (2.9 GB), and on a 4-core CPU the generation takes
about 5.5 hours (about 1.2 s per answer).

Experiment 8 is cached the same way, for all five readers. `results/qa_cache_hf_*.jsonl` holds the 2,500 answers
of each Hugging Face reader (the Llama-3.2 readers, Llama-3-8B-Instruct and Qwen2.5-7B-Instruct) and
`results/readers/judge_cache_Llama-3.2-3B-Instruct_v2.jsonl` every judgment, so `READERS=1` rebuilds every row of
experiment 8 on a CPU, the two rows that were generated on a GPU included, without downloading a reader. Only
regenerating answers from scratch needs the models. For the two 7-8B readers that means a CUDA GPU (they ran on
one NVIDIA A100 80 GB in fp16) and the models from Hugging Face; Llama 3 is gated, so accept Meta's license on its
model page and run `huggingface-cli login` first. Delete their two cache files, then:

```bash
MODELS="meta-llama/Meta-Llama-3-8B-Instruct Qwen/Qwen2.5-7B-Instruct" bash scripts/run_readers_gpu.sh
```

Individual steps. Steps marked **slow** take that long only when their answers are not cached; with the
shipped caches they finish in seconds.

```bash
bash scripts/download_data.sh                         # data/locomo10.json
bash scripts/download_models.sh                       # MiniLM (ONNX) and GloVe -> data/models/
bash scripts/download_flan_t5.sh                      # Flan-T5-large -> data/models/flan-t5-large
python3 scripts/run_retrieval.py                      # experiment 1 -> results/retrieval_*.md|csv
python3 scripts/run_retrieval.py --dense bge-small    # other dense models (needs Hugging Face access)
python3 scripts/run_memory.py                         # experiment 3 -> results/memory_*.md|csv
python3 scripts/analyze_multihop.py                   # multi-hop diagnostics and slate/bridging tests
python3 scripts/make_figures.py                       # results/figures/*.png
python3 scripts/run_qa.py --backend t5 --methods "BM25" "BM25 + RM3" "Dense (minilm)" "Hybrid linear a=0.5 (BM25 + minilm)"
                                                      #   experiment 2; slow: with experiment 4, about 5.5 h of Flan-T5 answers
python3 scripts/run_qa_memory.py --backend t5         # experiment 4 (needs run_qa.py and run_memory.py first)
python3 scripts/ablations.py                          # the ablation table -> results/ablations.md
bash scripts/download_readers.sh                      # Llama-3.2-1B/3B-Instruct (8.9 GB) -> data/models/
python3 scripts/run_readers.py --backend t5           # experiment 8, one reader at a time (500 questions)
python3 scripts/run_readers.py --backend hf --model data/models/Llama-3.2-1B-Instruct --dtype bf16   # slow: about 1 s per answer
python3 scripts/run_readers.py --backend hf --model data/models/Llama-3.2-3B-Instruct --dtype bf16   # slow: about 1.5 h
python3 scripts/judge_answers.py                      # LLM judge over every reader's answers (slow: about 1 h for 5,846 judgments on CPU)
python3 scripts/audit_judge.py                        # judge, EM and F1 against blind labels (held-out and dev sets)
python3 scripts/summarize_readers.py                  # experiment 8 tables -> results/readers/summary.md
MODELS="meta-llama/Meta-Llama-3-8B-Instruct Qwen/Qwen2.5-7B-Instruct" bash scripts/run_readers_gpu.sh
                                                      #   the two 7-8B readers, then judge, audit, summary (needs a CUDA GPU)
python3 scripts/run_qa.py --backend openai --model gpt-4o-mini   # needs OPENAI_API_KEY
bash scripts/download_more_data.sh                    # LongMemEval-S (277 MB) and PerLTQA (20 MB) -> data/
python3 scripts/run_more_datasets.py                  # experiment 5 -> results/longmemeval_*, results/perltqa_* (slow: 1.5 to 2 h)
python3 scripts/significance_more.py                  # experiment 5 tests -> results/more_significance.md
python3 scripts/corpus_stats.py                       # memory units per user -> results/more_corpus_stats.csv
python3 scripts/run_qa_more.py --backend t5           # experiment 5 answers (PerLTQA sample of 500, all LongMemEval)
python3 scripts/run_efficiency.py --reader            # experiment 6 -> results/efficiency.md (run alone, nothing else on the CPU)
python3 scripts/run_sweeps.py                         # experiment 7 -> results/hyperparameter_sweeps.md
python3 scripts/case_study.py                         # case study -> results/case_study.md
python3 -m pytest -q tests                            # unit tests (28, about 5 s, most of it the README number check)
python3 scripts/check_numbers.py                      # every number on the slides, in the figures and in the script vs. results/
python3 scripts/baseline_tests.py                     # CV-tuned BM25 / RM3 baselines and extra tests -> results/baseline_tests.md
```

The numbers that only the slides quote come from six more scripts. `SLIDES=1 bash run_all.sh` runs them in this
order; the times are from one run on this machine:

```bash
python3 scripts/full_rankings.py    # full rank of every evidence turn, not only the top 20 (200 s)
python3 scripts/slide_data.py       # Recall@k curves, multi-evidence ranks (14 s)
python3 scripts/tsne_minilm.py      # t-SNE map of one user's memory in the MiniLM space (19 s)
python3 scripts/slide_numbers.py    # the remaining quoted numbers and example texts (3 s)
python3 scripts/slide_tables.py     # LaTeX (booktabs) tables and paired tests -> results/tables/*.tex (27 s)
python3 scripts/signal_ci.py        # 95% bootstrap intervals for the personal-signal tests (3 s)
```

The slide sources in `slides/make_deck/` (and `slides/numbers.csv`) are not included in this repository, so the
number checks below are skipped here. The slides and every figure are built from `results/` by the code in `slides/make_deck/` (about a minute;
commands in `slides/make_deck/README.md`).

### Checking the numbers

Every number on the slides, in their speaker notes, in the speaker script and in every figure is listed in
`slides/numbers.csv` with the results file, row and column it was read from and how it was rounded. The deck
builder writes this list while it builds, and `python3 scripts/check_numbers.py` checks it twice: it reads every
listed value again from its file and compares it with what is shown, and it scans all slide, note, script and
figure text for numbers that are not in the list. A changed result or a number typed in by hand fails the check,
and `tests/test_numbers.py` runs these checks, the README one included, under `pytest`. Constants of the method and the layout (k = 5,
α = 0.5, the 10,000 permutations, step numbers) are listed with the source `design`. `--readme` adds a looser
check of this README: each number in its text and tables must occur in some file under `results/`. That shows a
number was computed, not that it is quoted from the right row. None of these checks needs the answer caches.

Every script uses fixed seeds, and the shipped results reproduce exactly on this machine. On another CPU or
with other library versions (a different `tokenizers` release, for example), two memories with exactly the
same score can come out in the other order. That can change the last digit of a few metrics and a permutation
p-value in its fourth decimal. Rerunning a
script overwrites its files in `results/`, so run `check_numbers.py` after the rerun to see which quoted
numbers moved.

### Hardware, and how long each stage took

Everything except the two 7-8B readers of experiment 8 ran on one cloud machine with no GPU:

| Part | What it was |
|---|---|
| CPU | Intel Xeon Processor @ 2.10GHz, 4 cores (1 thread per core), 260 MiB L3; AVX-512 with bf16 and AMX |
| Memory | 15.7 GiB RAM |
| GPU | none |
| Software | Linux 6.18, Python 3.13, PyTorch 2.15 (CUDA build, run without a GPU), transformers 5.24, onnxruntime 1.29 |

The two 7-8B readers (Llama-3-8B-Instruct and Qwen2.5-7B-Instruct) and the judge's passes over their answers ran
once on a second machine, on one NVIDIA A100-SXM4-80GB in fp16, with Python 3.10.12, PyTorch 2.14.1 (CUDA 12.6)
and transformers 5.20.2. These are older than the lower bounds in `requirements-qa.txt`, which come from the CPU
machine; both sets of versions produced the shipped results.

How the models ran on the CPU: MiniLM through onnxruntime (no PyTorch needed); Flan-T5-large in fp32 with
PyTorch; the Llama-3.2 readers and the judge in bfloat16 with PyTorch, which this CPU computes with its AMX
units; the 3B judge process uses about 8 GB of RAM. One question is answered at a time with greedy decoding;
the judge scores 8 answers per forward pass.

Times without a note come from one `QA=t5 READERS=1 bash run_all.sh` run in a fresh copy of the finished
repository (576 s in total; cached answers, so the LLM steps only re-score and no reader model is downloaded); the generation times come from the runs that produced the cached answers.

| Stage | Work | Time on this machine |
|---|---|---|
| Unit tests | 28 tests (`pytest`, including start-up) | about 4 s, most of it the number checks below (timed separately from the run below) |
| Experiment 1 (`run_retrieval.py`) | every ranker on 1,982 LoCoMo questions, including MiniLM embeddings of 5,882 turns | 161 s |
| Experiment 3 (`run_memory.py`) | five memory indexes, two signals, cross-validated weights | 359 s |
| Multi-hop analysis, ablation table, figures | | 30 s |
| Experiments 2 and 4 from the cached answers (`QA=t5`) | re-scoring 16,896 Flan-T5 answers | 14 s |
| Experiments 2 and 4, generating the answers | 16,896 Flan-T5-large answers at 1.0 to 1.6 s each | about 5.5 h (the last condition: 1,536 answers in 2,495 s) |
| Experiment 5 rankings (`MORE=1`) | mostly MiniLM embeddings for 470 LongMemEval users | 1.5 to 2 h (not re-timed; MiniLM alone is about 1.3 h at 10 s per user, experiment 6) |
| Experiment 8, Llama-3.2-1B-Instruct | 2,500 answers | about 1.0 s per answer (1,809 answers in 1,860 s) |
| Experiment 8, Llama-3.2-3B-Instruct | 2,500 answers | 5,332 s (2.1 s per answer) |
| Experiment 8, LLM judge | 5,846 judgments, 8 per forward pass | 3,708 s (0.63 s per judgment) |
| Experiment 8, Qwen2.5-7B-Instruct (A100 GPU) | 2,500 answers | about 361 s, including the model download |
| Experiment 8, Llama-3-8B-Instruct (A100 GPU) | 2,500 answers | 310 s, including the model download |
| Experiment 8, LLM judge on the 7-8B answers (A100 GPU) | 2,547 judgments | 31 s |
| Experiment 8 from the cached answers and judgments (`READERS=1`) | re-scoring, audit and tables | 6 s (timed with three readers) |
| One memory search (for comparison) | hybrid, one LoCoMo user | 2.4 ms (experiment 6) |

**Why some steps take hours on a CPU.** Retrieval is not the slow part: the hybrid searches a user's memory in
2 to 5 ms (experiment 6). The hours go to the reader LLMs, which write one answer per question and
memory condition, about a second each on 4 CPU cores. Experiments 2 and 4 alone are 16,896 Flan-T5 answers
(1,536 questions × 11 conditions), experiment 5 adds 3,880 more, and experiment 8 adds 5,000 Llama-3.2 answers on the CPU
(500 questions × 5 conditions × 2 readers) plus the judge's passes over every reader's answers. Every answer is cached in `results/`, so
`run_all.sh` re-scores the saved answers in seconds instead of regenerating them. On a GPU the same generation
is much faster: `scripts/run_readers_gpu.sh` produced the 5,000 answers of the two 7-8B readers in about 11
minutes on one A100 (table above).
