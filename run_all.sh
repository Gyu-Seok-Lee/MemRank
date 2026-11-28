#!/usr/bin/env bash
# Reproduce every number in README.md and docs/.
#   bash run_all.sh            # experiments 1 and 3 (retrieval over turns, facts, summaries), multi-hop analysis, figures
#   QA=t5 bash run_all.sh      # + experiments 2 and 4 with Flan-T5-large on CPU, all 1,536 questions (re-scores the cached answers
#                              #   without PyTorch or a download; only a missing answer needs requirements-qa.txt and the model)
#   QA=hf bash run_all.sh      # + experiment 2 with Qwen2.5-1.5B-Instruct from Hugging Face (300-question sample)
#   QA=openai bash run_all.sh  # + experiment 2 with gpt-4o-mini (needs OPENAI_API_KEY)
#   MORE=1 bash run_all.sh     # + experiment 5 (LongMemEval and PerLTQA), 6 (cost; its reader row needs QA=t5), 7 (sweeps)
#                              #   and the case study (1.5 to 2 h on 4 CPU cores, most of it encoding LongMemEval
#                              #   with MiniLM; with QA=t5 also the answers on the new datasets, about 1.2 h more)
#   READERS=1 bash run_all.sh  # + experiment 8: Flan-T5, Llama-3.2-1B/3B-Instruct readers and the Llama-3.2-3B judge on CPU
#                              #   (PyTorch and requirements-qa.txt only for a missing answer or judgment); the Llama-3-8B
#                              #   and Qwen2.5-7B rows are rebuilt from cache
#                              #   (all answers and judgments are cached in results/, so this only re-scores in seconds
#                              #   and downloads nothing; with an empty cache it downloads 8.9 GB and takes about
#                              #   2.2 h of generation and 1 h of judging on 4 CPU cores). Larger readers on a GPU:
#                              #   scripts/run_readers_gpu.sh
#   SLIDES=1 bash run_all.sh   # + the scripts behind numbers that only the slides quote (about 4.5 min)
# Every step prints its wall-clock time as "[time] ... s".
set -euo pipefail
cd "$(dirname "$0")"
step() { local t=$SECONDS; "$@"; echo "[time] $* : $((SECONDS - t)) s"; }
QA_METHODS=("BM25" "BM25 + RM3" "Dense (minilm)" "Hybrid linear a=0.5 (BM25 + minilm)")
step bash scripts/download_data.sh
step bash scripts/download_models.sh     # MiniLM (ONNX) and GloVe, about 0.5 GB
step python3 -m pytest -q tests
step python3 scripts/run_retrieval.py
step python3 scripts/run_memory.py       # experiment 3: turns / facts / summaries, recency and speaker signals
step python3 scripts/analyze_multihop.py
step python3 scripts/ablations.py        # one ablation table from the saved per-question results
step python3 scripts/baseline_tests.py   # CV-tuned BM25 / RM3 baselines and the extra tests of the main table
step python3 scripts/make_figures.py
case "${QA:-none}" in
  t5)        # Flan-T5 is downloaded only when an answer is missing from results/qa_cache_t5_flan-t5-large.jsonl.
             { python3 scripts/run_qa.py --backend t5 --methods "${QA_METHODS[@]}" --check >/dev/null \
               && python3 scripts/run_qa_memory.py --backend t5 --check >/dev/null; } || [ -d data/models/flan-t5-large ] \
               || step bash scripts/download_flan_t5.sh
             step python3 scripts/run_qa.py --backend t5 --methods "${QA_METHODS[@]}"
             step python3 scripts/run_qa_memory.py --backend t5 ;;   # experiment 4: granularity for QA
  hf)        step python3 scripts/run_qa.py --backend hf --n "${QA_N:-300}" --methods "${QA_METHODS[@]}" ;;
  openai)    step python3 scripts/run_qa.py --backend openai --methods "${QA_METHODS[@]}" ;;
  anthropic) step python3 scripts/run_qa.py --backend anthropic --methods "${QA_METHODS[@]}" ;;
  none)      echo "Skipping QA experiment (set QA=t5|hf|openai|anthropic to run it)." ;;
esac
if [ "${MORE:-0}" = 1 ]; then
  step bash scripts/download_more_data.sh                  # LongMemEval-S and PerLTQA -> data/
  step python3 scripts/corpus_stats.py                     # memory units per user (slide 12, docs)
  step python3 scripts/run_more_datasets.py                # experiment 5: same rankers and signals on both datasets
  step python3 scripts/significance_more.py                # experiment 5: tests against BM25
  [ "${QA:-none}" = t5 ] && step python3 scripts/run_qa_more.py --backend t5
  step python3 scripts/run_efficiency.py $([ "${QA:-none}" = t5 ] && echo --reader)   # experiment 6
  step python3 scripts/run_sweeps.py                       # experiment 7
  step python3 scripts/case_study.py
fi
if [ "${READERS:-0}" = 1 ]; then                      # experiment 8
  # Models are downloaded only when an answer or judgment is missing from the caches in results/.
  python3 scripts/run_readers.py --backend t5 --check >/dev/null || [ -d data/models/flan-t5-large ] \
    || step bash scripts/download_flan_t5.sh
  python3 scripts/run_readers.py --backend hf --model data/models/Llama-3.2-1B-Instruct --check >/dev/null \
    || step bash scripts/download_readers.sh 1B
  { python3 scripts/run_readers.py --backend hf --model data/models/Llama-3.2-3B-Instruct --check >/dev/null \
    && python3 scripts/judge_answers.py --check >/dev/null; } || step bash scripts/download_readers.sh 3B
  step python3 scripts/run_readers.py --backend t5
  step python3 scripts/run_readers.py --backend hf --model data/models/Llama-3.2-1B-Instruct --dtype bf16
  step python3 scripts/run_readers.py --backend hf --model data/models/Llama-3.2-3B-Instruct --dtype bf16
  # The two 7-8B readers ran once on a GPU (scripts/run_readers_gpu.sh); here their answers are only rebuilt
  # from the caches in results/, so no GPU and no download is needed. A model whose cache is incomplete is skipped.
  for m in meta-llama/Meta-Llama-3-8B-Instruct Qwen/Qwen2.5-7B-Instruct; do
    if python3 scripts/run_readers.py --backend hf --model "$m" --check >/dev/null; then
      step python3 scripts/run_readers.py --backend hf --model "$m" --dtype fp16
    else
      echo "skipping $m: its answers are not all cached (generate them on a GPU with scripts/run_readers_gpu.sh)"
    fi
  done
  step python3 scripts/judge_answers.py
  step python3 scripts/audit_judge.py
  step python3 scripts/summarize_readers.py
fi
if [ "${SLIDES:-0}" = 1 ]; then                       # numbers that only the slides quote (docs/reproduce.md)
  step python3 scripts/full_rankings.py
  step python3 scripts/slide_data.py
  step python3 scripts/tsne_minilm.py
  step python3 scripts/slide_numbers.py
  step python3 scripts/slide_tables.py
  step python3 scripts/signal_ci.py                    # 95% bootstrap intervals for slide 17
fi
[ "${QA:-none}" != none ] && python3 scripts/make_figures.py   # adds qa_f1.png and the QA panel of memory_granularity.png
exit 0
