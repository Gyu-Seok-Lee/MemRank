#!/usr/bin/env bash
# Experiment 8 with the two 7-8B readers on a GPU machine. The Llama-3-8B-Instruct and Qwen2.5-7B-Instruct
# rows of results/readers/summary.md come from one run of these commands on one NVIDIA A100-SXM4-80GB in fp16
# (Python 3.10.12, torch 2.14.1+cu126, transformers 5.20.2): about 6 min for Qwen and 5 min for Llama,
# including the model downloads, and 31 s for the judge. Each model needs about 16 GB of GPU memory in fp16.
#
# What it does: answers the same 500 LoCoMo questions under the same five memory conditions as
# scripts/run_readers.py on CPU, then re-runs the judge, the audit and the summary so the readers appear as
# rows in results/readers/summary.md. Answers already in results/qa_cache_hf_<model>.jsonl are not generated
# again (the script still stops if no CUDA GPU is found); delete a cache to regenerate that reader.
#
# Needs: the outputs of run_retrieval.py and run_memory.py in results/ (shipped in the repository),
# `pip install -r requirements-qa.txt`, a CUDA build of PyTorch, and Hugging Face access to the models
# (Llama 3 is gated: accept its license on huggingface.co and run `huggingface-cli login`).
# Llama-3-8B replaced the planned Llama-3.1-8B because access to 3.1 was still pending; Llama 3 reads 8K
# tokens and the longest prompt is 1,210 tokens.
#
#   bash scripts/run_readers_gpu.sh                 # both models, 500 questions
#   N=0 bash scripts/run_readers_gpu.sh             # all 1,536 questions (not run)
#   MODELS="Qwen/Qwen2.5-7B-Instruct" bash scripts/run_readers_gpu.sh
set -euo pipefail
cd "$(dirname "$0")/.."

N=${N:-500}
MODELS=${MODELS:-"meta-llama/Meta-Llama-3-8B-Instruct Qwen/Qwen2.5-7B-Instruct"}

python3 -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 'no CUDA GPU found')"
for m in $MODELS; do
  echo "== $m"
  python3 scripts/run_readers.py --backend hf --model "$m" --dtype fp16 --n "$N"
done
# The judge (Llama-3.2-3B-Instruct) runs on CPU or GPU; download it first if data/models lacks it.
[ -d data/models/Llama-3.2-3B-Instruct ] || bash scripts/download_readers.sh 3B
python3 scripts/judge_answers.py
python3 scripts/audit_judge.py      # the blind label check covers the CPU readers' answers only
python3 scripts/summarize_readers.py
