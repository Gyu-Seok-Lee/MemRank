#!/usr/bin/env bash
# Extra readers for experiment 8 (does the answer quality depend on the LLM?):
#   Llama-3.2-1B-Instruct (2.5 GB) and Llama-3.2-3B-Instruct (6.4 GB), bf16 safetensors.
# Taken from Google's public Vertex AI Model Garden bucket, because Hugging Face was unreachable
# where this project was built. Both are under the Llama 3.2 Community License (LICENSE.txt and
# USE_POLICY.md are downloaded next to the weights). With Hugging Face access you can instead pass
# --model meta-llama/Llama-3.2-1B-Instruct to scripts/run_readers.py.
#   bash scripts/download_readers.sh          # both
#   bash scripts/download_readers.sh 1B       # one
set -euo pipefail
cd "$(dirname "$0")/.."
BASE=https://storage.googleapis.com/vertex-model-garden-public-us/llama3.2
for size in "${@:-1B 3B}"; do
  for s in $size; do
    name=Llama-3.2-$s-Instruct
    out=data/models/$name
    mkdir -p "$out"
    files=$(curl -fsSL "https://storage.googleapis.com/storage/v1/b/vertex-model-garden-public-us/o?prefix=llama3.2/$name/&fields=items(name)" \
            | python3 -c "import json,sys; print(' '.join(i['name'].split('/')[-1] for i in json.load(sys.stdin)['items']))")
    for f in $files; do
      [ -s "$out/$f" ] || curl -fsSL "$BASE/$name/$f" -o "$out/$f"
    done
    echo "$out: $(du -sh "$out" | cut -f1)"
  done
done
