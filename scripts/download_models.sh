#!/usr/bin/env bash
# Local copies of the two dense models in the README tables (about 465 MB in total). MemRank always
# uses this MiniLM copy when it exists, so every machine reproduces the tables; bge-small and e5-small
# (not in the tables) need Hugging Face and sentence-transformers.
#   - all-MiniLM-L6-v2 as ONNX: the copy chromadb downloads by default (Apache-2.0).
#   - GloVe 6B 300d (Pennington et al., 2014; PDDL): gensim-data GitHub release.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p data/models/minilm-onnx
if [ ! -s data/models/minilm-onnx/onnx/model.onnx ]; then
  curl -fsSL https://chroma-onnx-models.s3.amazonaws.com/all-MiniLM-L6-v2/onnx.tar.gz -o data/models/minilm-onnx/onnx.tar.gz
  tar -xzf data/models/minilm-onnx/onnx.tar.gz -C data/models/minilm-onnx && rm data/models/minilm-onnx/onnx.tar.gz
fi
if [ ! -s data/models/glove-wiki-gigaword-300.gz ]; then
  curl -fsSL https://github.com/RaRe-Technologies/gensim-data/releases/download/glove-wiki-gigaword-300/glove-wiki-gigaword-300.gz \
    -o data/models/glove-wiki-gigaword-300.gz
fi
ls -la data/models data/models/minilm-onnx/onnx | sed 's/^/  /'
