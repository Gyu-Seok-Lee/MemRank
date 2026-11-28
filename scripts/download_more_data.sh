#!/usr/bin/env bash
# Download the two extra personal-memory datasets used in experiment 5.
#
# LongMemEval (Wu et al., ICLR 2025), the "S" setting: 500 questions, each with its own chat history of
#   about 50 user-assistant sessions. Official copy: huggingface.co/datasets/xiaowu0162/longmemeval.
#   Hugging Face and Google Drive were unreachable where this project was built, so by default this
#   script takes the same file from an npm package that redistributes it (@db0-ai/benchmark 0.3.0,
#   280 MB download). The script checks the SHA-256 below and stops if that copy does not match.
#   If you can reach Hugging Face, set LONGMEMEVAL_URL to the official longmemeval_s.json instead
#   (the cleaned 2025 release has the same questions; numbers may differ slightly).
# PerLTQA (Du et al., SIGHAN 2024), English version: 32 people with profile, relationship, event
#   and dialogue memories and 8,593 questions labeled with the memory they come from.
#   Official GitHub repository (CC BY-NC 4.0).
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p data
LME_SHA=d6f21ea9d60a0d56
if [ ! -s data/longmemeval_s.json ]; then
  if [ -n "${LONGMEMEVAL_URL:-}" ]; then
    curl -fsSL "$LONGMEMEVAL_URL" -o data/longmemeval_s.json
  else
    tmp=$(mktemp -d)
    curl -fsSL https://registry.npmjs.org/@db0-ai/benchmark/-/benchmark-0.3.0.tgz -o "$tmp/pkg.tgz"
    tar xzf "$tmp/pkg.tgz" -C "$tmp" package/data/longmemeval/longmemeval_s.json
    mv "$tmp/package/data/longmemeval/longmemeval_s.json" data/longmemeval_s.json
    rm -rf "$tmp"
  fi
fi
PL=https://raw.githubusercontent.com/Elvin-Yiming-Du/PerLTQA/main/Dataset/en
[ -s data/perltqa_en.json ] || curl -fsSL "$PL/perltqa_en.json" -o data/perltqa_en.json
[ -s data/perltmem_en.json ] || curl -fsSL "$PL/perltmem_en.json" -o data/perltmem_en.json
python3 - "$LME_SHA" "${LONGMEMEVAL_URL:-}" <<'PY'
import hashlib, json, sys
for f in ("data/longmemeval_s.json", "data/perltqa_en.json", "data/perltmem_en.json"):
    b = open(f, "rb").read()
    print(f"{f}: {len(json.loads(b))} records, sha256 {hashlib.sha256(b).hexdigest()[:16]}")
h = hashlib.sha256(open("data/longmemeval_s.json", "rb").read()).hexdigest()[:16]
if h != sys.argv[1]:
    msg = f"longmemeval_s.json sha256 {h} differs from the copy used for the README ({sys.argv[1]})"
    if not sys.argv[2]:  # the default npm copy must match exactly
        sys.exit(f"error: {msg}; delete data/longmemeval_s.json and run this script again")
    print(f"note: {msg} (LONGMEMEVAL_URL was set, so numbers may differ slightly)")
PY
