#!/usr/bin/env bash
# Download LoCoMo (Maharana et al., ACL 2024). License: CC BY-NC 4.0 (non-commercial).
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p data
URL=https://raw.githubusercontent.com/snap-research/locomo/main/data/locomo10.json
if [ ! -s data/locomo10.json ]; then
  curl -fsSL "$URL" -o data/locomo10.json
fi
python3 - <<'PY'
import hashlib, json
b = open("data/locomo10.json", "rb").read()
d = json.loads(b)
print(f"data/locomo10.json: {len(d)} conversations, {sum(len(x['qa']) for x in d)} QA, sha256 {hashlib.sha256(b).hexdigest()[:16]}")
PY
