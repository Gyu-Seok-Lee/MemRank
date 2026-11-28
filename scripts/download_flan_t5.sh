#!/usr/bin/env bash
# Flan-T5-large (Chung et al., 2022; Apache-2.0) from Google's official T5X checkpoint bucket,
# converted to a transformers folder in data/models/flan-t5-large. Use this when Hugging Face
# is unreachable; with Hugging Face access, --backend t5 loads google/flan-t5-large directly.
# Downloads about 2.9 GB (model weights only, no optimizer state).
set -euo pipefail
cd "$(dirname "$0")/.."
OUT=data/models/flan-t5-large
[ -s "$OUT/model.safetensors" ] && { echo "$OUT exists"; exit 0; }
CK=data/models/t5x/flan_t5_large/checkpoint_1164000
python3 - "$CK" <<'PY'
import json, os, sys, urllib.parse, urllib.request, concurrent.futures as cf
ck = sys.argv[1]
prefix = "pretrained_models/t5x/flan_t5_large/checkpoint_1164000/"
api = "https://storage.googleapis.com/storage/v1/b/t5-data/o?fields=items(name,size),nextPageToken&maxResults=1000&prefix=" + prefix
items, tok = [], None
while True:
    d = json.load(urllib.request.urlopen(api + (f"&pageToken={tok}" if tok else "")))
    items += [i for i in d.get("items", []) if "/target." in i["name"]]
    tok = d.get("nextPageToken")
    if not tok: break
def get(i):
    dst = os.path.join(ck, i["name"][len(prefix):])
    if os.path.exists(dst) and os.path.getsize(dst) == int(i["size"]): return
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    urllib.request.urlretrieve("https://storage.googleapis.com/t5-data/" + urllib.parse.quote(i["name"]), dst)
with cf.ThreadPoolExecutor(16) as ex: list(ex.map(get, items))
print(f"downloaded {len(items)} files")
PY
curl -fsSL https://storage.googleapis.com/t5-data/vocabs/cc_all.32000.100extra/sentencepiece.model -o data/models/t5x/spiece.model
python3 scripts/convert_flan_t5.py "$CK" data/models/t5x/spiece.model "$OUT" large
rm -rf data/models/t5x
