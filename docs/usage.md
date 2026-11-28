# Using MemRank: installation, the demo and the Python API

Part of the [MemRank README](../README.md). Every number here is checked against `results/` by `python3 scripts/check_numbers.py --readme`.

## Installation

Requires Python 3.10+. Everything in the quick start runs on a CPU; no GPU and no API key are needed. Every
number in the README and these pages was produced on one cloud machine with an Intel Xeon Processor @ 2.10GHz (4 cores),
15.7 GiB of RAM and no GPU, except the answers of the two 7-8B readers of experiment 8, which were generated once
on one NVIDIA A100 GPU and ship as caches ([Reproducing](reproduce.md) lists the hardware and how long each step took).

```bash
git clone <this repo> && cd cs410-memrank
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
bash scripts/download_data.sh       # LoCoMo -> data/locomo10.json (2.8 MB)
bash scripts/download_models.sh     # MiniLM (ONNX, 88 MB) and GloVe (377 MB) -> data/models/  (optional for the demo)
python3 scripts/demo.py --list      # the ten users and some example questions
bash scripts/download_more_data.sh  # optional: LongMemEval-S (277 MB) and PerLTQA (20 MB) -> data/
```

Only the answer experiments and `demo.py --answer` need PyTorch. A CPU-only build is enough and much smaller:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements-qa.txt
```

The scripts run from the repository folder as they are. To import `memrank` from your own code
elsewhere, also run `pip install -e .` (the package is described in `pyproject.toml`).

## Using the demo

`scripts/demo.py` searches one user's memory. Each LoCoMo conversation stands for one user's history.

```bash
python3 scripts/demo.py --conv conv-41 --question "What does Maria do to volunteer?"   # any question
python3 scripts/demo.py --conv conv-41 --qid 40 --granularity fact                     # a LoCoMo question
python3 scripts/demo.py --conv conv-41                                                 # interactive mode
python3 scripts/demo.py --web                                                          # http://localhost:8000
```

With `--qid`, the demo also prints the gold answer and marks (`*`) every memory built from an
annotated evidence turn, so you can see what the ranker got right:

```

Q: What are the names of John's children?
Gold answer: Kyle, Sara   evidence: D8:4, D22:7
fact memory, hybrid, recency=0.0, speaker=0.0
 #  score  type          session  date                            memory
 1   1.00  fact          8        6:03 pm on 6 March, 2023        John's one-year-old son is named Kyle. *
 2   1.00  fact          16       1:24 pm on 25 May, 2023         John shared a picture of his family at the beach with Maria.
 3   0.98  fact          2        6:10 pm on 22 December, 2022    John's family serves as a source of strength and motivation for him.
 4   0.97  fact          24       3:34 pm on 17 July, 2023        John is part of an organization where he works with passionate people and considers them like a family.
 5   0.95  fact          8        6:03 pm on 6 March, 2023        John had a picnic with his wife and kids recently.
* = evidence (1 of 5)
```

Kyle is found; the memory about his daughter Sara never uses the word "children" and is missed. This is
the multi-hop problem studied in [Results](results.md#results).

The speaker signal moves memories by or about the person the question names. On the same question with turns,
`--speaker 0.3` lifts John's turn about Kyle from third to second, because the second-ranked turn without the
signal is Maria's (with the MiniLM download; without it the hybrid falls back to BM25 and the ranks differ):

```bash
python3 scripts/demo.py --conv conv-41 --qid 40 --granularity turn               # Kyle's turn is 3rd
python3 scripts/demo.py --conv conv-41 --qid 40 --granularity turn --speaker 0.3 # and 2nd with the signal
```

| Option | Values (default first) | Meaning |
|---|---|---|
| `--conv` | conv-26, conv-30, ... (see `--list`) | which user's memory to search |
| `--question` / `--qid` | text / index | free question, or a benchmark question by 0-based index, shown with its gold answer and evidence (LoCoMo's adversarial questions are labeled as such) |
| `--granularity` | mixed, turn, fact, summary | memory unit type; `mixed` searches all three in one index |
| `--method` | hybrid, bm25, dense | ranking model; without the MiniLM download, `hybrid` falls back to BM25 |
| `--recency` | 0 (off) | weight of the recency signal, e.g. 0.1 (no effect on PerLTQA, whose memories have no session order) |
| `--speaker` | 0 (off) | weight of the speaker signal; 0.3 is the cross-validated weight for turns (no effect on LongMemEval, which has one user and no named people). `--profile` is the old name and still works |
| `--k` | 5 | number of memories shown |
| `--answer` | off | Flan-T5-large answers from the retrieved memories (first install CPU PyTorch and `requirements-qa.txt`, see Installation above, then `bash scripts/download_flan_t5.sh`) |
| `--web`, `--port` | off, 8000 | the same search as a small web page (standard library only); evidence rows are green |
| `--dataset` | locomo, longmemeval, perltqa | which benchmark's users to search (the web page uses LoCoMo) |

The other two datasets work the same way once `scripts/download_more_data.sh` has run. A LongMemEval
user is the chat history behind one question (granularity `turn` or `session`); a PerLTQA user is one
person and their profile, relationship, event and dialogue memories (granularity `item`, or one kind):

```bash
python3 scripts/demo.py --dataset perltqa --list
python3 scripts/demo.py --dataset perltqa --conv "Liang Xin" --qid 24         # "What is Zhang Lin interested in?"
python3 scripts/demo.py --dataset longmemeval --list
python3 scripts/demo.py --dataset longmemeval --conv 32260d93 --qid 0 --granularity turn   # a preference question
```

In the last example the user asks "Can you recommend a show or movie for me to watch tonight?". The
memory that matters is an earlier message saying they are an aspiring stand-up comedian: the hybrid ranks
it second (behind another "can you recommend" request), while `--method bm25` has no evidence in its top 5.
In the PerLTQA example the evidence is the relationship entry "College classmate, likes music and
photography": third with the hybrid, not in the BM25 top 5. These are the same rankings as in the
experiment tables, because the demo indexes the same text the experiments do. A LongMemEval search takes 15 to 20
seconds on our 4-core CPU, because it loads the dataset and MiniLM embeds that user's 524
messages; `--method bm25` takes about 5.

The search is also a small Python API:

```python
from memrank.memory import load_memories
from memrank.search import MemorySearcher

memory = {m.conv.conv_id: m for m in load_memories()}["conv-41"]
for hit in MemorySearcher(memory).search("Where did John go on vacation?", granularity="mixed", k=3, speaker=0.3):
    print(hit.rank, round(hit.score, 2), hit.unit.kind, hit.unit.date, hit.unit.text)
```
