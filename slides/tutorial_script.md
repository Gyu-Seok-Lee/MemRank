# MemRank software usage tutorial: script and screen order

Target length about 10.5 minutes: about 900 spoken words plus the time the commands take on screen. The
times below include that waiting (a LongMemEval search alone takes 15 to 20 seconds). Record the screen with a
terminal and a browser side by side; the README on GitHub is the only "slide". Commands are in the order you
type them.

Before recording, once:

```bash
cd cs410-memrank
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
bash scripts/download_data.sh && bash scripts/download_models.sh
bash scripts/download_more_data.sh                      # LongMemEval and PerLTQA, for part 6
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements-qa.txt && bash scripts/download_flan_t5.sh   # only for --answer in part 4
bash run_all.sh                                         # for part 8; do not start it live
```

Make the terminal font large (18 pt or more) and clear the screen before each part.

---

## 1. What MemRank is (0:00 to 0:40)

**Screen:** README on GitHub, top section and the framework figure.

> Hi, I'm Gyuseok Lee. This is MemRank, my CS 410 final project. When you talk to an assistant for
> months, you repeat your preferences, plans and past decisions, and a good assistant should
> remember them. MemRank finds the pieces of one user's past conversations that matter for the
> question they ask right now. It treats memory recall as a ranking problem you can inspect and
> measure. In this video I'll install it, search one user's memory from the command line, from Python
> and in a web page, and reproduce the experiments.

## 2. Install (0:40 to 1:40)

**Screen:** README "Quick start", then the terminal.

```bash
git clone <repo url> && cd cs410-memrank
pip install -r requirements.txt
bash scripts/download_data.sh
bash scripts/download_models.sh
```

> Everything here runs on a CPU, with no GPU and no API key; I ran it on a 4-core Intel Xeon machine.
> The first script downloads LoCoMo, a public benchmark of ten long two-person conversations. The
> second downloads a small sentence-embedding model, MiniLM, and GloVe word vectors for one baseline.
> If you skip it, MemRank still works with BM25 only. A third script, `download_more_data.sh`, fetches
> two more benchmarks, LongMemEval and PerLTQA, which I'll use later.

(While the downloads run, scroll to the Documentation table and open `docs/implementation.md`; point at
`memrank/memory.py`, `memrank/search.py` and `scripts/demo.py`.)

## 3. Users and their memory (1:40 to 2:20)

```bash
python3 scripts/demo.py --list
```

> Each conversation stands for one user's history. For example conv-41 is John and Maria, 32
> sessions over eight months. MemRank stores a history as three kinds of memory units: single
> turns, short facts about each speaker, and one summary per session. The facts and summaries come
> with LoCoMo; its authors wrote them with an LLM. Each unit keeps its session number and date.

## 4. Searching one user's memory (2:20 to 5:00)

```bash
python3 scripts/demo.py --conv conv-41 --qid 40 --granularity turn
```

> Here is a real LoCoMo question: what are the names of John's children? The demo prints the gold
> answer, Kyle and Sara, and stars every memory built from an evidence turn. With turns and the hybrid
> of BM25 and MiniLM, John's turn about Kyle is third. The turn about Sara is not in the top 5: it says
> "my daughter Sara", never "children". That is the multi-hop problem the project measures.

```bash
python3 scripts/demo.py --conv conv-41 --qid 40 --granularity turn --speaker 0.3
```

> The speaker option adds a bonus to memories by the person the question names, here John. With the
> cross-validated weight of 0.3, John's turn about Kyle moves up to second. Recency, a second option,
> favors later sessions. Both are off by default; the Results page shows where they help.

```bash
python3 scripts/demo.py --conv conv-41 --qid 40 --granularity fact
python3 scripts/demo.py --conv conv-41 --qid 40 --granularity mixed --k 10
```

> With facts, the first hit is a clean sentence, "John's one-year-old son is named Kyle". Mixed searches
> all three unit types in one index; the type column says which kind each memory is.

```bash
python3 scripts/demo.py --conv conv-41 --qid 40 --granularity fact --answer
```

> Finally `--answer` hands the retrieved memories to Flan-T5-large, which writes an answer. You can also
> type your own question with `--question`.

## 5. The Python API (5:00 to 5:40)

**Screen:** a Python prompt in the repository folder. Paste the block below (keep it in a scratch file);
do not type it live.

```python
from memrank.memory import load_memories
from memrank.search import MemorySearcher

memory = {m.conv.conv_id: m for m in load_memories()}["conv-41"]
searcher = MemorySearcher(memory)
for hit in searcher.search("What are the names of John's children?", granularity="turn", k=3, speaker=0.3):
    print(hit.rank, round(hit.score, 2), hit.unit.date, hit.unit.text[:60])
```

> The demo is a thin layer over this API. A searcher indexes one user's memory once; `search` takes the
> question, the unit type, the ranking method and the signal weights, and returns ranked hits with their
> score, type, date and text. These are the same three turns the demo showed.

## 6. The other two datasets (5:40 to 7:25)

```bash
python3 scripts/demo.py --dataset longmemeval --conv 32260d93 --qid 0 --granularity turn --method bm25
python3 scripts/demo.py --dataset longmemeval --conv 32260d93 --qid 0 --granularity turn
```

> The same demo works on two more datasets with `--dataset`. In LongMemEval each user has about 48
> chat sessions with an assistant. Here the user asks: can you recommend a show or movie for me to watch
> tonight? The useful memory is an earlier message where they said they are an aspiring stand-up
> comedian. BM25 has none of the evidence in its top 5, because the request shares almost no words with
> that message. The hybrid ranks it second.

(Each LongMemEval search takes 15 to 20 seconds, because MiniLM embeds that user's 524 messages first. Say
so while it runs.)

```bash
python3 scripts/demo.py --dataset perltqa --conv "Liang Xin" --qid 24
```

> PerLTQA stores one person's profile, relationships, events and dialogues. The question is "What is
> Zhang Lin interested in?", and the evidence is the relationship entry "college classmate, likes music
> and photography". The hybrid ranks it third. With BM25 alone it is not in the top 5, because
> "interested in" never appears in it.

## 7. Web page (7:25 to 8:05)

**Screen:** terminal, then the browser at http://localhost:8000.

```bash
python3 scripts/demo.py --web
```

> The same search has a small web page. Pick a user, type a question, and choose the unit type, the
> ranking method and the signal weights. If you paste a LoCoMo question, rows built from its evidence
> turns are green.

(Type "What are the names of John's children?" with conv-41, then switch from turn to fact. Stop the server
with Ctrl+C.)

## 8. Reproducing the experiments (8:05 to 9:20)

**Screen:** the terminal where `run_all.sh` finished before recording, then the `results/` folder.

```bash
python3 -m pytest -q tests
ls results
```

> The twenty-eight unit tests run in a few seconds on tiny synthetic data, and the last ones read every
> number on the slides and in the documentation back from the results files. `bash run_all.sh`, which I
> ran before recording, reproduces the ranking experiments and the figures in 9 to 11 minutes. Every
> table is a Markdown file in `results/`, next to the CSV files behind it. The reader LLMs' answers and
> the judge's verdicts are cached there too, so `QA=t5 READERS=1` re-scores all answer experiments,
> including the two larger readers I ran on a GPU, in seconds on top of that run. `MORE=1` adds the other two datasets and
> takes one and a half to two hours. The Reproducing page lists every option and how long each step took.

## 9. What the results say (9:20 to 10:15)

**Screen:** the README "Main results".

> Three takeaways. First, the kind of memory unit matters more than the ranker. With the same 150 words of
> memory, the mixed index gives the best answers for all five readers I tried: the judge accepts 39 to 50
> percent of their answers, against 30 to 41 percent with turns. With Flan-T5, turns plus facts does as well
> as the full mixed index, so the summaries add nothing. Second, the hybrid ranks as well as a tuned BM25
> with RM3 feedback, and its answer gain over BM25 is small. Third, the personal signals give only small
> gains, and multi-hop questions stay hard: the hybrid's top 10 holds all of their evidence only 18
> percent of the time.

## 10. Wrap up (10:15 to 10:35)

**Screen:** the Limitations page.

> The limitations are on this page: LoCoMo has only ten users, and the facts and summaries come with the
> dataset rather than being extracted by MemRank. The code, results and this video are linked from my
> TextData post. Thanks for watching.
