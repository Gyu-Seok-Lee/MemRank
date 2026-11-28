"""MemRank demo: ask a question about one user's conversation history and see which memories come back.

  python3 scripts/demo.py --list                                   # users (conversations) and example questions
  python3 scripts/demo.py --conv conv-26 --question "What did Caroline research?"
  python3 scripts/demo.py --conv conv-26 --qid 12                  # a LoCoMo question: shows gold answer and evidence hits
  python3 scripts/demo.py --conv conv-26                           # interactive: type questions, empty line to quit
  python3 scripts/demo.py --web                                    # small web page at http://localhost:8000

Options: --granularity turn|fact|summary|mixed (default mixed), --method bm25|dense|hybrid (default hybrid),
--k 5, --recency 0.1, --speaker 0.3 (signal weights; 0 turns a signal off; --profile is the old name of --speaker),
--answer (Flan-T5 reads the hits; needs torch, see requirements-qa.txt).
Needs only data/locomo10.json; the dense model is used when scripts/download_models.sh has been run.

The other two datasets (after scripts/download_more_data.sh) work the same way on the command line:
  python3 scripts/demo.py --dataset perltqa --list                 # 32 people
  python3 scripts/demo.py --dataset perltqa --conv "Liang Xin" --qid 0
  python3 scripts/demo.py --dataset longmemeval --list             # one chat history per question
  python3 scripts/demo.py --dataset longmemeval --conv <question_id> --qid 0 --granularity session
Granularities: LongMemEval turn|session; PerLTQA item (all memories)|profile|relationship|event|dialogue.
The web page uses LoCoMo.
"""
from __future__ import annotations

import argparse
import html
import sys
import textwrap
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from memrank.memory import load_memories, relevant  # noqa: E402
from memrank.search import GRANULARITIES, GRANULARITIES_BY_DATASET, METHODS, MemorySearcher  # noqa: E402

_searchers: dict[str, MemorySearcher] = {}
_reader = None


def user_id(m) -> str:
    return m.conv.conv_id if hasattr(m, "conv") else m.user


def queries(m):
    return m.conv.queries if hasattr(m, "conv") else m.queries


def searcher(mems, conv_id: str, dataset: str = "locomo") -> MemorySearcher:
    if conv_id not in _searchers:
        m = next((m for m in mems if user_id(m) == conv_id), None)
        if m is None:
            sys.exit(f"unknown user {conv_id}; see --list")
        _searchers[conv_id] = MemorySearcher(m, granularities=GRANULARITIES_BY_DATASET[dataset])
    return _searchers[conv_id]


def read_answer(question: str, hits, dataset: str = "locomo") -> str:
    global _reader
    if _reader is None:
        from memrank.llm import Backend
        _reader = Backend("t5")
    from memrank.llm import MIXED_HEADER, SYSTEM, SYSTEM_PERSONAL
    if dataset == "locomo":
        return _reader.answer(question, [h.unit.render() for h in hits], MIXED_HEADER, SYSTEM)
    return _reader.answer(question, [h.unit.render() for h in hits],
                          "Memories (each line is one memory, with its type and date):", SYSTEM_PERSONAL)


def list_users(mems, dataset: str = "locomo") -> None:
    if dataset != "locomo":
        for m in mems[:15]:
            kinds = {}
            for u in m.units:
                kinds[u.kind] = kinds.get(u.kind, 0) + 1
            print(f"{m.user}: " + ", ".join(f"{v} {k}s" for k, v in kinds.items()) + f", {len(m.queries)} questions")
            for i, q in enumerate(m.queries[:2]):
                print(f"    --qid {i}: {q.question}")
        if len(mems) > 15:
            print(f"... and {len(mems) - 15} more users (any id above works with --conv)")
        return
    for m in mems:
        c = m.conv
        n = {k: len(m.of(k)) for k in ("turn", "fact", "summary")}
        print(f"{c.conv_id}: {m.speakers[0]} and {m.speakers[1]}, {m.n_sessions} sessions, "
              f"{n['turn']} turns, {n['fact']} facts, {n['summary']} summaries")
        for i, q in enumerate(c.queries[:3]):
            print(f"    --qid {i}: {q.question}")


def gold_line(gold) -> str:
    """How the benchmark's answer is shown. LoCoMo category 5 questions are adversarial: the
    conversation does not support them, and the stored answer is the trap a reader should avoid."""
    if getattr(gold, "category", None) == 5:
        return f"Adversarial question (not answerable from the conversation; trap answer: {gold.answer})"
    return f"Gold answer: {gold.answer}"


def show(s: MemorySearcher, question: str, a, gold=None) -> None:
    hits = s.search(question, a.granularity, a.method, a.k, a.recency, a.speaker)
    if not gold:
        rel = set()
    elif hasattr(gold, "evidence"):  # LoCoMo: evidence turns, mapped to facts and summaries
        rel = relevant(s.memory.of(GRANULARITIES[a.granularity]), gold.evidence)
    else:                            # LongMemEval / PerLTQA: labels per granularity
        rel = gold.rel.get("item" if a.dataset == "perltqa" else a.granularity, set())
    print(f"\nQ: {question}")
    if gold:
        ev = gold.evidence if hasattr(gold, "evidence") else sorted(rel)
        print(f"{gold_line(gold)}   evidence: {', '.join(ev) or 'none'}")
    print(f"{a.granularity} memory, {a.method}, recency={a.recency}, speaker={a.speaker}"
          + ("" if s.dense_model else "  (dense model not downloaded: hybrid = BM25)"))
    print(f"{'#':>2}  {'score':>5}  {'type':<12}  {'session':<7}  {'date':<30}  memory")
    for h in hits:
        u = h.unit
        mark = " *" if u.uid in rel else ""
        text = textwrap.shorten(u.text, 110, placeholder=" ...")
        print(f"{h.rank:>2}  {h.score:5.2f}  {u.kind:<12}  {str(u.session or '-'):<7}  {u.date[:30]:<30}  {text}{mark}")
    if gold:
        print(f"* = evidence ({sum(h.unit.uid in rel for h in hits)} of {len(hits)})")
    if a.answer:
        try:
            ans = read_answer(question, hits, getattr(a, 'dataset', 'locomo'))
        except ImportError as e:
            sys.exit(f"--answer needs the reader libraries ({e.name or e} is missing). On a CPU machine:\n"
                     "  pip install torch --index-url https://download.pytorch.org/whl/cpu\n"
                     "  pip install -r requirements-qa.txt\n"
                     "  bash scripts/download_flan_t5.sh")
        print(f"Answer (Flan-T5 reading these {len(hits)} memories): {ans}")


PAGE = """<!doctype html><html><head><meta charset="utf-8"><title>MemRank demo</title>
<style>body{{font:15px/1.45 system-ui,sans-serif;margin:24px auto;max-width:1000px;padding:0 16px;color:#222}}
form{{display:flex;flex-wrap:wrap;gap:8px;align-items:center;margin-bottom:16px}}
input[name=q]{{flex:1 1 420px;padding:6px}} select,input{{padding:5px}}
table{{border-collapse:collapse;width:100%}} td,th{{border-bottom:1px solid #ddd;padding:6px;vertical-align:top;text-align:left}}
th{{background:#f3f3f3}} .k{{color:#666;font-size:13px}} .rel{{background:#eef7ee}}</style></head><body>
<h2>MemRank: search one user's conversation memory</h2>
<form>{controls}<button>Search</button></form>{body}</body></html>"""


def web(mems, a) -> None:
    convs = [m.conv.conv_id for m in mems]

    class H(BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802
            p = {k: v[0] for k, v in parse_qs(urlparse(self.path).query).items()}
            conv = p.get("conv", convs[0])
            q = p.get("q", "").strip()
            g = p.get("g", "mixed")
            g = g if g in GRANULARITIES else "mixed"
            meth = p.get("m", "hybrid")
            try:
                rec, prof, k = float(p.get("r", 0)), float(p.get("p", 0)), int(p.get("k", 5))
            except ValueError:
                rec, prof, k = 0.0, 0.0, 5
            opt = lambda name, vals, cur: (f'<select name="{name}">' + "".join(  # noqa: E731
                f'<option{" selected" if v == cur else ""}>{v}</option>' for v in vals) + "</select>")
            controls = (opt("conv", convs, conv) + f'<input name="q" placeholder="Ask about this user" '
                        f'value="{html.escape(q)}">' + opt("g", list(GRANULARITIES), g)
                        + opt("m", list(METHODS), meth)
                        + f'<label class="k">recency <input name="r" size="3" value="{rec}"></label>'
                        + f'<label class="k">speaker <input name="p" size="3" value="{prof}"></label>'
                        + f'<label class="k">k <input name="k" size="2" value="{k}"></label>')
            s = searcher(mems, conv if conv in convs else convs[0])
            m = s.memory
            body = (f'<p class="k">{m.speakers[0]} and {m.speakers[1]}: {m.n_sessions} sessions, '
                    f'{len(m.of("turn"))} turns, {len(m.of("fact"))} facts, {len(m.of("summary"))} summaries. '
                    'Example: ' + html.escape(m.conv.queries[0].question) + "</p>")
            if q:
                gold = next((x for x in m.conv.queries if x.question.strip().lower() == q.lower()), None)
                rel = relevant(m.of(GRANULARITIES[g]), gold.evidence) if gold and gold.evidence else set()
                try:
                    hits = s.search(q, g, meth if meth in METHODS else "hybrid", max(1, min(k, 50)), rec, prof)
                except Exception as e:  # show the problem on the page instead of dropping the connection
                    hits = []
                    body += f'<p class="k">Search failed: {html.escape(str(e))}</p>'
                rows = "".join(
                    f'<tr class="{"rel" if h.unit.uid in rel else ""}"><td>{h.rank}</td><td>{h.score:.2f}</td>'
                    f"<td>{h.unit.kind}</td><td>{h.unit.session}<br><span class=k>{html.escape(h.unit.date)}</span></td>"
                    f"<td>{html.escape(h.unit.text)}</td></tr>" for h in hits)
                body += ("<table><tr><th>#</th><th>score</th><th>type</th><th>session</th><th>memory</th></tr>"
                         + rows + "</table>")
                if gold:
                    body += (f'<p class="k">LoCoMo: {html.escape(gold_line(gold))}. '
                             "Green rows are built from its evidence turns.</p>")
            out = PAGE.format(controls=controls, body=body).encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.end_headers()
            self.wfile.write(out)

        def log_message(self, *args):
            pass

    print(f"MemRank demo on http://localhost:{a.port}  (Ctrl+C to stop)")
    HTTPServer(("127.0.0.1", a.port), H).serve_forever()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default="locomo", choices=list(GRANULARITIES_BY_DATASET))
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--conv", default=None, help="user: a LoCoMo conversation id (default conv-26), "
                    "a LongMemEval question id or a PerLTQA name")
    ap.add_argument("--question")
    ap.add_argument("--qid", type=int, help="0-based index of a benchmark question about this user "
                    "(--list shows the first ones)")
    ap.add_argument("--granularity", default=None,
                    help="LoCoMo turn|fact|summary|mixed (default mixed); LongMemEval turn|session (default "
                         "turn); PerLTQA item|profile|relationship|event|dialogue (default item)")
    ap.add_argument("--method", default="hybrid", choices=list(METHODS))
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--recency", type=float, default=0.0,
                    help="weight of the recency signal (later sessions score higher); no effect on PerLTQA")
    ap.add_argument("--speaker", "--profile", dest="speaker", type=float, default=0.0,
                    help="weight of the speaker signal (memories by or about the person the question names; "
                         "0.3 is the cross-validated weight); no effect on LongMemEval. --profile is the old name")
    ap.add_argument("--answer", action="store_true", help="let Flan-T5 answer from the hits")
    ap.add_argument("--web", action="store_true")
    ap.add_argument("--port", type=int, default=8000)
    a = ap.parse_args()
    if a.k < 1:
        ap.error("--k must be at least 1")
    if a.recency < 0 or a.speaker < 0:
        ap.error("--recency and --speaker must be >= 0")
    if a.qid is not None and a.question:
        ap.error("use --question or --qid, not both")
    grans = GRANULARITIES_BY_DATASET[a.dataset]
    a.granularity = a.granularity or {"locomo": "mixed", "longmemeval": "turn", "perltqa": "item"}[a.dataset]
    if a.granularity not in grans:
        ap.error(f"--granularity for {a.dataset}: one of {', '.join(grans)}")
    if a.dataset == "locomo":
        try:
            mems = load_memories()
        except FileNotFoundError:
            sys.exit("data missing: run `bash scripts/download_data.sh` first")
    else:
        from memrank.corpora import load_longmemeval, load_perltqa
        try:
            mems = load_longmemeval() if a.dataset == "longmemeval" else load_perltqa()
        except FileNotFoundError:
            sys.exit("data missing: run `bash scripts/download_more_data.sh` first")
    if a.list:
        return list_users(mems, a.dataset)
    if a.web:
        if a.dataset != "locomo":
            ap.error("the web page uses LoCoMo; drop --dataset")
        return web(mems, a)
    a.conv = a.conv or user_id(mems[0] if a.dataset != "locomo" else next(m for m in mems if user_id(m) == "conv-26"))
    s = searcher(mems, a.conv, a.dataset)
    if a.method == "dense" and s.dense_model is None:
        sys.exit("--method dense needs MiniLM: run `bash scripts/download_models.sh`, or use --method bm25")
    if a.qid is not None:
        qs = queries(s.memory)
        if not 0 <= a.qid < len(qs):
            sys.exit(f"--qid is 0-based; {a.conv} has {len(qs)} questions, so use 0 to {len(qs) - 1}")
        return show(s, qs[a.qid].question, a, qs[a.qid])
    if a.question:
        return show(s, a.question, a)
    who = (f"{s.memory.speakers[0]} and {s.memory.speakers[1]}" if hasattr(s.memory, "speakers")
           else f"{len(s.memory.units)} memories")
    print(f"{a.conv}: {who}. Ask a question (empty line quits).")
    while True:
        try:
            q = input("> ").strip()
        except EOFError:
            break
        if not q:
            break
        show(s, q, a)


if __name__ == "__main__":
    main()
