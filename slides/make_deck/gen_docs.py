"""Write slides/outline.md and slides/speaker_script.md from the deck's JSON.

The JSON is written by build_sprint.py next to the deck: one entry per slide with n, title, section and notes.
The speaker script is the notes, word for word, so every number in it is traced in slides/numbers.csv
under "slide N notes". The outline says what each slide shows and names its figure; it holds no result
numbers of its own, so nothing in it needs tracing.

Usage: python3 gen_docs.py OUT/MemRank_slides.pptx.json SLIDES_DIR
"""
import json
import sys

S = json.load(open(sys.argv[1]))
outdir = sys.argv[2]
WPM = 150  # a relaxed speaking pace

TITLE = {1: "MemRank: Personalized Memory Retrieval for Conversational Assistants"}

# What each slide shows, by slide title (one line each, no result numbers; those are on the slide and in the script).
SHOWS = {
    "Title": "Title, course and author.",
    "Background: Long-term memory of each user": "Why assistants keep a long-term memory of each user, with a LoCoMo memory figure.",
    "Motivation: An example": "The running LoCoMo example (John's children): the hybrid's ranked list; Sara's turn is far down, so the reader misses her.",
    "Motivation: Why it is hard": "Three cards: scattered evidence, different words, limited context.",
    "Problem setup: Memory recall as ranking": "The problem and goal: given one user's history and a question, rank the memories so the evidence is in the reader's budget B and the answer is right; the reader is fixed.",
    "Method: MemRank": "We build MemRank, a three-stage memory retrieval pipeline (mixed memory, hybrid ranking, budget packing), and evaluate it on 3 datasets with 5 readers.",
    "MemRank Stage 1: Mixed memory": "What mixed memory is (turn, fact, summary, each with an Evan example), then turns only versus mixed memory at the same budget (LoCoMo, the car question).",
    "MemRank Stage 2: Hybrid ranking": "BM25 and MiniLM explained in one line each; a PerLTQA relationship question where BM25's top pick is about the wrong person and the hybrid puts the evidence first.",
    "MemRank Stage 3: Budget packing": "Memories in rank order until the word budget B is used; the same B for every system; a frozen reader.",
    "Experiments: Datasets and metrics": "The three datasets, then ranker metrics (Recall@k, NDCG@10) and reader metrics (token F1 with the Kyle example, LLM judge).",
    "Experiments: Baselines, readers and implementation": "Baseline rankers, the systems compared on answers, the five reader LLMs, and implementation details.",
    "Result 1: Retrieval performance comparison": "Retrieval table for the default rankers on all three datasets.",
    "Result 2: Recall at different cutoffs": "Recall@k on LoCoMo at each cutoff k, with what each axis means.",
    "Result 3: Answer quality across readers": "Five readers on the LoCoMo reader set: no memory, BM25 turns, hybrid turns, MemRank, gold evidence.",
    "Result 4: Does memory help on other datasets?": "Flan-T5-large token F1 on LongMemEval and PerLTQA.",
    "Result 5: Ablation study": "One table: ranking without each half of the hybrid, and answers with turns only, facts only or no memory.",
    "Result 6: Efficiency": "Milliseconds per question for BM25, MiniLM and the hybrid on one CPU, and the reader for reference.",
    "Conclusion": "The problem, what MemRank is, three findings with one number each, and multi-hop questions as the limitation.",
    "Thank you": "Closing slide.",
}
assert all(x["title"] in SHOWS for x in S), [x["title"] for x in S if x["title"] not in SHOWS]

main = [x for x in S if x["section"] not in ("Appendix",)]
words = sum(len(x["notes"].split()) for x in main)
mins = round(words / WPM)
n_main = sum(1 for x in main if x["section"] != "Thank you")


def secs(notes):
    return max(10, round(len(notes.split()) / WPM * 60 / 5) * 5)


o = ["# MemRank presentation outline", "",
     "Title: **MemRank: Personalized Memory Retrieval for Conversational Assistants** (the proposal title).",
     "Deck: `slides/MemRank_slides.pptx` (and `.pdf`). Script to read while recording: `slides/speaker_script.md` "
     "(the same text is in the speaker notes).",
     "Figures: `slides/figures/` holds every figure and table as SVG, PDF and PNG.",
     "Numbers: every number on a slide, in the notes and in a figure is listed in `slides/numbers.csv` with the "
     "results file and row it comes from; `python3 scripts/check_numbers.py` re-reads every source and fails on "
     "any mismatch.",
     "This deck is the project presentation. The required course video is the usage tutorial in "
     "`slides/tutorial_script.md`.", ""]
prev = None
for x in S:
    if x["section"] != prev:
        o += ["", f"**{x['section']}**"]
        prev = x["section"]
    o.append(f"{x['n']}. **{TITLE.get(x['n'], x['title'])}.** {SHOWS[x['title']]}")
open(f"{outdir}/outline.md", "w").write("\n".join(o) + "\n")

sp = ["# MemRank speaker script", "",
      f"About {words:,} words for the main slides, roughly {mins} minutes at {WPM} words a minute. "
      "One section per slide. The same text is in the speaker notes of "
      "MemRank_slides.pptx.", ""]
for x in S:
    if x["section"] == "Appendix":
        continue
    sp += [f"## Slide {x['n']}: {TITLE.get(x['n'], x['title'])} (about {secs(x['notes'])} s)", "", x["notes"], ""]
open(f"{outdir}/speaker_script.md", "w").write("\n".join(sp))
print(words, "words,", mins, "min,", n_main, "main slides")
