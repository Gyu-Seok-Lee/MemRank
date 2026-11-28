# Task, data and methods

Part of the [MemRank README](../README.md). Every number here is checked against `results/` by `python3 scripts/check_numbers.py --readme`.

## Task and data

| | |
|---|---|
| Dataset | [LoCoMo](https://arxiv.org/abs/2402.17753) (Maharana et al., ACL 2024), public release `locomo10.json`, the main dataset (experiments 1 to 4 and 8). Two more datasets in experiment 5, below |
| License | CC BY-NC 4.0 (non-commercial). The data is downloaded by a script, not redistributed here. |
| Conversations | 10 two-person conversations, 272 sessions, 5,882 turns (369 to 689 turns each) |
| Images | 1,226 turns share a photo; the release includes a BLIP-2 caption for each |
| Queries | 1,986 QA items; 1,982 have at least one valid evidence turn id |
| Relevance | a turn is relevant to a question if it is listed in the question's `evidence` |

**Personal memory corpus.** Each conversation is one user's history and its own corpus: MemRank only
searches the memory of the user who asks. The history is split into memory units at three granularities.

| Memory unit | Units (10 users) | Words per unit | Example (conv-41) | Relevant to a question if |
|---|---|---|---|---|
| Turn | 5,882 | 26.8 | "John: Thanks, Maria! They're doing great. Our one-year-old is so cute, his name is Kyle!" | it is an evidence turn |
| Fact | 2,541 | 14.8 | "John's one-year-old son is named Kyle." | it was extracted from an evidence turn |
| Session summary | 272 | 105.2 | "... John expressed his condolences and updated Maria on his happy family life with wife and kids, particularly mentioning his one-year-old son, Kyle. ..." | its session contains an evidence turn |

A turn is rendered as `Speaker: text [shares image: caption]` (experiments 1 and 2 also prefix the
session date). Facts and summaries ship with LoCoMo: the dataset authors generated them from the
conversation, and every fact lists the turn(s) it came from, which gives fact-level relevance labels
for free. Every unit keeps its owner (the speaker it is about), session number and session date.

**Question categories.** `locomo10.json` stores a numeric category. We name them from the data
itself: category 2 questions are 77% "when..." questions (temporal); category 1 has 3.1 evidence
turns per question on average (multi-hop); category 4 has 1.07 (single-hop); category 3 asks for
inferences ("Would Caroline likely...", open-domain); category 5 has an `adversarial_answer`
and no gold answer (adversarial). Categories 1 to 4 together are the 1,540 questions most papers report on.

**Two more personal-memory datasets (experiment 5).** The proposal named MSC as the second dataset.
MSC has no labels for which past turns a later turn needs, and its download hosts were blocked here
(see Limitations), so it was replaced by two benchmarks that do label the evidence, chosen so each
tests a different kind of personal memory. `memrank/corpora.py` loads both into the same memory units.

| | LongMemEval-S ([Wu et al., ICLR 2025](https://arxiv.org/abs/2410.10813)) | PerLTQA ([Du et al., SIGHAN 2024](https://arxiv.org/abs/2402.16288)), English |
|---|---|---|
| What a "user" is | the chat history behind one question: about 48 user-assistant sessions, 493 turns | one person: profile, relationships, events and dialogues with an assistant |
| Users, questions | 470 (the 30 abstention questions have no evidence and are left out) | 32 people, 8,588 questions (5 point to an empty memory) |
| Memory units | turn (one message, 159 words on average), session (a whole chat) | item (about 66 per person: 13 profile, 9 relationship, 23 event, 21 dialogue) |
| Relevance | turns marked `has_answer`; the question's answer sessions | the memory item each question was written from |
| Question types | temporal reasoning 127, multi-session 121, knowledge update 72, single-session user 64 / assistant 56 / preference 30 | event 4,501, dialogue 2,833, relationship 897, profile 357 |
| Signal tested | recency (knowledge-update questions ask for the latest value) | speaker / person match (81% of questions name a person) |
| License | MIT | CC BY-NC 4.0 |

`scripts/download_more_data.sh` fetches both and checks the LongMemEval file's SHA-256 (see Limitations
on where that copy comes from).

**Data cleaning.** Six evidence strings are malformed (e.g. `"D8:6; D9:17"`, `"D:11:26"`).
We extract every well-formed `D<session>:<turn>` id and drop ids that do not exist.

## Methods

All lexical models share one tokenizer: lowercase, alphanumeric tokens, a small stopword list,
and light suffix stripping (`paintings` → `paint`).

| Method | Description | Course topic |
|---|---|---|
| BM25 | Okapi BM25, k1 = 1.2, b = 0.75, Lucene IDF | Vector space / probabilistic retrieval |
| BM25 + RM3 | Pseudo-relevance feedback: relevance model from top 5 BM25 turns, 10 expansion terms, original-query weight 0.6 | Feedback |
| QL Dirichlet | Query likelihood with Dirichlet prior smoothing, μ = 50 (turns are short) | Language models |
| TF-IDF cosine | Sublinear TF, smoothed IDF, L2-normalized cosine | Vector space model |
| LSA | TF-IDF matrix of all 5,882 turns, truncated SVD to 200 dimensions | Latent semantic analysis |
| Dense (MiniLM) | all-MiniLM-L6-v2 neural bi-encoder (384 dims, mean pooling), cosine similarity | (beyond the course) |
| Dense (GloVe) | Average of GloVe 6B 300d word vectors over non-stopword tokens, cosine similarity | Word embeddings |
| Hybrid RRF | Reciprocal rank fusion of BM25 and a second ranker (LSA or MiniLM), k = 60 | Fusion |
| Hybrid linear | α · second ranker + (1 − α) · BM25 after per-query min-max normalization; α = 0.5 fixed in advance, swept 0 to 1 as an analysis | Fusion |

**Memory units and signals (experiments 3 and 4).** Facts, summaries and mixed memory are ranked with
BM25, MiniLM and the linear hybrid (α = 0.5). The recency and speaker signals are added to the
min-max normalized hybrid score with weights chosen by leave-one-conversation-out cross-validation
(details in experiment 3). Code: `memrank/memory.py`, `memrank/search.py`.

**Which dense models, and why.** The environment that produced these results could not reach
Hugging Face, so the dense models come from other official distributions: all-MiniLM-L6-v2 as the
ONNX export that `chromadb` downloads by default (run with `onnxruntime`; it reproduces the
sentence-transformers documentation example, cosine 0.755 for "A man is eating food." vs.
"A man is eating a piece of bread."), and GloVe from the `gensim-data` GitHub release.
`scripts/download_models.sh` fetches both. bge-small-en-v1.5 and e5-small-v2 are only on Hugging Face;
the code runs them with `--dense bge-small e5-small` on a machine with Hugging Face access and
`pip install sentence-transformers`, but they are **not** in the tables below. MiniLM always uses the
ONNX copy when it is downloaded, so every machine gets the numbers in the tables.

**No training.** Every ranker is unsupervised or pretrained and used as is (zero-shot): nothing is fit
on the benchmark's relevance labels. The only choices made with labels are the signal weights (λ, β),
always by cross-validation over users, and the fusion weight α = 0.5, fixed in advance and only swept
as an analysis. Experiment 7 checks how much the default BM25, RM3, QL and LSA settings leave on the table.

**Metrics.** Recall@{1, 5, 10, 20} (fraction of a question's evidence turns retrieved),
**all-evidence recall@{5, 10, 20}** (1 if the top-k contains every evidence turn of the question,
else 0; equal to recall@k for single-evidence questions and stricter for multi-evidence ones,
where a reader needs all pieces), NDCG@10 with binary relevance, and MRR. Significance: two-sided paired sign-flip permutation test
(10,000 permutations) against BM25.

**Answer quality.** When a reader LLM answers from the retrieved memory, the answer is scored three ways:
token F1 against the gold answer (as in the LoCoMo paper), exact match (EM) after lowercasing and removing
punctuation, articles and "and", and an **LLM judge**: Llama-3.2-3B-Instruct reads the question, the gold answer
and the prediction and says Yes or No; the answer counts as correct when P(Yes) > 0.5 in one forward pass
(`scripts/judge_answers.py`; the prompt gives four short examples and says that an answer claiming the
information is not known is wrong). F1 and EM punish correct answers worded differently ("in May 2023" for
"May 2023" gets F1 0.8 and EM 0); the judge accepts them. The judge is small, runs locally, and is also one of the readers,
so it can favor its own wording. We checked it against 100 randomly drawn answers that we labeled without
seeing its decisions, drawn after the judge was frozen (`results/readers/judge_audit_heldout.csv`; experiment 8
gives the agreement), and
`results/readers/judge_checks.md` reports how often it accepts the gold answer and "I don't know". Papers use
GPT-4-class judges, which we could not run here.

**Readers.** Flan-T5-large (780M parameters, encoder-decoder) is the reader of experiments 2, 4 and 5.
Experiment 8 adds two decoder-only chat models of another family, Llama-3.2-1B-Instruct and
Llama-3.2-3B-Instruct, on the same questions, prompts and word budgets. All three run on the CPU with
greedy decoding (at most 32 new tokens), so every answer is reproducible.

### Related work and scope

Two studies are closest. The LoCoMo paper (Maharana et al., 2024) compares dialog turns, observations
(the facts MemRank uses) and session summaries as retrieval units for question answering, with a DRAGON
retriever and gpt-3.5-turbo as reader, and finds that observations work particularly well. LongMemEval
(Wu et al., 2025) studies how to design a chat assistant's memory: turns (rounds) beat whole sessions as
the stored values, replacing them with extracted facts or summaries loses information, and adding extracted
facts to the index keys ("key expansion") raises both recall and answer accuracy;
it uses a 1.5B dense retriever with GPT-4o and Llama 3.1 readers and a GPT-4o judge. SeCom (Pan et al.,
2025) compares turn-, session- and summary-level memory on LoCoMo and Long-MT-Bench+ and proposes
topic segments, built with GPT-4 and compressed with LLMLingua-2.

MemRank does not propose a new memory model. Its main finding (facts and turns in one index beat either
alone) is close to LongMemEval's key expansion, while the LoCoMo paper found observations alone worked best
with its retriever and reader. What it adds is a transparent, fully reproducible
comparison of the course's ranking models and their fusion on each user's own memory, measured both by
evidence metrics and by answer quality, on three benchmarks and with five open readers, with an equal
word budget across memory types and two personal signals (recency, speaker) tuned by
cross-validation over users. The mixed index of experiment 4 is close in spirit to LongMemEval's key
expansion, but ranks facts and turns as separate units in one index instead of attaching facts to turns.
