# MemRank speaker script

About 1,396 words for the main slides, roughly 9 minutes at 150 words a minute. One section per slide. The same text is in the speaker notes of MemRank_slides.pptx.

## Slide 1: MemRank: Personalized Memory Retrieval for Conversational Assistants (about 20 s)

Hi, I'm Gyuseok Lee, and this is my CS 410 project, MemRank: personalized memory retrieval for conversational assistants. The question is simple. When an assistant looks back over months of chats with one person, does it find the right memories for a new question?

## Slide 2: Background: Long-term memory of each user (about 25 s)

People now talk to the same assistant for months, and mention plans, family and preferences along the way. So assistants keep a long-term memory of each user and pull the right pieces back for each new question. In this project I look at that retrieval step on its own, on datasets where we know which messages hold the answer.

## Slide 3: Motivation: An example (about 30 s)

Here's an example from LoCoMo. John and Maria have talked over 32 sessions. The question is: what are the names of John's children? The answer is in two of John's turns, months apart. A strong ranker puts the Kyle turn at rank 3. The Sara turn says 'daughter', not 'children', and lands at rank 162. The reader only sees the top five, so it answers 'Kyle.' and misses Sara.

## Slide 4: Motivation: Why it is hard (about 30 s)

This one example shows three problems. First, scattered evidence. The answer is split across two turns, months apart, and each turn holds only part of it. Second, different words. Sara's turn says daughter, not children, so it shares almost no words with the question. Third, limited context. A small reader only takes a short context, so anything ranked lower is simply gone. The ranking decides what the reader can know.

## Slide 5: Problem setup: Memory recall as ranking (about 35 s)

So here is the problem. The input is one user's long chat history and a new question. The goal is to rank that user's memories so that the evidence lands in the few memories the reader actually sees, up to a word budget B, and the reader answers correctly. The reader is frozen. I only change what goes into the memory and how it is ranked. On LoCoMo, B is the length of the top five hybrid turns, 152 words on average; on the other two datasets it is 250.

## Slide 6: Method: MemRank (about 35 s)

We build MemRank, a three-stage memory retrieval pipeline, and evaluate it on three datasets with five readers. None of the parts is new on its own; the question is how far they get together under one word budget. Stage one builds a mixed memory: besides the raw turns, each user's index holds short facts and session summaries. Stage two ranks that memory with a hybrid of BM25 and MiniLM, averaged with alpha 0.5. Stage three packs the top memories into a fixed word budget and hands them to a frozen reader.

## Slide 7: MemRank Stage 1: Mixed memory (about 40 s)

Stage one is the mixed memory. One index per user holds three kinds of units: the raw turns, short facts, and one summary per session. The facts and summaries come with LoCoMo. Here is why it helps. Take the question 'What kind of car does Evan drive?' With turns only, 5 turns fill the 188-word budget. The Prius turn comes last, and a turn above it mentions a truck, so the reader says 'A truck.' With mixed memory, the same 188 words hold 8 units, and the fact about Evan's Prius is at the top. Now the answer is 'A Prius.'

## Slide 8: MemRank Stage 2: Hybrid ranking (about 35 s)

Stage two combines two rankers. BM25 is the classic word-matching ranker. MiniLM is a small sentence-embedding model, so it matches meaning. Here's an example from PerLTQA: what role does Wang Yu play in Xia Tong's life? BM25's top pick is about Xia Tong's supervisor, Wang Min. It shares the names and the words 'role' and 'play', but it's the wrong person, and the real evidence is at rank 8. MiniLM sees that 'romantic partner' answers 'what role', and the hybrid puts the evidence first.

## Slide 9: MemRank Stage 3: Budget packing (about 35 s)

Stage three decides what the reader actually sees. We take memories in rank order until the word budget B is used, and cut the last one to fit. B is the same for every system we compare: on LoCoMo it is the length of the top five hybrid turns, 152 words on average, and 250 words on the other two datasets. The reader is frozen, with no training, so any gain comes from the memory and the ranking, not from the reader.

## Slide 10: Experiments: Datasets and metrics (about 45 s)

Three datasets. LoCoMo has 10 long two-person conversations and 1,982 questions with labeled evidence turns. LongMemEval adds 470 questions over user-assistant chats, and PerLTQA 8,588 questions over one person's profile, relationships and events. Because the evidence is labeled, I score both halves. For the ranker, recall at k is the share of the evidence in the top k, and NDCG at ten also rewards putting it near the top. For the reader, token F1 is word overlap with the gold answer: for John's children, the gold is 'Kyle, Sara' and the answer 'Kyle' gets .67. The LLM judge, Llama 3.2 3B, says correct or not, and I checked it against 100 answers I labeled by hand.

## Slide 11: Experiments: Baselines, readers and implementation (about 30 s)

The baselines are standard rankers over the same memory: BM25, BM25 with RM3 query expansion, query likelihood, TF-IDF, MiniLM alone, and rank fusion of BM25 and MiniLM. For answers I compare five systems: no memory, BM25 over turns, the hybrid over turns, which is MemRank without stage one, full MemRank, and the gold evidence as an upper bound. 5 frozen reader models answer from the same contexts. The small ones ran on a CPU, the two larger ones on one GPU.

## Slide 12: Result 1: Retrieval performance comparison (about 20 s)

First, retrieval. On LoCoMo the hybrid lifts recall at ten from .634 to .677, and it also ties BM25 with RM3 tuned by cross-validation, .684. On LongMemEval the hybrid is best, and on PerLTQA it is about the same as BM25. MiniLM alone is below BM25 on all three datasets, so classic IR still matters.

## Slide 13: Result 2: Recall at different cutoffs (about 35 s)

This plot shows how much of the evidence each ranker finds as it returns more memories. The x axis is k, the number of memories returned; the y axis is the share of the evidence in those k. The hybrid is on top from k equals two onward, and the dashed line is k equals five, about what the reader sees. BM25 with RM3 stays close the whole way, while MiniLM alone stays lowest. So the gain holds at every list length, not only at ten.

## Slide 14: Result 3: Answer quality across readers (about 30 s)

Does better retrieval mean better answers? Here are 5 readers on 500 LoCoMo questions. The percent is the share of answers the LLM judge marks correct. With no memory they get 9% to 14% right. Swapping BM25 turns for hybrid turns changes little. Full MemRank, the MemRank column, is the clear step up, and its gain over hybrid turns is significant for all 5 readers. What the reader sees matters more than which ranker fills it.

## Slide 15: Result 4: Does memory help on other datasets? (about 25 s)

Does memory help beyond LoCoMo? Here Flan-T5-large reads at most 250 words of retrieved memory, and the score is token F1. These datasets come without facts or summaries, so the memory is turns on LongMemEval and memory items on PerLTQA. Retrieved memory roughly doubles to triples F1 on both. The hybrid is a bit above BM25 on LongMemEval; on PerLTQA the difference is not significant, p equals .475.

## Slide 16: Result 5: Ablation study (about 30 s)

Ablations remove one part at a time. For ranking, the hybrid's recall at ten is .677. Without MiniLM, that is BM25 alone, it drops to .634; without BM25 it drops much further, to .455; and rank fusion instead of the score average also loses. For answers, full MemRank gets F1 .434. Turns only gives .384, facts only .407, and no memory .102. So both halves of the hybrid matter, and the facts are what make the mixed memory work.

## Slide 17: Result 6: Efficiency (about 15 s)

Finally, cost, on one CPU. BM25 takes 0.29 milliseconds per question and the hybrid 2.40. The reader takes about a second for one answer, so the retrieval cost is negligible next to the reader.

## Slide 18: Conclusion (about 40 s)

To wrap up. The problem: an assistant has a long history with each user and must put the right memories into a small reader context. MemRank does this in three stages: a mixed memory of turns, facts and summaries; a hybrid of BM25 and MiniLM to rank it; and budget packing for a frozen reader. The mixed memory gives the best answers for all 5 readers. The hybrid lifts LoCoMo recall at ten from .634 to .677, and retrieval takes milliseconds. The main limit is multi-hop questions, where all of the evidence is rarely found, so that is the next step. Thanks for listening.

## Slide 19: Thank you (about 10 s)

Thank you. I'm happy to take questions.
