# LLM-judge sanity checks

Judge: Llama-3.2-3B-Instruct, P(Yes) > 0.5 counts as correct; 500 questions.

- Gold answer judged against itself: accepted for 100.0% of questions.
- "I don't know" as the prediction: accepted for 0.0% of questions.
- Exact-match answers accepted by the judge: 99.5%.
- Over all 12,500 answers the judge accepts 37.7% and exact match 19.0%; they agree on 81.1%. The judge is meant to accept more than EM (correct answers worded differently); how many of its extra acceptances are right is measured in judge_audit.md.
