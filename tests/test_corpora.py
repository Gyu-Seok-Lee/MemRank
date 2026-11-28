"""Loaders for LongMemEval and PerLTQA, on tiny files with the real field names."""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from memrank.corpora import load_longmemeval, load_perltqa, person_signal, session_recency  # noqa: E402

LME = [
    {"question_id": "q1", "question_type": "knowledge-update", "question": "Where do I work now?",
     "answer": "Acme", "question_date": "2023/06/01 (Thu) 10:00",
     "haystack_session_ids": ["s_new", "s_old"],
     "haystack_dates": ["2023/05/20 (Sat) 09:00", "2023/01/02 (Mon) 08:30"],
     "haystack_sessions": [
         [{"role": "user", "content": "I just started at Acme.", "has_answer": True},
          {"role": "assistant", "content": "Congratulations!"}],
         [{"role": "user", "content": "I work at Initech."}, {"role": "assistant", "content": "Nice."}]],
     "answer_session_ids": ["s_new"]},
    {"question_id": "q2_abs", "question_type": "single-session-user", "question": "?", "answer": "",
     "question_date": "", "haystack_session_ids": [], "haystack_dates": [], "haystack_sessions": [],
     "answer_session_ids": []},
]

MEM = [{"profile": {"Protagonist": "Ann Lee", "Occupation": "nurse"},
        "social_relationship": {"R1": {"Supporting Characters": "Bo Chen", "Relationship": "friend",
                                       "Description": "Old school friend."}},
        "events": {"R1_E1": {"content": "Ann and Bo hiked Mt. Tam.", "Creation Time": "2020-04-01"}},
        "dialogues": {"R1_E1#D1": {"contents": {"2020-04-02": ["AI: How was it?", ["Ann: Great&#39;s"]]}},
                      "R1_E1#D2": {"contents": {}}}}]
QA = [{"Ann Lee": {
    "profile": [{"Question": "What is Ann's job?", "Answer": "nurse", "Reference Memory": "Occupation"}],
    "social_relationship": [{"R1": [{"Question": "Who is Bo Chen to Ann?", "Answer": "friend",
                                      "Reference Memory": "R1"}]}],
    "events": [{"R1_E1": [{"Question": "Where did Ann and Bo hike?", "Answer": "Mt. Tam",
                           "Reference Memory": "['R1_E1', 'R1']"}]}],
    "dialogues": []}}]


def test_longmemeval(tmp_path):
    p = tmp_path / "lme.json"
    p.write_text(json.dumps(LME))
    [c] = load_longmemeval(p)                     # the abstention question is dropped
    q = c.queries[0]
    assert q.rel == {"session": {"s_new"}, "turn": {"s_new#0"}}
    turns, sessions = c.of("turn"), c.of("session")
    assert len(turns) == 4 and len(sessions) == 2
    assert turns[0].text == "user: I just started at Acme."
    # sessions are numbered by date, so the later session is 2 even though it is listed first
    assert {u.uid: u.session for u in sessions} == {"s_new": 2, "s_old": 1}
    assert sessions[0].sources == frozenset({"s_new#0", "s_new#1"})
    assert np.allclose(session_recency(sessions, c.n_sessions), [1.0, 0.5])


def test_perltqa(tmp_path):
    (tmp_path / "qa.json").write_text(json.dumps(QA))
    (tmp_path / "mem.json").write_text(json.dumps(MEM))
    [c] = load_perltqa(tmp_path / "qa.json", tmp_path / "mem.json")
    kinds = {u.uid: u.kind for u in c.units}
    assert kinds == {"P:Occupation": "profile", "R1": "relationship", "R1_E1": "event",
                     "R1_E1#D1": "dialogue", "R1_E1#D2": "dialogue"}
    dia = next(u for u in c.units if u.uid == "R1_E1#D1")
    assert dia.text == "AI: How was it? Ann: Great's" and dia.date == "2020-04-02" and dia.owner == "Bo Chen"
    rel = {q.category: q.rel["item"] for q in c.queries}
    assert rel == {"profile": {"P:Occupation"}, "relationship": {"R1"}, "event": {"R1_E1", "R1"}}
    assert c.people == ("Ann Lee", "Bo Chen")


def test_person_signal(tmp_path):
    (tmp_path / "qa.json").write_text(json.dumps(QA))
    (tmp_path / "mem.json").write_text(json.dumps(MEM))
    [c] = load_perltqa(tmp_path / "qa.json", tmp_path / "mem.json")
    owners = [u.owner for u in c.units]
    s = person_signal(c.units, "Who is Bo Chen to Ann?", c.people)
    assert list(s) == [1.0 if o == "Bo Chen" else 0.0 for o in owners]
    # PerLTQA names are surname first, so the name without its first word is the given name
    assert person_signal(c.units, "What did Chen say?", c.people).sum() == owners.count("Bo Chen")
    assert person_signal(c.units, "What is the weather?", c.people).sum() == 0
