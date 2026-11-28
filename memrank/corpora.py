"""Two more personal-memory datasets, loaded into the same shape as LoCoMo's memory.

Each dataset becomes a list of `PersonalCorpus` objects: one user's memory units (MemoryUnit, as in
memrank/memory.py) and the questions asked about that user, with the relevant unit ids at each
granularity the dataset labels.

LongMemEval-S (Wu et al., ICLR 2025)
  One user per question: the question's own chat history of about 50 user-assistant sessions.
  turn     one chat message ("user: ..." or "assistant: ..."), relevant if LongMemEval marks it
           has_answer (questions with no marked turn are left out at this level)
  session  one whole session, relevant if it is one of the question's answer sessions
  The 30 abstention questions (ids ending in _abs) have no evidence and are left out.
  Category: LongMemEval's question type (single-session-user, multi-session, knowledge-update, ...).

PerLTQA (Du et al., SIGHAN 2024), English version
  One user per protagonist (32 people). Their memory has four kinds of items:
  profile       one attribute ("Occupation: chemical and pharmaceutical engineer")
  relationship  one person in their life and how they relate
  event         one event narrative they took part in
  dialogue      one dated conversation between them and an AI assistant
  Each question names the item it was written from ("Reference Memory"), so relevance is item-level.
  Category: the kind of item the question is about. `owner` is the person an item is about (the
  protagonist for profile items, the other person for the rest), used by the profile signal.
"""
from __future__ import annotations

import ast
import json
import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np

from .memory import MemoryUnit, recency_signal

DATA = Path(__file__).resolve().parent.parent / "data"
LME_PATH = DATA / "longmemeval_s.json"
PERLTQA_QA = DATA / "perltqa_en.json"
PERLTQA_MEM = DATA / "perltmem_en.json"


@dataclass
class MemQuery:
    """One benchmark question about a user, with its gold answer and relevant unit ids per granularity (`rel`)."""
    qid: str
    question: str
    answer: str
    category: str
    rel: dict[str, set[str]]        # granularity -> relevant unit ids
    date: str = ""


@dataclass
class PersonalCorpus:
    """One user's memory in LongMemEval or PerLTQA: memory units, questions, session count and the people the profile signal looks for."""
    user: str
    units: list[MemoryUnit]
    queries: list[MemQuery]
    n_sessions: int
    people: tuple[str, ...] = ()    # names the profile signal looks for in a question

    def of(self, kind: str) -> list[MemoryUnit]:
        """Units of one kind."""
        return [u for u in self.units if u.kind == kind]


# ---------------- LongMemEval ----------------

def _lme_date(s: str) -> datetime:
    return datetime.strptime(s.split(" (")[0] + " " + s.split(") ")[-1], "%Y/%m/%d %H:%M")


def load_longmemeval(path: Path | str = LME_PATH, limit: int | None = None) -> list[PersonalCorpus]:
    """Load LongMemEval-S: one user per question, with turn and session units and turn/session relevance labels."""
    out = []
    for item in json.loads(Path(path).read_text()):
        if item["question_id"].endswith("_abs"):
            continue
        sids, dates, sessions = item["haystack_session_ids"], item["haystack_dates"], item["haystack_sessions"]
        order = sorted(range(len(sids)), key=lambda i: _lme_date(dates[i]))
        sess_no = {i: r + 1 for r, i in enumerate(order)}        # 1 = oldest session
        units, ev_turns = [], set()
        for i, (sid, date, turns) in enumerate(zip(sids, dates, sessions)):
            lines = []
            for j, t in enumerate(turns):
                uid = f"{sid}#{j}"
                text = f"{t['role']}: {t['content'].strip()}"
                lines.append(text)
                units.append(MemoryUnit(uid, "turn", sess_no[i], date, t["role"], text, frozenset([uid])))
                if t.get("has_answer"):
                    ev_turns.add(uid)
            units.append(MemoryUnit(sid, "session", sess_no[i], date, "both", "\n".join(lines),
                                    frozenset(f"{sid}#{j}" for j in range(len(turns)))))
        rel = {"session": set(item["answer_session_ids"]) & set(sids), "turn": ev_turns}
        q = MemQuery(item["question_id"], item["question"], str(item["answer"]), item["question_type"],
                     rel, item["question_date"])
        out.append(PersonalCorpus(item["question_id"], units, [q], len(sids)))
        if limit and len(out) >= limit:
            break
    return out


# ---------------- PerLTQA ----------------

def _refs(raw) -> list[str]:
    if isinstance(raw, str) and raw.startswith("["):
        return [str(x) for x in ast.literal_eval(raw)]
    return [str(raw)]


def _clean(s: str) -> str:
    return s.replace("&#39;", "'").replace("’", "'").strip()


def _strings(x) -> list[str]:
    """All strings inside a nested list/dict (a few PerLTQA dialogues nest their turns)."""
    if isinstance(x, str):
        return [x]
    if isinstance(x, dict):
        x = list(x.values())
    return [s for y in x for s in _strings(y)] if isinstance(x, list) else []


def load_perltqa(qa_path: Path | str = PERLTQA_QA, mem_path: Path | str = PERLTQA_MEM) -> list[PersonalCorpus]:
    """Load PerLTQA: one user per person, with profile, relationship, event and dialogue units and item-level labels."""
    mem = {m["profile"]["Protagonist"]: m for m in json.loads(Path(mem_path).read_text())}
    out = []
    for block in json.loads(Path(qa_path).read_text()):
        (name, qa), = block.items()
        m = mem[name]
        units = []
        for attr, val in m["profile"].items():
            if attr == "Protagonist":
                continue
            units.append(MemoryUnit(f"P:{attr}", "profile", 0, "", name, f"{name}'s {attr}: {val}",
                                    frozenset([f"P:{attr}"])))
        rel_owner = {}
        for rid, r in m["social_relationship"].items():
            other = r.get("Supporting Characters", "")
            rel_owner[rid] = other
            units.append(MemoryUnit(rid, "relationship", 0, "", other,
                                    f"{other} ({r.get('Relationship', '')} of {name}): {r.get('Description', '')}",
                                    frozenset([rid])))
        ev_date = {}
        for eid, e in m["events"].items():
            owner = rel_owner.get(eid.rsplit("_", 1)[0], "")
            ev_date[eid] = str(e.get("Creation Time", ""))
            units.append(MemoryUnit(eid, "event", 0, ev_date[eid], owner, _clean(e["content"]),
                                    frozenset([eid])))
        for did, d in m["dialogues"].items():
            eid = did.split("#")[0]
            owner = rel_owner.get(eid.rsplit("_", 1)[0], "")
            contents = d.get("contents") or {}
            when = next(iter(contents), "")
            text = " ".join(_clean(t) for t in _strings(contents))
            units.append(MemoryUnit(did, "dialogue", 0, when, owner, text, frozenset([did])))
        queries = []
        n = 0
        for it in qa["profile"]:
            n += 1
            queries.append(MemQuery(f"{name}|profile|{n}", _clean(it["Question"]), _clean(it["Answer"]),
                                    "profile", {"item": {f"P:{it['Reference Memory']}"}}))
        for cat, label in (("social_relationship", "relationship"), ("events", "event"),
                           ("dialogues", "dialogue")):
            for x in qa[cat]:
                for _, lst in x.items():
                    for it in lst:
                        n += 1
                        queries.append(MemQuery(f"{name}|{label}|{n}", _clean(it["Question"]),
                                                _clean(it["Answer"]), label,
                                                {"item": set(_refs(it["Reference Memory"]))}))
        people = tuple(sorted({name, *[o for o in rel_owner.values() if o]}))
        out.append(PersonalCorpus(name, units, queries, 1, people))
    return out


def person_signal(units: list[MemoryUnit], question: str, people: tuple[str, ...]) -> np.ndarray:
    """1 for memories about a person the question names (full name, or the given name alone)."""
    q = question.lower()
    named = set()
    for p in people:
        parts = p.lower().split()
        if re.search(rf"\b{re.escape(p.lower())}\b", q) or (
                len(parts) > 1 and re.search(rf"\b{re.escape(' '.join(parts[1:]))}\b", q)):
            named.add(p)
    if not named:
        return np.zeros(len(units))
    return np.array([1.0 if u.owner in named else 0.0 for u in units])


session_recency = recency_signal  # same signal as on LoCoMo (memory.recency_signal)
