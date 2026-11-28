"""A user's personal memory corpus at three granularities, plus two re-ranking signals.

The proposal splits a user's conversation history into memory units at different
granularities and indexes them as a personal corpus. LoCoMo ships all three:

  turn     one dialogue turn ("D3:12"), as in experiment 1
  fact     one observation LoCoMo extracted about a speaker ("Caroline is planning to
           study counseling."), each linked to the turn(s) it came from
  summary  one summary per session (about 100 words), covering every turn of that session

Relevance for a query follows the QA evidence turns:
  turn     relevant if it is an evidence turn
  fact     relevant if any of its source turns is an evidence turn
  summary  relevant if its session contains an evidence turn

Re-ranking signals (added to the min-max normalised retrieval score):
  recency  session index / number of sessions, so later sessions score higher
  profile  1 if the unit belongs to the person the question asks about, else 0.
           The "profile" is the speaker each memory is about: a turn's speaker, a fact's
           owner. Summaries cover both speakers and get the signal for either name.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .data import DATA_PATH, Conversation, load_locomo
from .retrievers import minmax

KINDS = ("turn", "fact", "summary")
_ID_RE = re.compile(r"D(\d+):(\d+)")


@dataclass(frozen=True)
class MemoryUnit:
    """One memory unit (turn, fact or summary) of a user's personal corpus."""
    uid: str               # "D3:12" (turn), "F3:4" (fact), "S3" (summary)
    kind: str              # turn | fact | summary
    session: int
    date: str
    owner: str             # speaker name, or "both" for a summary
    text: str
    sources: frozenset     # evidence turn ids this unit covers

    def render(self, use_date: bool = True) -> str:
        """Text of the unit as indexed: optional session date, a [fact] or [session summary] tag, then the text."""
        if self.kind == "turn":
            body = self.text
        elif self.kind == "fact":
            body = f"[fact] {self.text}"
        elif self.kind == "summary":
            body = f"[session summary] {self.text}"
        else:  # LongMemEval sessions, PerLTQA profile / relationship / event / dialogue items
            body = f"[{self.kind}] {self.text}"
        return f"({self.date}) {body}" if use_date and self.date else body


@dataclass
class PersonalMemory:
    """One LoCoMo user's memory: turns, facts and summaries of one conversation."""
    conv: Conversation
    speakers: tuple[str, str]
    units: list[MemoryUnit]
    n_sessions: int

    def of(self, kinds: tuple[str, ...] | str) -> list[MemoryUnit]:
        """Units of the given kind or kinds."""
        kinds = (kinds,) if isinstance(kinds, str) else kinds
        return [u for u in self.units if u.kind in kinds]


def _ids(raw) -> list[str]:
    s = " ".join(raw) if isinstance(raw, list) else str(raw)
    return [f"D{int(a)}:{int(b)}" for a, b in _ID_RE.findall(s.replace("D:", "D"))]


def load_memories(path: Path | str = DATA_PATH) -> list[PersonalMemory]:
    """One PersonalMemory per LoCoMo conversation, with turns, facts and summaries."""
    raw = {item["sample_id"]: item for item in json.loads(Path(path).read_text())}
    out = []
    for conv in load_locomo(path):
        item = raw[conv.conv_id]
        c = item["conversation"]
        speakers = (c["speaker_a"], c["speaker_b"])
        turn_ids = conv.uid_set
        by_session: dict[int, set[str]] = {}
        units: list[MemoryUnit] = []
        for u in conv.units:
            by_session.setdefault(u.session, set()).add(u.uid)
            units.append(MemoryUnit(u.uid, "turn", u.session, u.date, u.speaker,
                                    u.render(use_date=False), frozenset([u.uid])))
        dates = {u.session: u.date for u in conv.units}
        for key, per_speaker in item.get("observation", {}).items():
            sn = int(re.search(r"\d+", key).group())
            i = 0
            for owner, facts in per_speaker.items():
                for fact in facts:
                    text, src = fact[0], fact[1] if len(fact) > 1 else []
                    srcs = frozenset(s for s in _ids(src) if s in turn_ids)
                    i += 1
                    units.append(MemoryUnit(f"F{sn}:{i}", "fact", sn, dates.get(sn, ""), owner,
                                            str(text), srcs))
        for key, text in item.get("session_summary", {}).items():
            sn = int(re.search(r"\d+", key).group())
            units.append(MemoryUnit(f"S{sn}", "summary", sn, dates.get(sn, ""), "both",
                                    str(text), frozenset(by_session.get(sn, set()))))
        out.append(PersonalMemory(conv, speakers, units, max(by_session)))
    return out


def relevant(units: list[MemoryUnit], evidence: list[str]) -> set[str]:
    """Ids of the units built from at least one evidence turn (the relevance labels for facts and summaries)."""
    ev = set(evidence)
    return {u.uid for u in units if u.sources & ev}


def recency_signal(units: list[MemoryUnit], n_sessions: int) -> np.ndarray:
    """Recency in [0, 1]: session number / number of sessions (the last session scores 1).
    Units without a session order (session 0, as in PerLTQA) score 0."""
    return np.array([u.session / n_sessions if n_sessions else 0.0 for u in units], dtype=float)


def profile_signal(units: list[MemoryUnit], question: str, speakers: tuple[str, str]) -> np.ndarray:
    """Profile signal (speaker match): 1 for units owned by a speaker the question names (and for session
    summaries, which cover both speakers), else 0. All zeros if the question names neither speaker."""
    q = question.lower()
    named = {s for s in speakers if re.search(rf"\b{re.escape(s.lower())}\b", q)}
    if not named:
        return np.zeros(len(units))
    return np.array([1.0 if (u.owner in named or u.owner == "both") else 0.0 for u in units])


def rescore(base: np.ndarray, recency: np.ndarray | None = None, profile: np.ndarray | None = None,
            lam: float = 0.0, beta: float = 0.0) -> np.ndarray:
    """Final score: min-max normalized base score + recency weight x recency + profile weight x profile signal."""
    s = minmax(base)
    if lam and recency is not None:
        s = s + lam * recency
    if beta and profile is not None:
        s = s + beta * profile
    return s


def pack(ranked: list[MemoryUnit], budget_words: int) -> list[MemoryUnit | str]:
    """Take units in rank order until the word budget is used; the last one is cut to fit."""
    out, used = [], 0
    for u in ranked:
        n = len(u.text.split())
        if used + n <= budget_words:
            out.append(u)
            used += n
        else:
            left = budget_words - used
            if left >= 8:  # keep a cut unit only if a meaningful piece fits
                words = u.text.split()[:left]
                out.append(MemoryUnit(u.uid, u.kind, u.session, u.date, u.owner,
                                      " ".join(words) + " ...", u.sources))
            break
    return out
