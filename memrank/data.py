"""Load LoCoMo and turn it into per-conversation memory corpora and queries.

A memory unit is one dialogue turn (LoCoMo `dia_id`, e.g. "D3:12").
A query is one LoCoMo QA item; its relevant units are the QA `evidence` turn ids.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "locomo10.json"

# Category ids as they appear in locomo10.json. Names follow the mapping used by
# the LoCoMo evaluation code and most follow-up work (see docs/data_and_methods.md).
CATEGORY_NAMES = {
    1: "multi-hop",
    2: "temporal",
    3: "open-domain",
    4: "single-hop",
    5: "adversarial",
}

_EVID_RE = re.compile(r"D(\d+):(\d+)")


@dataclass
class Unit:
    """One LoCoMo dialogue turn (with its optional BLIP-2 image caption)."""
    uid: str            # dia_id, e.g. "D3:12"
    session: int
    date: str
    speaker: str
    text: str
    caption: str | None  # BLIP-2 caption if the turn shared an image

    def render(self, use_caption: bool = True, use_date: bool = True) -> str:
        """Text of the turn as indexed: `Speaker: text [shares image: caption]`, optionally prefixed by the session date."""
        s = f"{self.speaker}: {self.text}"
        if use_caption and self.caption:
            s += f" [shares image: {self.caption}]"
        if use_date:
            s = f"({self.date}) {s}"
        return s


@dataclass
class Query:
    """One LoCoMo question: answer (the trap answer for adversarial category 5), category and cleaned evidence turn ids."""
    qid: str
    conv_id: str
    question: str
    answer: str | None
    category: int
    evidence: list[str] = field(default_factory=list)


@dataclass
class Conversation:
    """One LoCoMo conversation: its turns and questions."""
    conv_id: str
    units: list[Unit]
    queries: list[Query]

    @property
    def uid_set(self) -> set[str]:
        """Ids of all turns."""
        return {u.uid for u in self.units}


def _clean_evidence(raw: list[str]) -> list[str]:
    """Some evidence strings are malformed ("D8:6; D9:17", "D:11:26").
    Extract every well-formed Dx:y id and drop the rest."""
    out: list[str] = []
    for e in raw:
        for s, t in _EVID_RE.findall(str(e).replace("D:", "D")):
            uid = f"D{int(s)}:{int(t)}"
            if uid not in out:
                out.append(uid)
    return out


def load_locomo(path: Path | str = DATA_PATH) -> list[Conversation]:
    """Load data/locomo10.json into Conversations; evidence ids are cleaned and kept only if the turn exists."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run `bash scripts/download_data.sh` first.")
    raw = json.loads(path.read_text())
    convs: list[Conversation] = []
    for item in raw:
        cid = item["sample_id"]
        c = item["conversation"]
        units: list[Unit] = []
        sess_keys = sorted(
            (k for k in c if re.fullmatch(r"session_\d+", k)),
            key=lambda k: int(k.split("_")[1]),
        )
        for sk in sess_keys:
            sn = int(sk.split("_")[1])
            date = c.get(f"{sk}_date_time", "")
            for t in c[sk]:
                units.append(Unit(
                    uid=t["dia_id"], session=sn, date=date, speaker=t["speaker"],
                    text=t.get("text", ""), caption=t.get("blip_caption"),
                ))
        uids = {u.uid for u in units}
        queries: list[Query] = []
        for i, q in enumerate(item["qa"]):
            ev = [e for e in _clean_evidence(q.get("evidence", [])) if e in uids]
            ans = q.get("answer", q.get("adversarial_answer"))
            queries.append(Query(
                qid=f"{cid}-q{i}", conv_id=cid, question=q["question"],
                answer=None if ans is None else str(ans), category=int(q["category"]),
                evidence=ev,
            ))
        convs.append(Conversation(cid, units, queries))
    return convs


def stats(convs: list[Conversation]) -> dict:
    """Dataset statistics printed in docs/data_and_methods.md."""
    n_units = sum(len(c.units) for c in convs)
    n_q = sum(len(c.queries) for c in convs)
    n_q_ev = sum(1 for c in convs for q in c.queries if q.evidence)
    n_img = sum(1 for c in convs for u in c.units if u.caption)
    return {
        "conversations": len(convs),
        "turns": n_units,
        "turns_with_image": n_img,
        "qa": n_q,
        "qa_with_valid_evidence": n_q_ev,
        "sessions": sum(len({u.session for u in c.units}) for c in convs),
    }
