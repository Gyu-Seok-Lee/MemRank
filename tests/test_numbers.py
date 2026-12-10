"""Every number in the presentation must come from results/ (scripts/check_numbers.py)."""
import csv
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if not (ROOT / "slides" / "make_deck" / "nums.py").exists():
    pytest.skip("slide sources (slides/make_deck/) are not in this repository", allow_module_level=True)
sys.path.insert(0, str(ROOT / "scripts"))
import check_numbers as cn  # noqa: E402


def test_every_number_matches_its_results_file():
    rows = cn.load_manifest()
    bad, counts = cn.check_sources(rows)
    assert not bad, "\n".join(bad[:20])
    assert counts["value"] > 400                       # the manifest is not empty


def test_every_number_shown_is_in_the_manifest():
    bad, n = cn.check_coverage(cn.load_manifest())
    assert not bad, "\n".join(bad[:20])
    assert n > 500


def test_a_changed_value_is_caught(tmp_path, monkeypatch):
    rows = cn.load_manifest()
    i = next(k for k, r in enumerate(rows) if r["format"] == "p3")
    rows[i] = dict(rows[i], shown=".999")
    path = tmp_path / "numbers.csv"
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    monkeypatch.setattr(cn, "MANIFEST", path)
    bad, _ = cn.check_sources(cn.load_manifest())
    assert len(bad) == 1 and ".999" in bad[0]


def test_an_untraced_number_is_caught(monkeypatch):
    real = cn.slide_texts
    monkeypatch.setattr(cn, "slide_texts", lambda: real() + [("slide 15 notes", "Accuracy rose to 71.3%.")])
    bad, _ = cn.check_coverage(cn.load_manifest())
    assert len(bad) == 1 and "71.3%" in bad[0]


def test_readme_numbers_occur_in_results():
    bad, n = cn.check_readme()
    assert not bad, "\n".join(bad[:20])
    assert n > 1000
