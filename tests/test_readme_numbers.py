"""Every number in README.md comes from a key of results/*.json.

ceu.readme_report writes the README's generated sections and records, for each number it
writes, the results key(s) it read, how it combined them and how it formatted the value.
These tests check that README.md is what the generator writes from the committed results,
re-read every recorded key from disk with their own JSON walk and compare the re-formatted
value with the text, and fail on any number in a generated section without a record or any
number in the hand-written prose outside the allowlist (years, arXiv identifiers, Python
3.12, the license version, Figure 1, 1,000, 95%, 10% and 0). Numbers inside code spans and
code blocks (commands, paths, hashes) are not read as results.
"""

import json

import pytest

from ceu.config import ROOT
from ceu.readme_report import (
    FORMATS,
    OPS,
    build_readme,
    generated_sections,
    load_results,
    number_tokens,
    prose_numbers,
    render_sections,
    untraced_numbers,
)

README = ROOT / "README.md"


def _walk(key: str):
    """The value at ``file:path``, read from disk independently of ceu.readme_report."""
    name, _, path = key.partition(":")
    obj = json.loads((ROOT / "results" / name).read_text())
    for part in path.split("/") if path else []:
        part = part.replace("~1", "/").replace("~0", "~")
        obj = obj[int(part)] if isinstance(obj, list) else obj[part]
    return obj


@pytest.fixture(scope="module")
def sections():
    return render_sections(load_results(ROOT))


def test_readme_is_in_sync_with_results():
    text = README.read_text()
    assert build_readme(text, load_results(ROOT)) == text, (
        "README.md is out of date; run `make report`"
    )


def test_every_traced_number_matches_its_results_key(sections):
    checked = 0
    for name, (_, traces) in sections.items():
        for tr in traces:
            vals = [_walk(k) for k in tr.keys]
            if tr.fmt == "verbatim":
                assert tr.text in number_tokens(vals[0]), (name, tr)
            else:
                assert FORMATS[tr.fmt](OPS[tr.op](vals)) == tr.text, (name, tr)
            checked += 1
    assert checked > 100


def test_every_number_in_a_generated_section_has_a_results_key(sections):
    text = README.read_text()
    assert set(generated_sections(text)) == set(sections)
    assert untraced_numbers(text, sections) == {}


def test_hand_written_prose_holds_only_allowlisted_numbers():
    assert prose_numbers(README.read_text()) == []


def test_the_checks_catch_numbers_typed_by_hand(sections):
    body, _ = sections["h1"]
    text = (
        "Intro 2026, arXiv:2206.12532, Python 3.12, 1,000 users, 95% CIs, 10% budget.\n"
        f"<!-- BEGIN GENERATED: h1 -->\n{body}\nA hand-typed 12.5% here.\n"
        "<!-- END GENERATED: h1 -->\nProse with a lift of +27.7% and `code 42`.\n"
    )
    assert untraced_numbers(text, sections) == {"h1": ["12.5%"]}
    assert prose_numbers(text) == ["+27.7%"]


@pytest.mark.parametrize(
    "text, tokens",
    [
        ("R2(c) at r = 5, f6 x f7, H1, P4b and 0.85", ["5", "0.85"]),
        (
            "[104, 108] and 4,198,908 users, -26% [-34, -19]",
            ["104", "108", "4,198,908", "-26%", "-34", "-19"],
        ),
        ("a 4.2M-user set and `make robust-r6`", ["4.2"]),
    ],
)
def test_number_tokens(text, tokens):
    assert number_tokens(text) == tokens


def _synthetic_reproduction(summary: dict) -> dict:
    per = [
        {"target": "data", "seconds": 61.9, "data_gb_after": 0.906},
        {"target": "audit-file", "seconds": 2551.1, "data_gb_after": 4.385},
        {"target": "sim", "seconds": 10812.4, "data_gb_after": 4.4},
        {"target": "report", "seconds": 12.0, "data_gb_after": 6.8},
    ]
    return {
        "runtime": {
            "hardware": {
                "cpu": "Apple M3 Pro",
                "logical_cpus": 11,
                "memory_gb": 18.0,
                "thread_cap": 5,
            },
            "completed": True,
            "per_target": per,
            "total_seconds": round(sum(r["seconds"] for r in per), 1),
            "largest_data_gb_after_a_target": 6.8,
        },
        "json_summary": summary,
    }


@pytest.mark.parametrize(
    "summary, words",
    [
        ({"files_compared": 25, "identical": 3, "runtime fields only": 22}, "All 25 results files"),
        (
            {"files_compared": 25, "identical": 3, "runtime fields only": 20, "differs": 2},
            "2 differ in some value",
        ),
    ],
)
def test_reproduce_section_traces_a_timing_record(summary, words):
    from ceu.readme_report import resolve

    results = {**load_results(ROOT), "reproduction.json": _synthetic_reproduction(summary)}
    body, traces = render_sections(results)["reproduce"]
    assert words in body and "3.7 hours" in body and "`sim` 180 min" in body
    for tr in traces:
        vals = [resolve(results, k) for k in tr.keys]
        expected = tr.text if tr.fmt == "verbatim" else FORMATS[tr.fmt](OPS[tr.op](vals))
        assert expected == tr.text
    text = f"<!-- BEGIN GENERATED: reproduce -->\n{body}\n<!-- END GENERATED: reproduce -->\n"
    assert untraced_numbers(text, {"reproduce": (body, traces)}) == {}
