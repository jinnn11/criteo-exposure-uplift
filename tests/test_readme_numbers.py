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


def _synthetic_reproduction(summary: dict, hashed=(), text_lines=(), later=None) -> dict:
    per = [
        {"target": "data", "seconds": 61.9, "data_gb_after": 0.906},
        {"target": "audit-file", "seconds": 2551.1, "data_gb_after": 4.385},
        {"target": "sim", "seconds": 10812.4, "data_gb_after": 4.4},
        {"target": "report", "seconds": 12.0, "data_gb_after": 6.8},
    ]
    for i, r in enumerate(per):
        r["load_average_start"] = [2.0 + i, 1.0, 1.0]
        r["load_average_end"] = [3.0 + 2 * i, 1.0, 1.0]  # 3.0 to 9.0; starts 2.0 to 5.0
    text = {
        "README.md": {"identical": True, "lines_differing": []},
        "RESULTS.md": {
            "identical": not text_lines,
            "lines_differing": [{"line": n} for n, _ in text_lines],
            "lines_with_other_numbers_differing": sum(not same for _, same in text_lines),
        },
    }
    return {
        "clone_head": "abc1234def5678",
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
        "hashed_files": list(hashed),
        "text_files": text,
        "changed_after_clone": {"head": "f" * 40, "files": later or {}},
    }


def _check_traces(results: dict, body: str, traces: list) -> None:
    from ceu.readme_report import resolve

    for tr in traces:
        vals = [resolve(results, k) for k in tr.keys]
        expected = tr.text if tr.fmt == "verbatim" else FORMATS[tr.fmt](OPS[tr.op](vals))
        assert expected == tr.text
    text = f"<!-- BEGIN GENERATED: reproduce -->\n{body}\n<!-- END GENERATED: reproduce -->\n"
    assert untraced_numbers(text, {"reproduce": (body, traces)}) == {}


@pytest.mark.parametrize(
    "summary, hashed, words",
    [
        (
            {"files_compared": 25, "identical": 3, "runtime fields only": 22},
            (),
            "All 25 results files of the fresh run matched this repository's as committed at "
            "that commit: 3 identical and 22 differing only in runtime fields",
        ),
        (
            {
                "files_compared": 25,
                "identical": 3,
                "runtime fields only": 20,
                "runtime fields and file hashes only": 2,
            },
            ("results/selection.json",),
            "and 2 differing only in runtime fields and in the file hash they record for "
            "`results/selection.json`, a file whose own differences are runtime fields only",
        ),
        (
            {"files_compared": 25, "identical": 3, "runtime fields only": 20, "differs": 2},
            (),
            "2 differ in some value",
        ),
    ],
)
def test_reproduce_section_traces_a_timing_record(summary, hashed, words):
    rep = _synthetic_reproduction(summary, hashed)
    results = {**load_results(ROOT), "reproduction.json": rep}
    body, traces = render_sections(results)["reproduce"]
    assert words in body
    assert "at commit `abc1234`" in body and "13,437.4 seconds" in body and "3.7 hours" in body
    assert "Seconds per target: `data` 61.9, `audit-file` 2,551.1, `sim` 10,812.4" in body
    assert "load average, read when each target started and ended, ranged from 2.0 to 9.0" in body
    assert "README.md and RESULTS.md were identical" in body
    assert "No results value changed in this repository after that commit" in body
    _check_traces(results, body, traces)


def test_reproduce_section_names_differing_report_lines_and_later_changes():
    rep = _synthetic_reproduction(
        {"files_compared": 25, "identical": 25},
        text_lines=[(11, True)],
        later={
            "results/a.json": "values changed",
            "results/b.json": "runtime fields only",
            "docs/data/c.json": "values changed",
        },
    )
    results = {**load_results(ROOT), "reproduction.json": rep}
    body, traces = render_sections(results)["reproduce"]
    assert (
        "README.md was identical and RESULTS.md differed in 1 line, with the same numbers "
        "apart from recorded times and hashes" in body
    )
    assert (
        "After that commit, 2 results files changed in value in this repository "
        "(`results/a.json` and `docs/data/c.json`)" in body
    )
    _check_traces(results, body, traces)
    rep["text_files"]["RESULTS.md"] = {
        "identical": False,
        "lines_differing": [{"line": 3}, {"line": 9}],
        "lines_with_other_numbers_differing": 1,
    }
    body, traces = render_sections(results)["reproduce"]
    assert "RESULTS.md differed in 2 lines, 1 of them in other numbers too" in body
    _check_traces(results, body, traces)


def test_results_md_reproduction_section_reads_the_record():
    from ceu.robustness_report import render_reproduction

    rep = _synthetic_reproduction(
        {"files_compared": 25, "identical": 3, "runtime fields and file hashes only": 22},
        hashed=("results/selection.json",),
        text_lines=[(11, True)],
        later={"results/a.json": "values changed", "results/b.json": "runtime fields only"},
    )
    rep["runtime"]["hardware"] |= {"performance_cores": "5", "efficiency_cores": "6", "os": "x"}
    text = render_reproduction({"reproduction.json": rep})
    assert "A fresh clone (commit `abc1234`)" in text and "13,437.4 s, or 224 min" in text
    assert "| `sim` | 10,812.4 | 180.2 | 4.0 → 7.0 | 4.4 |" in text
    assert "the recorded hashes that differ are those of `results/selection.json`" in text
    assert "No value differs outside them." in text
    assert "RESULTS.md differs in 1 line (line 11; the same numbers apart from recorded" in text
    assert "1 results file changed in value (`results/a.json`) and 1 in runtime fields only" in text
    rep["json_summary"] = {"files_compared": 25, "identical": 24, "differs": 1}
    text = render_reproduction({"reproduction.json": rep})
    assert "1 differing in some other value" in text and "No value differs" not in text
