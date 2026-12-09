"""Generated report sections: marker handling, and DATA.md in sync with results/*.json."""

import pytest

from ceu.config import RESULTS, ROOT
from ceu.contract import EXPECTED_DERIVED
from ceu.io import read_json
from ceu.report import build_data_card, fill, render_contract

TEXT = "intro\n<!-- BEGIN GENERATED: a -->\nold\n<!-- END GENERATED: a -->\noutro 1.5\n"


def test_fill_replaces_only_the_marked_section():
    out = fill(TEXT, "a", "new 2.0")
    assert (
        out == "intro\n<!-- BEGIN GENERATED: a -->\nnew 2.0\n<!-- END GENERATED: a -->\noutro 1.5\n"
    )
    assert fill(out, "a", "new 2.0") == out  # idempotent


@pytest.mark.parametrize("text", ["no markers", TEXT + TEXT])
def test_fill_requires_exactly_one_section(text):
    with pytest.raises(ValueError):
        fill(text, "a", "x")


def test_contract_table_uses_the_contract_precision():
    table = render_contract(read_json(RESULTS / "contract.json"))
    wald, dp = EXPECTED_DERIVED["wald_visit_pp"]
    assert f"| {wald:.{dp}f} pp |" in table
    assert "| 13,979,592 |" in table


def test_data_card_is_in_sync_with_results():
    text = (ROOT / "DATA.md").read_text()
    contract = read_json(RESULTS / "contract.json")
    audit = read_json(RESULTS / "audit.json")
    assert build_data_card(text, contract, audit) == text, "run `make report`"
