"""The Hugging Face Space's data is generated, current, and says what LEADERBOARD.md says."""

import importlib.util
import json
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "export_space.py"


@pytest.fixture(scope="module")
def module():
    spec = importlib.util.spec_from_file_location("export_space", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["export_space"] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def exported(module):
    return module.export()


def test_the_committed_file_is_current(module, exported):
    """Like LEADERBOARD.md: a corpus change must regenerate the Space's data."""
    assert (ROOT / "space" / "data.json").read_text() == module.render(exported), (
        "space/data.json is stale: run python scripts/export_space.py"
    )


def _leaderboard_orders() -> dict[str, list[str]]:
    orders: dict[str, list[str]] = {}
    task = None
    for line in (ROOT / "LEADERBOARD.md").read_text().splitlines():
        heading = re.match(r"^### (\S+)", line)
        if heading:
            task = heading.group(1)
            orders[task] = []
            continue
        row = re.match(r"^\| `([^`]+)` \|", line)
        if row and task:
            orders[task].append(row.group(1))
    return orders


def test_every_board_is_ordered_as_leaderboard_md_orders_it(exported):
    orders = _leaderboard_orders()
    assert {b["task"] for b in exported["boards"]} == set(orders)
    for board in exported["boards"]:
        assert [row["backbone"] for row in board["rows"]] == orders[board["task"]], board["task"]


def test_the_verdicts_total_what_the_docs_quote(exported):
    """The same paired re-fit as tests/results/test_sweep_totals.py, so the
    Space cannot show a different count of ties from the one CLAUDE.md pins."""
    from tests.results.test_sweep_totals import _verdicts

    expected = {"ordered": 0, "tied": 0, "reversed": 0}
    for counts in _verdicts().values():
        for verdict in expected:
            expected[verdict] += counts[verdict]
    got = {"ordered": 0, "tied": 0, "reversed": 0}
    for board in exported["boards"]:
        for pair in board["pairs"] or []:
            if pair["verdict"]:
                got[pair["verdict"]] += 1
    assert got == expected


def test_a_board_without_a_sweep_says_so(exported):
    # Zero-shot probes train nothing; scene_classification's sweep is held out.
    unswept = {b["task"] for b in exported["boards"] if b["pairs"] is None}
    assert unswept == {"retrieval", "correspondence", "similarity", "scene_classification"}


def test_one_pair_per_adjacent_row(exported):
    for board in exported["boards"]:
        if board["pairs"] is not None:
            assert len(board["pairs"]) == len(board["rows"]) - 1, board["task"]


def test_the_file_is_strict_json():
    # allow_nan=False at write time; a NaN would break the page's JSON.parse.
    json.loads((ROOT / "space" / "data.json").read_text(), parse_constant=pytest.fail)
