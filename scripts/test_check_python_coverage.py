"""
Tests of ``scripts/check_python_coverage.py``, the Python coverage limits.

The reports are written by hand in the layout of ``coverage json``: only the
``totals`` object is read, and its numbers are synthetic.

Run with ``python -m pytest scripts/test_check_python_coverage.py``.
"""

import json

import check_python_coverage as gate
import pytest

LINES = gate.LINE_LIMIT
BRANCHES = gate.BRANCH_LIMIT


def _report(tmp_path, covered_lines, covered_branches, total=1000):
    """Write a report with ``total`` statements and branches."""
    totals = {
        "covered_lines": covered_lines,
        "num_statements": total,
        "covered_branches": covered_branches,
        "num_branches": total,
    }
    path = tmp_path / "python.json"
    path.write_text(json.dumps({"totals": totals}))
    return str(path)


def _per_mille(percent):
    return percent * 10


def test_passes_exactly_at_both_limits(tmp_path, capsys):
    """A total equal to its limit passes: the comparison is exact."""
    path = _report(tmp_path, _per_mille(LINES), _per_mille(BRANCHES))
    assert gate.main([path]) == 0
    out = capsys.readouterr().out
    assert f"limit {LINES}%" in out
    assert f"limit {BRANCHES}%" in out


def test_a_total_that_rounds_up_to_the_limit_fails(tmp_path):
    """One line short of the limit fails although it prints as the limit."""
    path = _report(tmp_path, 100_000 * LINES // 100 - 1, 100_000, 100_000)
    assert gate.main([path]) == 1


def test_fails_one_line_below_the_line_limit(tmp_path):
    path = _report(tmp_path, _per_mille(LINES) - 1, _per_mille(BRANCHES))
    assert gate.main([path]) == 1


def test_fails_one_branch_below_the_branch_limit(tmp_path):
    path = _report(tmp_path, _per_mille(LINES), _per_mille(BRANCHES) - 1)
    assert gate.main([path]) == 1


def test_prints_both_figures_and_both_limits(tmp_path, capsys):
    path = _report(tmp_path, 990, 950)
    assert gate.main([path]) == 0
    out = capsys.readouterr().out
    assert "990 of 1000" in out
    assert "950 of 1000" in out


def test_each_failure_is_reported_when_both_fail(tmp_path, capsys):
    path = _report(tmp_path, 0, 0)
    assert gate.main([path]) == 1
    assert capsys.readouterr().out.count("fail") == 2


@pytest.mark.parametrize(
    "totals",
    [
        {"covered_lines": 10, "num_statements": 10},
        {
            "covered_lines": 10,
            "num_statements": 10,
            "covered_branches": 0,
            "num_branches": 0,
        },
        {},
    ],
    ids=["no branch keys", "no branches measured", "empty totals"],
)
def test_report_without_branch_data_exits_2(tmp_path, totals, capsys):
    path = tmp_path / "python.json"
    path.write_text(json.dumps({"totals": totals}))
    assert gate.main([str(path)]) == 2
    assert capsys.readouterr().err


@pytest.mark.parametrize(
    "text",
    [None, "not json", "[]", '{"files": {}}'],
    ids=["missing", "not json", "wrong type", "no totals"],
)
def test_unreadable_report_exits_2(tmp_path, text, capsys):
    path = tmp_path / "python.json"
    if text is not None:
        path.write_text(text)
    assert gate.main([str(path)]) == 2
    assert capsys.readouterr().err
