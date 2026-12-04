"""
Check the Python package's line and branch coverage against two limits.

usage: python scripts/check_python_coverage.py REPORT

REPORT is ``coverage json``, written with ``--fail-under=0`` so that
coverage.py's own combined limit, which cannot tell lines from branches, does
not decide. The totals are read and each is compared with its own limit:
``LINE_LIMIT`` for the statements run, ``BRANCH_LIMIT`` for the branches
taken, in whole percent. The comparison is on the integers, never on a rounded
percentage. Both figures and both limits are printed. The limits are raised
by hand and lowered only in a commit that says why.

Exit status: 0 when both pass, 1 when one fails, 2 when the report cannot be
read or holds no branch data. Standard library only.
"""

import json
import sys

LINE_LIMIT = 98
BRANCH_LIMIT = 94


class ReportError(Exception):
    """A report that cannot be read or has not the expected shape."""


def passes(covered, total, limit):
    """Return whether ``covered`` of ``total`` is at least ``limit`` percent.

    The comparison is on integers: no rounding can carry a total over its
    limit.
    """
    return covered * 100 >= limit * total


def read_totals(path):
    """Return ``(lines run, statements, branches taken, branches)``."""
    try:
        with open(path, encoding="utf-8") as handle:
            totals = json.load(handle)["totals"]
        figures = (
            totals["covered_lines"],
            totals["num_statements"],
            totals["covered_branches"],
            totals["num_branches"],
        )
    except (OSError, ValueError) as error:
        raise ReportError(f"cannot read report {path}: {error}") from error
    except (KeyError, TypeError) as error:
        raise ReportError(
            f"report {path} has no line and branch totals: {error!r}"
        ) from error
    if not all(isinstance(n, int) for n in figures):
        raise ReportError(f"report {path} has totals that are not integers")
    if not figures[1]:
        raise ReportError(f"report {path} measures no statement")
    if not figures[3]:
        raise ReportError(
            f"report {path} has no branch data: run coverage with "
            "branch = true"
        )
    return figures


def _line(label, covered, total, limit):
    ok = passes(covered, total, limit)
    print(
        f"{label}: {covered} of {total} ({100 * covered / total:.2f}%, "
        f"limit {limit}%): " + ("pass" if ok else "fail")
    )
    return ok


def main(argv):
    if len(argv) != 1:
        print(__doc__.strip().split("\n\n")[1], file=sys.stderr)
        return 2
    try:
        lines, statements, branches, arcs = read_totals(argv[0])
    except ReportError as error:
        print(error, file=sys.stderr)
        return 2
    lines_ok = _line("python lines", lines, statements, LINE_LIMIT)
    branches_ok = _line("python branches", branches, arcs, BRANCH_LIMIT)
    return 0 if lines_ok and branches_ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
