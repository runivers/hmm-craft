"""
Check that a change to the package comes with a change to CHANGES.rst.

usage: python scripts/check_changelog.py BASE HEAD [--event FILE]

The files are those that change from the merge base of BASE and HEAD to HEAD;
a renamed file counts under both names. A file belongs to the package when it
is under ``src/hmmcraft/`` outside ``src/hmmcraft/tests/``, or under ``ext/``.
A change to a file of the package needs a change to ``CHANGES.rst`` (any
change to that file), unless the pull request carries the ``no-changelog``
label. The labels are read from FILE, the event payload of a pull request;
without ``--event`` none is read. The payload is read whenever ``--event`` is
given, so that one that cannot be read fails whatever the files are.

Exit status: 0 when the check passes, 1 when a change to the package leaves
CHANGES.rst unchanged, 2 on a usage, git or payload error. Standard library
only.
"""

import argparse
import json
import subprocess
import sys

PACKAGE = "src/hmmcraft/"
TESTS = "src/hmmcraft/tests/"
KERNEL = "ext/"
CHANGELOG = "CHANGES.rst"
LABEL = "no-changelog"


class EventError(ValueError):
    """The event payload does not have the form of a pull request event."""


def _git(*args):
    return subprocess.run(
        ["git", *args],
        check=True,
        capture_output=True,
        encoding="utf-8",
        errors="replace",
    ).stdout


def changed_files(base, head):
    """Return the merge base of ``base`` and ``head`` and the names of the
    files that differ from it to ``head``. Renames are not detected, so a
    renamed file is listed under its old and its new name."""
    merge_base = _git("merge-base", base, head).strip()
    names = _git(
        "diff",
        "--name-only",
        "--no-renames",
        "--no-relative",
        "-z",
        merge_base,
        head,
    ).split("\0")
    return merge_base, [name for name in names if name]


def in_package(path):
    """Return whether ``path`` belongs to the package: ``src/hmmcraft/``
    outside its tests, or the kernel under ``ext/``."""
    return (
        path.startswith(PACKAGE) and not path.startswith(TESTS)
    ) or path.startswith(KERNEL)


def labels(payload):
    """Return the label names of a pull request event ``payload``; raise
    ``ValueError`` when it has none in the expected form."""
    try:
        found = payload["pull_request"]["labels"]
    except (KeyError, TypeError):
        raise EventError(
            'the event has no "pull_request" with "labels"'
        ) from None
    if not isinstance(found, list):
        raise EventError('"labels" of the pull request is not a list')
    names = set()
    for label in found:
        if not isinstance(label, dict) or not isinstance(
            label.get("name"), str
        ):
            raise EventError('a label has no string "name"')
        names.add(label["name"])
    return names


def read_labels(path):
    """Return the label names of the event payload file ``path``."""
    with open(path, encoding="utf-8") as file:
        return labels(json.load(file))


def main(argv):
    parser = argparse.ArgumentParser(
        prog="check_changelog.py",
        description="Check that a change to the package changes CHANGES.rst.",
    )
    parser.add_argument("base")
    parser.add_argument("head")
    parser.add_argument("--event", metavar="FILE")
    args = parser.parse_args(argv)
    try:
        names = set() if args.event is None else read_labels(args.event)
    except (OSError, ValueError) as error:
        print(f"{args.event}: {error}", file=sys.stderr)
        return 2
    try:
        merge_base, files = changed_files(args.base, args.head)
    except subprocess.CalledProcessError as error:
        command = " ".join(str(part) for part in error.cmd[1:])
        print(
            f"git {command}: exit {error.returncode}\n{error.stderr.strip()}",
            file=sys.stderr,
        )
        return 2
    package = [path for path in files if in_package(path)]
    print(
        f"merge base {merge_base[:12]}; {len(files)} file(s) changed,"
        f" {len(package)} of the package (src/hmmcraft/ outside its tests,"
        " ext/)"
    )
    for path in package:
        print(f"  {path}")
    if not package:
        print("No file of the package changes.")
    elif CHANGELOG in files:
        print(f"{CHANGELOG} changes.")
    elif LABEL in names:
        print(
            f"{CHANGELOG} does not change; the pull request carries the"
            f" {LABEL} label."
        )
    else:
        print(
            f'{CHANGELOG} does not change. Add a line under "Unreleased" in'
            f" {CHANGELOG}, written as the entries there are"
            " (CONTRIBUTING.md). For a change that needs no line, the"
            f" maintainer may apply the {LABEL} label."
        )
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
