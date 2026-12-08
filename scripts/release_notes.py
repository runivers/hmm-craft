"""
Print the notes of a GitHub release from its CHANGES.rst section.

Usage: ``python3 -I scripts/release_notes.py <version>``. The notes are the
section under the heading ``Version <version>``, from its first line to the
next heading of any level, with the blank lines around it removed and each
RST inline literal (````x````) written as a Markdown code span (```x```),
then a line that says how to install the version and what the release's
files are. They are written to standard output as UTF-8.

The script refuses, with a message on standard error and exit status 1, a
version with no section or with two, an empty section, ``Unreleased``, a
section whose first line is not ``Released on <Month D, YYYY>.``, and a
section of hmmlearn's own history (from ``Version 0.3.3`` down). It also
refuses a backtick that is not part of an inline literal and an RST explicit
markup line (``..``), which Markdown would not show as written. A usage error
exits 2. Standard library only; Python 3.11 or newer.
"""

import argparse
import datetime
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
CHANGELOG = ROOT / "CHANGES.rst"
# CHANGES.rst's preamble: the sections from this heading down are hmmlearn's.
UPSTREAM_FIRST = "Version 0.3.3"
VERSION = re.compile(r"[0-9]+(\.[0-9]+)*([a-z0-9.+]*)")
ADORNMENT = re.compile(r"([!-/:-@\[-`{-~])\1*")
MONTHS = (
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
)
RELEASED = re.compile(
    r"Released on (?P<month>[A-Z][a-z]+) (?P<day>[1-9][0-9]?), "
    r"(?P<year>[0-9]{4})\."
)
LITERAL = re.compile(r"``([^`]+)``")
MARKUP = re.compile(r"\s*\.\.(\s|$)")
INSTALL = (
    "Install with `pip install hmm-craft=={version}`. The files below are the "
    "ones on PyPI for this version; `SHA256SUMS` lists their SHA-256 digests."
)


class NotesError(Exception):
    """A section of CHANGES.rst that cannot be the notes of a release."""


def headings(lines):
    """Return ``(index, title)`` of each section heading in ``lines``.

    A heading is a line that does not start with a space, followed by a line
    of one repeated punctuation character at least as long as it, as RST
    requires of an underline; the level does not matter. A line of
    punctuation alone is never a title.
    """
    found = []
    for i in range(len(lines) - 1):
        title, under = lines[i], lines[i + 1]
        if (
            title.strip()
            and not title[0].isspace()
            and not ADORNMENT.fullmatch(title)
            and ADORNMENT.fullmatch(under)
            and len(under) >= len(title)
        ):
            found.append((i, title))
    return found


def released_on(line):
    """Return the ISO date of a ``Released on <Month D, YYYY>.`` line.

    The month is one of twelve English names, matched exactly, whatever the
    locale; a date that does not exist raises ``NotesError``.
    """
    match = RELEASED.fullmatch(line)
    if not match or match["month"] not in MONTHS:
        raise NotesError(
            f"the section does not start with 'Released on <Month D, YYYY>.':"
            f" {line!r}"
        )
    month = MONTHS.index(match["month"]) + 1
    try:
        day = datetime.date(int(match["year"]), month, int(match["day"]))
    except ValueError as error:
        raise NotesError(f"{line!r}: {error}") from None
    return day.isoformat()


def section(text, version):
    """Return the lines of the section ``Version <version>`` of ``text``.

    The section runs from the line after its underline to the next heading of
    any level, or to the end; the blank lines around it are removed.
    """
    if version == "Unreleased":
        raise NotesError("'Unreleased' is not a released version")
    if not VERSION.fullmatch(version):
        raise NotesError(f"{version!r} is not a version")
    lines = text.splitlines()
    found = headings(lines)
    titles = [title for _, title in found]
    wanted = f"Version {version}"
    if titles.count(wanted) != 1:
        where = "no section" if wanted not in titles else "two sections"
        raise NotesError(f"CHANGES.rst has {where} {wanted!r}")
    if titles.count(UPSTREAM_FIRST) != 1:
        raise NotesError(f"CHANGES.rst has no single {UPSTREAM_FIRST!r}")
    at = titles.index(wanted)
    if at >= titles.index(UPSTREAM_FIRST):
        raise NotesError(f"{wanted!r} is part of hmmlearn's history")
    start = found[at][0] + 2
    end = found[at + 1][0] if at + 1 < len(found) else len(lines)
    body = lines[start:end]
    while body and not body[0].strip():
        body.pop(0)
    while body and not body[-1].strip():
        body.pop()
    if not body:
        raise NotesError(f"the section {wanted!r} is empty")
    return body


def notes(text, version):
    """Return the release notes of ``version`` from the changelog ``text``."""
    body = section(text, version)
    released_on(body[0])
    for line in body:
        if MARKUP.match(line):
            raise NotesError(f"RST markup Markdown does not show: {line!r}")
        if "`" in LITERAL.sub("", line):
            raise NotesError(f"a backtick outside ``...``: {line!r}")
    converted = "\n".join(LITERAL.sub(r"`\1`", line) for line in body)
    return f"{converted}\n\n{INSTALL.format(version=version)}\n"


def main(argv=None):
    """Print the notes of the version given; return the exit status."""
    parser = argparse.ArgumentParser(
        description="Print a version's release notes from CHANGES.rst."
    )
    parser.add_argument("version", help="the version, without the tag's v")
    args = parser.parse_args(argv)
    try:
        text = notes(CHANGELOG.read_text(encoding="utf-8"), args.version)
    except NotesError as error:
        print(f"release_notes.py: {error}", file=sys.stderr)
        return 1
    sys.stdout.buffer.write(text.encode("utf-8"))
    sys.stdout.flush()
    return 0


if __name__ == "__main__":
    sys.exit(main())
