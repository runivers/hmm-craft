"""
Tests of ``scripts/release_notes.py``, and of the version CITATION.cff gives.

The section rules run on small changelogs written here. The real
``CHANGES.rst`` must give notes for each of the fork's versions, and
``CITATION.cff``'s top-level ``version`` and ``date-released`` must be the
newest ``Version`` heading of ``CHANGES.rst`` and its ``Released on`` date
(``RELEASING.md``, "Making a release", step 1). Both files are read as text:
no YAML parser is needed or installed in the floor environment.

Run with ``python -m pytest scripts/test_release_notes.py``.
"""

import pathlib
import re

import pytest
import release_notes

ROOT = pathlib.Path(__file__).resolve().parent.parent
CITATION = ROOT / "CITATION.cff"
# Column 0 only: the references list holds hmmlearn's own version, indented.
TOP_KEY = re.compile(r'^(version|date-released): "([^"]*)"$', re.MULTILINE)
INSTALL = (
    "Install with `pip install hmm-craft=={}`. The files below are the "
    "ones on PyPI for this version; `SHA256SUMS` lists their SHA-256 digests."
)
UPSTREAM = """\
Version 0.3.3
~~~~~~~~~~~~~

Released on October 31, 2024.

- Provide wheels compatible with numpy 2.

Version 0.3.2
-------------

Released on March 1st, 2024.

- An old entry.
"""


def changelog(*sections):
    """Return a changelog with the given sections, then hmmlearn's."""
    head = "hmm-craft Changelog\n===================\n\nA preamble.\n\n"
    return head + "".join(sections) + UPSTREAM


def version(number, *lines, released="Released on May 4, 2026."):
    """Return a ``Version <number>`` section with the given lines."""
    title = f"Version {number}"
    body = "".join(f"{line}\n" for line in lines)
    return f"{title}\n{'~' * len(title)}\n\n{released}\n\n{body}\n"


def citation_keys(text):
    """Return CITATION.cff's top-level quoted ``version`` and
    ``date-released``, each found exactly once at column 0."""
    keys = {}
    for key, value in TOP_KEY.findall(text):
        assert key not in keys, f"CITATION.cff: {key} appears twice"
        keys[key] = value
    return keys


def test_notes_are_the_section_then_the_install_line():
    text = changelog(
        version("1.1.0", "- Added: ``x``."),
        version("1.0.0", "- Fixed: ``y`` and ``z``.", "  Second line."),
    )
    assert release_notes.notes(text, "1.0.0") == (
        "Released on May 4, 2026.\n\n- Fixed: `y` and `z`.\n"
        "  Second line.\n\n" + INSTALL.format("1.0.0") + "\n"
    )


@pytest.mark.parametrize("under", ["~", "-", "=", "^"])
def test_a_section_ends_at_the_next_heading_of_any_level(under):
    later = "Notes\n" + under * 5 + "\n\nNot part of it.\n\n"
    text = changelog(version("1.0.0", "- One."), later)
    assert release_notes.notes(text, "1.0.0") == (
        "Released on May 4, 2026.\n\n- One.\n\n"
        + INSTALL.format("1.0.0")
        + "\n"
    )


def test_the_last_section_of_the_fork_ends_at_hmmlearns_first():
    text = changelog(version("1.0.0", "- A."))
    assert release_notes.section(text, "1.0.0") == [
        "Released on May 4, 2026.",
        "",
        "- A.",
    ]


@pytest.mark.parametrize("count", [0, 2], ids=["none", "two"])
def test_a_changelog_without_one_hmmlearn_first_heading_is_refused(count):
    text = changelog(version("1.0.0", "- A."))
    if count == 0:
        text = text.replace("0.3.3", "0.3.4")
    else:
        text += UPSTREAM.replace("0.3.2", "0.3.1")
    with pytest.raises(release_notes.NotesError, match="no single"):
        release_notes.notes(text, "1.0.0")


@pytest.mark.parametrize(
    "lines",
    [
        ("- A.", "--"),
        ("- A.", "  x", "~~~"),
        ("- A.", "", "----", "----"),
    ],
    ids=["short-underline", "indented-title", "title-of-punctuation"],
)
def test_lines_rst_does_not_read_as_a_heading_stay_in_the_section(lines):
    text = changelog(version("1.0.0", *lines))
    assert release_notes.section(text, "1.0.0") == [
        "Released on May 4, 2026.",
        "",
        *lines,
    ]


@pytest.mark.parametrize(
    ("number", "message"),
    [
        ("2.0.0", "no section 'Version 2.0.0'"),
        ("1.0.0", "two sections 'Version 1.0.0'"),
        ("Unreleased", "'Unreleased' is not a released version"),
        ("v1.0.0", "'v1.0.0' is not a version"),
        ("0.3.3", "part of hmmlearn's history"),
        ("0.3.2", "part of hmmlearn's history"),
    ],
    ids=["missing", "twice", "unreleased", "tag", "upstream", "older"],
)
def test_a_version_without_one_section_of_the_fork_is_refused(number, message):
    text = changelog(
        "Unreleased\n~~~~~~~~~~\n\n- Next.\n\n",
        version("1.0.0", "- A."),
        version("1.0.0", "- B."),
    )
    with pytest.raises(release_notes.NotesError, match=re.escape(message)):
        release_notes.notes(text, number)


@pytest.mark.parametrize(
    ("section", "message"),
    [
        ("Version 1.0.0\n~~~~~~~~~~~~~\n\n\n", "is empty"),
        (version("1.0.0", "- A.", released=""), "Released on"),
        (
            version("1.0.0", released="Released on 4 May, 2026."),
            "Released on",
        ),
        (
            version("1.0.0", released="Released on Mai 4, 2026."),
            "Released on",
        ),
        (
            version("1.0.0", released="Released on May 1st, 2026."),
            "Released on",
        ),
        (
            version("1.0.0", released="Released on May 04, 2026."),
            "Released on",
        ),
        (
            version("1.0.0", released="Released on February 30, 2026."),
            "day is out of range",
        ),
        (version("1.0.0", "- See `link`_."), "backtick"),
        (version("1.0.0", "- A :class:`x`."), "backtick"),
        (version("1.0.0", "- A ``literal", "  over two lines``."), "backtick"),
        (version("1.0.0", "- A.", "", ".. note:: hidden"), "markup"),
        (version("1.0.0", "- A.", "  ..", "  comment"), "markup"),
    ],
    ids=[
        "empty",
        "no-released-line",
        "day-first",
        "month-not-english",
        "ordinal-day",
        "day-with-leading-zero",
        "no-such-day",
        "link",
        "role",
        "literal-over-two-lines",
        "directive",
        "comment",
    ],
)
def test_a_section_markdown_would_not_show_as_written_is_refused(
    section, message
):
    with pytest.raises(release_notes.NotesError, match=message):
        release_notes.notes(changelog(section), "1.0.0")


@pytest.mark.parametrize(
    ("line", "date"),
    [
        ("Released on January 1, 2027.", "2027-01-01"),
        ("Released on November 18, 2026.", "2026-11-18"),
        ("Released on December 5, 2026.", "2026-12-05"),
    ],
)
def test_released_on_gives_the_iso_date(line, date):
    assert release_notes.released_on(line) == date


def test_main_prints_the_notes_and_refuses_with_status_1(capsysbinary):
    assert release_notes.main(["0.6.0"]) == 0
    out, err = capsysbinary.readouterr()
    assert out.startswith(b"Released on December 5, 2026.\n\n- Fixed: `fit`")
    assert out.endswith(INSTALL.format("0.6.0").encode() + b"\n")
    assert err == b""
    assert release_notes.main(["0.0.1"]) == 1
    out, err = capsysbinary.readouterr()
    assert out == b""
    assert b"no section 'Version 0.0.1'" in err


def _fork_versions():
    """Return the fork's versions in CHANGES.rst, newest first.

    Read with a pattern of this file, not the script's heading rule, so that
    a broken script fails these rows instead of their collection.
    """
    text = release_notes.CHANGELOG.read_text(encoding="utf-8")
    found = re.findall(r"^Version (\S+)\n~+$", text, re.MULTILINE)
    return found[: found.index("0.3.3")] if "0.3.3" in found else found


@pytest.mark.parametrize("number", _fork_versions())
def test_every_version_of_the_fork_has_notes(number):
    text = release_notes.CHANGELOG.read_text(encoding="utf-8")
    assert release_notes.notes(text, number)


def test_the_fork_has_released_versions():
    assert "0.6.0" in _fork_versions()
    assert "0.3.3" not in _fork_versions()


def test_citation_keys_are_read_at_column_0_only():
    text = (
        'cff-version: 1.2.0\nversion: "1.2.3"\ndate-released: "2026-05-04"\n'
        "references:\n  - type: software\n    version: 0.3.3\n"
        '    version: "0.3.3"\n'
    )
    assert citation_keys(text) == {
        "version": "1.2.3",
        "date-released": "2026-05-04",
    }
    assert citation_keys("references:\n  version: 0.3.3\n") == {}
    assert citation_keys("version: 1.2.3\n") == {}


def test_citation_gives_the_newest_version_and_its_date():
    text = release_notes.CHANGELOG.read_text(encoding="utf-8")
    newest = _fork_versions()[0]
    date = release_notes.released_on(release_notes.section(text, newest)[0])
    assert citation_keys(CITATION.read_text(encoding="utf-8")) == {
        "version": newest,
        "date-released": date,
    }
