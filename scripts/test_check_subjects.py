"""
Tests of ``scripts/check_subjects.py``, the commit subject check of a pull
request.

Each test builds a small repository in a temporary directory, with git's
global and system configuration and hooks switched off, and runs the check on
a range of it. The subject rule is also tested directly, on ``problems``.

Run with ``python -m pytest scripts/test_check_subjects.py``.
"""

import os
import pathlib
import subprocess
import sys

import check_signoff
import check_subjects
import pytest

SCRIPT = pathlib.Path(check_subjects.__file__).resolve()
ME = ("Ann Example", "ann@example.org")
OTHER = ("Bob Example", "bob@example.org")
BOT = ("dependabot[bot]", "49699333+dependabot[bot]@users.noreply.github.com")
GITHUB = ("GitHub", "noreply@github.com")
# A subject of a commit of hmmlearn, outside the form.
UPSTREAM_SUBJECT = "Fix zero-sum normalization along axis zero"


def _env():
    """Return an environment that reaches no configuration or repository
    outside the test's own."""
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    env.update(GIT_CONFIG_GLOBAL=os.devnull, GIT_CONFIG_NOSYSTEM="1")
    return env


def _git(repo, *args, author=ME, committer=ME):
    env = _env()
    env.update(
        GIT_AUTHOR_NAME=author[0],
        GIT_AUTHOR_EMAIL=author[1],
        GIT_COMMITTER_NAME=committer[0],
        GIT_COMMITTER_EMAIL=committer[1],
    )
    result = subprocess.run(
        ["git", "-C", str(repo), "-c", "core.hooksPath=" + os.devnull, *args],
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip()


def _signoff(who):
    return f"Signed-off-by: {who[0]} <{who[1]}>"


@pytest.fixture
def repo(tmp_path):
    _git(tmp_path, "init", "-q", "-b", "main")
    _commit(tmp_path, "base", "chore: base\n\n" + _signoff(ME))
    return tmp_path


def _commit(repo, name, message, author=ME, committer=ME, cleanup="default"):
    (repo / name).write_text(name + "\n")
    _git(repo, "add", name)
    _git(
        repo,
        "commit",
        "-q",
        "--cleanup=" + cleanup,
        "-m",
        message,
        author=author,
        committer=committer,
    )
    return _git(repo, "rev-parse", "HEAD")


def _check(repo, base, head="HEAD", env=None, text=True):
    return subprocess.run(
        [sys.executable, "-I", str(SCRIPT), base, head],
        cwd=repo,
        env=_env() if env is None else env,
        capture_output=True,
        text=text,
        check=False,
    )


def _branch(repo):
    base = _git(repo, "rev-parse", "HEAD")
    _git(repo, "switch", "-q", "-c", "topic")
    return base


def test_valid_subject_passes(repo):
    """A subject in the form passes."""
    base = _branch(repo)
    _commit(repo, "a", "fix: a\n\nBody.\n\n" + _signoff(ME))
    result = _check(repo, base)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "ok" in result.stdout
    assert "1 commit" in result.stdout


def test_subject_without_a_body_passes(repo):
    """A message that is only a subject passes."""
    base = _branch(repo)
    _commit(repo, "a", "fix: a")
    assert _git(repo, "log", "-1", "--format=%B") == "fix: a"
    result = _check(repo, base)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "ok" in result.stdout


def test_subject_without_a_type_fails(repo):
    """A subject with no type fails and names the commit and the form."""
    base = _branch(repo)
    sha = _commit(repo, "a", "Add a test")
    result = _check(repo, base)
    assert result.returncode == 1
    assert sha[:12] in result.stdout
    assert "not <type>: <description>" in result.stdout


def test_unknown_type_fails(repo):
    """A type outside the seven fails."""
    base = _branch(repo)
    _commit(repo, "a", "build: set the package metadata")
    result = _check(repo, base)
    assert result.returncode == 1
    assert "invalid" in result.stdout


@pytest.mark.parametrize(
    ("length", "code"),
    [(71, 0), (72, 1), (100, 1)],
    ids=["71-passes", "72-fails", "100-fails"],
)
def test_subject_length(repo, length, code):
    """A subject passes at 71 characters and fails from 72."""
    base = _branch(repo)
    _commit(repo, "a", "fix: " + "a" * (length - 5))
    result = _check(repo, base)
    assert result.returncode == code, result.stdout + result.stderr
    if code:
        assert f"{length} characters, more than 71" in result.stdout
    else:
        assert "ok" in result.stdout


def test_length_counts_characters_not_bytes(repo):
    """The limit counts characters: 71 of them in 136 bytes pass."""
    base = _branch(repo)
    _commit(repo, "a", "docs: " + "é" * 65)
    result = _check(repo, base)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "ok" in result.stdout


def test_one_bad_commit_among_good_ones_fails(repo):
    """One bad subject fails the range and the bad commit is named."""
    base = _branch(repo)
    _commit(repo, "a", "fix: a")
    bad = _commit(repo, "b", "fix b")
    _commit(repo, "c", "fix: c")
    result = _check(repo, base)
    assert result.returncode == 1
    assert bad[:12] in result.stdout
    assert "1 of 3" in result.stdout


def test_subject_is_the_first_line_only(repo):
    """A form on a later line does not stand for the subject."""
    base = _branch(repo)
    _commit(repo, "a", "Bad subject\n\nfix: a")
    result = _check(repo, base)
    assert result.returncode == 1
    assert "invalid" in result.stdout


def test_empty_first_line_fails(repo):
    """An empty first line fails, though git's %s would skip it."""
    base = _branch(repo)
    _commit(repo, "a", "\nfix: a", cleanup="verbatim")
    result = _check(repo, base)
    assert result.returncode == 1, result.stdout + result.stderr
    assert "the first line is empty" in result.stdout


def test_empty_message_fails(repo):
    """An empty message fails with a verdict, not a traceback."""
    base = _branch(repo)
    (repo / "a").write_text("a\n")
    _git(repo, "add", "a")
    _git(repo, "commit", "-q", "--allow-empty-message", "-m", "")
    result = _check(repo, base)
    assert result.returncode == 1, result.stdout + result.stderr
    assert "Traceback" not in result.stderr
    assert "the first line is empty" in result.stdout


def test_crlf_message_passes(repo):
    """A carriage return ending the subject line is not part of it."""
    base = _branch(repo)
    _commit(repo, "a", "fix: a\r\n\r\nBody.\r\n", cleanup="verbatim")
    stored = subprocess.run(
        ["git", "-C", str(repo), "cat-file", "-p", "HEAD"],
        env=_env(),
        check=True,
        capture_output=True,
    ).stdout
    assert b"\r\n" in stored
    result = _check(repo, base)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "ok" in result.stdout


def test_carriage_return_inside_the_subject_does_not_end_it(repo):
    """Only a newline ends the subject: a carriage return within the first
    line leaves the rest of the line in it, and its length counts."""
    base = _branch(repo)
    _commit(repo, "a", "fix: a\r" + "x" * 80, cleanup="verbatim")
    result = _check(repo, base)
    assert result.returncode == 1, result.stdout + result.stderr
    assert "87 characters, more than 71" in result.stdout


def test_merge_commit_skipped(repo):
    """A merge commit is not checked."""
    base = _branch(repo)
    _commit(repo, "a", "fix: a")
    _git(repo, "switch", "-q", "main")
    _commit(repo, "m", "fix: m")
    _git(repo, "switch", "-q", "topic")
    _git(repo, "merge", "-q", "--no-ff", "--no-edit", "main")
    result = _check(repo, base)
    assert result.returncode == 0, result.stdout
    assert "2 commit" in result.stdout


def test_dependabot_commit_exempt(repo):
    """Dependabot's own commit is exempt from the form."""
    base = _branch(repo)
    _commit(repo, "a", "Bump the actions group", author=BOT, committer=GITHUB)
    result = _check(repo, base)
    assert result.returncode == 0, result.stdout
    assert "exempt" in result.stdout
    assert "(dependabot[bot])" in result.stdout


def test_dependabot_author_with_another_committer_not_exempt(repo):
    """Anyone can set the author, so GitHub as committer is required."""
    base = _branch(repo)
    _commit(repo, "a", "Bump the actions group", author=BOT, committer=OTHER)
    assert _check(repo, base).returncode == 1


def test_dependabot_identities_equal_check_signoffs():
    """The two scripts exempt the same identities."""
    assert check_subjects.EXEMPT_IDENTITIES == check_signoff.EXEMPT_IDENTITIES


def test_cherry_pick_x_commit_exempt(repo):
    """A commit taken with git cherry-pick -x keeps its upstream subject."""
    _git(repo, "switch", "-q", "-c", "upstream")
    upstream = _commit(
        repo, "u", UPSTREAM_SUBJECT, author=OTHER, committer=OTHER
    )
    _git(repo, "switch", "-q", "main")
    base = _branch(repo)
    _git(repo, "cherry-pick", "-x", upstream, author=OTHER, committer=ME)
    stored = _git(repo, "log", "-1", "--format=%B").split("\n")
    assert f"(cherry picked from commit {upstream})" in stored
    result = _check(repo, base)
    assert result.returncode == 0, result.stdout + result.stderr
    assert f"(cherry-pick of {upstream[:12]})" in result.stdout


def test_cherry_pick_line_with_a_short_hash_not_exempt(repo):
    """The line needs the full 40-character hash."""
    base = _branch(repo)
    message = (
        UPSTREAM_SUBJECT + "\n\n(cherry picked from commit " + "a" * 7 + ")"
    )
    _commit(repo, "a", message)
    assert _check(repo, base).returncode == 1


@pytest.mark.parametrize(
    "line",
    [
        "See (cherry picked from commit " + "a" * 40 + ")",
        "(cherry picked from commit " + "a" * 40 + ") ",
        "(cherry picked from commit " + "A" * 40 + ")",
        "(cherry-picked from commit " + "a" * 40 + ")",
    ],
    ids=["prefix", "trailing-space", "upper-case", "hyphen"],
)
def test_cherry_pick_line_must_be_exact(repo, line):
    """Only the exact line, on a line of its own, exempts a subject."""
    base = _branch(repo)
    _commit(
        repo, "a", UPSTREAM_SUBJECT + "\n\n" + line + "\n", cleanup="verbatim"
    )
    assert _check(repo, base).returncode == 1


@pytest.mark.parametrize(
    ("subject", "passes"),
    [
        *[(f"{t}: a", True) for t in check_subjects.TYPES],
        ("fix: run the k-means start on one thread", True),
        ("", False),
        ("a fix", False),
        ("Fix: a", False),
        ("fix(ci): a", False),
        ("fix!: a", False),
        ("build: a", False),
        ("fix:a", False),
        ("fix: ", False),
        ("fix:  a", False),
        ("fix : a", False),
        (" fix: a", False),
    ],
    ids=lambda value: repr(value) if isinstance(value, str) else str(value),
)
def test_problems(subject, passes):
    """``problems`` is empty exactly for a subject in the form."""
    assert (check_subjects.problems(subject) == []) is passes


def test_problems_reports_type_and_length_together():
    """A subject with both faults gets both reasons."""
    assert len(check_subjects.problems("build: " + "a" * 70)) == 2


def test_empty_range_passes(repo):
    """A range with no commit passes."""
    head = _git(repo, "rev-parse", "HEAD")
    result = _check(repo, head, head)
    assert result.returncode == 0
    assert "0 commit" in result.stdout


def test_unknown_revision_prints_git_error_as_text(repo):
    """On an unknown revision, git's error is printed as text, not as the
    representation of bytes."""
    result = _check(repo, "0" * 40, "HEAD", env={**_env(), "LC_ALL": "C"})
    assert result.returncode == 2
    assert result.stderr.startswith("fatal: "), result.stderr


def test_wrong_arguments_are_an_error(repo):
    """One argument instead of two exits 2."""
    result = subprocess.run(
        [sys.executable, "-I", str(SCRIPT), "HEAD"],
        cwd=repo,
        env=_env(),
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 2
