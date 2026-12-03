"""
Tests of ``scripts/check_changelog.py``, the changelog check of a pull request.

The git tests build a small repository in a temporary directory, with git's
global and system configuration and hooks switched off, and run the check on
a range of it. The prefix rule is tested directly.

Run with ``python -m pytest scripts/test_check_changelog.py``.
"""

import json
import os
import pathlib
import subprocess
import sys

import check_changelog
import pytest

SCRIPT = pathlib.Path(check_changelog.__file__).resolve()
ME = ("Ann Example", "ann@example.org")
HMM = "src/hmmcraft/hmm.py"
TEST_HMM = "src/hmmcraft/tests/test_hmm.py"
KERNEL = "ext/_hmmc.cpp"
FILES = [
    HMM,
    TEST_HMM,
    KERNEL,
    "CHANGES.rst",
    "README.rst",
    "doc/index.rst",
    ".github/workflows/ci.yml",
    "scripts/check_x.py",
    "examples/plot_x.py",
]


def _env():
    """Return an environment that reaches no configuration or repository
    outside the test's own."""
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    env.update(GIT_CONFIG_GLOBAL=os.devnull, GIT_CONFIG_NOSYSTEM="1")
    env.update(
        GIT_AUTHOR_NAME=ME[0],
        GIT_AUTHOR_EMAIL=ME[1],
        GIT_COMMITTER_NAME=ME[0],
        GIT_COMMITTER_EMAIL=ME[1],
    )
    return env


def _git(repo, *args):
    result = subprocess.run(
        ["git", "-C", str(repo), "-c", "core.hooksPath=" + os.devnull, *args],
        env=_env(),
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip()


def _body(name):
    """Several lines of distinct content, so that git sees a rename."""
    return "".join(f"{name} line {i}\n" for i in range(12))


def _write(repo, name, text=None):
    path = repo / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(_body(name) if text is None else text, encoding="utf-8")


def _commit(repo, message="change"):
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", message)
    return _git(repo, "rev-parse", "HEAD")


@pytest.fixture
def repo(tmp_path):
    _git(tmp_path, "init", "-q", "-b", "main")
    for name in FILES:
        _write(tmp_path, name)
    _commit(tmp_path, "base")
    return tmp_path


def _branch(repo):
    base = _git(repo, "rev-parse", "HEAD")
    _git(repo, "switch", "-q", "-c", "topic")
    return base


def _event(tmp_path, *names):
    path = tmp_path.parent / (tmp_path.name + "_event.json")
    payload = {"pull_request": {"labels": [{"name": n} for n in names]}}
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def _check(repo, base, head="HEAD", event=None):
    args = [sys.executable, "-I", str(SCRIPT), base]
    if head is not None:
        args.append(head)
    if event is not None:
        args += ["--event", str(event)]
    return subprocess.run(
        args,
        cwd=repo,
        env=_env(),
        capture_output=True,
        text=True,
        check=False,
    )


def test_package_change_without_changelog_fails(repo):
    base = _branch(repo)
    _write(repo, HMM, "changed\n")
    _commit(repo)
    result = _check(repo, base, event=_event(repo))
    assert result.returncode == 1, result.stdout + result.stderr
    for text in (HMM, "CHANGES.rst", "no-changelog"):
        assert text in result.stdout


def test_package_change_with_changelog_passes(repo):
    base = _branch(repo)
    _write(repo, HMM, "changed\n")
    _write(repo, "CHANGES.rst", "changed\n")
    _commit(repo)
    result = _check(repo, base, event=_event(repo))
    assert result.returncode == 0, result.stdout + result.stderr


def test_kernel_change_without_changelog_fails(repo):
    base = _branch(repo)
    _write(repo, KERNEL, "changed\n")
    _commit(repo)
    result = _check(repo, base, event=_event(repo))
    assert result.returncode == 1, result.stdout + result.stderr
    assert KERNEL in result.stdout


@pytest.mark.parametrize(
    "path",
    [
        pytest.param(TEST_HMM, id="tests"),
        pytest.param("doc/index.rst", id="docs"),
        pytest.param("README.rst", id="readme"),
        pytest.param(".github/workflows/ci.yml", id="workflow"),
        pytest.param("scripts/check_x.py", id="script"),
        pytest.param("examples/plot_x.py", id="example"),
    ],
)
def test_change_outside_the_package_passes(repo, path):
    base = _branch(repo)
    _write(repo, path, "changed\n")
    _commit(repo)
    result = _check(repo, base, event=_event(repo))
    assert result.returncode == 0, result.stdout + result.stderr


def test_changelog_change_alone_passes(repo):
    base = _branch(repo)
    _write(repo, "CHANGES.rst", "changed\n")
    _commit(repo)
    result = _check(repo, base, event=_event(repo))
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize("kind", ["added", "deleted"])
def test_added_or_deleted_package_file_counts(repo, kind):
    base = _branch(repo)
    if kind == "added":
        _write(repo, "src/hmmcraft/new.py")
    else:
        (repo / HMM).unlink()
    _commit(repo)
    result = _check(repo, base, event=_event(repo))
    assert result.returncode == 1, result.stdout + result.stderr


@pytest.mark.parametrize(
    ("old", "new", "code"),
    [
        pytest.param(HMM, "src/hmmcraft/tests/hmm.py", 1, id="out-of-package"),
        pytest.param(
            TEST_HMM, "src/hmmcraft/test_hmm.py", 1, id="into-package"
        ),
        pytest.param(KERNEL, "doc/_hmmc.cpp", 1, id="kernel-out"),
        pytest.param(
            TEST_HMM, "src/hmmcraft/tests/test_hmm2.py", 0, id="within-tests"
        ),
    ],
)
def test_rename_counts_under_both_names(repo, old, new, code):
    base = _branch(repo)
    (repo / new).parent.mkdir(parents=True, exist_ok=True)
    (repo / old).rename(repo / new)
    head = _commit(repo)
    status = _git(repo, "diff", "--name-status", "-M", base, head)
    assert status.startswith("R"), status
    result = _check(repo, base, event=_event(repo))
    assert result.returncode == code, result.stdout + result.stderr


def test_label_lets_a_package_change_pass(repo):
    base = _branch(repo)
    _write(repo, HMM, "changed\n")
    _commit(repo)
    result = _check(repo, base, event=_event(repo, "no-changelog"))
    assert result.returncode == 0, result.stdout + result.stderr
    assert "no-changelog" in result.stdout


@pytest.mark.parametrize(
    "label",
    [
        pytest.param("documentation", id="other"),
        pytest.param("No-Changelog", id="case"),
        pytest.param("changelog", id="prefix"),
    ],
)
def test_other_labels_do_not(repo, label):
    base = _branch(repo)
    _write(repo, HMM, "changed\n")
    _commit(repo)
    result = _check(repo, base, event=_event(repo, label))
    assert result.returncode == 1, result.stdout + result.stderr


def test_without_an_event_no_label_is_read(repo):
    base = _branch(repo)
    _write(repo, HMM, "changed\n")
    _commit(repo)
    result = _check(repo, base)
    assert result.returncode == 1, result.stdout + result.stderr


def test_change_on_the_base_after_the_branch_point_is_not_counted(repo):
    base = _branch(repo)
    _write(repo, "README.rst", "changed\n")
    _commit(repo)
    _git(repo, "switch", "-q", "main")
    _write(repo, HMM, "changed on main\n")
    main_tip = _commit(repo)
    result = _check(repo, main_tip, "topic", event=_event(repo))
    assert result.returncode == 0, result.stdout + result.stderr
    assert base != main_tip


def test_base_merged_into_the_branch_is_not_counted(repo):
    _branch(repo)
    _write(repo, "README.rst", "changed\n")
    _commit(repo)
    _git(repo, "switch", "-q", "main")
    _write(repo, HMM, "changed on main\n")
    main_tip = _commit(repo)
    _git(repo, "switch", "-q", "topic")
    _git(repo, "merge", "-q", "--no-ff", "-m", "merge main", "main")
    result = _check(repo, main_tip, "topic", event=_event(repo))
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize(
    ("path", "code"),
    [
        pytest.param("src/hmmcraft/a b é.py", 1, id="package"),
        pytest.param("src/hmmcraft/tests/a b é.py", 0, id="tests"),
    ],
)
def test_package_path_with_space_and_non_ascii(repo, path, code):
    base = _branch(repo)
    _write(repo, path, "changed\n")
    _commit(repo)
    result = _check(repo, base, event=_event(repo))
    assert result.returncode == code, result.stdout + result.stderr
    if code:
        assert path in result.stdout


@pytest.mark.parametrize(
    ("path", "expected"),
    [
        ("src/hmmcraft/hmm.py", True),
        ("src/hmmcraft/tests/x.py", False),
        ("src/hmmcraft/tests/conftest.py", False),
        ("src/hmmcraft/testsuite.py", True),
        ("src/hmmcraft_x/a.py", False),
        ("ext/_hmmc.cpp", True),
        ("doc/ext/a.py", False),
        ("extras/a.cpp", False),
        ("CHANGES.rst", False),
        ("hmmcraft/hmm.py", False),
    ],
)
def test_in_package(path, expected):
    assert check_changelog.in_package(path) is expected


@pytest.mark.parametrize(
    "event",
    [
        pytest.param(None, id="missing"),
        pytest.param("not json", id="not-json"),
        pytest.param({"action": "opened"}, id="no-pull-request"),
        pytest.param(
            {"pull_request": {"labels": "x"}}, id="labels-not-a-list"
        ),
        pytest.param(
            {"pull_request": {"labels": [{"id": 1}]}}, id="label-without-name"
        ),
    ],
)
def test_unreadable_event_is_an_error(repo, event):
    base = _branch(repo)
    _write(repo, HMM, "changed\n")
    _commit(repo)
    path = repo.parent / (repo.name + "_bad.json")
    if isinstance(event, str):
        path.write_text(event, encoding="utf-8")
    elif event is not None:
        path.write_text(json.dumps(event), encoding="utf-8")
    result = _check(repo, base, event=path)
    assert result.returncode == 2, result.stdout + result.stderr
    assert "Traceback" not in result.stderr


def test_event_is_read_when_no_package_file_changes(repo):
    base = _branch(repo)
    _write(repo, "README.rst", "changed\n")
    _commit(repo)
    path = repo.parent / (repo.name + "_bad.json")
    path.write_text(json.dumps({"action": "opened"}), encoding="utf-8")
    result = _check(repo, base, event=path)
    assert result.returncode == 2, result.stdout + result.stderr


def test_unknown_revision_is_an_error(repo):
    result = _check(repo, "0" * 40)
    assert result.returncode == 2, result.stdout + result.stderr
    assert "Traceback" not in result.stderr


def test_unrelated_histories_are_an_error(repo):
    _git(repo, "switch", "-q", "--orphan", "other")
    _write(repo, "unrelated.txt")
    _commit(repo, "orphan")
    result = _check(repo, "main", "other")
    assert result.returncode == 2, result.stdout + result.stderr
    assert "Traceback" not in result.stderr


def test_wrong_arguments_are_an_error(repo):
    result = _check(repo, "main", head=None)
    assert result.returncode == 2


def test_empty_range_passes(repo):
    head = _git(repo, "rev-parse", "HEAD")
    result = _check(repo, head, head, event=_event(repo))
    assert result.returncode == 0, result.stdout + result.stderr
