"""
Tests of ``scripts/check_sdist.py``, the sdist's files against git's.

Each case builds a small repository in a temporary directory, with git's
global and system configuration and hooks switched off, and writes a real
``.tar.gz`` with ``tarfile``, so the script reads the same kind of input it
gets in CI. Nothing is built or downloaded.

Run with ``python -m pytest scripts/test_check_sdist.py``.
"""

import io
import os
import pathlib
import subprocess
import sys
import tarfile

import check_sdist
import pytest

SCRIPT = pathlib.Path(check_sdist.__file__).resolve()
TOP = "hmm_craft-1.0"
TRACKED = ("README", "pkg/a.py", "pkg/b.txt")


def _env(**extra):
    """Return an environment that reaches no configuration or repository
    outside the test's own."""
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    env.update(GIT_CONFIG_GLOBAL=os.devnull, GIT_CONFIG_NOSYSTEM="1", **extra)
    return env


def _git(repo, *args):
    subprocess.run(
        ["git", "-C", str(repo), "-c", "core.hooksPath=" + os.devnull, *args],
        env=_env(),
        check=True,
        capture_output=True,
    )


@pytest.fixture
def repo(tmp_path):
    """A repository whose index holds ``TRACKED`` (nothing is committed:
    ``git ls-files`` reads the index)."""
    root = tmp_path / "repo"
    root.mkdir()
    _git(root, "init", "-q", "-b", "main")
    for name in TRACKED:
        path = root / name
        path.parent.mkdir(exist_ok=True)
        path.write_text("x\n")
    _git(root, "add", "--", *TRACKED)
    return root


def _sdist(path, members=None, top=TOP, dirs=None):
    """Write a ``.tar.gz`` at ``path`` and return it.

    ``members`` is a list of names or ``(name, tarfile type)`` pairs, by
    default the tracked files and ``GENERATED``. ``dirs`` are the directory
    entries, by default the top, ``pkg`` and the egg-info directory.
    """
    if members is None:
        members = [f"{top}/{n}" for n in (*TRACKED, *check_sdist.GENERATED)]
    if dirs is None:
        dirs = [top, f"{top}/pkg", f"{top}/src/hmm_craft.egg-info"]
    with tarfile.open(path, "w:gz") as tar:
        for name in dirs:
            info = tarfile.TarInfo(name)
            info.type = tarfile.DIRTYPE
            info.mode = 0o755
            tar.addfile(info)
        for member in members:
            name, kind = (
                member
                if isinstance(member, tuple)
                else (member, tarfile.REGTYPE)
            )
            info = tarfile.TarInfo(name)
            info.type = kind
            if kind in (tarfile.SYMTYPE, tarfile.LNKTYPE):
                info.linkname = "target"
            tar.addfile(
                info, io.BytesIO(b"") if kind == tarfile.REGTYPE else None
            )
    return path


def _run(repo, *sdists, args=(), cwd=None, env=None):
    cmd = [sys.executable, "-I", str(SCRIPT), *map(str, sdists)]
    if repo is not None:
        cmd += ["--root", str(repo)]
    cmd += list(args)
    return subprocess.run(
        cmd,
        cwd=cwd,
        env=env or _env(),
        check=False,
        capture_output=True,
        text=True,
    )


def _lines(result):
    """The difference lines of stderr, without the summary."""
    return result.stderr.splitlines()[:-1]


@pytest.mark.parametrize("top", [TOP, "other-9"])
def test_an_sdist_of_the_tracked_and_generated_files_passes(
    repo, tmp_path, top
):
    """The top directory is stripped and not compared; directory entries
    are skipped; every ``GENERATED`` file is accepted though untracked."""
    members = [f"{top}/{n}" for n in (*TRACKED, *check_sdist.GENERATED)]
    sdist = _sdist(tmp_path / "s.tar.gz", members, top=top)
    result = _run(repo, sdist)
    assert result.returncode == 0, result.stderr
    assert "no difference" in result.stdout
    assert f"{len(TRACKED)} tracked by git" in result.stdout
    assert (
        f"{len(check_sdist.GENERATED)} written by the build" in result.stdout
    )


def test_a_member_git_does_not_track_fails_and_is_named(repo, tmp_path):
    """A file in the sdist that git does not track is a difference."""
    members = [f"{TOP}/{n}" for n in (*TRACKED, *check_sdist.GENERATED)]
    sdist = _sdist(tmp_path / "s.tar.gz", [*members, f"{TOP}/pkg/c.py"])
    result = _run(repo, sdist)
    assert result.returncode == 1
    assert "pkg/c.py: in the sdist, not tracked by git" in result.stderr


def test_a_tracked_file_missing_from_the_sdist_fails_and_is_named(
    repo, tmp_path
):
    """A tracked file the sdist lacks is a difference."""
    members = [
        f"{TOP}/{n}"
        for n in (*TRACKED, *check_sdist.GENERATED)
        if n != "pkg/a.py"
    ]
    result = _run(repo, _sdist(tmp_path / "s.tar.gz", members))
    assert result.returncode == 1
    assert "pkg/a.py: tracked by git, not in the sdist" in result.stderr


@pytest.mark.parametrize(
    "missing", ["PKG-INFO", "src/hmm_craft.egg-info/SOURCES.txt"]
)
def test_a_generated_file_missing_fails(repo, tmp_path, missing):
    """A ``GENERATED`` file absent from the sdist is a difference."""
    members = [
        f"{TOP}/{n}"
        for n in (*TRACKED, *check_sdist.GENERATED)
        if n != missing
    ]
    result = _run(repo, _sdist(tmp_path / "s.tar.gz", members))
    assert result.returncode == 1
    assert f"{missing}: written by the build (GENERATED)" in result.stderr


def test_differences_are_printed_one_per_line_sorted(repo, tmp_path):
    """One line per difference, sorted, then one summary line."""
    members = [
        f"{TOP}/{n}"
        for n in (*TRACKED, *check_sdist.GENERATED)
        if n != "pkg/a.py"
    ]
    members += [f"{TOP}/z.txt", f"{TOP}/a0.txt"]
    result = _run(repo, _sdist(tmp_path / "s.tar.gz", members))
    assert result.returncode == 1
    lines = _lines(result)
    assert len(lines) == 3
    assert lines == sorted(lines)
    assert result.stderr.splitlines()[-1].startswith("3 difference(s)")


@pytest.mark.parametrize(
    ("members", "dirs"),
    [
        pytest.param(None, [TOP, "b-1.0"], id="second-directory"),
        pytest.param(["PKG-INFO"], [TOP], id="file-beside-directory"),
        pytest.param([], [], id="empty-archive"),
    ],
)
def test_more_than_one_top_level_entry_fails(repo, tmp_path, members, dirs):
    """Exactly one top-level entry is expected, and it is a directory."""
    if members is None:
        members = [
            f"{TOP}/{n}" for n in (*TRACKED, *check_sdist.GENERATED)
        ] + ["b-1.0/x"]
    elif members:
        members = [
            *(f"{TOP}/{n}" for n in (*TRACKED, *check_sdist.GENERATED)),
            *members,
        ]
    result = _run(repo, _sdist(tmp_path / "s.tar.gz", members, dirs=dirs))
    assert result.returncode == 1
    assert "top level:" in result.stderr


def test_a_file_outside_any_directory_fails(repo, tmp_path):
    """A regular file at the top level is a difference."""
    sdist = _sdist(tmp_path / "s.tar.gz", ["README"], dirs=[])
    result = _run(repo, sdist)
    assert result.returncode == 1
    assert "README: a file outside the top directory" in result.stderr


@pytest.mark.parametrize(
    ("kind", "word"),
    [
        (tarfile.SYMTYPE, "symbolic link"),
        (tarfile.LNKTYPE, "hard link"),
        (tarfile.FIFOTYPE, "FIFO"),
        (tarfile.CHRTYPE, "character device"),
    ],
    ids=["symlink", "hardlink", "fifo", "chardev"],
)
def test_a_member_that_is_not_a_regular_file_fails(repo, tmp_path, kind, word):
    """A tracked name that is not a regular file is caught by its type."""
    members = [
        f"{TOP}/{n}"
        for n in (*TRACKED, *check_sdist.GENERATED)
        if n != "README"
    ]
    members.append((f"{TOP}/README", kind))
    result = _run(repo, _sdist(tmp_path / "s.tar.gz", members))
    assert result.returncode == 1
    assert f"not a regular file ({word})" in result.stderr


@pytest.mark.parametrize(
    "name",
    [f"{TOP}/../x", f"{TOP}/./x", f"{TOP}//x", "/x"],
    ids=["dotdot", "dot", "double-slash", "absolute"],
)
def test_an_unsafe_member_name_fails(repo, tmp_path, name):
    """A name with an empty, ``.`` or ``..`` part is a difference."""
    members = [f"{TOP}/{n}" for n in (*TRACKED, *check_sdist.GENERATED)]
    result = _run(repo, _sdist(tmp_path / "s.tar.gz", [*members, name]))
    assert result.returncode == 1
    assert "unsafe member name" in result.stderr


def test_a_member_listed_twice_fails(repo, tmp_path):
    """The same path twice in the archive is a difference."""
    members = [f"{TOP}/{n}" for n in (*TRACKED, *check_sdist.GENERATED)]
    result = _run(
        repo, _sdist(tmp_path / "s.tar.gz", [*members, f"{TOP}/pkg/a.py"])
    )
    assert result.returncode == 1
    assert "pkg/a.py: in the sdist 2 times" in result.stderr


def test_tracked_names_come_from_the_root_not_the_working_directory(
    repo, tmp_path
):
    """Run from a subdirectory, ``--root`` still names the tree's top."""
    result = _run(repo, _sdist(tmp_path / "s.tar.gz"), cwd=repo / "pkg")
    assert result.returncode == 0, result.stderr


def test_a_name_outside_ascii_compares_equal(repo, tmp_path):
    """git's ``-z`` listing and the archive's names decode the same way."""
    (repo / "pkg" / "é.txt").write_text("x\n")
    _git(repo, "add", "--", "pkg/é.txt")
    members = [
        f"{TOP}/{n}" for n in (*TRACKED, "pkg/é.txt", *check_sdist.GENERATED)
    ]
    result = _run(repo, _sdist(tmp_path / "s.tar.gz", members))
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("usage", ["none", "two", "absent"])
def test_usage_errors_exit_two(repo, tmp_path, usage):
    """No sdist, two sdists, a missing file: status 2, no traceback."""
    good = _sdist(tmp_path / "s.tar.gz")
    args = {
        "none": (),
        "two": (good, good),
        "absent": (tmp_path / "absent.tar.gz",),
    }[usage]
    result = _run(repo, *args)
    assert result.returncode == 2
    assert "Traceback" not in result.stderr


def test_a_file_that_is_not_gzip_exits_two(repo, tmp_path):
    """An unreadable archive is an sdist error, not a traceback."""
    bad = tmp_path / "bad.tar.gz"
    bad.write_bytes(b"not a gzip file")
    result = _run(repo, bad)
    assert result.returncode == 2
    assert "Traceback" not in result.stderr


def test_a_truncated_sdist_exits_two(repo, tmp_path):
    """A gzip stream cut in half raises ``EOFError`` inside tarfile."""
    good = _sdist(tmp_path / "s.tar.gz")
    data = good.read_bytes()
    cut = tmp_path / "cut.tar.gz"
    cut.write_bytes(data[: len(data) // 2])
    result = _run(repo, cut)
    assert result.returncode == 2
    assert "Traceback" not in result.stderr


def test_a_root_that_is_no_repository_exits_two(repo, tmp_path):
    """git's own error becomes status 2; no enclosing repository is found."""
    none = tmp_path / "none"
    none.mkdir()
    env = _env(GIT_CEILING_DIRECTORIES=str(tmp_path))
    result = _run(none, _sdist(tmp_path / "s.tar.gz"), env=env)
    assert result.returncode == 2
    assert "Traceback" not in result.stderr


def test_a_root_that_is_not_the_top_of_the_tree_exits_two(repo, tmp_path):
    """From a subdirectory ``ls-files`` lists a subtree, so it is refused."""
    result = _run(repo / "pkg", _sdist(tmp_path / "s.tar.gz"))
    assert result.returncode == 2
    assert "Traceback" not in result.stderr
