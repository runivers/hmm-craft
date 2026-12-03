"""
Check that the sdist holds the files git tracks, and no other file but those
the build writes.

usage: python3 -I scripts/check_sdist.py SDIST [--root DIR]

SDIST is a .tar.gz with one top directory, stripped from each name. Its
regular files are compared with ``git ls-files`` in DIR, the top of a git
work tree (default: the repository this script is in), and ``GENERATED``,
the files setuptools and setuptools-scm write into the sdist. A file in one
set and not the other is a difference; so is a member that is neither a
regular file nor a directory, a name with an empty, ``.`` or ``..`` part, a
name listed twice, or a second entry at the top level. Directory entries are
not compared. Names are read; nothing is extracted.

Exit status: 0 when the sets are equal, 1 on a difference (each printed to
standard error, sorted), 2 on a usage, sdist or git error. Standard library
only.
"""

import argparse
import collections
import pathlib
import subprocess
import sys
import tarfile
import zlib

ROOT = pathlib.Path(__file__).resolve().parent.parent

# The files setuptools and setuptools-scm write into the sdist, with the build
# requirements of ci/build_requirements.txt. Literal names, not a pattern: a
# file a newer release adds or drops then fails the pull request that moves
# the requirements, and this list changes in that commit.
GENERATED = frozenset(
    {
        "PKG-INFO",
        "setup.cfg",
        "src/hmm_craft.egg-info/PKG-INFO",
        "src/hmm_craft.egg-info/SOURCES.txt",
        "src/hmm_craft.egg-info/dependency_links.txt",
        "src/hmm_craft.egg-info/requires.txt",
        "src/hmm_craft.egg-info/scm_file_list.json",
        "src/hmm_craft.egg-info/scm_version.json",
        "src/hmm_craft.egg-info/top_level.txt",
    }
)

KINDS = {
    tarfile.SYMTYPE: "symbolic link",
    tarfile.LNKTYPE: "hard link",
    tarfile.CHRTYPE: "character device",
    tarfile.BLKTYPE: "block device",
    tarfile.FIFOTYPE: "FIFO",
}


class CheckError(Exception):
    """A usage, sdist or git error (exit status 2)."""


def tracked_files(root):
    """Return the set of paths ``git ls-files`` lists in ``root``."""

    def git(*args):
        try:
            result = subprocess.run(
                ["git", "-C", str(root), *args],
                check=True,
                capture_output=True,
            )
        except (OSError, subprocess.CalledProcessError) as exc:
            detail = getattr(exc, "stderr", b"") or b""
            text = detail.decode("utf-8", "replace").strip()
            raise CheckError(
                f"git {args[0]} failed in {root}: {text or exc}"
            ) from exc
        return result.stdout

    prefix = git("rev-parse", "--show-prefix").decode("utf-8", "replace")
    if prefix.strip():
        raise CheckError(f"{root} is not the top of a git work tree")
    raw = git("ls-files", "-z").decode("utf-8", "surrogateescape")
    return {name for name in raw.split("\0") if name}


def sdist_members(path):
    """Return the members of the .tar.gz at ``path``, read, not extracted."""
    try:
        with tarfile.open(path, "r:gz", encoding="utf-8") as tar:
            return tar.getmembers()
    except (OSError, EOFError, tarfile.TarError, zlib.error) as exc:
        raise CheckError(f"cannot read {path}: {exc}") from exc


def differences(members, tracked):
    """Return the sorted difference lines between ``members`` and git."""
    lines = []
    tops = set()
    files = []
    for member in members:
        name = member.name
        parts = name.split("/")
        if any(part in ("", ".", "..") for part in parts):
            lines.append(f"{name}: unsafe member name")
            continue
        tops.add(parts[0])
        if member.isdir():
            continue
        if not member.isfile():
            kind = KINDS.get(member.type, f"type {member.type!r}")
            lines.append(f"{name}: not a regular file ({kind})")
            continue
        if len(parts) == 1:
            lines.append(f"{name}: a file outside the top directory")
            continue
        files.append("/".join(parts[1:]))
    if len(tops) != 1:
        lines.append(
            f"top level: {len(tops)} entries ({', '.join(sorted(tops))}), "
            "one directory expected"
        )
        return sorted(lines)
    for name, count in collections.Counter(files).items():
        if count > 1:
            lines.append(f"{name}: in the sdist {count} times")
    present = set(files)
    expected = tracked | GENERATED
    lines.extend(
        f"{name}: in the sdist, not tracked by git"
        for name in present - expected
    )
    for name in expected - present:
        if name in tracked:
            lines.append(f"{name}: tracked by git, not in the sdist")
        else:
            lines.append(
                f"{name}: written by the build (GENERATED), not in the sdist"
            )
    return sorted(lines)


def main(argv):
    """Run the check; return the exit status."""
    parser = argparse.ArgumentParser(
        usage="python3 -I scripts/check_sdist.py SDIST [--root DIR]",
        description=__doc__.split("\n\n")[0],
    )
    parser.add_argument("sdist", type=pathlib.Path)
    parser.add_argument("--root", type=pathlib.Path, default=ROOT)
    args = parser.parse_args(argv)
    try:
        tracked = tracked_files(args.root)
        members = sdist_members(args.sdist)
    except CheckError as exc:
        print(f"check_sdist: {exc}", file=sys.stderr)
        return 2
    found = differences(members, tracked)
    if found:
        for line in found:
            print(line, file=sys.stderr)
        print(
            f"{len(found)} difference(s) between {args.sdist} and the files "
            "git tracks; a file the build writes is listed in GENERATED in "
            "scripts/check_sdist.py.",
            file=sys.stderr,
        )
        return 1
    count = sum(1 for m in members if m.isfile())
    print(
        f"{args.sdist}: {count} files, {len(tracked)} tracked by git and "
        f"{len(GENERATED)} written by the build; no difference."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
