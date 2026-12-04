"""
Check the subject line of every commit of a pull request.

usage: python scripts/check_subjects.py BASE HEAD

Each commit reachable from HEAD and not from BASE, merges excepted, is
checked. Its subject is the first line of its message, without a final
carriage return; lines are split at newline characters only, as git splits
them. The subject passes when it reads ``<type>: <description>``: one of the
types in ``TYPES``, a colon, one space and a description that starts with a
character other than whitespace; and when it is at most ``LIMIT`` (71)
characters long, counted as a Python string, so that a character outside
ASCII counts once.

Two kinds of commit are exempt. Dependabot's, by the rule of
``check_signoff.py``: its author name and address and GitHub as committer,
since anyone can set an author. A commit taken from hmmlearn with
``git cherry-pick -x``, which keeps its author's message: one line of the
message is exactly ``(cherry picked from commit <40 hexadecimal digits>)``.
That line is text anyone can write. The exemption trusts it for the form of
the subject only: the same commit still needs a sign-off with its author's
or its committer's address, which ``check_signoff.py`` checks on the same
pull request, so the committer who took the commit certifies it.

Exit status: 0 when every commit passes, 1 when one does not (each one is
printed), 2 on a usage or git error. Standard library only.
"""

import re
import subprocess
import sys

TYPES = ("feat", "fix", "docs", "test", "refactor", "chore", "style")
LIMIT = 71
# The identities of check_signoff.py's EXEMPT_IDENTITIES, copied: CI runs
# each script alone (python3 -I, from a temporary directory), so neither can
# import the other. A test checks that the two sets are equal.
# (author name, author address, committer name, committer address)
EXEMPT_IDENTITIES = {
    (
        "dependabot[bot]",
        "49699333+dependabot[bot]@users.noreply.github.com",
        "GitHub",
        "noreply@github.com",
    ),
}
SUBJECT = re.compile("(?:" + "|".join(TYPES) + r"): \S.*")
CHERRY_PICK = re.compile(r"\(cherry picked from commit ([0-9a-f]{40})\)")
# The fields of one commit, separated by NUL; the message comes last, so a
# separator inside it does not shift the other fields.
FORMAT = "%H%x00%an%x00%ae%x00%cn%x00%ce%x00%B"


def _git(*args):
    # Decoded here rather than by subprocess.run, whose text mode would turn a
    # carriage return into a newline and so end a subject early.
    result = subprocess.run(["git", *args], check=True, capture_output=True)
    return result.stdout.decode("utf-8", "replace")


def commits(base, head):
    """Return ``(sha, author name, author address, committer name,
    committer address, message)`` for each non-merge commit of
    ``base..head``."""
    shas = _git("rev-list", "--no-merges", f"{base}..{head}").split()
    return [
        tuple(_git("show", "-s", "--format=" + FORMAT, sha).split("\x00", 5))
        for sha in shas
    ]


def subject_of(message):
    """Return the first line of ``message``, without a final carriage
    return."""
    return message.split("\n", 1)[0].removesuffix("\r")


def cherry_picked_from(message):
    """Return the hash of the first ``(cherry picked from commit <hash>)``
    line of ``message``, or ``None``."""
    for line in message.split("\n"):
        match = CHERRY_PICK.fullmatch(line.removesuffix("\r"))
        if match:
            return match.group(1)
    return None


def problems(subject):
    """Return the reasons ``subject`` is outside the form; empty when it
    passes."""
    if not subject:
        return ["the first line is empty"]
    reasons = []
    if not SUBJECT.fullmatch(subject):
        reasons.append("not <type>: <description>")
    if len(subject) > LIMIT:
        reasons.append(f"{len(subject)} characters, more than {LIMIT}")
    return reasons


def main(argv):
    if len(argv) != 2:
        print(__doc__.strip().splitlines()[2], file=sys.stderr)
        return 2
    base, head = argv
    try:
        found = commits(base, head)
    except subprocess.CalledProcessError as error:
        print(error.stderr.decode("utf-8", "replace").strip(), file=sys.stderr)
        return 2
    failed = 0
    for sha, name, author, committer_name, committer, message in found:
        subject = subject_of(message)
        origin = cherry_picked_from(message)
        if (name, author, committer_name, committer) in EXEMPT_IDENTITIES:
            print(f"exempt   {sha[:12]} {subject} ({name})")
        elif origin:
            print(
                f"exempt   {sha[:12]} {subject} (cherry-pick of {origin[:12]})"
            )
        elif reasons := problems(subject):
            failed += 1
            print(f"invalid  {sha[:12]} {subject}: {'; '.join(reasons)}")
        else:
            print(f"ok       {sha[:12]} {subject}")
    print(
        f"{len(found)} commit(s) checked; {failed} of {len(found)} with a"
        " subject outside the form."
    )
    if failed:
        print(
            "A subject reads <type>: <description>, the type one of"
            f" {', '.join(TYPES)}, at most {LIMIT} characters"
            " (CONTRIBUTING.md)."
        )
        print(
            "Reword the last commit with git commit --amend, an earlier one"
            " with git rebase -i and its reword command, then push again."
        )
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
