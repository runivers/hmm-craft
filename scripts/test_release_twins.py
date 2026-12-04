"""
Tests that the two "Check the artifact ids" steps of the workflows are twins.

``wheels.yml`` (its ``twine`` job) and ``release.yml`` (its ``publish`` job)
each carry a step that checks the artifact ids the build jobs reported before
``download-artifact`` runs. The two share one run script and differ only in
the environment they feed it. This file reads both workflows as text (no YAML
parser is needed or installed in the floor environment), takes the ``run:``
block of that step from each, and requires exactly one such step per file and
equal blocks.

Run with ``python -m pytest scripts/test_release_twins.py``.
"""

import pathlib
import re

import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent
WORKFLOWS = ROOT / ".github" / "workflows"
STEP_NAME = "Check the artifact ids the build jobs reported"
RUN_KEY = re.compile(r"^\s*run:\s*\|\s*$")


def _indent(line):
    return len(line) - len(line.lstrip())


def run_blocks(text, step_name=STEP_NAME):
    """Return the dedented ``run: |`` block of each step named ``step_name``.

    A step starts at ``- name: <step_name>`` and ends at the next non-blank
    line at or below the dash's indent (the next step or a comment between
    steps). The block is the lines deeper than the ``run:`` key, up to the
    next non-blank line at or below its indent, dedented by their own common
    indent so files that nest the step at different depths compare equal. A
    matching step with no ``run: |`` gives an empty block.
    """
    lines = text.splitlines()
    blocks = []
    for start, line in enumerate(lines):
        if line.strip() != f"- name: {step_name}":
            continue
        dash = _indent(line)
        run = None
        for i in range(start + 1, len(lines)):
            if lines[i].strip() and _indent(lines[i]) <= dash:
                break
            if run is None and RUN_KEY.match(lines[i]):
                run = i
        block = []
        if run is not None:
            key = _indent(lines[run])
            for line in lines[run + 1 :]:
                if line.strip() and _indent(line) <= key:
                    break
                block.append(line)
            while block and not block[-1].strip():
                block.pop()
        indents = [_indent(line) for line in block if line.strip()]
        cut = min(indents, default=0)
        blocks.append("\n".join(line[cut:] for line in block))
    return blocks


def _single_block(path):
    blocks = run_blocks(path.read_text())
    assert len(blocks) == 1, (
        f"{path.name}: expected one step named {STEP_NAME!r}, "
        f"found {len(blocks)}"
    )
    assert blocks[0], f"{path.name}: the step has no `run: |` block"
    return blocks[0]


def _twins_differ(wheels_path, release_path):
    """Return a failure message, or ``None`` when the two blocks are equal."""
    wheels = _single_block(wheels_path)
    release = _single_block(release_path)
    if wheels == release:
        return None
    return (
        f"the run blocks of {wheels_path.name} and {release_path.name} "
        "differ:\n"
        f"--- {wheels_path.name}\n{wheels}\n--- {release_path.name}\n{release}"
    )


TWO_STEPS = """\
jobs:
  a:
    steps:
    - name: Check the artifact ids the build jobs reported
      run: |
        echo one
    - name: Other
      run: echo no
  b:
    steps:
    - name: Check the artifact ids the build jobs reported
      run: |
        echo two
"""


def test_extractor_counts_every_step_of_that_name():
    assert run_blocks(TWO_STEPS) == ["echo one", "echo two"]


def test_extractor_block_ends_at_a_comment_or_the_next_step():
    text = (
        "    - name: Check the artifact ids the build jobs reported\n"
        "      env:\n"
        "        X: 1\n"
        "      run: |\n"
        "        echo a\n"
        "\n"
        "          indented\n"
        "    # a comment between steps\n"
        "        echo not part of it\n"
        "    - name: Next\n"
    )
    assert run_blocks(text) == ["echo a\n\n  indented"]


def test_extractor_ignores_the_indent_depth_of_the_step():
    shallow = (
        "- name: Check the artifact ids the build jobs reported\n"
        "  run: |\n"
        "    for c in $C; do\n"
        "      echo $c\n"
        "    done\n"
    )
    deep = "".join("      " + line + "\n" for line in shallow.splitlines())
    assert run_blocks(shallow) == run_blocks(deep)
    assert run_blocks(deep) == ["for c in $C; do\n  echo $c\ndone"]


def test_extractor_finds_no_step_in_unrelated_text():
    assert run_blocks("- name: Other\n  run: |\n    echo x\n") == []


def test_the_two_release_workflows_check_the_artifact_ids_alike():
    wheels, release = WORKFLOWS / "wheels.yml", WORKFLOWS / "release.yml"
    message = _twins_differ(wheels, release)
    assert message is None, message


@pytest.mark.parametrize("name", ["wheels.yml", "release.yml"])
def test_each_workflow_has_one_artifact_id_check(name):
    assert _single_block(WORKFLOWS / name)
