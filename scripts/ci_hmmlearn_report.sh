#!/bin/sh
# Compare this package's fits with hmmlearn 0.3.3's, allowing the exceptions
# DIFFERENCES.md names, and report the result.
#
# usage: scripts/ci_hmmlearn_report.sh WORKDIR
#
# WORKDIR is the one scripts/ci_bit_equality.sh has just filled: this script
# takes its cell (WORKDIR/cell.env), its environment with this package
# installed (WORKDIR/fork) and its dependency versions (WORKDIR/pins.txt).
# hmmlearn 0.3.3 is built from the upstream tag, with the same compiler and
# build settings, in a third environment with those versions. Its dump writes
# the pickled models, and this package's dump loads them.
#
# Exit status: 0 when the comparison ran, whether or not it found a difference
# outside the exceptions (a difference is printed as a warning and written to
# the run's summary); otherwise the failure's status. PYTHON and MKVENV as in
# ci_bit_equality.sh; UPSTREAM overrides the repository the tag is cloned from.
set -eu

tag=0.3.3
tag_commit=67c5a95009afe95317923c9fbe75f47962037f48
allow=E1,E2,E3,E4,E5,E6,E7,E8,E9,E10,E11,E12,E13,E14
upstream=${UPSTREAM:-https://github.com/hmmlearn/hmmlearn}
python=${PYTHON:-python3}
mkvenv=${MKVENV:-"$python -m venv"}

work=${1:?usage: ci_hmmlearn_report.sh WORKDIR}
root=$(cd "$(dirname "$0")/.." && pwd)
case $work in /*) ;; *) work=$PWD/$work ;; esac
cell=unknown

# CI runs this step with continue-on-error: without a warning, a report that
# could not run would pass unread.
no_report() {
    code=$?
    if [ "$code" -ne 0 ]; then
        line="::warning title=hmmlearn 0.3.3 report ($cell)::no report"
        line="$line (exit $code); see the step's log"
        echo "$line"
        if [ -n "${GITHUB_STEP_SUMMARY:-}" ]; then
            echo "$line" >> "$GITHUB_STEP_SUMMARY"
        fi
    fi
}
trap no_report EXIT

if [ ! -f "$work/cell.env" ] || [ ! -x "$work/fork/bin/python" ] \
    || [ ! -f "$work/pins.txt" ]; then
    echo "$work is not one scripts/ci_bit_equality.sh has filled" >&2
    exit 2
fi
NPY_DISABLE_CPU_FEATURES=
# shellcheck source=/dev/null
. "$work/cell.env"
case $cell in floor | latest) ;; *) echo "unknown cell: $cell" >&2; exit 2 ;; esac
if [ "$cell" = floor ]; then
    export NPY_DISABLE_CPU_FEATURES
else
    unset NPY_DISABLE_CPU_FEATURES
fi
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export HMMCRAFT_SEED=0 PIP_DISABLE_PIP_VERSION_CHECK=1

rm -rf "$work/hmmlearn-$tag" "$work/upstream" "$work/dump_upstream" \
    "$work/dump_fork_upstream" "$work/report.txt"

echo "== hmmlearn source: $upstream at $tag"
git clone -q -c advice.detachedHead=false --depth 1 --branch "$tag" \
    "$upstream" "$work/hmmlearn-$tag"
got=$(git -C "$work/hmmlearn-$tag" rev-parse HEAD)
if [ "$got" != "$tag_commit" ]; then
    echo "tag $tag is $got, expected $tag_commit" >&2
    exit 1
fi

echo "== hmmlearn environment ($cell)"
$mkvenv "$work/upstream"
"$work/upstream/bin/python" -m pip install -q --only-binary :all: \
    --require-hashes -r "$root/ci/build_requirements.txt"
"$work/upstream/bin/python" -m pip install -q --only-binary :all: \
    -c "$work/pins.txt" numpy scipy scikit-learn threadpoolctl
cat "$work/pins.txt"
echo "-- numpy runtime, as the machine offers it"
(unset NPY_DISABLE_CPU_FEATURES
 "$work/upstream/bin/python" -I -c "import numpy; numpy.show_runtime()")
# As in ci_bit_equality.sh: a misspelt name would leave its target on.
if [ "$cell" = floor ]; then
    "$work/upstream/bin/python" -I -c "
from numpy.core._multiarray_umath import __cpu_dispatch__, __cpu_features__
on = [k for k in __cpu_dispatch__
      if k.startswith('AVX512') and __cpu_features__[k]]
print('AVX-512 dispatch targets still on (upstream):', ' '.join(on) or 'none')
raise SystemExit(1 if on else 0)"
fi

echo "== build and install hmmlearn $tag"
SETUPTOOLS_SCM_PRETEND_VERSION=$tag "$work/upstream/bin/python" -m pip \
    install -q --no-build-isolation --no-deps "$work/hmmlearn-$tag"
"$work/upstream/bin/python" -I -c \
    "import importlib.metadata as m; print('hmmlearn', m.version('hmmlearn'))"
"$work/fork/bin/python" -I -c \
    "import importlib.metadata as m; print('hmm-craft', m.version('hmm-craft'))"

cd "$root"
echo "== bit equality against hmmlearn $tag, exceptions $allow"
"$work/upstream/bin/python" -I scripts/bit_equality.py dump \
    --package hmmlearn --out "$work/dump_upstream"
"$work/fork/bin/python" -I scripts/bit_equality.py dump \
    --package hmmcraft --out "$work/dump_fork_upstream" \
    --load-pickles "$work/dump_upstream"
code=0
"$work/fork/bin/python" -I scripts/bit_equality.py compare \
    "$work/dump_upstream" "$work/dump_fork_upstream" --allow "$allow" \
    > "$work/report.txt" || code=$?
cat "$work/report.txt"

verdict=$(tail -n 1 "$work/report.txt")
if [ -n "${GITHUB_STEP_SUMMARY:-}" ]; then
    lines=$(wc -l < "$work/report.txt")
    {
        echo "### hmmlearn 0.3.3 report ($cell)"
        echo
        echo "$verdict"
        echo
        echo '```'
        head -n 200 "$work/report.txt"
        echo '```'
        if [ "$lines" -gt 200 ]; then
            echo
            echo "(first 200 of $lines lines; the step's log has all)"
        fi
    } >> "$GITHUB_STEP_SUMMARY"
fi

case $code in
    0) ;;
    1)
        echo "::warning title=hmmlearn 0.3.3 report ($cell)::$verdict," \
            "outside the exceptions E1 to E14"
        ;;
    *) exit "$code" ;;
esac
