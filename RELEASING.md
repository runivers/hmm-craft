# How a release is built

A release is a tag. Nothing is built or uploaded from a maintainer's machine, and
no credential is stored in the repository or its settings: PyPI
accepts the upload because it trusts the `release.yml` workflow of this
repository, through [trusted publishing](https://docs.pypi.org/trusted-publishers/).

## What runs, and when

| Workflow | Runs on | Does |
|---|---|---|
| `ci.yml` | pull request, push to `main`, manual, weekly | The style rules (no Python line of 80 characters or more, `ruff check`, no style finding added, the workflows checked by actionlint with shellcheck on their `run:` scripts and by zizmor offline), `types (pyright)` (no type error added), `kernel warnings (<cell>)` (both modules of the C++ kernel compiled with warnings as errors by GCC, clang, Apple clang and MSVC, each the runner image's compiler, and a planted warning that must fail the build), `docs (sphinx)` (the documentation built with Sphinx, the gallery's examples run, any warning an error), then the suite and the bit-equality check against the previous release (`ref_tag` in `scripts/ci_bit_equality.sh`), with only the exceptions named against that release, E15, E16, E17 and E18 now, in two cells: `floor` (the declared minimum versions, on Python 3.11) and `latest` (the newest wheels, on Python 3.12). In each cell a second step compares the fits with hmmlearn 0.3.3's, with the exceptions `DIFFERENCES.md` names, as a report that does not fail the cell (`scripts/ci_hmmlearn_report.sh`): its verdict is in the run's summary, and a difference outside those exceptions shows as a warning. On a pull request, `sign-off` checks that every commit except a merge carries a `Signed-off-by` line with its author's or its committer's address (`scripts/check_signoff.py`, the base branch's copy), then that its subject has the form `<type>: <description>` of `CONTRIBUTING.md`, at most 71 characters, a commit taken from hmmlearn with `git cherry-pick -x` excepted (`scripts/check_subjects.py`, the base branch's copy once it has one); Dependabot's commits are exempt from both. The weekly run shows a new release of NumPy, SciPy or scikit-learn that breaks the suite, or under which the fits differ from those of the release the check compares with; both are installed at the same versions, so a release that changes both fits alike is not seen. A manual run also starts `contraction-arm`, a measurement that gates nothing: on Linux aarch64 and macOS arm64, `scripts/measure_contraction.sh` builds hmmlearn 0.3.3 with and without `-ffp-contract=off` and this package, compares their results and uploads them. |
| `instrumented.yml` | pull request, push to `main`, manual, weekly | Three jobs, each with the newest NumPy, SciPy and scikit-learn wheels; nothing they build is published. `coverage` builds the C++ kernel with `--coverage`, counters updated atomically (`-fprofile-update=atomic`, for the kernel's threads), and without optimisation, runs the suite under coverage.py, and reports line and branch coverage of the Python package (tests left out) and of `ext/` (gcovr). It fails when any of four limits is not met: the Python lines and the Python branches (`LINE_LIMIT` and `BRANCH_LIMIT` in `scripts/check_python_coverage.py`, which reads `coverage json` and compares the counts as exact integers), the kernel's lines and the kernel's branches (`fail-under-line` and `fail-under-branch` in `[tool.gcovr]` of `pyproject.toml`, compared with gcovr's figure, truncated to one decimal). On a pull request it also fails when fewer than 90% of the lines the pull request adds or changes run, or fewer than 85% of their branches are taken, the Python package and the kernel each on its own (`scripts/check_diff_coverage.py`, the base branch's copy). A limit is raised by hand and lowered only in a commit that says why; an exclusion marker (`CONTRIBUTING.md`) goes only on a line the module cannot reach. Reports: the log and the run's `coverage-reports` artifact. `sanitizers` builds the kernel with AddressSanitizer and UndefinedBehaviorSanitizer and runs the suite; an invalid memory access or undefined behaviour in the kernel that the sanitizers detect stops the suite and fails the job, with the report in the log. Floating-point checks are off: the kernel takes the logarithm of zero on purpose. `thread-sanitizer` builds the kernel with ThreadSanitizer, which cannot be combined with AddressSanitizer in one build, and runs the tests of the kernel's threads (`src/hmmcraft/tests/test_kernel_threads.py`); a data race between the threads that ThreadSanitizer detects stops the run and fails the job, with the report in the log. |
| `codeql.yml` | pull request, push to `main`, manual, weekly | GitHub's CodeQL with its `security-extended` queries, in two jobs: `codeql (c-cpp)` builds both modules of the C++ kernel, with the build requirements from `ci/build_requirements.txt`, while CodeQL reads each compiled file; `codeql (python)` reads the Python code without a build. The results are uploaded as the repository's code scanning alerts. A job fails on a build or analysis error, not on an alert. |
| `changelog.yml` | pull request: opened, pushed to, reopened, a label added or removed | `changelog` fails when the pull request changes a file under `src/hmmcraft/` outside its tests, or under `ext/`, and does not change `CHANGES.rst`; the files are those it changes since it left its base branch, a renamed file under both names. The `no-changelog` label, which the maintainer applies, lets it pass (`scripts/check_changelog.py`, the base branch's copy; its unit tests run in `ci.yml`). A workflow of its own, so that a label change starts nothing else. |
| `wheels.yml` | pull request, manual, weekly, and called by `release.yml` | cibuildwheel builds the wheels and tests each one from the installed wheel; one job builds the sdist, checks that it holds every file git tracks and, beyond them, only the files the build writes (`scripts/check_sdist.py`; its unit tests run in `ci.yml`), installs it and runs the suite. `twine` then downloads the sdist and the wheels by the artifact ids their jobs report, checks that there are five wheels per cell built and one sdist, and checks the metadata of each with `twine check --strict`; it uploads nothing. On Windows, each wheel takes the C++ runtime of the build tools' redistributable, and `scripts/check_windows_runtime.py` checks it against the modules (its unit tests run in `ci.yml`). A pull request builds the Linux wheels only, x86_64 and aarch64; the other runs build all 25. |
| `release.yml` | a pushed tag `v<version>` | Calls `wheels.yml` for everything; meanwhile `notes` prints the release notes of the tag's version, its section of `CHANGES.rst` (`scripts/release_notes.py`), and fails when there is none or the script refuses it, before anything is uploaded. Then `publish` uploads to PyPI after the maintainer approves the `pypi` environment. The publish job downloads only the artifacts whose ids `wheels.yml` reports, as `twine` does: an artifact replaced after its build job ran has another id, is not downloaded, and the count of 25 wheels and one sdist fails. The "Check the artifact ids" step is a twin of `wheels.yml`'s; `scripts/test_release_twins.py` fails when the two differ. After the upload, `github-release`, the only job that can write to the repository, downloads the same artifacts, checks their count and version again, writes `SHA256SUMS` (the SHA-256 digest of each file) and creates the GitHub release of the tag, published, with those files and the notes; it fails when the tag already has a release, which it never edits. `scripts/test_release_twins.py` and `scripts/test_release_notes.py` run in the checks' own tests list of `scripts/ci_bit_equality.sh`, as the other scripts' tests do. |
| `pins.yml` | manual, weekly | `scripts/check_pins.py` compares each pin of `ci/build_requirements.txt`, `ci/tool_requirements.txt`, `ci/coverage_requirements.txt`, `ci/lint_requirements.txt`, `ci/type_requirements.txt`, `ci/docs_requirements.txt`, `ci/workflow_lint_requirements.txt`, `ci/twine_requirements.txt` and `ci/test_requirements.txt` with the newest final, unyanked release on PyPI and fails naming each older pin, with the command that updates it; the actionlint release that `ci/actionlint.sha256` names is compared with the latest release on GitHub, asked without a token; `ci/floor_constraints.txt` is not read. It does not run on a pull request, which a release elsewhere must not turn red; its unit tests run in `ci.yml`. |

The wheels are CPython 3.11 to 3.15 (GIL builds) for Linux x86_64 and aarch64
(`manylinux_2_28`, built on native runners), macOS arm64 and x86_64, and Windows
AMD64: 25 wheels and the sdist. There are no musllinux, free-threaded or 32-bit
wheels. No cell skips its tests: a cell that cannot run them ships no wheel.

Each wheel cell and the sdist job report the id of the artifact they upload as
an output of `wheels.yml`. A new cell needs its output in `wheels.yml`, and in
`release.yml` its id and its wheels added to the publish job's count and to the
github-release job's. Until the output is there, `twine` fails on every run
that builds the cell; until the id and the count are there, a release fails,
before it uploads when the publish job lacks them, after it when only the
github-release job does.

Each Windows wheel holds `hmm_craft.libs/msvcp140-<hash>.dll`, the C++ runtime
the kernel's modules import. cibuildwheel runs delvewheel on every Windows
wheel, at the version cibuildwheel pins (not pinned here). delvewheel copies
the first `msvcp140.dll` of the wheel's architecture it finds, renames it with
a hash based on its contents and points the modules at that name, so they load
this copy even when the process has already loaded another `msvcp140.dll`.
Microsoft requires the runtime to be at least as new as the newest build tools
used for any component, so `wheels.yml` chooses the copy. Before the build, a
step asks vswhere for the Visual Studio installation the way setuptools does,
so both name the same one, and takes the runtime directory of that
installation's default redistributable
(`VC\Redist\MSVC\<version>\x64\Microsoft.VC*.CRT`); it fails unless it finds
exactly one. delvewheel searches that directory before `PATH` (`--add-path`)
and runs with its warnings as errors, its own check of the runtime against the
modules' build tools included. After the repair,
`scripts/check_windows_runtime.py` reads the wheel and fails it when the
runtime's version, in its first two numbers, is older than the newest toolset
its modules were built with (their linker version); the log shows both for
each wheel. It reads only the wheel, so it runs on any platform:
`python -I scripts/check_windows_runtime.py <wheel or directory>`. The 0.5.0
Windows wheels were built before this check and carry an older runtime than
their build tools.

GitHub stops the weekly runs of a public repository after 60 days without
activity; the maintainer turns them back on.

The bit-equality check, and what it compares, is described in `DIFFERENCES.md`.
`scripts/ci_bit_equality.sh floor <directory>` (or `latest`) runs the same cell
on a machine with a network connection, with `python3` or the interpreter the
environment variable `PYTHON` names; CI runs `floor` on Python 3.11 and
`latest` on 3.12. The clone must hold the commit of the release the script
compares with (`ref_commit`). `scripts/ci_hmmlearn_report.sh <directory>`, run
next on the same directory, makes that cell's report against hmmlearn 0.3.3.

## Pinned inputs

- **Build requirements** are in `ci/build_requirements.txt`, pinned with hashes
  and installed before every build, which then runs without build isolation.
  `ci/tool_requirements.txt` pins `build`, which makes the sdist.
  The build also writes files into the sdist that git does not track
  (`PKG-INFO`, `setup.cfg`, the `egg-info` directory); `GENERATED` in
  `scripts/check_sdist.py` lists them, so an update of setuptools or
  setuptools-scm that adds or drops one fails the sdist job until the list is
  changed in the same commit.
  `ci/coverage_requirements.txt` pins coverage.py and gcovr for the `coverage`
  job; neither the release build nor the sdist job installs it.
  `ci/lint_requirements.txt` pins ruff for the `style` job.
  `ci/type_requirements.txt` pins pyright, the node it runs on, and the
  numeric stack and pytest whose types it reads, for the `types` job.
  `ci/docs_requirements.txt` pins Sphinx, its extensions, matplotlib and the
  package's dependencies for the `docs` job. It is compiled for Python 3.13,
  which the newest Sphinx requires, and the job runs on 3.13; a Sphinx that
  needs a newer Python moves the lock's `--python-version` and the job's
  Python together (the docs job's Python is a tool environment, not the
  package's floor). `ci/workflow_lint_requirements.txt` pins zizmor and
  shellcheck for the `style` job's workflow checks; it is kept apart from the
  lint lock because shellcheck's wheels do not cover Linux aarch64.
  `ci/twine_requirements.txt` pins twine for `wheels.yml`'s `twine` job; it is
  kept out of `ci/tool_requirements.txt`, so no job that builds a release file
  installs it. `ci/test_requirements.txt` pins the package's dependencies and
  pytest for `wheels.yml`'s test environments: each wheel cell installs it
  before the wheel and the `sdist` job before the sdist, so both test against
  the locked versions; the `latest` cell of `ci.yml` still tests the newest
  NumPy, SciPy and scikit-learn. It is compiled for Python 3.11 and pins NumPy
  and SciPy twice: the newest releases for Python 3.12 and later and, since
  those require 3.12, the newest with CPython 3.11 wheels for 3.11; `pins.yml`
  compares only the higher pin, so a newer release for 3.11 is not reported.
  All nine are regenerated from their `.in` files with the command in their
  first lines. The command's `--no-header` drops those lines, so they are put
  back by hand. It keeps the versions already in the file, so a pin that is not in the `.in`
  file moves only when `--upgrade-package <name>` is added. `pins.yml` fails
  each week while a pin of any of them is older than the newest release on
  PyPI, and prints the command that updates it. A pin that another pin caps
  is compared with the newest release below the cap, and reported as held
  while a newer release exists above it (`HOLDS` in `scripts/check_pins.py`,
  each with its reason). A hold fails the check once the capping pin moves
  or the held pin reaches the cap, until its cap is read again.
  actionlint has no wheel on PyPI: the `style` job downloads the release
  archive that `ci/actionlint.sha256` names and checks it with `sha256sum
  --strict --check` before unpacking it. To move it, replace the file's one
  line with the archive's line from the release's
  `actionlint_<version>_checksums.txt`; `pins.yml` prints both. A newer
  zizmor or actionlint can report findings in workflows that did not change:
  the commit that moves the pin fixes them, or the pin stays.
- **The documentation** is built in `ci.yml`'s `docs` job with `-W`. The job
  downloads scikit-learn's Sphinx inventory with retries to
  `doc/source/sklearn-objects.inv` (untracked) before the build; `conf.py`
  reads that copy first and the site second.
- **Style checks** run in `ci.yml`'s `style` job with the pinned ruff.
  `ruff check .` reads `[tool.ruff]` in `pyproject.toml` (pyflakes and syntax
  errors, which must stay at zero). `scripts/check_ruff_baseline.py` counts the
  findings of a wider, fixed list of rules (the ones ruff 0.17.5 selects by
  default, written out in the script) per file and rule, and compares them
  with `ci/ruff_baseline.json`: a count that rises, or a new file or rule,
  fails; a count that falls fails too until the baseline is lowered. After
  fixing findings, lower it with
  `python3 -I scripts/check_ruff_baseline.py --update`, which refuses while
  any count is above the baseline, and commit the file. The baseline is empty:
  no file has a finding, so any finding fails the check. The list does not
  follow ruff's defaults, so a ruff upgrade adds no rule; it can still find
  more under a listed rule. The baseline never rises: the commit that moves
  to a newer ruff fixes what it finds, or the pin stays.
- **Type check** runs in `ci.yml`'s `types` job, not in `style`. pyright's
  standard mode runs over `src/hmmcraft` (`[tool.pyright]` in
  `pyproject.toml`) from the hashed `ci/type_requirements.txt`, which holds
  pyright with its node (`nodejs-wheel-binaries`); nothing is downloaded
  when it runs.
  `scripts/check_pyright_baseline.py` first compares each pin of the lock with
  the installed version, then counts the errors per file and rule and compares
  them with `ci/pyright_baseline.json`: a count that rises, or a new file or
  rule, fails; a count that falls fails too until the baseline is lowered with
  `python -I scripts/check_pyright_baseline.py --update`, which refuses while
  any count is above the baseline. The numeric stack and pytest are pinned so
  that a release elsewhere does not move the count. A newer pyright or numpy
  stub can report errors that no change to the code removes, so
  `--update --allow-rise` may raise the baseline, in a commit that changes
  `ci/type_requirements.txt` and the baseline and nothing else; the diff of
  the baseline shows each rise.
- **The floor** is `ci/floor_constraints.txt`. The `floor` cell installs exactly
  those versions from binary wheels and checks that `numpy`, `scipy`,
  `scikit-learn` and `threadpoolctl` are the declared minimums.
  `scripts/test_floor_constraints.py` fails if a minimum in `pyproject.toml`,
  the file's pin or a build requirement drifts apart. The cell also turns
  numpy's AVX-512 loops off (`NPY_DISABLE_CPU_FEATURES`, see `DIFFERENCES.md`).
  Once the numpy floor is 2.0.2 or later, that setting is removed from
  `scripts/ci_bit_equality.sh`.
- **Actions** are pinned by commit, with the release in a comment. Dependabot
  opens one pull request a month with the newer releases
  (`.github/dependabot.yml`); the maintainer reads their changes before merging
  it. The pin of `github/codeql-action` also fixes the CodeQL version and its
  queries, so the pull request that moves it can bring alerts in code it does
  not change. Dependabot does not touch the build requirements, which are
  updated by hand.

## Version numbers

Versions are `MAJOR.MINOR.PATCH`. The first release of hmm-craft is `0.4.0`:
hmmlearn's last release is `0.3.3`, and `0.3.4` would read as a patch of it.

- A **patch** release (`0.4.1`) changes no fit and adds no public name: it
  fixes a crash, a wrong error, the packaging or the documentation. It may
  also make a fit that depended on where an array was placed in memory come
  out the same on every run; that change is named in `CHANGES.rst` and
  `DIFFERENCES.md`.
- A **minor** release (`0.5.0`) may add an option, a parameter or a function,
  or change a fit. Each changed fit is named in `CHANGES.rst` and
  `DIFFERENCES.md`.

The fits of each release are compared with those of the release before it.
Up to 0.6.0 they were held to hmmlearn 0.3.3's; until 1.0 they are still
compared with them in a report that does not block.

## Deprecations

A public name, a parameter or a default is removed or changed only after one
minor release in which using it raises a `DeprecationWarning` that says what
replaces it, with a line in `CHANGES.rst`. A model saved with pickle or joblib
by one minor release is not promised to load in another.

## Supported versions

A Python version is supported until its end of life and dropped in the next
minor release after it; Python 3.11 reaches its end of life in October 2027.
The minimum versions of NumPy, SciPy, scikit-learn and threadpoolctl rise only
then, or when a fix needs an API that the minimum does not have. A new CPython
version gets wheels once NumPy, SciPy and scikit-learn all publish wheels for
it.

## Making a release

1. Move the entries under "Unreleased" in `CHANGES.rst` to a heading
   `Version <version>` whose first line is `Released on <Month D, YYYY>.`, and
   set `version: "<version>"` and `date-released: "<YYYY-MM-DD>"` in
   `CITATION.cff` to the same version and day, in one commit on `main`; wait
   for its checks to pass. `scripts/test_release_notes.py` fails while
   `CITATION.cff` gives a version or a day other than the newest heading of
   `CHANGES.rst`, and `python3 -I scripts/release_notes.py <version>` prints
   the release's notes or says what in the section it refuses.
2. Run `wheels.yml` by hand on `main` while that commit is its head, and wait
   until every job has passed, `twine` included. Only then is the commit tagged.
3. Tag that commit `v<version>` (for example `v0.4.0`) and push the tag. The
   version of every file comes from the tag, and the publish job refuses files
   that carry another one, or a count other than 25 wheels and one sdist.
4. Approve the `pypi` environment when the build jobs have passed; the
   `notes` job's log shows the notes the release will carry. The upload
   follows, then the `github-release` job creates the GitHub release of the
   tag with the files uploaded, their `SHA256SUMS` and those notes. A file
   uploaded to PyPI cannot be replaced, so a mistake is corrected by the next
   version. A release found to be broken is yanked on PyPI, never deleted, so
   that an install pinned to it still finds it.
5. After the upload, in one commit on `main`, set `ref_tag` and `ref_commit`
   in `scripts/ci_bit_equality.sh` to the tag just pushed and the commit it
   points to, and remove the exceptions named against the release before:
   each entry of `EXCEPTIONS` in `scripts/bit_equality.py` that names that
   release as its reference, with its rule and its tests, its id in `allow`
   in `scripts/ci_bit_equality.sh`, and its row in the table under
   "Exceptions of the comparison with the previous release" in
   `DIFFERENCES.md`. `scripts/test_bit_equality.py` fails while such an entry
   is left. The check then compares every later change with this release,
   starting with no exception; a later change that moves a fit is named
   against it. What changed against the release before stays in
   `CHANGES.rst` and in `DIFFERENCES.md`: the rows under "Differences from
   the previous release" move under a heading that names this release, and
   that section again says "None since" this release. Only the check's
   exceptions are removed.

If a release run fails before `publish`, re-run all jobs or cut a new tag.
"Re-run failed jobs" is safe but may stop at the artifact-id check: a job that
is not re-run keeps its outputs from the previous attempt, and a superseded or
stale artifact id is dropped, so the check and the count fail before the upload.

If `github-release` fails, the files are on PyPI already. First delete any
release or draft it left for the tag: `gh` refuses a tag that already has one.
Then re-run that job ("Re-run failed jobs": `publish` passed and does not run
again), or make the release by hand from a checkout of the tag, with the 25
wheels and the sdist downloaded from the version's page on PyPI into `dist`:

    python3 -I scripts/release_notes.py <version> > notes.md
    (cd dist && export LC_ALL=C && sha256sum -- * > SHA256SUMS)
    gh release create v<version> --verify-tag --title "hmm-craft <version>" \
        --notes-file notes.md dist/*

The PyPI project needs a trusted publisher for this repository, the workflow
`release.yml` and the environment `pypi`; the environment needs the maintainer
as its required reviewer.

## Where a file came from

The publish step uploads each file with an attestation (PEP 740), made through
trusted publishing, that names this repository and the workflow run that built
the file. PyPI shows it on the file's page. Tags are not signed: the attestation
is the record of where a published file came from.

macOS x86_64 is the first platform dropped when its cell breaks or GitHub retires
the runner.
