"""
Check that a fit of this package is bit-equal to a reference's.

The reference is a release of this package or hmmlearn 0.3.3. The two cannot
be imported together, so the check has two steps, run in two Python
environments that have the same Python, numpy, scipy, scikit-learn and
threadpoolctl versions. The reference is dumped in its own environment:

    python -I scripts/bit_equality.py dump --package hmmcraft --out REF
    python -I scripts/bit_equality.py dump --package hmmlearn --out REF

then this package in the other, and the two dumps are compared:

    python -I scripts/bit_equality.py dump --package hmmcraft --out FORK \
        [--load-pickles REF] [--n-threads N]
    python -I scripts/bit_equality.py compare REF FORK [--allow E1,E2]

``dump`` fits a fixed list of models on synthetic data (a seeded generator,
no file read) and writes every fitted array, the score, both decodes, the
posteriors and a sample, one ``.npz`` per model. It then runs the underflow
cases: models whose scaled forward pass underflows on one sample, in a
prediction and in a fit with ``implementation="scaling"``. Then come the
fits on many short sequences, then the added families (priors, a
left-to-right chain, sequences of one sample at four features, models built
by ``set_params``, some given stale ``n_iter`` and ``tol`` by the constructor,
variational models fitted with one letter left out of ``params``, the
models that drew their emission start from ``random_state`` fitted twice or
sampled without it, and a ``GMMHMM`` fitted as ``tied`` and then as
``full``) and their pickled models, and last the fits that reach the branches
0.6.0 added and two that show a change named against that release, all of
which name it. It refuses to run unless the
thread-count variables are all ``1``: where a start is seeded,
the k-means partial sums are added in the order the threads finish. ``compare``
checks the two dumps byte for byte. A difference is accepted only where the
table ``EXCEPTIONS`` names it, only if listed by ``--allow``, and only if it
has exactly the shape that entry describes. Exit status of ``compare``: 0
equal, 1 a difference, 2 the two dumps cannot be compared.

Each entry of ``EXCEPTIONS`` names the reference it is a difference from
(hmmlearn 0.3.3, or a release of this package): ``compare`` refuses
``--allow`` naming an entry of another reference than the dump it is given.
A fit case may name the first release of this package that runs it
(``since``), the first with the option it uses or the branch it reaches or,
for a case added to show a change named against a release, that release: a
dump of hmmlearn, or of an older release (a version of three numbers),
leaves it out and records it, whether or not it could fit it, and
``compare`` reports it apart from the differences, without comparing it.
``check-version VERSION`` exits 1, with a message naming both versions,
when this package at VERSION is a release older than the newest ``since``
of the cases: its dump would leave those cases out, and ``compare`` would
pass without comparing them. Only hmmlearn's dump writes the pickled models,
and ``--load-pickles`` takes only such a dump: a model pickled by one minor
release of this package is not promised to load in another
(``RELEASING.md``).

``--n-threads N`` fits this package's models with ``n_threads=N`` (default
1, the value the comparison with hmmlearn uses; hmmlearn has no such
parameter). A dump at another count is compared file by file with the
one-thread dump made in the same environment (``diff -r`` of ``cases/``):
dumps are reproducible byte for byte, and ``n_threads`` changes no fit.

Only numpy, threadpoolctl and the package under test are used, so the script
runs under ``python -I`` in either environment.
"""

import argparse
import hashlib
import importlib
import importlib.metadata
import json
import logging
import os
import pickle
import platform
import re
import sys
import types
import warnings
from collections import Counter, namedtuple
from pathlib import Path

import numpy as np

N_COMPONENTS = 3
N_ITER = 10
SEQUENCE_LENGTHS = (300, 200)
# Many short sequences: lengths of one sample, which have no transition to
# count, up to some tens, 220 sequences and 5082 samples in all, more than 4096
# rows, so that a computation that takes the rows in blocks of up to that size
# takes several.
SHORT_LENGTHS = np.tile([1, 2, 3, 5, 8, 13, 21, 34, 55, 89], 22)
N_TRIALS = 5
MODEL_SEED = 0
# The seed of numpy's global generator before each model of the dump.
GLOBAL_SEED = 0
SAMPLE_SEED = 1
N_SAMPLES = 50
COVARIANCE_TYPES = ("spherical", "diag", "full", "tied")
IMPLEMENTATIONS = ("log", "scaling")
THREAD_VARIABLES = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
)
DISTRIBUTIONS = {"hmmlearn": "hmmlearn", "hmmcraft": "hmm-craft"}

# An entry of ``EXCEPTIONS``: the reference it is a difference from, written
# as ``compare`` prints a dump's package and version, the item that made the
# change, and what it excuses.
Named = namedtuple("Named", "reference item what")
HMMLEARN_REFERENCE = "hmmlearn 0.3.3"

# id -> Named. The rules are in ``_KEY_RULES`` and ``_Case`` below. An id is
# never given twice; the last given is E20.
EXCEPTIONS = {
    "E1": Named(
        HMMLEARN_REFERENCE,
        "hmmlearn pull request 589",
        "covars_ of a spherical GaussianHMM has one matrix per state",
    ),
    "E2": Named(
        HMMLEARN_REFERENCE,
        "hmmlearn pull request 589",
        (
            "sample() of a spherical GaussianHMM uses the variance of the "
            "state drawn"
        ),
    ),
    "E3": Named(
        HMMLEARN_REFERENCE,
        "hmmlearn issue 188",
        "the log-probability of decode(algorithm='map')",
    ),
    "E4": Named(
        HMMLEARN_REFERENCE,
        "hmmlearn pull request 573",
        "a GaussianHMM that updates covariances but not means fits",
    ),
    "E5": Named(
        HMMLEARN_REFERENCE,
        "hmmlearn pull request 584",
        "normalize(axis=0) of a zero-sum slice is 0, not NaN",
    ),
    "E6": Named(
        HMMLEARN_REFERENCE,
        "fork additions",
        (
            "state_occupancy_, stop_reason_, n_covars_regularized_ and the "
            "covars_floor, kmeans_params and n_threads parameters"
        ),
    ),
    "E7": Named(
        HMMLEARN_REFERENCE,
        "hmm-craft issue 40",
        (
            "a sequence that underflows with implementation='scaling' is "
            "computed with the log functions"
        ),
    ),
    "E8": Named(
        HMMLEARN_REFERENCE,
        "hmm-craft issue 38",
        (
            "a PoissonHMM fit with a non-zero lambdas_prior or "
            "lambdas_weight updates each state's rates with that state's "
            "own mass"
        ),
    ),
    "E9": Named(
        HMMLEARN_REFERENCE,
        "hmm-craft issue 43",
        (
            "the GMMHMM start draws the means of a cluster smaller than "
            "n_mix from random_state, not numpy's global generator"
        ),
    ),
    "E10": Named(
        HMMLEARN_REFERENCE,
        "hmm-craft issue 45",
        (
            "aic and bic of a GMMHMM count the free mixture weights of "
            "every state, not of one"
        ),
    ),
    "E11": Named(
        HMMLEARN_REFERENCE,
        "hmm-craft issue 35",
        (
            "n_iter, tol and verbose set after construction reach the "
            "monitor the constructor built"
        ),
    ),
    "E12": Named(
        HMMLEARN_REFERENCE,
        "hmm-craft issue 36",
        "fit leaves random_state and n_trials as passed",
    ),
    "E13": Named(
        HMMLEARN_REFERENCE,
        "hmm-craft issue 36",
        "fit leaves the GMMHMM priors as passed",
    ),
    "E14": Named(
        HMMLEARN_REFERENCE,
        "hmm-craft issue 46",
        (
            "a sequence of probability zero with implementation='scaling' "
            "raises an error that says so"
        ),
    ),
    "E15": Named(
        "hmmcraft 0.6.0",
        "hmm-craft issue 135",
        (
            "an error of the E-step after an M-step left a parameter not "
            "finite is raised as the error that names it"
        ),
    ),
    "E16": Named(
        "hmmcraft 0.6.0",
        "hmm-craft issue 164",
        (
            "a sequence of probability zero with implementation='scaling' "
            "raises an error that names it"
        ),
    ),
    "E17": Named(
        "hmmcraft 0.6.0",
        "hmm-craft issue 134",
        (
            "a state with no expected transition out of it keeps its "
            "transmat_ row, and a CategoricalHMM state without posterior "
            "mass its emissionprob_ row"
        ),
    ),
    "E18": Named(
        "hmmcraft 0.6.0",
        "hmm-craft issue 269",
        (
            "a numerical failure raises NumericalError, a subclass of "
            "ValueError, with the same message"
        ),
    ),
    "E19": Named(
        "hmmcraft 0.6.0",
        "hmm-craft issue 267",
        "fit sets stop_reason_, why its iterations ended",
    ),
    "E20": Named(
        "hmmcraft 0.6.0",
        "hmm-craft issue 271",
        (
            "fit sets n_covars_regularized_, the covariances the density "
            "factored only with 1e-7 added"
        ),
    ),
}
# The error hmmlearn 0.3.3 raises where E7 applies.
UNDERFLOW_ERROR = [
    "ValueError",
    (
        "forward pass failed with underflow; consider using "
        "implementation='log' instead"
    ),
]
# The error this package raises where E14 and E16 apply, matched whole: in
# each case the sequence of probability zero is the first of its sequences.
# Its class is the one E18 names.
ZERO_PROBABILITY_ERROR = [
    "NumericalError",
    (
        "forward pass failed with underflow; a sequence has probability "
        "zero under the model (the first at index 0; its log-probability is "
        "-inf)"
    ),
]
# The error 0.6.0 raises where E16 applies, without the index.
ZERO_PROBABILITY_ERROR_060 = [
    "ValueError",
    (
        "forward pass failed with underflow; a sequence has probability "
        "zero under the model (its log-probability is -inf)"
    ),
]

# The error 0.6.0's predictions raise where E17 applies: the first state's
# transmat_ row is all zeros.
ROW_SUMS_ERROR_060 = [
    "ValueError",
    "transmat_ rows must sum to 1 (got row sums of [0. 1. 1.])",
]

# The error 0.6.0's fit raises where E15 applies: numpy's finiteness check,
# called by SciPy's factorization of a covariance in the E-step.
NOT_FINITE_INPUT_ERROR = ["ValueError", "array must not contain infs or NaNs"]
# The message of this package's error where E15 applies, matched whole: the
# parameter first not finite and the M-step that left it, the streak and the
# parameter of the last M-step when they differ, the E-step that raised, and
# the sentence a model may add.
NAMED_E_STEP_ERROR = re.compile(
    r"\w+ was not finite \(NaN or infinite\) after the M-step of "
    r"iteration (?P<first>[1-9]\d*)"
    r"(?P<streak>, and every M-step since left a value that is not finite)?"
    r"; fit ended in the E-step of iteration (?P<estep>[1-9]\d*)"
    r"(?P<last> with \w+ not finite)?\.(?: [^\n]+)?"
)

# The class of this package's error where E18 applies, and the messages it
# has there, each matched whole: the factorization of a covariance that
# fails even with the diagonal raised (stats.py; not _utils.py's check of
# an assigned covariance, an argument error), fit's error for a parameter
# not finite when its loop ends, and the error naming a sequence of
# probability zero. Where E15 or E16 also changes the message, that entry
# requires E18 for the class.
NUMERICAL_ERROR = "NumericalError"
NUMERICAL_MESSAGES = (
    re.compile(r"'covars' must be symmetric, positive-definite"),
    re.compile(
        r"\w+ was not finite \(NaN or infinite\) after the M-step of "
        r"iteration [1-9]\d*(?:; fit ended after that M-step|, and every "
        r"M-step since left a value that is not finite; fit ended at "
        r"iteration [1-9]\d* with \w+ not finite)\.(?: [^\n]+)?"
    ),
    re.compile(
        r"forward pass failed with underflow; a sequence has probability "
        r"zero under the model \(the first at index (?:0|[1-9]\d*); its "
        r"log-probability is -inf\)"
    ),
)

FORK_ONLY_ARRAYS = (
    "state_occupancy_",
    "stop_reason_",
    "n_covars_regularized_",
)
FORK_ONLY_PARAMS = {
    "covars_floor": None,
    "kmeans_params": None,
    "n_threads": 1,
}

# A fall of the log-likelihood (or lower bound) larger than this is a
# decrease: the square root of float64's machine epsilon, the margin below
# which ConvergenceMonitor.report logs no warning.
STOP_REASON_MARGIN = np.finfo(np.float64).eps ** (1 / 2)


def _expected_stop_reason(history, count, tol, n_iter):
    """
    The ``stop_reason_`` that ``fit`` gives after ``count`` iterations with
    the last values of the monitor's ``history`` (Python floats) and the
    parameters ``tol`` and ``n_iter``; None when no reason fits: the loop
    ended short of ``n_iter`` without the tolerance met.
    """
    if count == 0:
        return "n_iter"
    if len(history) >= 2:
        delta = history[-1] - history[-2]
        if delta < tol:
            return "decrease" if delta < -STOP_REASON_MARGIN else "tol"
    return "n_iter" if count == n_iter else None


def _stop_reason_problem(case, value, skip_ref=False):
    """
    What is wrong with ``value``, the fork's ``stop_reason_`` after a fit
    that returned, or None: it must be a 0-d string equal to the reason
    recomputed from the fork's own ``monitor_history``, ``monitor_iter`` and
    parameters ``tol`` and ``n_iter``. ``"monitor"`` is refused: no case
    assigns a monitor of its own. ``skip_ref`` is not read: the reference
    has no part in the reason.
    """
    if value.dtype.kind != "U" or value.shape != ():
        return f"not a 0-d string: {value.dtype} {value.shape}"
    reason = value.item()
    if reason == "monitor":
        return "names a monitor of its own; no case assigns one"
    arrays, params = case.fork["arrays"], case.fork["params"] or {}
    missing = [
        n for n in ("monitor_history", "monitor_iter") if n not in arrays
    ]
    missing += [n for n in ("tol", "n_iter") if n not in params]
    if missing:
        return f"cannot be recomputed: {', '.join(missing)} missing"
    count, n_iter = int(arrays["monitor_iter"]), params["n_iter"]
    expected = _expected_stop_reason(
        arrays["monitor_history"].tolist(), count, params["tol"], n_iter
    )
    if expected is None:
        return (
            f"{reason!r}, but {count} of {n_iter} iterations ran without the "
            "tolerance met"
        )
    if reason != expected:
        return f"{reason!r}, expected {expected!r}"
    return None


# The recording subclass's count, at each M-step's entry, of the model's
# covariance matrices whose plain Cholesky factorization fails.
UNFACTORED_KEY = "m01_unfactored_covars"
# A class that sets n_covars_regularized_ -> the attribute holding the
# covariances its density factors.
_RECOUNTED = {"GaussianHMM": "_covars_", "GMMHMM": "covars_"}


def _covariance_matrices(params):
    """
    The number of covariance matrices of a model with these parameters:
    ``n_components`` for a full ``GaussianHMM``, one for a tied one;
    ``n_components * n_mix`` for a full ``GMMHMM``, ``n_components`` for a
    tied one. None when a parameter is missing.
    """
    nc, covariance_type = params.get("n_components"), params["covariance_type"]
    if nc is None:
        return None
    if "n_mix" not in params:
        return nc if covariance_type == "full" else 1
    return nc * params["n_mix"] if covariance_type == "full" else nc


def _regularized_problem(case, value, skip_ref=False):
    """
    What is wrong with ``value``, the fork's ``n_covars_regularized_`` after
    a fit that returned, or None: a non-negative 0-d integer, 0 for a
    spherical or diagonal model (the fork's ``covariance_type``, that of
    the last fit). For a full or tied one in a fit case, equal to the
    fork's recount (``UNFACTORED_KEY``) and, unless ``skip_ref``, to the
    reference's where it has one; in the fit of an underflow case, which
    runs no recording subclass, at most one per covariance matrix and
    iteration.
    """
    if value.dtype.kind not in "iu" or value.shape != ():
        return f"not a 0-d integer: {value.dtype} {value.shape}"
    n = int(value)
    if n < 0:
        return f"{n}, a negative count"
    params = case.fork["params"] or {}
    covariance_type = params.get("covariance_type")
    if covariance_type in ("spherical", "diag"):
        return (
            None
            if n == 0
            else f"{n} for a {covariance_type} model, expected 0"
        )
    if covariance_type not in ("full", "tied"):
        return f"cannot be checked: covariance_type {covariance_type!r}"
    if case.meta["kind"] == "fit":
        sides = [("fork", case.fork)]
        if not skip_ref:
            sides.append(("reference", case.ref))
        for side, dump in sides:
            recount = dump["arrays"].get(UNFACTORED_KEY)
            if recount is None:
                if side == "fork":
                    return "no recount recorded to check"
                continue
            if n != int(recount):
                return f"{n}, the {side}'s recount gives {int(recount)}"
        return None
    iterations = case.fork["arrays"].get("monitor_iter")
    matrices = _covariance_matrices(params)
    if iterations is None or matrices is None:
        return "cannot be checked: monitor_iter or n_components missing"
    bound = int(iterations) * matrices
    if n > bound:
        return (
            f"{n} above {bound}, {matrices} covariance matrices in each of "
            f"{int(iterations)} iterations"
        )
    return None


# A key of FORK_ONLY_ARRAYS whose value a rule recomputes -> (whether a fit
# of the case's class records it, the rule). The rule takes the case, the
# fork's value and whether to leave the reference's recordings out (E4, E8)
# and returns what is wrong, or None. E6 checks every key here against
# hmmlearn 0.3.3; each has its own entry against the release before the one
# that added it.
_FORK_VALUE_RULES = {
    "stop_reason_": (lambda case: True, _stop_reason_problem),
    "n_covars_regularized_": (
        lambda case: case.meta["cls"] in _RECOUNTED,
        _regularized_problem,
    ),
}


# ---------------------------------------------------------------------------
# Synthetic data. Pure numpy, RandomState(10), no call into the package.
# ---------------------------------------------------------------------------

_STARTPROB = np.array([0.5, 0.3, 0.2])
_TRANSMAT = np.array(
    [[0.80, 0.15, 0.05], [0.10, 0.80, 0.10], [0.05, 0.15, 0.80]]
)
_GAUSS3_MEANS = np.array([[0.0, 0.0, 0.0], [3.0, -2.0, 1.0], [-3.0, 2.0, 4.0]])
_GAUSS3_FACTORS = np.array(
    [
        np.diag([0.5, 0.7, 0.9]),
        [[1.0, 0.0, 0.0], [0.6, 0.8, 0.0], [0.3, 0.2, 0.9]],
        np.diag([1.2, 0.6, 0.8]),
    ]
)
_GAUSS1_MEANS = np.array([[-2.0], [0.0], [3.0]])
_GAUSS1_SCALES = np.array([0.5, 1.0, 0.7])
_MIX_MEANS = np.array(
    [
        [[-4.0, -4.0], [-1.0, -1.0]],
        [[1.0, 5.0], [4.0, 2.0]],
        [[6.0, -3.0], [9.0, -6.0]],
    ]
)
_MIX_SCALE = 0.8
_CAT_PROBS = np.array(
    [[0.7, 0.1, 0.1, 0.1], [0.1, 0.7, 0.1, 0.1], [0.1, 0.1, 0.4, 0.4]]
)
_MULTI_PROBS = np.array(
    [[0.4, 0.3, 0.2, 0.1], [0.1, 0.2, 0.3, 0.4], [0.25, 0.25, 0.25, 0.25]]
)
_LAMBDAS = np.array([[2.0, 5.0, 1.0], [10.0, 2.0, 4.0], [1.0, 1.0, 12.0]])
# 120 consecutive rows replaced by one repeated row, far from the rest: a
# state that holds only these rows has no spread, and a covariance floor binds.
_COLLAPSE_ROWS = slice(40, 160)
_COLLAPSE_ROW = np.array([9.0, 9.0, 9.0])
# One feature with no spread at all: a pooled (tied) covariance has an
# eigenvalue near zero, where a per-state collapse leaves it far from zero.
_FLAT_VALUE = 5.0
# A left-to-right chain (the left-right model of hmmlearn's tutorial): it
# starts in the first state and from each state stays or moves to the next,
# until the last, which it keeps. Zeros in both, on 10 sequences of 10.
_LR_STARTPROB = np.array([1.0, 0.0, 0.0])
_LR_TRANSMAT = np.array([[0.5, 0.5, 0.0], [0.0, 0.5, 0.5], [0.0, 0.0, 1.0]])
_LR_LENGTHS = np.full(10, 10)
# Four features, so that a one-row covariance solve of full and tied
# models runs at a size where its order can show; four sequences of one
# sample among 40, 924 samples in all.
_WIDE_LENGTHS = np.tile([1, 2, 3, 5, 8, 13, 21, 34, 55, 89], 4)
_WIDE_MEANS = np.array(
    [[0.0, 0.0, 0.0, 0.0], [3.0, -2.0, 1.0, -1.0], [-3.0, 2.0, 4.0, 1.0]]
)
_WIDE_FACTORS = np.array(
    [
        np.diag([0.5, 0.7, 0.9, 0.6]),
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.6, 0.8, 0.0, 0.0],
            [0.3, 0.2, 0.9, 0.0],
            [0.1, -0.3, 0.2, 0.7],
        ],
        np.diag([1.2, 0.6, 0.8, 1.0]),
    ]
)


def _chain(rs, lengths, startprob=_STARTPROB, transmat=_TRANSMAT):
    states = []
    for n in lengths:
        s = np.empty(n, dtype=int)
        s[0] = (startprob.cumsum() > rs.rand()).argmax()
        for t in range(1, n):
            s[t] = (transmat[s[t - 1]].cumsum() > rs.rand()).argmax()
        states.append(s)
    return np.concatenate(states)


def make_data():
    """
    Return ``{name: dict(X=, lengths=, truth=)}`` for every data family.

    ``truth`` holds the parameters the data was drawn from; the fixed starts
    are these moved by a fixed amount.
    """
    return _draw_families(
        np.random.RandomState(10), np.array(SEQUENCE_LENGTHS)
    )


# The families drawn again on the short sequences, each renamed "short-<name>".
_SHORT_SOURCES = ("gauss3", "gmm", "cat", "multi", "pois")


def make_short_data():
    """
    Return ``{name: dict(X=, lengths=, truth=)}`` for the families drawn on
    ``SHORT_LENGTHS``, from the same generator and seed as ``make_data``.
    """
    data = _draw_families(np.random.RandomState(10), np.array(SHORT_LENGTHS))
    return {"short-" + name: data[name] for name in _SHORT_SOURCES}


def make_added_data():
    """
    Return ``{name: dict(X=, lengths=, truth=)}`` for the added families:
    the three-feature Gaussian and the categorical family of the
    left-to-right chain, and the four-feature Gaussian of the three-state
    chain. Each is drawn from its own ``RandomState(10)``.
    """
    lr = _draw_families(
        np.random.RandomState(10), _LR_LENGTHS, _LR_STARTPROB, _LR_TRANSMAT
    )
    return {
        "lr-gauss3": lr["gauss3"],
        "lr-cat": lr["cat"],
        "wide4": _draw_wide(np.random.RandomState(10)),
    }


def _draw_wide(rs):
    lengths = _WIDE_LENGTHS
    n = int(lengths.sum())
    states = _chain(rs, lengths)
    z = rs.standard_normal((n, 4))
    X = _WIDE_MEANS[states] + np.einsum("tij,tj->ti", _WIDE_FACTORS[states], z)
    covs = np.einsum("kij,klj->kil", _WIDE_FACTORS, _WIDE_FACTORS)
    truth = {
        "startprob": _STARTPROB,
        "transmat": _TRANSMAT,
        "means": _WIDE_MEANS,
        "covs": covs,
        # GMMHMM: two components per state, as for "gauss1".
        "mix_means": _WIDE_MEANS[:, None, :]
        + np.array([-0.5, 0.5])[None, :, None],
        "mix_covs": covs,
    }
    return {"X": X, "lengths": lengths, "truth": truth}


def _draw_families(rs, lengths, startprob=_STARTPROB, transmat=_TRANSMAT):
    n = int(lengths.sum())
    states = _chain(rs, lengths, startprob, transmat)
    nc = N_COMPONENTS
    common = {"startprob": startprob, "transmat": transmat}

    z = rs.standard_normal((n, 3))
    gauss3 = _GAUSS3_MEANS[states] + np.einsum(
        "tij,tj->ti", _GAUSS3_FACTORS[states], z
    )
    covs3 = np.einsum("kij,klj->kil", _GAUSS3_FACTORS, _GAUSS3_FACTORS)
    collapse = gauss3.copy()
    collapse[_COLLAPSE_ROWS] = _COLLAPSE_ROW
    flat = gauss3.copy()
    flat[:, 2] = _FLAT_VALUE

    z = rs.standard_normal((n, 1))
    gauss1 = _GAUSS1_MEANS[states] + _GAUSS1_SCALES[states][:, None] * z
    covs1 = (_GAUSS1_SCALES**2)[:, None, None]

    comp = (rs.rand(n) > 0.5).astype(int)
    z = rs.standard_normal((n, 2))
    gmm = _MIX_MEANS[states, comp] + _MIX_SCALE * z
    mix_covs = np.tile(_MIX_SCALE**2 * np.eye(2), (nc, 1, 1))

    cdf = _CAT_PROBS.cumsum(axis=1)[states]
    cat = (cdf > rs.rand(n)[:, None]).argmax(axis=1)[:, None]

    multi = np.array(
        [rs.multinomial(N_TRIALS, _MULTI_PROBS[s]) for s in states]
    )
    pois = rs.poisson(_LAMBDAS[states])

    gauss3_truth = dict(common, means=_GAUSS3_MEANS, covs=covs3)
    # The fixed start of the collapse family puts state 2 on the repeated row
    # (the start is these means plus 0.5).
    collapse_means = _GAUSS3_MEANS.copy()
    collapse_means[2] = _COLLAPSE_ROW - 0.5
    collapse_truth = dict(gauss3_truth, means=collapse_means)
    gauss1_truth = dict(common, means=_GAUSS1_MEANS, covs=covs1)
    # GMMHMM: two components per state, around each state's mean.
    gauss1_truth["mix_means"] = (
        _GAUSS1_MEANS[:, None, :] + np.array([-0.5, 0.5])[None, :, None]
    )
    gauss1_truth["mix_covs"] = covs1
    gmm_truth = dict(common, mix_means=_MIX_MEANS, mix_covs=mix_covs)
    return {
        "gauss3": {"X": gauss3, "lengths": lengths, "truth": gauss3_truth},
        "flat": {"X": flat, "lengths": lengths, "truth": gauss3_truth},
        "gauss1": {"X": gauss1, "lengths": lengths, "truth": gauss1_truth},
        "collapse": {
            "X": collapse,
            "lengths": lengths,
            "truth": collapse_truth,
        },
        "gmm": {"X": gmm, "lengths": lengths, "truth": gmm_truth},
        "cat": {
            "X": cat,
            "lengths": lengths,
            "truth": dict(common, emission=_CAT_PROBS),
        },
        "multi": {
            "X": multi,
            "lengths": lengths,
            "truth": dict(common, emission=_MULTI_PROBS),
        },
        "pois": {
            "X": pois,
            "lengths": lengths,
            "truth": dict(common, lambdas=_LAMBDAS),
        },
    }


# The underflow families: a copy of a family with one row far from every
# state. No generator is drawn from.
_FAR_ROW = 50
_FAR_VALUE = 1000
_FAR_SOURCES = {"far-gauss3": "gauss3", "far-gmm": "gmm", "far-pois": "pois"}


def make_underflow_data(data):
    """
    Return ``{name: dict(X=, lengths=, truth=)}`` for the underflow families,
    each a copy of its source family in ``data`` with row ``_FAR_ROW`` (in the
    first sequence) set to ``_FAR_VALUE``.
    """
    out = {}
    for name, source in _FAR_SOURCES.items():
        X = data[source]["X"].copy()
        X[_FAR_ROW] = _FAR_VALUE
        out[name] = dict(data[source], X=X)
    return out


def _digest(*arrays):
    h = hashlib.sha256()
    for array in arrays:
        a = np.ascontiguousarray(array)
        h.update(f"{a.dtype}{a.shape}".encode())
        h.update(a.tobytes())
    return h.hexdigest()


# ---------------------------------------------------------------------------
# The list of fits.
# ---------------------------------------------------------------------------

# class -> (module, name of the sufficient statistic holding the state mass,
#           data families)
_CLASSES = {
    "GaussianHMM": ("hmm", "post", ("gauss3", "gauss1", "collapse", "flat")),
    "GMMHMM": ("hmm", "post_sum", ("gmm", "gauss1")),
    "VariationalGaussianHMM": ("vhmm", "post", ("gauss3",)),
    "CategoricalHMM": ("hmm", None, ("cat",)),
    "MultinomialHMM": ("hmm", None, ("multi",)),
    "PoissonHMM": ("hmm", "post", ("pois",)),
    "VariationalCategoricalHMM": ("vhmm", None, ("cat",)),
}
_COVARIANCE_CLASSES = ("GaussianHMM", "GMMHMM", "VariationalGaussianHMM")
_FIXED_CLASSES = (
    "GaussianHMM",
    "GMMHMM",
    "CategoricalHMM",
    "MultinomialHMM",
    "PoissonHMM",
)
_GAUSSIAN_PARAMS = (
    ("stmc", "neginf"),
    ("stmc", "default"),
    ("stm", "default"),
    ("st", "default"),
    ("stc", "default"),
)
# class -> its data family on the short sequences. GaussianHMM is fitted with
# one of its variants: the others change only which Gaussian statistics are
# gathered, not how the sequences are taken.
_SHORT_CLASSES = {
    "GaussianHMM": "short-gauss3",
    "GMMHMM": "short-gmm",
    "VariationalGaussianHMM": "short-gauss3",
    "CategoricalHMM": "short-cat",
    "MultinomialHMM": "short-multi",
    "PoissonHMM": "short-pois",
    "VariationalCategoricalHMM": "short-cat",
}
_SHORT_GAUSSIAN_PARAMS = (("stmc", "neginf"),)


def _case_name(cls, data, cov, start, impl, params, tol):
    suffix = "" if tol == "default" else "-tol" + tol
    return "|".join(
        [cls, data, cov or "-", start, impl, (params or "default") + suffix]
    )


def build_cases():
    """
    Return the list of fit cases; each is a dict, the model's recipe.

    The cases on the short sequences come after the two-sequence ones, the
    added families after all the others.
    """
    cases = []
    for cls, (_, stat_key, families) in _CLASSES.items():
        variants = (
            _GAUSSIAN_PARAMS if cls == "GaussianHMM" else ((None, "default"),)
        )
        cases += _class_cases(cls, stat_key, families, variants)
    for cls, family in _SHORT_CLASSES.items():
        variants = (
            _SHORT_GAUSSIAN_PARAMS
            if cls == "GaussianHMM"
            else ((None, "default"),)
        )
        cases += _class_cases(cls, _CLASSES[cls][1], (family,), variants)
    return cases + _added_cases()


def _is_short(case):
    return case["data"] in _SHORT_CLASSES.values()


def _is_added(case):
    return "family" in case


def _section(case):
    """The part of the dump a fit case belongs to."""
    if _is_added(case):
        return "added"
    return "short" if _is_short(case) else "main"


# The added families. Each case carries ``family`` and ``prior`` (a set of
# prior keywords, see ``_prior_keywords``, or None); a case built by
# ``set_params`` carries ``build``.
_PRIOR_CLASSES = (
    ("GaussianHMM", "gauss3"),
    ("GMMHMM", "gmm"),
    ("PoissonHMM", "pois"),
    ("CategoricalHMM", "cat"),
    ("MultinomialHMM", "multi"),
)
_SET_PARAMS_CLASSES = (
    ("VariationalGaussianHMM", "gauss3"),
    ("VariationalCategoricalHMM", "cat"),
)
# The set_params cases, besides the four-feature GaussianHMM fits, that a
# set_params-monitor case takes as its twin: one per variational class.
_SET_PARAMS_MONITOR_TWINS = (
    ("VariationalGaussianHMM", "full", "log"),
    ("VariationalCategoricalHMM", None, "log"),
)
# The refit cases: the models that drew their emission start from a
# generator they then kept in random_state, each fitted twice ("refit",
# compared under E12 with its twin, the main seeded case) or once with two
# more samples ("sample"; the MultinomialHMM built with n_trials=None).
_REFIT_CLASSES = (
    ("CategoricalHMM", "cat"),
    ("MultinomialHMM", "multi"),
    ("PoissonHMM", "pois"),
)
# The leftover cases: a GMMHMM with as many mixture components as states on
# the four-feature data, fitted as "full" (the twin) or as "tied" and then
# as "full" on the same object ("tied-then-full", compared under E13 with
# its twin). 0.3.3's tied arrays of the priors then broadcast to the full
# shapes, so its second fit kept the tied covariance weight.
_LEFTOVER_N_MIX = 3
# The letters cases: each variational class with one letter left out of
# params, the point estimate of that letter then set by no M-step.
_LETTERS_CLASSES = (
    ("VariationalCategoricalHMM", "cat", ("te", "se", "st")),
    ("VariationalGaussianHMM", "gauss3", ("tmc", "smc")),
)


# The cases of the branches 0.6.0 added to the M-steps and to fit, and the
# cases added to show a change named against 0.6.0, each carrying that
# release as its ``since``. Two starts move the fixed start:
# "unreachable" sets the first state's start probability and every
# transition into it to zero, each row then divided by its new sum;
# "zero-weight" gives the second mixture component of the first state the
# weight zero. Either leaves that state or component without posterior mass
# in every iteration, whatever the data.
_NAMED_SINCE = "0.6.0"
_FIXED_STARTS = ("fixed", "unreachable", "zero-weight")


def _covariances(cls):
    return COVARIANCE_TYPES if cls in _COVARIANCE_CLASSES else (None,)


def _added_case(
    cls,
    data,
    cov,
    start,
    impl,
    family,
    prior=None,
    *,
    params=None,
    tol="default",
    build=None,
    twin=None,
    n_trials=N_TRIALS,
    n_mix=None,
    since=None,
):
    stat_key = _CLASSES[cls][1]
    name = _case_name(cls, data, cov, start, impl, params, tol)
    if prior is not None:
        name += "|prior=" + prior
    if n_mix is not None:
        name += f"|n_mix={n_mix}"
    if build is not None:
        name += "|" + build
    case = {
        "name": name,
        "kind": "fit",
        "cls": cls,
        "data": data,
        "cov": cov,
        "start": start,
        "impl": impl,
        "params": params,
        "tol": tol,
        "stat_key": stat_key,
        "stat_defined": stat_key is not None
        and (cls != "GaussianHMM" or "m" in (params or "stmc")),
        "family": family,
        "prior": prior,
    }
    if build is not None:
        case["build"] = build
    if twin is not None:
        case["twin"] = twin
    if n_trials != N_TRIALS:
        case["n_trials"] = n_trials
    if n_mix is not None:
        case["n_mix"] = n_mix
    if since is not None:
        case["since"] = since
    return case


def _added_cases():
    prior_cases = [
        _added_case(cls, data, cov, "fixed", impl, "prior", "strong")
        for cls, data in _PRIOR_CLASSES
        for cov in _covariances(cls)
        for impl in IMPLEMENTATIONS
    ]
    lr_cases = []
    for cov in COVARIANCE_TYPES:
        for impl in IMPLEMENTATIONS:
            lr_cases += [
                _added_case(
                    "GaussianHMM", "lr-gauss3", cov, "lr", impl, "lr", "strong"
                ),
                _added_case(
                    "GaussianHMM",
                    "lr-gauss3",
                    cov,
                    "fixed",
                    impl,
                    "lr",
                    "weak",
                ),
                _added_case(
                    "GaussianHMM", "lr-gauss3", cov, "lr-seeded", impl, "lr"
                ),
            ]
    for impl in IMPLEMENTATIONS:
        for start, prior in (("lr", "strong"), ("fixed", "weak-emission")):
            lr_cases.append(
                _added_case(
                    "CategoricalHMM", "lr-cat", None, start, impl, "lr", prior
                )
            )
    wide_cases = []
    for cls in ("GaussianHMM", "GMMHMM"):
        variant = (
            {"params": "stmc", "tol": "neginf"} if cls == "GaussianHMM" else {}
        )
        for cov in ("full", "tied"):
            for start in ("fixed", "seeded"):
                wide_cases.extend(
                    _added_case(
                        cls, "wide4", cov, start, impl, "wide", **variant
                    )
                    for impl in IMPLEMENTATIONS
                )
    set_params_cases = [
        _added_case(
            cls,
            data,
            cov,
            "fixed",
            impl,
            "set_params",
            "strong",
            build="set_params",
        )
        for cls, data in _PRIOR_CLASSES
        for cov in _covariances(cls)
        for impl in IMPLEMENTATIONS
    ] + [
        _added_case(
            cls, data, cov, "seeded", impl, "set_params", build="set_params"
        )
        for cls, data in _SET_PARAMS_CLASSES
        for cov in _covariances(cls)
        for impl in IMPLEMENTATIONS
    ]
    # Built with stale n_iter and tol, then given every keyword by
    # set_params: each fits as its twin only where set_params reaches the
    # monitor the constructor built (E11).
    monitor_cases = [
        _added_case(
            c["cls"],
            c["data"],
            c["cov"],
            c["start"],
            c["impl"],
            "set_params",
            c["prior"],
            params=c["params"],
            tol=c["tol"],
            build="set_params-monitor",
            twin=c["name"],
        )
        for c in wide_cases + set_params_cases
        if (c["cls"] == "GaussianHMM" and c["family"] == "wide")
        or (c["cls"], c["cov"], c["impl"]) in _SET_PARAMS_MONITOR_TWINS
    ]
    letters_cases = [
        _added_case(cls, data, cov, "seeded", impl, "letters", params=params)
        for cls, data, variants in _LETTERS_CLASSES
        for cov in _covariances(cls)
        for impl in IMPLEMENTATIONS
        for params in variants
    ]
    refit_cases = []
    for cls, data in _REFIT_CLASSES:
        for impl in IMPLEMENTATIONS:
            twin = _case_name(cls, data, None, "seeded", impl, None, "default")
            refit_cases += [
                _added_case(
                    cls,
                    data,
                    None,
                    "seeded",
                    impl,
                    "refit",
                    build="refit",
                    twin=twin,
                ),
                _added_case(
                    cls,
                    data,
                    None,
                    "seeded",
                    impl,
                    "refit",
                    build="sample",
                    n_trials=None if cls == "MultinomialHMM" else N_TRIALS,
                ),
            ]
    leftover_cases = []
    for impl in IMPLEMENTATIONS:
        keywords = {"n_mix": _LEFTOVER_N_MIX}
        twin = _added_case(
            "GMMHMM", "wide4", "full", "seeded", impl, "leftover", **keywords
        )
        leftover_cases += [
            twin,
            _added_case(
                "GMMHMM",
                "wide4",
                "tied",
                "seeded",
                impl,
                "leftover",
                build="tied-then-full",
                twin=twin["name"],
                **keywords,
            ),
        ]
    return (
        prior_cases
        + lr_cases
        + wide_cases
        + set_params_cases
        + monitor_cases
        + letters_cases
        + refit_cases
        + leftover_cases
        + _named_cases()
    )


def _named_cases():
    """
    The cases of 0.6.0's branches, after every other fit: a state without
    posterior mass (``empty-state``), a mixture component without it
    (``empty-component``), a ``PoissonHMM`` prior of unequal entries per
    state (``per-state-prior``) and ``VariationalGaussianHMM`` covariances
    with kept means (``kept-means``); then the ``CategoricalHMM`` fits with a
    state without posterior mass (``kept-rows``), which reach no branch 0.6.0
    added and name 0.6.0, the release E17 is named against.
    """

    def case(cls, data, cov, start, impl, family, prior=None, params=None):
        return _added_case(
            cls,
            data,
            cov,
            start,
            impl,
            family,
            prior,
            params=params,
            since=_NAMED_SINCE,
        )

    cases = []
    for cov in COVARIANCE_TYPES:
        for impl in IMPLEMENTATIONS:
            cases += [
                case(
                    "GaussianHMM",
                    "gauss3",
                    cov,
                    "unreachable",
                    impl,
                    "empty-state",
                    params=params,
                )
                for params in ("stmc", "mc")
            ]
            cases += [
                case(
                    "GMMHMM",
                    "gmm",
                    cov,
                    "unreachable",
                    impl,
                    "empty-state",
                    params=params,
                )
                for params in (None, "c")
            ]
    cases += [
        case(
            "PoissonHMM",
            "pois",
            None,
            "unreachable",
            impl,
            "empty-state",
            "no-weight",
        )
        for impl in IMPLEMENTATIONS
    ]
    for cov in COVARIANCE_TYPES:
        # A tied covariance divides by the state's mass, not the
        # component's: only the clipped weights reach a branch.
        priors = ("weak-weights",) if cov == "tied" else (None, "weak-weights")
        cases += [
            case(
                "GMMHMM",
                "gmm",
                cov,
                "zero-weight",
                impl,
                "empty-component",
                prior,
            )
            for impl in IMPLEMENTATIONS
            for prior in priors
        ]
    cases += [
        case(
            "PoissonHMM",
            "pois",
            None,
            "fixed",
            impl,
            "per-state-prior",
            "per-state",
        )
        for impl in IMPLEMENTATIONS
    ]
    # A tied fit runs no test of its scales.
    cases += [
        case(
            "VariationalGaussianHMM",
            "gauss3",
            cov,
            "seeded",
            impl,
            "kept-means",
            params="stc",
        )
        for cov in ("spherical", "diag", "full")
        for impl in IMPLEMENTATIONS
    ]
    cases += [
        case("CategoricalHMM", "cat", None, "unreachable", impl, "kept-rows")
        for impl in IMPLEMENTATIONS
    ]
    return cases


def _class_cases(cls, stat_key, families, variants):
    cases = []
    covs = COVARIANCE_TYPES if cls in _COVARIANCE_CLASSES else (None,)
    starts = ("fixed", "seeded") if cls in _FIXED_CLASSES else ("seeded",)
    for data in families:
        for cov in covs:
            for start in starts:
                for impl in IMPLEMENTATIONS:
                    for params, tol in variants:
                        stat_defined = stat_key is not None and (
                            cls != "GaussianHMM" or "m" in params
                        )
                        cases.append(
                            {
                                "name": _case_name(
                                    cls, data, cov, start, impl, params, tol
                                ),
                                "kind": "fit",
                                "cls": cls,
                                "data": data,
                                "cov": cov,
                                "start": start,
                                "impl": impl,
                                "params": params,
                                "tol": tol,
                                "stat_key": stat_key,
                                "stat_defined": stat_defined,
                            }
                        )
    return cases


# The underflow cases: (class, data family, start, family of the warm start).
# "fixed" is the fixed start of build_model; "tiny" and "zero" move the
# fixed start's emission column _TINY_COLUMN into the next and set it to
# _TINY or to zero; "warm" is the seeded scaling fit on the clean family,
# refitted without initialization.
_UNDERFLOW_CLASSES = (
    ("GaussianHMM", "far-gauss3", "fixed", None),
    ("GMMHMM", "far-gmm", "fixed", None),
    ("PoissonHMM", "far-pois", "fixed", None),
    ("CategoricalHMM", "cat", "tiny", None),
    ("MultinomialHMM", "multi", "tiny", None),
    ("VariationalGaussianHMM", "far-gauss3", "warm", "gauss3"),
    ("VariationalCategoricalHMM", "cat", "warm", "cat"),
    ("CategoricalHMM", "cat", "zero", None),
)
# Below the kernel's threshold of 1e-300, above zero. Column 0, not the last:
# some scipy versions replace the last probability of a categorical row.
_TINY = 1e-320
_TINY_COLUMN = 0
# The emission count of the warm VariationalCategoricalHMM's column 0.
_TINY_COUNT = 1e-5


def build_underflow_cases():
    """
    Return the underflow cases. ``expect`` is ``"fallback"`` where the log
    functions give a finite log-likelihood, ``"error"`` where none can.
    """
    cases = []
    for cls, data, start, clean in _UNDERFLOW_CLASSES:
        covs = COVARIANCE_TYPES if cls in _COVARIANCE_CLASSES else (None,)
        for cov in covs:
            for step in ("predict", "fit"):
                if step == "predict" and cls == "VariationalCategoricalHMM":
                    # Prediction reads emissionprob_, which the warm start
                    # leaves as the clean fit made it: nothing underflows.
                    continue
                cases.append(
                    {
                        "name": "|".join(
                            ["underflow", step, cls, data, cov or "-", start]
                        ),
                        "kind": "underflow",
                        "step": step,
                        "cls": cls,
                        "data": data,
                        "clean": clean,
                        "cov": cov,
                        "start": start,
                        "impl": "scaling",
                        "params": None,
                        "tol": "default",
                        "expect": "error" if start == "zero" else "fallback",
                    }
                )
    return cases


def _spherical_variances(covs):
    return np.trace(covs, axis1=-2, axis2=-1) / covs.shape[-1]


def _gaussian_covars(covs, covariance_type):
    covs = covs * 1.5
    if covariance_type == "full":
        return covs
    if covariance_type == "diag":
        return np.diagonal(covs, axis1=-2, axis2=-1).copy()
    if covariance_type == "tied":
        return covs.mean(axis=0)
    return _spherical_variances(covs)


def _mixture_covars(covs, covariance_type, n_mix):
    covs = covs * 1.5
    if covariance_type == "full":
        return np.repeat(covs[:, None], n_mix, axis=1)
    if covariance_type == "diag":
        diag = np.diagonal(covs, axis1=-2, axis2=-1)
        return np.repeat(diag[:, None], n_mix, axis=1)
    if covariance_type == "tied":
        return covs
    return np.repeat(_spherical_variances(covs)[:, None], n_mix, axis=1)


def _threaded(case, n_threads):
    """``case`` with ``n_threads`` recorded, or ``case`` itself at 1."""
    return case if n_threads == 1 else dict(case, n_threads=n_threads)


def _model_keywords(case):
    """
    Return the constructor keywords of ``case``. ``n_threads`` is among them
    only when the case records a count other than 1, so that hmmlearn's
    constructors never receive it.
    """
    name = case["cls"]
    kw = {
        "n_components": N_COMPONENTS,
        "n_iter": N_ITER,
        "implementation": case["impl"],
        "random_state": MODEL_SEED,
    }
    if case["start"] in (*_FIXED_STARTS, "lr"):
        kw["init_params"] = ""
    elif case["start"] == "lr-seeded":
        # The tutorial's left-right model: the start and transition matrix
        # set, the emissions from the seeded start.
        kw["init_params"] = "mc"
    if case["cov"]:
        kw["covariance_type"] = case["cov"]
    if case["params"]:
        kw["params"] = case["params"]
    if case["tol"] == "neginf":
        kw["tol"] = -np.inf
    if name == "GMMHMM":
        kw["n_mix"] = case.get("n_mix", 2)
    if name == "MultinomialHMM":
        kw["n_trials"] = case.get("n_trials", N_TRIALS)
    if case.get("n_threads", 1) != 1:
        kw["n_threads"] = case["n_threads"]
    return kw


def _prior_keywords(case, truth):
    """
    Return the prior keywords of ``case``, at the shapes the classes
    document. ``"strong"``: as in hmmlearn's ``test_fit_with_priors``, a
    Dirichlet prior of ``10 * p + 2`` on probabilities ``p`` (the mixture
    weights included, so that none can become negative), the generating
    means and covariances with weight 2, ``covars_prior=1.0`` for GMMHMM as
    in hmmlearn's ``test_gmm_hmm``, 2 for both Poisson parameters.
    ``"weak"``: ``1 / n_components`` for the start and the transitions,
    ``"weak-emission"``: ``1 / n_features`` for the categorical emissions,
    the variational models' defaults. For the cases of 0.6.0's branches:
    ``"weak-weights"``, ``1 / n_mix`` for the mixture weights;
    ``"per-state"``, twice the generating Poisson rates averaged over the
    features, one unequal entry per state, with weight 2; ``"no-weight"``,
    2 for the Poisson prior with weight 0.
    """
    prior = case.get("prior")
    nc = N_COMPONENTS
    if prior is None:
        return {}
    if prior == "weak-emission":
        n_symbols = truth["emission"].shape[1]
        return {"emissionprob_prior": np.full((nc, n_symbols), 1 / n_symbols)}
    if prior == "weak":
        return {
            "startprob_prior": np.full(nc, 1 / nc),
            "transmat_prior": np.full((nc, nc), 1 / nc),
        }
    if prior == "weak-weights":
        # 1 / n_mix, below one as the weak set's 1 / n_components.
        return {"weights_prior": np.full((nc, 2), 1 / 2)}
    if prior == "per-state":
        # The generating rates averaged over the features, with weight 2:
        # one entry per state, unequal.
        return {
            "lambdas_prior": 2.0 * truth["lambdas"].mean(axis=1),
            "lambdas_weight": np.full(nc, 2.0),
        }
    if prior == "no-weight":
        return {
            "lambdas_prior": np.full(nc, 2.0),
            "lambdas_weight": np.zeros(nc),
        }
    if prior != "strong":
        raise ValueError(f"unknown prior set: {prior!r}")
    kw = {
        "startprob_prior": 10 * truth["startprob"] + 2.0,
        "transmat_prior": 10 * truth["transmat"] + 2.0,
    }
    name, cov = case["cls"], case["cov"]
    if name == "GaussianHMM":
        covs = truth["covs"]
        kw["means_prior"] = truth["means"]
        kw["means_weight"] = 2.0
        if cov == "full":
            kw["covars_prior"] = covs
        elif cov == "tied":
            kw["covars_prior"] = covs.mean(axis=0)
        elif cov == "diag":
            kw["covars_prior"] = np.diagonal(covs, axis1=1, axis2=2).copy()
        else:
            # One variance per state, as a column: an (n_components,) array
            # would be read per feature.
            kw["covars_prior"] = _spherical_variances(covs)[:, None]
        n_features = covs.shape[-1]
        kw["covars_weight"] = 2.0 + (
            n_features if cov in ("full", "tied") else 0
        )
    elif name == "GMMHMM":
        kw["weights_prior"] = 10 * np.full((nc, 2), 0.5) + 2.0
        kw["means_prior"] = truth["mix_means"]
        kw["means_weight"] = 2.0
        kw["covars_prior"] = 1.0
    elif name == "PoissonHMM":
        # One entry per state, the documented shape, all equal: hmmlearn
        # 0.3.3 reads the array along the features, as many here as
        # states, and equal entries give it the same prior.
        kw["lambdas_prior"] = np.full(nc, 2.0)
        kw["lambdas_weight"] = np.full(nc, 2.0)
    elif name == "CategoricalHMM":
        kw["emissionprob_prior"] = 10 * truth["emission"] + 2.0
    return kw


# The keywords of the convergence monitor. 0.3.3's monitor takes them from
# the constructor only, so a set_params case gives them there; a
# set_params-monitor case gives the constructor the stale values below and
# set_params every keyword, these included.
_MONITOR_KEYWORDS = ("n_iter", "tol", "verbose")
_STALE_N_ITER = 1
_STALE_TOL = np.inf


def build_model(modules, case, data):
    """Return the unfitted model of ``case``."""
    cls = getattr(modules[_CLASSES[case["cls"]][0]], case["cls"])
    kw = dict(_model_keywords(case), **_prior_keywords(case, data["truth"]))
    if case.get("build") == "set_params":
        monitor = {k: kw.pop(k) for k in _MONITOR_KEYWORDS if k in kw}
        model = cls(**monitor)
        model.set_params(**kw)
    elif case.get("build") == "set_params-monitor":
        stale = {"n_iter": _STALE_N_ITER}
        if "tol" in kw:
            stale["tol"] = _STALE_TOL
        model = cls(**stale)
        model.set_params(**kw)
    else:
        model = cls(**kw)
    if case["start"] in (*_FIXED_STARTS, "lr"):
        _set_fixed_start(model, case, data["truth"])
        _move_fixed_start(model, case)
    if case["start"] in ("lr", "lr-seeded"):
        model.startprob_ = data["truth"]["startprob"].copy()
        model.transmat_ = data["truth"]["transmat"].copy()
    return model


def _move_fixed_start(model, case):
    """Give the first state, or its second component, no posterior mass."""
    if case["start"] == "unreachable":
        startprob = np.array(model.startprob_)
        transmat = np.array(model.transmat_)
        startprob[0] = 0.0
        transmat[:, 0] = 0.0
        model.startprob_ = startprob / startprob.sum()
        model.transmat_ = transmat / transmat.sum(axis=1)[:, None]
    elif case["start"] == "zero-weight":
        weights = np.array(model.weights_)
        weights[0] = [1.0, 0.0]
        model.weights_ = weights


def _fixed_chain(truth):
    """The fixed start's ``startprob_`` and ``transmat_`` for ``truth``."""
    nc = N_COMPONENTS
    return (
        0.8 * truth["startprob"] + 0.2 / nc,
        0.8 * truth["transmat"] + 0.2 / nc,
    )


def _fixed_emission(truth):
    """The fixed start's ``emissionprob_`` for ``truth``."""
    n_symbols = truth["emission"].shape[1]
    return 0.8 * truth["emission"] + 0.2 / n_symbols


def _set_fixed_start(model, case, truth):
    nc = N_COMPONENTS
    model.startprob_, model.transmat_ = _fixed_chain(truth)
    name = case["cls"]
    if name == "GaussianHMM":
        model.means_ = truth["means"] + 0.5
        model.covars_ = _gaussian_covars(truth["covs"], case["cov"])
    elif name == "GMMHMM":
        model.weights_ = np.full((nc, 2), 0.5)
        model.means_ = truth["mix_means"] + 0.5
        model.covars_ = _mixture_covars(truth["mix_covs"], case["cov"], 2)
    elif name in ("CategoricalHMM", "MultinomialHMM"):
        model.emissionprob_ = _fixed_emission(truth)
    elif name == "PoissonHMM":
        model.lambdas_ = truth["lambdas"] + 0.5


def _e17_start(name):
    """
    The ``"unreachable"`` start's ``transmat_`` or ``emissionprob_`` (*name*)
    of the families drawn from the default chain, computed here: the rows
    E17 lets this package keep.
    """
    if name == "emissionprob_":
        return _fixed_emission({"emission": _CAT_PROBS})
    startprob, transmat = _fixed_chain(
        {"startprob": _STARTPROB, "transmat": _TRANSMAT}
    )
    start = types.SimpleNamespace(startprob_=startprob, transmat_=transmat)
    _move_fixed_start(start, {"start": "unreachable"})
    return start.transmat_


# ---------------------------------------------------------------------------
# What is recorded for one fitted model.
# ---------------------------------------------------------------------------


def _as_array(name, value):
    array = np.asarray(value)
    if array.dtype == object:
        raise TypeError(f"{name}: cannot record an object array")
    return array


def _model_arrays(model):
    """Every fitted array of ``model``, after the fit or after its failure."""
    arrays = {}
    for name, value in vars(model).items():
        if name.endswith("_") and name != "monitor_":
            arrays[name] = _as_array(name, value)
    n_features = getattr(model, "n_features", None)
    if n_features is not None:
        arrays["n_features"] = np.asarray(n_features)
    monitor = model.monitor_
    arrays["monitor_history"] = np.asarray(
        list(monitor.history), dtype=np.float64
    )
    arrays["monitor_iter"] = np.asarray(monitor.iter)
    arrays["monitor_converged"] = np.asarray(monitor.converged)
    rs = vars(model).get("random_state")
    if isinstance(rs, np.random.RandomState):
        _, key, pos, has_gauss, cached = rs.get_state()
        arrays["random_state_key"] = key
        arrays["random_state_pos"] = np.asarray(pos)
        arrays["random_state_gauss"] = np.asarray([has_gauss, cached])
    _, key, pos, _, _ = np.random.get_state()
    arrays["global_random_key"] = key
    arrays["global_random_pos"] = np.asarray(pos)
    return arrays


def _json_default(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.random.RandomState):
        return "<RandomState>"
    text = repr(value)
    if " at 0x" in text:
        raise TypeError(f"parameter without a stable repr: {text}")
    return text


def _params_json(model):
    return json.loads(json.dumps(model.get_params(), default=_json_default))


def _error(exc):
    return [type(exc).__name__, str(exc)]


def _recorders(arrays, errors, prefix):
    """Return ``run`` and ``put``, which record into ``arrays``, ``errors``."""

    def run(step, func):
        try:
            return func()
        except Exception as exc:  # noqa: BLE001
            errors[prefix + step] = _error(exc)
            return None

    def put(key, value):
        if value is not None:
            arrays[prefix + key] = _as_array(key, value)

    return run, put


def _probe_inference(model, X, lengths, arrays, errors, prefix=""):
    """Score, both decodes and the posteriors, recording each result."""
    run, put = _recorders(arrays, errors, prefix)
    put("score", run("score", lambda: model.score(X, lengths)))
    for algorithm in ("viterbi", "map"):
        out = run(
            f"decode_{algorithm}",
            lambda a=algorithm: model.decode(X, lengths, a),
        )
        if out is not None:
            put(f"decode_{algorithm}_logprob", out[0])
            put(f"decode_{algorithm}_states", out[1])
    put(
        "predict_proba",
        run("predict_proba", lambda: model.predict_proba(X, lengths)),
    )


def _probe(model, X, lengths, arrays, errors, prefix=""):
    """Run every read-only call on a fitted model, recording each result."""
    _probe_inference(model, X, lengths, arrays, errors, prefix)
    run, put = _recorders(arrays, errors, prefix)
    out = run(
        "sample", lambda: model.sample(N_SAMPLES, random_state=SAMPLE_SEED)
    )
    if out is not None:
        put("sample_X", out[0])
        put("sample_states", out[1])
    try:
        put("covars_", model.covars_)
    except AttributeError:
        pass
    except Exception as exc:  # noqa: BLE001
        errors[prefix + "covars_"] = _error(exc)
    # The variational models have no information criteria: no key on
    # either side, so a package that adds or drops one shows as a key that
    # one side lacks.
    for name in ("aic", "bic"):
        if callable(getattr(model, name, None)):
            put(name, run(name, lambda n=name: getattr(model, n)(X, lengths)))


def _unfactored_covars(model, name):
    """
    The number of the covariance matrices in ``model``'s attribute ``name``
    whose plain Cholesky factorization raises ``LinAlgError``. A matrix that
    is not finite, which scipy refuses with ``ValueError``, is not counted:
    the density does not retry it.
    """
    # Imported once the thread variables are checked (module docstring).
    from scipy import linalg

    covars = np.asarray(getattr(model, name))
    nf = covars.shape[-1]
    count = 0
    for cv in covars.reshape(-1, nf, nf):
        try:
            linalg.cholesky(cv, lower=True)
        except linalg.LinAlgError:
            count += 1
        except ValueError:
            pass
    return count


def _recording_class(cls, stat_key):
    """
    Subclass of ``cls`` that keeps what its last M-step was given: the state
    mass the class itself accumulates (``stat_key``) and an independent sum of
    the posteriors of the E-step. A ``GaussianHMM`` or ``GMMHMM`` with full or
    tied covariances also counts, over each fit, the covariance matrices
    whose plain factorization fails at each M-step's entry: those the E-step
    before it read (``_unfactored_covars``).
    """
    recounted = _RECOUNTED.get(cls.__name__)

    class Recorder(cls):
        def fit(self, X, lengths=None):
            # Counted afresh at each fit: a refit and a tied-then-full case
            # fit twice.
            self._rec_unfactored = (
                0
                if recounted is not None
                and self.covariance_type in ("full", "tied")
                else None
            )
            return super().fit(X, lengths)

        def _accumulate_sufficient_statistics(
            self, stats, X, lattice, posteriors, fwdlattice, bwdlattice
        ):
            if getattr(self, "_rec_sum", None) is None:
                self._rec_sum = np.zeros(self.n_components)
            self._rec_sum += posteriors.sum(axis=0)
            super()._accumulate_sufficient_statistics(
                stats, X, lattice, posteriors, fwdlattice, bwdlattice
            )

        def _do_mstep(self, stats):
            if getattr(self, "_rec_unfactored", None) is not None:
                self._rec_unfactored += _unfactored_covars(self, recounted)
            self._rec_post_sum = self._rec_sum
            self._rec_sum = None
            if stat_key is not None:
                self._rec_stat = stats[stat_key].copy()
            super()._do_mstep(stats)

    Recorder.__name__ = cls.__name__
    Recorder.__qualname__ = cls.__qualname__
    return Recorder


def _is_hmmlearn(modules):
    return modules["vhmm"].__name__.split(".")[0] == "hmmlearn"


def _fit(modules, model, case, X, lengths):
    """
    Fit ``model``. hmmlearn's model of a ``letters`` case is given, by
    assignment, the point estimates its ``fit`` does not set: a uniform
    ``transmat_`` before the fit where ``"t"`` is left out (0.3.3's loop reads
    its row sums after each M-step), and after the fit each estimate whose
    letter is left out, from its posterior. Those estimates are compared
    with this script's transcription of 0.3.3's M-step (the posterior over
    its total, each row over its own for the matrices), not with code 0.3.3
    ran; the posteriors, the monitor's history and the predictions are
    0.3.3's own. This package's model is fitted as it is: it must set the
    same estimates itself. The model of a ``refit`` case is fitted twice;
    that of a ``tied-then-full`` case is fitted, given
    ``covariance_type="full"`` and fitted again.
    """
    assign = case.get("family") == "letters" and _is_hmmlearn(modules)
    letters = case["params"] or ""
    if assign and "t" not in letters:
        model.transmat_ = np.full(
            (N_COMPONENTS, N_COMPONENTS), 1 / N_COMPONENTS
        )
    model.fit(X, lengths)
    if case.get("build") == "refit":
        model.fit(X, lengths)
    elif case.get("build") == "tied-then-full":
        model.covariance_type = "full"
        model.fit(X, lengths)
    if not assign:
        return
    if "s" not in letters:
        start = model.startprob_posterior_
        model.startprob_ = start / start.sum()
    if "t" not in letters:
        trans = model.transmat_posterior_
        model.transmat_ = trans / trans.sum(axis=1)[:, None]
    if "e" not in letters and hasattr(model, "emissionprob_posterior_"):
        emission = model.emissionprob_posterior_
        model.emissionprob_ = emission / emission.sum(axis=1)[:, None]


def _fit_recorded(modules, case, data, plain_arrays):
    """Refit with the recording subclass; check it changed nothing."""
    recorder_cls = _recording_class(
        getattr(modules[_CLASSES[case["cls"]][0]], case["cls"]),
        case["stat_key"],
    )
    np.random.seed(GLOBAL_SEED)
    model = build_model(modules, case, data)
    model.__class__ = recorder_cls
    _fit(modules, model, case, data["X"], data["lengths"])
    arrays = _model_arrays(model)
    for key in sorted(set(arrays) | set(plain_arrays)):
        if (
            key not in arrays
            or key not in plain_arrays
            or (arrays[key].tobytes() != plain_arrays[key].tobytes())
        ):
            raise AssertionError(
                f"{case['name']}: the recording subclass moved {key}"
            )
    out = {"m01_post_sum_last": model._rec_post_sum}
    if case["stat_key"] is not None:
        out["m01_stat_last"] = model._rec_stat
    unfactored = getattr(model, "_rec_unfactored", None)
    if unfactored is not None:
        out[UNFACTORED_KEY] = np.asarray(unfactored, dtype=np.int64)
    return out


def _dump_fit(modules, case, data, pickle_dir):
    arrays, errors = {}, {}
    X, lengths = data["X"], data["lengths"]
    np.random.seed(GLOBAL_SEED)
    model = build_model(modules, case, data)
    params = None
    try:
        _fit(modules, model, case, X, lengths)
    except Exception as exc:  # noqa: BLE001
        errors["fit"] = _error(exc)
    arrays.update(_model_arrays(model))
    if "fit" not in errors:
        params = _params_json(model)
        _probe(model, X, lengths, arrays, errors)
        arrays.update(_fit_recorded(modules, case, data, _model_arrays(model)))
        if pickle_dir is not None:
            blob = pickle.dumps(model)
            (pickle_dir / f"{case['index']:04d}.pkl").write_bytes(blob)
        if case.get("build") == "sample":
            _sample_from_the_model(model, arrays, errors)
    return {"meta": case, "arrays": arrays, "errors": errors, "params": params}


def _sample_from_the_model(model, arrays, errors):
    """
    Record a sample drawn with ``random_state=MODEL_SEED``, then one drawn
    from the model's own ``random_state``. Last, since the second may
    advance a generator the model holds.
    """
    run, put = _recorders(arrays, errors, "")
    for label, keywords in (
        ("sample_model_seed", {"random_state": MODEL_SEED}),
        ("sample_unseeded", {}),
    ):
        out = run(label, lambda k=keywords: model.sample(N_SAMPLES, **k))
        if out is not None:
            put(label + "_X", out[0])
            put(label + "_states", out[1])


def _underflow_model(modules, case, data):
    """The model of an underflow case, before the call that underflows."""
    if case["start"] == "warm":
        clean = data[case["clean"]]
        model = build_model(modules, dict(case, start="seeded"), clean)
        model.fit(clean["X"], clean["lengths"])
        model.init_params = ""
        if case["cls"] == "VariationalCategoricalHMM":
            model.emissionprob_posterior_[:, _TINY_COLUMN] = _TINY_COUNT
        return model
    model = build_model(modules, dict(case, start="fixed"), data[case["data"]])
    if case["start"] in ("tiny", "zero"):
        emission = np.array(model.emissionprob_)
        emission[:, _TINY_COLUMN + 1] += emission[:, _TINY_COLUMN]
        emission[:, _TINY_COLUMN] = _TINY if case["start"] == "tiny" else 0
        model.emissionprob_ = emission
    return model


def _dump_underflow(modules, case, data):
    """
    A prediction case predicts on the first sequence alone, with
    ``implementation="log"`` (the plain keys) and then ``"scaling"`` (keys
    prefixed ``scaling:``); a fit case fits on every sequence and, when the
    fit returns, probes the fitted model.
    """
    arrays, errors = {}, {}
    family = data[case["data"]]
    X, lengths = family["X"], family["lengths"]
    np.random.seed(GLOBAL_SEED)
    model = _underflow_model(modules, case, data)
    params = None
    if case["step"] == "predict":
        first = X[: lengths[0]]
        for impl, prefix in (("log", ""), ("scaling", "scaling:")):
            model.implementation = impl
            _probe_inference(model, first, None, arrays, errors, prefix)
    else:
        try:
            model.fit(X, lengths)
        except Exception as exc:  # noqa: BLE001
            errors["fit"] = _error(exc)
        arrays.update(_model_arrays(model))
        if "fit" not in errors:
            params = _params_json(model)
            _probe(model, X, lengths, arrays, errors)
    return {"meta": case, "arrays": arrays, "errors": errors, "params": params}


class _MappingUnpickler(pickle.Unpickler):
    """Load a pickle written under another package name."""

    def __init__(self, file, source, target):
        super().__init__(file)
        self._source, self._target = source, target

    def find_class(self, module, name):
        if module == self._source or module.startswith(self._source + "."):
            module = self._target + module[len(self._source) :]
        return super().find_class(module, name)


def _dump_pickled(package, pickle_file, case, data):
    arrays, errors = {}, {}
    with open(pickle_file, "rb") as f:
        model = _MappingUnpickler(f, "hmmlearn", package).load()
    _probe(model, data["X"], data["lengths"], arrays, errors)
    return {
        "meta": dict(case, kind="pickled"),
        "arrays": arrays,
        "errors": errors,
        "params": _params_json(model),
    }


# ---------------------------------------------------------------------------
# Utilities: normalize and fill_covars on fixed arrays.
# ---------------------------------------------------------------------------


def _utility_inputs():
    rs = np.random.RandomState(10)
    cases = []
    a1 = rs.rand(7) + 0.1
    cases += [
        ("normalize", {"axis": None}, a1),
        ("normalize", {"axis": 0}, a1),
    ]
    a2 = rs.rand(4, 5) + 0.1
    a2[1, :] = 0
    a2[:, 3] = 0
    a2f = a2.astype(np.float32)
    for axis in (None, 0, 1, -1):
        cases.append(("normalize", {"axis": axis}, a2))
    cases.append(("normalize", {"axis": 0}, a2f))
    a3 = rs.rand(3, 4, 5) + 0.1
    a3[1, 2, :] = 0
    a3[:, 1, 3] = 0
    a3[2, :, 4] = 0
    for axis in (None, 0, 1, 2, -1):
        cases.append(("normalize", {"axis": axis}, a3))
    nc, nf = 3, 2
    cases += [
        (
            "fill_covars",
            {"covariance_type": "full", "n_components": nc, "n_features": nf},
            rs.rand(nc, nf, nf) + 1,
        ),
        (
            "fill_covars",
            {"covariance_type": "diag", "n_components": nc, "n_features": nf},
            rs.rand(nc, nf) + 1,
        ),
        (
            "fill_covars",
            {"covariance_type": "tied", "n_components": nc, "n_features": nf},
            rs.rand(nf, nf) + 1,
        ),
        (
            "fill_covars",
            {
                "covariance_type": "spherical",
                "n_components": nc,
                "n_features": nf,
            },
            rs.rand(nc) + 1,
        ),
    ]
    # The layouts a spherical GaussianHMM holds: one variance repeated over
    # the features, whether it comes from the start or from a fit.
    for label, values, nf in (
        ("start-0.1", np.full(3, 0.1), 3),
        ("start-steps", np.array([0.1, 0.2, 0.3]), 3),
        ("start-one-feature", np.array([0.1, 0.7]), 1),
        ("fitted", rs.rand(3) + 0.5, 3),
        ("fitted-wide", rs.rand(2) + 0.5, 9),
    ):
        tiled = np.tile(values[:, None], (1, nf))
        cases.append(
            (
                "fill_covars",
                {
                    "covariance_type": "spherical",
                    "n_components": len(values),
                    "n_features": nf,
                    "layout": label,
                },
                tiled,
            )
        )
    return cases


def _utility_name(index, kind, options):
    text = ",".join(f"{k}={v}" for k, v in sorted(options.items()))
    return f"{kind}|{index:02d}|{text}"


def build_utility_cases():
    out = []
    for index, (kind, options, array) in enumerate(_utility_inputs()):
        out.append(
            {
                "name": _utility_name(index, kind, options),
                "kind": kind,
                "options": options,
                "input": array,
                "dtype": str(array.dtype),
            }
        )
    return out


def _dump_utility(package, case):
    utils = importlib.import_module(f"{package}.utils")
    options = {k: v for k, v in case["options"].items() if k != "layout"}
    source = case["input"]
    errors = {}
    result = None
    try:
        if case["kind"] == "normalize":
            result = source.copy()
            with np.errstate(all="ignore"):
                utils.normalize(result, **options)
        else:
            result = utils.fill_covars(source.copy(), **options)
    except Exception as exc:  # noqa: BLE001
        errors["call"] = _error(exc)
    arrays = {"input": source}
    if result is not None:
        arrays["result"] = _as_array("result", result)
    meta = {k: v for k, v in case.items() if k != "input"}
    return {"meta": meta, "arrays": arrays, "errors": errors, "params": None}


# ---------------------------------------------------------------------------
# Writing and reading a dump.
# ---------------------------------------------------------------------------


def write_dump(out, environment, data_sha256, cases, left_out=None):
    """
    Write ``cases`` (dicts ``meta``, ``arrays``, ``errors``, ``params``),
    ``environment`` and ``left_out`` (the cases not run, ``{name: since}``)
    under the directory ``out``.
    """
    out = Path(out)
    (out / "cases").mkdir(parents=True, exist_ok=True)
    entries = {}
    for number, case in enumerate(cases):
        file = f"{number:04d}.npz"
        np.savez(out / "cases" / file, **case["arrays"])
        entries[case["meta"]["name"]] = {
            "meta": case["meta"],
            "errors": case["errors"],
            "params": case["params"],
            "file": file,
        }
    manifest = {
        "format": 1,
        "environment": environment,
        "data_sha256": data_sha256,
        "cases": entries,
        "left_out": left_out or {},
    }
    (out / "manifest.json").write_text(
        json.dumps(
            manifest,
            indent=1,
            sort_keys=True,
            default=_json_default,
            allow_nan=True,
        )
    )


def read_dump(path):
    """Return ``(manifest, {case name: {arrays, ...}})`` for a dump."""
    path = Path(path)
    manifest = json.loads((path / "manifest.json").read_text())
    cases = {}
    for name, entry in manifest["cases"].items():
        with np.load(path / "cases" / entry["file"]) as npz:
            arrays = {key: npz[key] for key in npz.files}
        cases[name] = dict(entry, arrays=arrays)
    return manifest, cases


# ---------------------------------------------------------------------------
# The dump command.
# ---------------------------------------------------------------------------


def _require_one_thread():
    wrong = {
        v: os.environ.get(v)
        for v in THREAD_VARIABLES
        if os.environ.get(v) != "1"
    }
    if wrong:
        raise SystemExit(
            "refusing to run: set "
            + ", ".join(THREAD_VARIABLES)
            + " to 1 before starting Python (now: "
            + repr(wrong)
            + ")"
        )


def _file_sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _environment(package, modules):
    import scipy
    import sklearn
    import threadpoolctl

    extension = importlib.import_module(f"{package}._hmmc")
    return {
        "package": package,
        "package_version": importlib.metadata.version(DISTRIBUTIONS[package]),
        "extension_sha256": _file_sha256(extension.__file__),
        "script_sha256": _file_sha256(__file__),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "scikit_learn": sklearn.__version__,
        "threadpoolctl": threadpoolctl.__version__,
        "machine": f"{platform.system()} {platform.machine()}",
        "thread_variables": {v: os.environ.get(v) for v in THREAD_VARIABLES},
        # threadpoolctl lists the libraries in the order they were found,
        # which changes between runs.
        "threadpool_info": sorted(
            threadpoolctl.threadpool_info(),
            key=lambda lib: (lib["filepath"], lib["internal_api"]),
        ),
    }


def _release(version):
    """The tuple of a version of three decimal numbers, or ``None``."""
    parts = version.split(".")
    if len(parts) != 3 or not all(p.isdecimal() for p in parts):
        return None
    return tuple(int(p) for p in parts)


def runs_case(since, package, version):
    """
    Whether a dump of ``package`` at ``version`` runs a case whose first
    release is ``since``.

    A case with no ``since`` always runs. ``since`` names a release of this
    package, so hmmlearn runs none of them. A release of this package (a
    version of three numbers, as a build from its tag records it) runs the
    cases that name it or an older one; any other version is a build between
    two releases, which runs every case of its own script. ``since`` is the
    first release with the option the case uses or the branch it reaches,
    which can be older than the release the case was written in, or, for a
    case added to show a change named against a release, that release.
    """
    if since is None:
        return True
    if package == "hmmlearn":
        return False
    release = _release(version)
    return release is None or release >= _release(since)


def newest_since(cases):
    """The newest ``since`` of ``cases``, or ``None`` if none names one."""
    sinces = [case["since"] for case in cases if case.get("since")]
    return max(sinces, key=_release, default=None)


def fork_version_refusal(version, since):
    """
    Why this package at ``version`` cannot be checked against its cases
    whose newest first release is ``since``, or ``None`` if it can.

    A release older than ``since`` would leave those cases out of its dump,
    and ``compare`` would report them without comparing them. A build
    between two releases runs every case and is never refused.
    """
    if runs_case(since, "hmmcraft", version):
        return None
    return (
        f"hmm-craft {version} is a release older than {since}, the first "
        "release of some of the cases: its dump would leave them out"
    )


def _split_by_release(fits, package, version):
    """
    Split ``(index, case)`` pairs into those ``package`` at ``version`` runs
    and ``{name: since}`` of those it leaves out.
    """
    kept, left_out = [], {}
    for index, case in fits:
        since = case.get("since")
        if runs_case(since, package, version):
            kept.append((index, case))
        else:
            left_out[case["name"]] = since
    return kept, left_out


def dump(package, out, load_pickles=None, n_threads=1):
    """
    Fit every case with ``package``, its models with ``n_threads`` (at most
    the processors the process may use), and write the dump to ``out``.
    """
    _require_one_thread()
    import threadpoolctl

    warnings.simplefilter("ignore")
    logging.disable(logging.CRITICAL)
    modules = {
        name: importlib.import_module(f"{package}.{name}")
        for name in ("hmm", "vhmm")
    }
    data = make_data()
    out = Path(out)
    pickle_dir = None
    if package == "hmmlearn":
        pickle_dir = out / "pickles"
        pickle_dir.mkdir(parents=True, exist_ok=True)
    results = []
    fits = [
        (index, _threaded(case, n_threads))
        for index, case in enumerate(build_cases())
    ]
    with threadpoolctl.threadpool_limits(limits=1):
        environment = _environment(package, modules)
        # Each case keeps its index in the full list: hmmlearn's pickle files
        # are named by it.
        fits, left_out = _split_by_release(
            fits, package, environment["package_version"]
        )
        for index, case in fits:
            if _section(case) == "main":
                results.append(
                    _dump_indexed_fit(modules, index, case, data, pickle_dir)
                )
        results.extend(
            _dump_utility(package, case) for case in build_utility_cases()
        )
        if load_pickles is not None:
            results += _pickle_pass(
                package, Path(load_pickles), data, section="main"
            )
        # Last, so the cases above keep their file numbers.
        data.update(make_underflow_data(data))
        for built in build_underflow_cases():
            case = _threaded(built, n_threads)
            family = data[case["data"]]
            lengths = family["lengths"].tolist()
            if case["step"] == "predict":
                lengths = lengths[:1]
            case = dict(
                case, lengths=lengths, n_features=int(family["X"].shape[1])
            )
            results.append(_dump_underflow(modules, case, data))
        # Then, for the same reason: the fits on the short sequences, then
        # their pickled models, on data drawn only now.
        data.update(make_short_data())
        for index, case in fits:
            if _section(case) == "short":
                results.append(
                    _dump_indexed_fit(modules, index, case, data, pickle_dir)
                )
        if load_pickles is not None:
            results += _pickle_pass(
                package, Path(load_pickles), data, section="short"
            )
        # Last again: the added families, then their pickled models.
        data.update(make_added_data())
        for index, case in fits:
            if _section(case) == "added":
                results.append(
                    _dump_indexed_fit(modules, index, case, data, pickle_dir)
                )
        if load_pickles is not None:
            results += _pickle_pass(
                package, Path(load_pickles), data, section="added"
            )
    data_sha256 = {
        name: _digest(d["X"], d["lengths"]) for name, d in data.items()
    }
    for case in build_utility_cases():
        data_sha256[case["name"]] = _digest(case["input"])
    environment["pickles_loaded"] = load_pickles is not None
    write_dump(out, environment, data_sha256, results, left_out)
    n_fits = sum(r["meta"]["kind"] == "fit" for r in results)
    n_underflow = sum(r["meta"]["kind"] == "underflow" for r in results)
    print(
        f"wrote {len(results)} cases ({n_fits} fits, {n_underflow} "
        f"underflow cases) to {out}"
        + (f", left out {len(left_out)}" if left_out else "")
    )
    return 0


def _dump_indexed_fit(modules, index, case, data, pickle_dir):
    family = data[case["data"]]
    case = dict(
        case,
        index=index,
        lengths=family["lengths"].tolist(),
        n_features=int(family["X"].shape[1]),
    )
    return _dump_fit(modules, case, family, pickle_dir)


def _pickle_pass(package, ref_dir, data, section):
    """Probe the reference's pickled fits of one section of the dump."""
    manifest = json.loads((ref_dir / "manifest.json").read_text())
    results = []
    for name, entry in manifest["cases"].items():
        meta = entry["meta"]
        if meta["kind"] != "fit" or entry["errors"].get("fit"):
            continue
        if _section(meta) != section:
            continue
        file = ref_dir / "pickles" / f"{meta['index']:04d}.pkl"
        case = dict(meta, name="pickled:" + name)
        results.append(_dump_pickled(package, file, case, data[meta["data"]]))
    return results


# ---------------------------------------------------------------------------
# The compare command.
# ---------------------------------------------------------------------------

Difference = namedtuple("Difference", "case key text")

_COMPARED_ENVIRONMENT = (
    "python",
    "numpy",
    "scipy",
    "scikit_learn",
    "threadpoolctl",
    "script_sha256",
    "machine",
)
_PROBE_STEPS = (
    "score",
    "decode_viterbi",
    "decode_map",
    "predict_proba",
    "sample",
    "covars_",
    "aic",
    "bic",
)
_PICKLED = "pickled:"
# The state of numpy's global generator after a fit, as ``_model_arrays``
# records it.
_GLOBAL_RANDOM_KEYS = ("global_random_key", "global_random_pos")
# The prediction steps E7 applies to -> the keys each records.
_E7_STEPS = {
    "score": ("score",),
    "predict_proba": ("predict_proba",),
    "decode_map": ("decode_map_logprob", "decode_map_states"),
}
# The steps whose error E14 may excuse, by the case's step.
_E14_STEPS = {
    "predict": tuple("scaling:" + step for step in _E7_STEPS),
    "fit": ("fit",),
}
# The families of the "unreachable" cases, drawn from the default chain.
_E17_DATA = ("gauss3", "gmm", "pois", "cat")
# The parameters whose rows E17 may excuse.
_E17_ROWS = ("transmat_", "emissionprob_")
# The prediction steps 0.6.0 refused where E17 applies -> the keys each
# records.
_E17_STEPS = {
    "score": ("score",),
    "decode_viterbi": ("decode_viterbi_logprob", "decode_viterbi_states"),
    "decode_map": ("decode_map_logprob", "decode_map_states"),
    "predict_proba": ("predict_proba",),
    "sample": ("sample_X", "sample_states"),
    "aic": ("aic",),
    "bic": ("bic",),
}


# The parameters whose non-zero value makes E8 apply, and the keys it
# excuses: everything the fitted rates move, but the state occupancy, which
# E6 checks against the fork's own recorded sums.
_E8_PRIORS = ("lambdas_prior", "lambdas_weight")
_E8_KEYS = (
    "lambdas_",
    "startprob_",
    "transmat_",
    "monitor_history",
    "score",
    "aic",
    "bic",
    "decode_viterbi_logprob",
    "decode_viterbi_states",
    "decode_map_logprob",
    "decode_map_states",
    "predict_proba",
    "sample_X",
    "sample_states",
    "m01_post_sum_last",
    "m01_stat_last",
)


class Result:
    """Outcome of a comparison."""

    def __init__(self):
        self.refused = []
        self.differences = []
        self.fired = Counter()
        self.examples = {}
        # Cases compared, equal, with their twin's reference, by the
        # exception that swapped it (E11 counts its own in ``fired``).
        self.swapped = Counter()
        self.n_cases = 0
        self.n_arrays = 0
        # (side, since, name) of each case one dump or both left out.
        self.left_out = []
        self.ref_environment = None
        self.fork_environment = None

    @property
    def code(self):
        if self.refused:
            return 2
        return 1 if self.differences else 0

    def fire(self, exception, case):
        self.fired[exception] += 1
        self.examples.setdefault(exception, [])
        if case not in self.examples[exception]:
            self.examples[exception].append(case)


def _same(a, b):
    return (
        a.dtype == b.dtype
        and a.shape == b.shape
        and (a.tobytes() == b.tobytes())
    )


def _nan_sign_only(ref, fork):
    """
    Whether ``fork`` differs from ``ref`` only in the sign bit of NaN
    entries: the same dtype (a float of 2, 4 or 8 bytes) and shape, one
    entry or more that differs, and every entry that differs NaN on both
    sides with the same payload.
    """
    if (
        ref.dtype != fork.dtype
        or ref.shape != fork.shape
        or ref.dtype.kind != "f"
        or ref.dtype.itemsize not in (2, 4, 8)
    ):
        return False
    bits = np.dtype(f"u{ref.dtype.itemsize}")
    a = np.ascontiguousarray(ref).view(bits)
    b = np.ascontiguousarray(fork).view(bits)
    sign = bits.type(1) << bits.type(8 * ref.dtype.itemsize - 1)
    differ = a != b
    return bool(
        differ.any()
        and ((a ^ b)[differ] == sign).all()
        and np.isnan(ref[differ]).all()
        and np.isnan(fork[differ]).all()
    )


def _finite(value):
    return value.dtype.kind != "f" or bool(np.isfinite(value).all())


def _describe(ref, fork):
    if ref.dtype != fork.dtype:
        return f"dtype: reference {ref.dtype}, fork {fork.dtype}"
    if ref.shape != fork.shape:
        return f"shape: reference {ref.shape}, fork {fork.shape}"
    size = ref.dtype.itemsize
    rb = np.ascontiguousarray(ref).view(np.uint8).reshape(-1, size)
    fb = np.ascontiguousarray(fork).view(np.uint8).reshape(-1, size)
    first = int((rb != fb).any(axis=1).argmax())
    # Plain Python values: numpy 2 prints a scalar as np.float64(...).
    index = tuple(int(i) for i in np.unravel_index(first, ref.shape))
    a, b = ref.reshape(-1)[first].item(), fork.reshape(-1)[first].item()
    return (
        f"{ref.dtype} {ref.shape}: first difference at {index}: "
        f"reference {a!r}, fork {b!r}"
    )


def _canonical(value):
    return json.dumps(value, sort_keys=True, allow_nan=True)


def _normalised_error(error):
    if error is None:
        return None
    return [error[0], error[1].replace("hmmcraft", "hmmlearn")]


def _refusals(ref, fork):
    """Reasons the two dumps cannot be compared; empty if they can."""
    reasons = []
    ref_env, fork_env = ref[0]["environment"], fork[0]["environment"]
    reasons.extend(
        f"environment differs in {field}: reference "
        f"{ref_env.get(field)!r}, fork {fork_env.get(field)!r}"
        for field in _COMPARED_ENVIRONMENT
        if ref_env.get(field) != fork_env.get(field)
    )
    for label, env in (("reference", ref_env), ("fork", fork_env)):
        wrong = {k: v for k, v in env["thread_variables"].items() if v != "1"}
        if wrong:
            reasons.append(f"{label} was not run at one thread: {wrong}")
    if ref[0]["data_sha256"] != fork[0]["data_sha256"]:
        reasons.append("the two sides saw different input data")
    ref_cases = {n: c for n, c in ref[1].items() if not n.startswith(_PICKLED)}
    fork_cases = {
        n: c for n, c in fork[1].items() if not n.startswith(_PICKLED)
    }
    unexplained, _ = _one_sided(ref, fork)
    if unexplained:
        reasons.append(f"the case lists differ: {unexplained[:5]}")
    for name in ref_cases:
        if name in fork_cases and (
            ref_cases[name]["meta"] != fork_cases[name]["meta"]
        ):
            reasons.append(f"the recipe of case {name} differs")
            break
    reasons.extend(
        f"{name} has no reference case"
        for name in fork[1]
        if name.startswith(_PICKLED) and name[len(_PICKLED) :] not in ref[1]
    )
    return reasons


def _one_sided(ref, fork):
    """
    ``(unexplained, left_out)`` for the cases of one dump only.

    A case of one dump only is explained when the other dump recorded leaving
    it out for the ``since`` the case carries; ``left_out`` lists each such
    case, and each case both dumps left out, as ``(side, since, name)``, the
    side being the dump that left it out (``"both"``). ``unexplained`` is the
    sorted list of the other names.
    """
    ref_left = ref[0].get("left_out", {})
    fork_left = fork[0].get("left_out", {})
    unexplained, left_out = [], []
    for side, cases, other, other_left in (
        ("reference", fork[1], ref[1], ref_left),
        ("fork", ref[1], fork[1], fork_left),
    ):
        for name, case in cases.items():
            if name.startswith(_PICKLED) or name in other:
                continue
            since = case["meta"].get("since")
            if since is not None and other_left.get(name) == since:
                left_out.append((side, since, name))
            else:
                unexplained.append(name)
    left_out.extend(
        ("both", since, name)
        for name, since in ref_left.items()
        if fork_left.get(name) == since
    )
    return sorted(unexplained), sorted(left_out)


def _map_sum(posteriors, lengths, logged):
    """The sum ``decode`` forms for the MAP states, in its order."""
    total = 0
    for part in np.split(posteriors, np.cumsum(lengths))[:-1]:
        peak = np.max(part, axis=1)
        total += (np.log(peak) if logged else peak).sum()
    return np.asarray(total)


def _names_the_e_step(message):
    """
    Whether ``message`` is this package's error for an E-step that raised
    after an M-step left a parameter not finite, with its iterations
    consistent: the E-step follows the M-step of the first such value, right
    after it unless every M-step since left one, as the streak says.
    """
    match = NAMED_E_STEP_ERROR.fullmatch(message)
    if match is None:
        return False
    streak = match["streak"] is not None
    if streak != (match["last"] is not None):
        return False
    first, estep = int(match["first"]), int(match["estep"])
    return estep > first + 1 if streak else estep == first + 1


class _Case:
    """What is compared for one case, and the exceptions that may excuse it."""

    def __init__(self, name, ref, fork, allow, result):
        self.name, self.ref, self.fork = name, ref, fork
        self.allow, self.result = allow, result
        self.meta = fork["meta"]
        self.pickled = name.startswith(_PICKLED)
        self.pending = {}

    @property
    def is_fit(self):
        return self.meta["kind"] in ("fit", "pickled")

    def _is(self, cls, covariance_type=None):
        return (
            self.is_fit
            and self.meta["cls"] == cls
            and (
                covariance_type is None or self.meta["cov"] == covariance_type
            )
        )

    def collect(self):
        """Strict comparison: every difference, before any exception."""
        ref, fork = self.ref, self.fork
        steps = set(ref["errors"]) | set(fork["errors"])
        if self.pickled:
            steps &= set(_PROBE_STEPS)
        for step in sorted(steps):
            a = _normalised_error(ref["errors"].get(step))
            b = _normalised_error(fork["errors"].get(step))
            if a != b:
                self.pending["errors:" + step] = f"reference {a}, fork {b}"
        ref_params, fork_params = ref["params"], fork["params"]
        if (ref_params is None) != (fork_params is None):
            self.pending["params"] = "one side has no parameters"
        elif ref_params is not None:
            for name in sorted(set(ref_params) | set(fork_params)):
                a = _canonical(ref_params.get(name, "<absent>"))
                b = _canonical(fork_params.get(name, "<absent>"))
                if a != b:
                    self.pending["params:" + name] = f"reference {a}, fork {b}"
        keys = (
            set(fork["arrays"])
            if self.pickled
            else (set(ref["arrays"]) | set(fork["arrays"]))
        )
        for key in sorted(keys):
            if key not in fork["arrays"]:
                self.pending[key] = "missing in the fork"
            elif key not in ref["arrays"]:
                self.pending[key] = "only in the fork"
            else:
                self.result.n_arrays += 1
                a, b = ref["arrays"][key], fork["arrays"][key]
                if not _same(a, b):
                    self.pending[key] = _describe(a, b)

    def problem(self, key, text):
        self.result.differences.append(Difference(self.name, key, text))

    def excuse(self, exception, key):
        self.pending.pop(key, None)
        self.result.fire(exception, self.name)

    def apply_exceptions(self):
        allow = self.allow
        if "E7" in allow and self._e7_applies():
            self._rule_e7()
        if "E14" in allow and self._e14_applies():
            self._rule_e14()
        if "E15" in allow and self.meta["kind"] == "fit":
            self._rule_e15()
        if "E16" in allow and self._e14_applies():
            self._rule_e16()
        # Before E17, which counts a fit as raised only once the error of
        # its fit is excused.
        if "E18" in allow:
            self._rule_e18()
        if "E17" in allow and self._e17_applies():
            self._rule_e17()
        if "E19" in allow and self._e19_applies():
            self._check_fork_value("E19", "stop_reason_")
        if "E20" in allow and self._e19_applies():
            self._check_fork_value("E20", "n_covars_regularized_")
        e4_clean = False
        if self.pending and "E4" in allow and self._e4_applies():
            e4_clean = self._rule_e4()
        elif self.pending:
            for key in list(self.pending):
                for exception, rule in _KEY_RULES:
                    if exception in allow and rule(self, key):
                        break
        e8_clean = False
        if (
            "E8" in allow
            and self._e8_applies()
            and any(key in self.pending for key in _E8_KEYS)
        ):
            e8_clean = self._rule_e8()
        if (
            "E9" in allow
            and self._e9_applies()
            and any(key in self.pending for key in _GLOBAL_RANDOM_KEYS)
        ):
            self._rule_e9()
        if "E6" in allow:
            self._rule_e6(skip_ref=e4_clean or e8_clean)
        for key, text in self.pending.items():
            self.problem(key, text)

    # E4 -----------------------------------------------------------------

    def _e4_applies(self):
        params = self.meta.get("params") or ""
        return (
            self.meta["kind"] == "fit"
            and self._is("GaussianHMM")
            and "c" in params
            and "m" not in params
        )

    def _rule_e4(self):
        fork = self.fork
        if fork["errors"]:
            self.problem(
                "E4", f"the fork's fit or probe raised: {fork['errors']}"
            )
            return False
        bad = [
            k
            for k, v in fork["arrays"].items()
            if v.dtype.kind == "f" and not np.isfinite(v).all()
        ]
        if bad:
            self.problem("E4", f"non-finite in the fork: {bad}")
            return False
        # The state of numpy's global generator is not a result of the fit:
        # it stays compared, as the parameters this package adds do.
        for key in list(self.pending):
            if (
                key not in FORK_ONLY_ARRAYS
                and key not in _GLOBAL_RANDOM_KEYS
                and not key.startswith(
                    ("params:covars_floor", "params:kmeans_params")
                )
            ):
                self.pending.pop(key)
        self.result.fire("E4", self.name)
        return True

    # E7 -----------------------------------------------------------------

    def _e7_applies(self):
        return (
            self.meta["kind"] == "underflow"
            and self.meta["expect"] == "fallback"
        )

    def _rule_e7(self):
        if self.meta["step"] == "fit":
            self._rule_e7_fit()
            return
        ref, fork = self.ref, self.fork
        for step, keys in _E7_STEPS.items():
            name = "scaling:" + step
            if ref["errors"].get(name) != UNDERFLOW_ERROR:
                self.problem(
                    "E7",
                    "the reference did not raise the underflow "
                    f"error in {step}: {ref['errors'].get(name)}",
                )
                continue
            if name in fork["errors"]:
                self.problem(
                    "E7", f"the fork raised in {step}: {fork['errors'][name]}"
                )
                continue
            twins = {key: ref["arrays"].get(key) for key in keys}
            if step == "decode_map":
                # 0.3.3's twin sums the posteriors (E3): the fork's value is
                # the sum of their logs.
                posteriors = ref["arrays"].get("predict_proba")
                twins["decode_map_logprob"] = (
                    None
                    if posteriors is None
                    else (
                        _map_sum(posteriors, self.meta["lengths"], logged=True)
                    )
                )
            ok = True
            for key, twin in twins.items():
                value = fork["arrays"].get("scaling:" + key)
                if value is None or twin is None:
                    self.problem(
                        "E7", f"scaling:{key} or its log twin is missing"
                    )
                    ok = False
                elif not _finite(value):
                    self.problem("E7", f"scaling:{key} is not finite")
                    ok = False
                elif not _same(twin, value):
                    self.problem(
                        "E7",
                        f"scaling:{key} differs from the reference's "
                        "log twin: " + _describe(twin, value),
                    )
                    ok = False
            if ok:
                for key in (
                    "errors:" + name,
                    *("scaling:" + k for k in keys),
                ):
                    if key in self.pending:
                        self.excuse("E7", key)

    def _rule_e7_fit(self):
        if self.ref["errors"].get("fit") != UNDERFLOW_ERROR:
            self.problem(
                "E7",
                "the reference's fit did not raise the "
                f"underflow error: {self.ref['errors']}",
            )
            return
        if self.fork["errors"]:
            self.problem(
                "E7", f"the fork's fit or probe raised: {self.fork['errors']}"
            )
            return
        bad = [k for k, v in self.fork["arrays"].items() if not _finite(v)]
        if bad:
            self.problem("E7", f"non-finite in the fork: {bad}")
            return
        # The state of numpy's global generator is not a result of the fit:
        # it stays compared.
        for key in list(self.pending):
            if key not in _GLOBAL_RANDOM_KEYS:
                self.pending.pop(key)
        self.result.fire("E7", self.name)

    # E14 ----------------------------------------------------------------

    def _e14_applies(self):
        return (
            self.meta["kind"] == "underflow" and self.meta["expect"] == "error"
        )

    def _rule_e14(self):
        # Only the error of each step is excused, and only from 0.3.3's
        # underflow error to this package's probability-zero error: every
        # array of the case and every other error stays compared.
        for step in _E14_STEPS[self.meta["step"]]:
            key = "errors:" + step
            if (
                key in self.pending
                and self.ref["errors"].get(step) == UNDERFLOW_ERROR
                and self.fork["errors"].get(step) == ZERO_PROBABILITY_ERROR
            ):
                self.excuse("E14", key)

    # E15 ----------------------------------------------------------------

    def _rule_e15(self):
        # Only the error of the fit is excused, and only from numpy's error
        # for an array not finite to the error naming the parameter: every
        # array of the case and every other error stays compared.
        # The class is E18's to excuse, so both must be allowed.
        key = "errors:fit"
        fork = self.fork["errors"].get("fit")
        if (
            key in self.pending
            and "E18" in self.allow
            and self.ref["errors"].get("fit") == NOT_FINITE_INPUT_ERROR
            and fork is not None
            and fork[0] == NUMERICAL_ERROR
            and _names_the_e_step(fork[1])
        ):
            self.excuse("E15", key)
            self.result.fire("E18", self.name)

    # E16 ----------------------------------------------------------------

    def _rule_e16(self):
        # Only the error of each step E14 may excuse, and only from 0.6.0's
        # probability-zero error to the one naming the sequence: every array
        # of the case and every other error stays compared. The class is
        # E18's to excuse, so both must be allowed.
        if "E18" not in self.allow:
            return
        for step in _E14_STEPS[self.meta["step"]]:
            key = "errors:" + step
            if (
                key in self.pending
                and self.ref["errors"].get(step) == ZERO_PROBABILITY_ERROR_060
                and self.fork["errors"].get(step) == ZERO_PROBABILITY_ERROR
            ):
                self.excuse("E16", key)
                self.result.fire("E18", self.name)

    # E18 ----------------------------------------------------------------

    def _rule_e18(self):
        # Only the class of an error, from ValueError to NumericalError,
        # with the same message, one of NUMERICAL_MESSAGES: every array of
        # the case and every other error stays compared.
        for key in [k for k in self.pending if k.startswith("errors:")]:
            step = key[len("errors:") :]
            ref = self.ref["errors"].get(step)
            fork = self.fork["errors"].get(step)
            if (
                ref is not None
                and fork is not None
                and ref[0] == "ValueError"
                and fork[0] == NUMERICAL_ERROR
                and ref[1] == fork[1]
                and any(m.fullmatch(fork[1]) for m in NUMERICAL_MESSAGES)
            ):
                self.excuse("E18", key)

    # E17 ----------------------------------------------------------------

    def _e17_applies(self):
        return (
            self.meta["kind"] == "fit"
            and self.meta.get("start") == "unreachable"
            and self.meta.get("data") in _E17_DATA
        )

    def _rule_e17(self):
        # Only the rows 0.6.0 left all zeros that this package kept, the
        # predictions 0.6.0 refused for them and, in a fit that raised with a
        # kept row turned NaN, the sign of a NaN: every other row, array and
        # error stays compared.
        rows = {
            name: self._e17_rows_kept(name)
            for name in _E17_ROWS
            if name in self.pending
        }
        nan_row = any(kind == "nan" for kind, _ in rows.values())
        transmat_kept = False
        for name, (kind, signed) in rows.items():
            if kind in ("start", "nan") and (nan_row or not signed):
                self.excuse("E17", name)
                transmat_kept = transmat_kept or name == "transmat_"
        if nan_row:
            # A NaN the later iterations give can have either sign.
            for key in list(self.pending):
                a = self.ref["arrays"].get(key)
                b = self.fork["arrays"].get(key)
                if a is not None and b is not None and _nan_sign_only(a, b):
                    self.excuse("E17", key)
        if not transmat_kept or "fit" in self.fork["errors"]:
            return
        n_components = self.fork["arrays"]["transmat_"].shape[0]
        for step, keys in _E17_STEPS.items():
            key = "errors:" + step
            if key in self.pending and self._e17_answers(
                step, keys, n_components
            ):
                self.excuse("E17", key)
                for name in keys:
                    self.excuse("E17", name)

    def _e17_rows_kept(self, name):
        """
        ``(kind, signed)``: how *name* differs in rows the reference holds
        all zeros, and the count of rows that differ only in the sign of
        NaN entries, allowed after a fit that raised the same error on both
        sides (or one E15 or E18 excused). *kind* is ``"start"`` when the
        fork holds the start's row in each kept row, byte for byte,
        ``"nan"`` when it holds all NaN in one or more of them after such a
        fit, ``None`` when no row is kept or another row differs.
        """
        ref = self.ref["arrays"].get(name)
        fork = self.fork["arrays"].get(name)
        if (
            ref is None
            or fork is None
            or ref.dtype != fork.dtype
            or ref.shape != fork.shape
            or ref.ndim != 2
        ):
            return None, 0
        rows = [
            r
            for r in range(ref.shape[0])
            if ref[r].tobytes() != fork[r].tobytes()
        ]
        start = _e17_start(name)
        zeros = np.zeros(ref.shape[1], ref.dtype).tobytes()
        raised = (
            "fit" in self.fork["errors"] and "errors:fit" not in self.pending
        )
        kept = nan = signed = 0
        for r in rows:
            if raised and _nan_sign_only(ref[r], fork[r]):
                signed += 1
                continue
            if ref[r].tobytes() != zeros:
                return None, signed
            kept += 1
            if start.shape == fork.shape and (
                fork[r].tobytes() == start[r].tobytes()
            ):
                continue
            if not (
                raised and fork.dtype.kind == "f" and np.isnan(fork[r]).all()
            ):
                return None, signed
            nan += 1
        if nan:
            return "nan", signed
        return ("start" if kept else None), signed

    def _e17_answers(self, step, keys, n_components):
        """
        Whether the reference refused *step* with 0.6.0's row-sums error
        and the fork answered it, with each of *keys* recorded on its side
        only: finite values, and states of the model.
        """
        if (
            self.ref["errors"].get(step) != ROW_SUMS_ERROR_060
            or step in self.fork["errors"]
        ):
            return False
        for key in keys:
            if self.pending.get(key) != "only in the fork":
                return False
            value = self.fork["arrays"][key]
            if key.endswith("_states"):
                if value.dtype.kind not in "iu" or not (
                    ((value >= 0) & (value < n_components)).all()
                ):
                    return False
            elif value.dtype.kind not in "fiu" or not np.isfinite(value).all():
                return False
        return True

    # E19 ----------------------------------------------------------------

    def _e19_applies(self):
        # The cases that fit, not a pickled model's, which dumps only its
        # predictions.
        return self.meta["kind"] == "fit" or (
            self.meta["kind"] == "underflow" and self.meta.get("step") == "fit"
        )

    def _check_fork_value(self, exception, key, skip_ref=False):
        """
        Check *key*, which only the fork records, by its rule in
        ``_FORK_VALUE_RULES``: absent after a fit that raised and on a class
        that does not record it, present after one of a class that does
        that returned, and accepted by the rule (given *skip_ref*). Excused
        under *exception* when it holds; reported otherwise.
        """
        recorded, rule = _FORK_VALUE_RULES[key]
        value = self.fork["arrays"].get(key)
        if "fit" in self.fork["errors"]:
            if value is not None:
                self.pending[key] = "set by a fit that raised"
            return
        if not recorded(self):
            if value is not None:
                self.pending[key] = (
                    f"set on a {self.meta['cls']}, which does not record it"
                )
            return
        if value is None:
            self.pending[key] = "missing in the fork"
            return
        self.result.n_arrays += 1
        text = rule(self, value, skip_ref)
        if text is not None:
            self.pending[key] = text
        elif key in self.pending:
            self.excuse(exception, key)

    # E8 -----------------------------------------------------------------

    def _e8_applies(self):
        params = self.fork["params"] or {}
        return (
            self.meta["kind"] == "fit"
            and self.meta["cls"] == "PoissonHMM"
            and any(
                params.get(name) is not None
                and bool(np.any(np.asarray(params[name], dtype=float) != 0))
                for name in _E8_PRIORS
            )
        )

    def _rule_e8(self):
        ref, fork = self.ref["arrays"], self.fork["arrays"]
        if self.ref["errors"] or self.fork["errors"]:
            self.problem(
                "E8",
                f"a fit or probe raised: reference {self.ref['errors']}, "
                f"fork {self.fork['errors']}",
            )
            return False
        bad = [k for k, v in fork.items() if not _finite(v)]
        if bad:
            self.problem("E8", f"non-finite in the fork: {bad}")
            return False
        # The log-likelihood of the first E-step comes before any M-step.
        a, b = ref.get("monitor_history"), fork.get("monitor_history")
        if (
            a is None
            or b is None
            or not _same(a.reshape(-1)[:1], b.reshape(-1)[:1])
        ):
            self.problem(
                "E8",
                "the first value of monitor_history differs or is missing",
            )
            return False
        keys = [
            k for k in _E8_KEYS if k in self.pending and k in ref and k in fork
        ]
        changed = [
            k
            for k in keys
            if ref[k].dtype != fork[k].dtype or ref[k].shape != fork[k].shape
        ]
        if changed:
            self.problem("E8", f"dtype or shape differs: {changed}")
            return False
        for key in keys:
            self.excuse("E8", key)
        return True

    # E9 -----------------------------------------------------------------

    def _e9_applies(self):
        meta, params = self.meta, self.fork.get("params")
        return (
            meta.get("cls") == "GMMHMM"
            and (
                meta["kind"] == "fit"
                or (meta["kind"] == "underflow" and meta.get("step") == "fit")
            )
            and params is not None
            and params.get("random_state") is not None
        )

    def _rule_e9(self):
        # Excused only where the fork left numpy's global generator as the
        # dump seeded it before the model: nothing of the fit drew from it.
        _, key, pos, _, _ = np.random.RandomState(GLOBAL_SEED).get_state()
        seeded = {"global_random_key": key, "global_random_pos": pos}
        fork = self.fork["arrays"]
        for name in _GLOBAL_RANDOM_KEYS:
            if name not in self.pending:
                continue
            if name not in fork or not _same(
                np.asarray(seeded[name]), fork[name]
            ):
                self.problem(
                    "E9",
                    f"{name}: the fork moved numpy's global generator",
                )
                continue
            self.excuse("E9", name)

    # E6 -----------------------------------------------------------------

    def _rule_e6(self, skip_ref):
        for key in list(self.pending):
            name = key[len("params:") :]
            if (
                key.startswith("params:")
                and name in FORK_ONLY_PARAMS
                and (
                    name not in (self.ref["params"] or {})
                    and (self.fork["params"] or {}).get(name)
                    == FORK_ONLY_PARAMS[name]
                )
            ):
                self.excuse("E6", key)
        if self.meta["kind"] == "fit":
            for key in _FORK_VALUE_RULES:
                self._check_fork_value("E6", key, skip_ref)
        if self.meta["kind"] != "fit" or "fit" in self.fork["errors"]:
            return
        key = "state_occupancy_"
        occupancy = self.fork["arrays"].get(key)
        if occupancy is None:
            self.pending[key] = "missing in the fork"
            return
        self.result.n_arrays += 1
        recorded = []
        for side, arrays in (
            ("reference", self.ref["arrays"]),
            ("fork", self.fork["arrays"]),
        ):
            if side == "reference" and skip_ref:
                continue
            names = ["m01_post_sum_last"]
            if self.meta.get("stat_defined"):
                names.append("m01_stat_last")
            recorded += [(side, n, arrays[n]) for n in names if n in arrays]
        if not any(side == "fork" for side, _, _ in recorded):
            self.pending[key] = "no sum of the posteriors recorded to check"
            return
        for side, name, value in recorded:
            if not _same(value, occupancy):
                self.pending[key] = (
                    f"differs from the {side}'s {name}: "
                    + _describe(value, occupancy)
                )
                return
        self.excuse("E6", key)


def _rule_e1(case, key):
    meta, ref, fork = case.meta, case.ref, case.fork
    if case._is("GaussianHMM", "spherical") and key in ("_covars_", "covars_"):
        n_features = meta["n_features"]
    elif (
        meta["kind"] == "fill_covars"
        and key == "result"
        and meta["options"]["covariance_type"] == "spherical"
    ):
        n_features = meta["options"]["n_features"]
    else:
        return False
    a, b = ref["arrays"][key], fork["arrays"][key]
    if a.dtype != b.dtype or a.shape == b.shape:
        return False
    if a.ndim == 2 and b.ndim == 1 and a.shape[0] == b.shape[0]:
        ok = all(
            _same(np.ascontiguousarray(a[:, j]), b) for j in range(a.shape[1])
        )
    elif a.ndim == 3 and b.ndim == 3:
        ok = _same(np.ascontiguousarray(a[::n_features]), b)
    else:
        ok = False
    if ok:
        case.excuse("E1", key)
    return ok


def _rule_e2(case, key):
    if not (
        case._is("GaussianHMM", "spherical")
        and key == "sample_X"
        and case.meta["n_features"] > 1
    ):
        return False
    ref, fork = case.ref["arrays"], case.fork["arrays"]
    states = ref.get("sample_states")
    if states is None or not _same(states, fork.get("sample_states")):
        return False
    first = states == 0
    a, b = ref[key], fork[key]
    if (
        a.dtype != b.dtype
        or a.shape != b.shape
        or not _same(
            np.ascontiguousarray(a[first]), np.ascontiguousarray(b[first])
        )
    ):
        return False
    case.excuse("E2", key)
    return True


def _rule_e3(case, key):
    if (
        key != "decode_map_logprob"
        or "predict_proba" not in case.ref["arrays"]
        # A decode that one package did not record stays a difference.
        or key not in case.ref["arrays"]
        or key not in case.fork["arrays"]
    ):
        return False
    posteriors = case.ref["arrays"]["predict_proba"]
    lengths = case.meta["lengths"]
    a, b = case.ref["arrays"][key], case.fork["arrays"][key]
    if not (
        _same(a, _map_sum(posteriors, lengths, logged=False))
        and _same(b, _map_sum(posteriors, lengths, logged=True))
    ):
        return False
    case.excuse("E3", key)
    return True


def _rule_e5(case, key):
    meta = case.meta
    if not (
        meta["kind"] == "normalize"
        and key == "result"
        and meta["options"].get("axis") == 0
    ):
        return False
    source = case.ref["arrays"]["input"]
    zero = np.broadcast_to(source.sum(axis=0) == 0, source.shape)
    a, b = case.ref["arrays"][key], case.fork["arrays"][key]
    if a.dtype != b.dtype or a.shape != b.shape:
        return False
    ok = (
        np.isnan(a[zero]).all()
        and (b[zero] == 0).all()
        and _same(
            np.ascontiguousarray(a[~zero]), np.ascontiguousarray(b[~zero])
        )
    )
    if ok:
        case.excuse("E5", key)
    return ok


def _criterion(key, score, n_params, n_samples):
    """``aic`` or ``bic`` as both packages compute it from the score."""
    if key == "aic":
        return np.asarray(-2 * score + 2 * n_params)
    return np.asarray(-2 * score + n_params * np.log(n_samples))


def _rule_e10(case, key):
    """
    ``aic`` or ``bic`` of a ``GMMHMM`` whose fork value counts
    ``(n_components - 1) * (n_mix - 1)`` more free scalars than 0.3.3's.

    Both values are recomputed from 0.3.3's score and must match to the bit,
    so any other difference, however small, stays reported.
    """
    if not (case._is("GMMHMM") and key in ("aic", "bic")):
        return False
    ref, fork = case.ref["arrays"], case.fork["arrays"]
    params = case.fork["params"] or {}
    nc, nm = params.get("n_components"), params.get("n_mix")
    if (
        not all(isinstance(v, int) for v in (nc, nm))
        or any(k not in ref for k in ("score", "aic", key))
        or key not in fork
        # round() below raises on NaN and inf.
        or not _finite(ref["aic"])
    ):
        return False
    score = ref["score"]
    # The number of free scalars 0.3.3's aic counts, held to the bit below.
    n_ref = round(float((ref["aic"] + 2 * score) / 2))
    n_samples = sum(case.meta["lengths"])
    if not (
        _same(ref[key], _criterion(key, score, n_ref, n_samples))
        and _same(
            fork[key],
            _criterion(key, score, n_ref + (nc - 1) * (nm - 1), n_samples),
        )
    ):
        return False
    case.excuse("E10", key)
    return True


# E12: the classes whose fit stored the generator of its emission draw in
# random_state, and the keys ``_model_arrays`` records from that generator.
_E12_CLASSES = ("CategoricalHMM", "MultinomialHMM", "PoissonHMM")
_E12_GENERATOR_KEYS = (
    "random_state_key",
    "random_state_pos",
    "random_state_gauss",
)
# The sample drawn without random_state -> the one drawn with MODEL_SEED.
_E12_SAMPLES = {
    "sample_unseeded_X": "sample_model_seed_X",
    "sample_unseeded_states": "sample_model_seed_states",
}


def _rule_e12(case, key):
    """
    What ``fit`` no longer writes into ``random_state`` and ``n_trials``,
    for the three classes that wrote them, outside the pickled cases.

    ``params:random_state``: 0.3.3's generator against ``MODEL_SEED`` here.
    A generator key: in 0.3.3's dump only, this package's parameter being
    ``MODEL_SEED`` or not recorded (a fit that raised). ``params:n_trials``
    of a fit built with ``n_trials=None``: 0.3.3's row totals, ``N_TRIALS``
    for every sample, against ``None`` here. The sample drawn without
    ``random_state``: this package's equal, byte for byte, to 0.3.3's
    sample with ``MODEL_SEED``, 0.3.3's own two samples differing.
    """
    meta = case.meta
    if (
        case.pickled
        or meta["kind"] not in ("fit", "underflow")
        or meta["cls"] not in _E12_CLASSES
    ):
        return False
    ref, fork = case.ref, case.fork
    fork_params = fork["params"] or {}
    if key == "params:random_state":
        ok = (ref["params"] or {}).get("random_state") == "<RandomState>" and (
            fork_params.get("random_state") == MODEL_SEED
        )
    elif key in _E12_GENERATOR_KEYS:
        ok = (
            key in ref["arrays"]
            and key not in fork["arrays"]
            and fork_params.get("random_state", MODEL_SEED) == MODEL_SEED
        )
    elif key == "params:n_trials":
        totals = (ref["params"] or {}).get("n_trials")
        ok = (
            meta["cls"] == "MultinomialHMM"
            and "n_trials" in meta
            and meta["n_trials"] is None
            and "n_trials" in fork_params
            and fork_params["n_trials"] is None
            and isinstance(totals, list)
            and len(totals) == sum(meta["lengths"])
            and all(t == N_TRIALS for t in totals)
        )
    elif key in _E12_SAMPLES and meta.get("build") == "sample":
        seeded = ref["arrays"].get(_E12_SAMPLES[key])
        own = ref["arrays"].get(key)
        value = fork["arrays"].get(key)
        ok = (
            seeded is not None
            and own is not None
            and value is not None
            and _same(seeded, value)
            and not _same(seeded, own)
        )
    else:
        return False
    if ok:
        case.excuse("E12", key)
    return ok


# E13: the GMMHMM priors 0.3.3's fit replaced by arrays.
_E13_PRIORS = (
    "weights_prior",
    "means_prior",
    "means_weight",
    "covars_prior",
    "covars_weight",
)


def _e13_stored(covariance_type, nc, nm, nf):
    """
    ``{name: (shape, default)}``: the shape hmmlearn 0.3.3's ``fit`` stores
    each prior with and, for a covariance prior, the number it fills a
    None one with (None for the others); a transcription of its
    ``_fix_priors_shape`` and ``_init_covar_priors``. An unknown covariance
    type has no covariance prior.
    """
    stored = {
        "weights_prior": ((nc, nm), None),
        "means_prior": ((nc, nm, nf), None),
        "means_weight": ((nc, nm), None),
    }
    covars = {
        "full": ((nc, nm, nf, nf), 0.0, (nc, nm), -(1.0 + nf + 1.0)),
        "tied": ((nc, nf, nf), 0.0, (nc,), -(nm + nf + 1.0)),
        "diag": ((nc, nm, nf), -1.5, (nc, nm, nf), 0.0),
        "spherical": ((nc, nm), -(nm + 2.0) / 2.0, (nc, nm), 0.0),
    }.get(covariance_type)
    if covars is not None:
        stored["covars_prior"] = covars[0], covars[1]
        stored["covars_weight"] = covars[2], covars[3]
    return stored


def _rule_e13(case, key):
    """
    A ``GMMHMM`` prior that ``fit`` no longer writes, outside the pickled
    cases: 0.3.3's value has the shape its ``fit`` stores, for the
    covariance type, ``n_components`` and ``n_mix`` of its parameters and
    the width of ``X``, and equals, entry for entry and type for type,
    this package's value broadcast to that shape, a None covariance prior
    standing for the number 0.3.3 fills it with.
    """
    meta = case.meta
    name = key.removeprefix("params:")
    if (
        case.pickled
        or meta["kind"] != "fit"
        or meta["cls"] != "GMMHMM"
        or name == key
        or name not in _E13_PRIORS
    ):
        return False
    ref_params = case.ref["params"] or {}
    fork_params = case.fork["params"] or {}
    nc, nm = ref_params.get("n_components"), ref_params.get("n_mix")
    if (
        name not in ref_params
        or name not in fork_params
        or not all(type(v) is int for v in (nc, nm))
    ):
        return False
    stored = _e13_stored(
        ref_params.get("covariance_type"), nc, nm, meta["n_features"]
    )
    if name not in stored:
        return False
    shape, default = stored[name]
    value = fork_params[name]
    if value is None:
        value = default
    reference = ref_params[name]
    try:
        expected = np.broadcast_to(np.asarray(value), shape).tolist()
    except ValueError:
        return False
    ok = (
        value is not None
        and np.shape(reference) == shape
        and _canonical(expected) == _canonical(reference)
    )
    if ok:
        case.excuse("E13", key)
    return ok


_KEY_RULES = (
    ("E1", _rule_e1),
    ("E2", _rule_e2),
    ("E3", _rule_e3),
    ("E5", _rule_e5),
    ("E10", _rule_e10),
    ("E12", _rule_e12),
    ("E13", _rule_e13),
)

# The builds whose fit is compared with its twin's reference, by exception.
_TWIN_BUILDS = {
    "set_params-monitor": "E11",
    "refit": "E12",
    "tied-then-full": "E13",
}


def _twin(fork_case, ref_cases, allow):
    """
    ``(exception, reference case)`` a fit is compared with, or
    ``(None, None)``.

    Under E11 a ``set_params-monitor`` fit is compared with its twin's
    reference, 0.3.3's fit of the same model given ``n_iter`` and ``tol``
    by its constructor; under E12 a ``refit`` fit, the model fitted twice,
    with 0.3.3's fit of the same model fitted once; under E13 a
    ``tied-then-full`` fit with 0.3.3's fit of a new ``full`` model. A twin
    absent from the reference dump means no swap. Nothing is excused by the
    swap; only the reference changes, every exception applying as for any
    case. A pickled model is compared with its own reference. E11 fires,
    and E12 and E13 count a swap, once per such fit that ends with no
    difference; ``compare`` prints that count as cases compared with their
    twin's reference.
    """
    meta = fork_case["meta"]
    exception = _TWIN_BUILDS.get(meta.get("build"))
    if exception not in allow or meta["kind"] != "fit":
        return None, None
    twin = ref_cases.get(meta.get("twin"))
    return (None, None) if twin is None else (exception, twin)


def _e12_sample_problems(ref_case, fork_case):
    """
    What a ``sample`` case must show under E12 and does not: 0.3.3's two
    samples differ, this package's sample without ``random_state`` is
    0.3.3's sample with ``MODEL_SEED``, and a fit built with
    ``n_trials=None`` leaves it ``None``. An equal result is no evidence
    of the change.
    """
    ref, fork = ref_case["arrays"], fork_case["arrays"]
    problems = []
    if all(
        key in ref and seeded in ref and _same(ref[key], ref[seeded])
        for key, seeded in _E12_SAMPLES.items()
    ):
        problems.append(
            "the reference's sample without random_state equals its "
            "sample with the model's seed: the case shows no move"
        )
    if not all(
        key in fork and seeded in ref and _same(ref[seeded], fork[key])
        for key, seeded in _E12_SAMPLES.items()
    ):
        problems.append(
            "the fork's sample without random_state is not the "
            "reference's sample with the model's seed"
        )
    meta = fork_case["meta"]
    params = fork_case["params"] or {}
    if (
        "n_trials" in meta
        and meta["n_trials"] is None
        and params.get("n_trials", "<absent>") is not None
    ):
        problems.append("the fork's n_trials is not None")
    return problems


def _same_arrays(a, b):
    """Whether two cases hold the same arrays, every one equal as bytes."""
    a, b = a["arrays"], b["arrays"]
    return set(a) == set(b) and all(_same(a[k], b[k]) for k in a)


def _allow_refusal(reference, allow):
    """
    Why ``allow`` cannot be used against the dump whose environment is
    ``reference``, or ``None``: every entry it names must be a difference
    from that dump's package and version.
    """
    name = f"{reference.get('package')} {reference.get('package_version')}"
    others = {}
    for exception in allow:
        entry = EXCEPTIONS.get(exception)
        if entry is not None and entry.reference != name:
            others.setdefault(entry.reference, []).append(exception)
    if not others:
        return None
    named = "; ".join(
        ", ".join(ids)
        + (" is a difference" if len(ids) == 1 else " are differences")
        + f" from {other}"
        for other, ids in others.items()
    )
    return (
        f"{named}; the reference is {name}: allow only the exceptions "
        "named against it"
    )


def compare_dumps(ref_dir, fork_dir, allow=()):
    """
    Compare two dumps and return a ``Result``.

    ``allow`` lists the exception ids a difference may be excused by.
    """
    result = Result()
    ref, fork = read_dump(ref_dir), read_dump(fork_dir)
    result.ref_environment = ref[0]["environment"]
    result.fork_environment = fork[0]["environment"]
    result.refused = _refusals(ref, fork)
    refusal = _allow_refusal(result.ref_environment, allow)
    if refusal:
        result.refused.append(refusal)
    if result.refused:
        return result
    _, result.left_out = _one_sided(ref, fork)
    allow = set(allow)
    for name, fork_case in fork[1].items():
        ref_case = ref[1].get(name.removeprefix(_PICKLED))
        if ref_case is None:
            # Left out of the reference: reported, not compared.
            continue
        exception, twin = _twin(fork_case, ref[1], allow)
        before = len(result.differences)
        case = _Case(name, twin or ref_case, fork_case, allow, result)
        if twin is not None and _same_arrays(ref_case, twin):
            case.problem(
                exception,
                "the reference's fit equals its twin's: the case shows no "
                "move",
            )
        if (
            "E12" in allow
            and not case.pickled
            and fork_case["meta"].get("build") == "sample"
        ):
            for text in _e12_sample_problems(ref_case, fork_case):
                case.problem("E12", text)
        case.collect()
        case.apply_exceptions()
        if twin is not None and len(result.differences) == before:
            if exception == "E11":
                result.fire("E11", name)
            else:
                result.swapped[exception] += 1
        result.n_cases += 1
    if result.fork_environment.get("pickles_loaded"):
        eligible = {
            n
            for n, c in ref[1].items()
            if c["meta"]["kind"] == "fit" and "fit" not in c["errors"]
        }
        loaded = {
            n[len(_PICKLED) :] for n in fork[1] if n.startswith(_PICKLED)
        }
        for name in sorted(eligible - loaded):
            result.differences.append(
                Difference(
                    _PICKLED + name, "case", "no pickled model was loaded"
                )
            )
    return result


def _left_out_lines(result):
    """One line per side and ``since`` of the cases a dump left out."""
    groups = {}
    for side, since, name in result.left_out:
        groups.setdefault((side, since), []).append(name)
    lines = []
    for (side, since), names in sorted(groups.items()):
        if side == "both":
            where = "both dumps"
        else:
            env = (
                result.ref_environment
                if side == "reference"
                else result.fork_environment
            )
            where = f"the {side} ({env['package']} {env['package_version']})"
        lines.append(
            f"left out of {where}: {len(names)} case(s) since {since}, "
            f"e.g. {names[0]}"
        )
    return lines


def format_result(result):
    """The text ``compare`` prints."""
    lines = []
    for label, env in (
        ("reference", result.ref_environment),
        ("fork", result.fork_environment),
    ):
        lines.append(
            f"{label}: {env['package']} {env['package_version']}, "
            f"Python {env['python']}, numpy {env['numpy']}, scipy "
            f"{env['scipy']}, scikit-learn {env['scikit_learn']}, "
            f"threadpoolctl {env['threadpoolctl']}, {env['machine']}, "
            f"threads {sorted(set(env['thread_variables'].values()))}"
        )
    lines.extend(f"REFUSED: {reason}" for reason in result.refused)
    if not result.refused:
        lines.append(
            f"compared {result.n_cases} cases, {result.n_arrays} arrays "
            "byte for byte"
        )
        lines.extend(_left_out_lines(result))
        named = set(result.fired) | set(result.swapped)
        for exception in sorted(named, key=list(EXCEPTIONS).index):
            _, item, what = EXCEPTIONS[exception]
            count = result.fired[exception]
            done = []
            if exception == "E11":
                # E11 excuses nothing: it counts the cases compared, equal,
                # with their twin's reference.
                done.append(
                    f"compared {count} case(s) with their twin's reference"
                )
            elif count:
                done.append(
                    f"excused {count} difference(s) in "
                    f"{len(result.examples[exception])} case(s)"
                )
            if result.swapped[exception]:
                done.append(
                    f"compared {result.swapped[exception]} case(s) with "
                    "their twin's reference"
                )
            example = result.examples.get(exception, ["-"])[0]
            lines.append(
                f"exception {exception} ({item}: {what}) "
                f"{'; '.join(done)}, e.g. {example}"
            )
    lines.extend(
        f"DIFFERENCE {diff.case} | {diff.key} | {diff.text}"
        for diff in result.differences
    )
    equal = (
        "equal apart from the named exceptions"
        if result.fired or result.swapped
        else "bit-equal"
    )
    verdict = {
        0: equal,
        1: f"{len(result.differences)} difference(s)",
        2: "not comparable",
    }[result.code]
    lines.append(f"result: {verdict} (exit {result.code})")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Command line.
# ---------------------------------------------------------------------------


def _load_pickles_refusal(ref_dir):
    """
    Why ``--load-pickles ref_dir`` cannot run, or ``None`` if it can: only a
    dump made with ``--package hmmlearn`` writes pickled models.
    """
    manifest = Path(ref_dir) / "manifest.json"
    if not manifest.is_file():
        return f"--load-pickles takes a dump; {ref_dir} has no manifest.json"
    environment = json.loads(manifest.read_text())["environment"]
    if environment.get("package") == "hmmlearn":
        return None
    return (
        "--load-pickles takes a dump made with --package hmmlearn, the only "
        f"one that writes pickles; {ref_dir} was made with "
        f"{environment.get('package')} {environment.get('package_version')}"
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("dump")
    p.add_argument("--package", choices=sorted(DISTRIBUTIONS), required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--load-pickles", metavar="REFDIR")
    p.add_argument("--n-threads", type=int, default=1, metavar="N")
    p = sub.add_parser("compare")
    p.add_argument("ref")
    p.add_argument("fork")
    p.add_argument("--allow", default="")
    p = sub.add_parser("check-version")
    p.add_argument("version")
    args = parser.parse_args(argv)
    if args.command == "check-version":
        refusal = fork_version_refusal(
            args.version, newest_since(build_cases())
        )
        if refusal:
            print(refusal, file=sys.stderr)
            return 1
        return 0
    if args.command == "dump":
        if args.n_threads < 1:
            parser.error("--n-threads must be at least 1")
        if args.package == "hmmlearn" and args.n_threads != 1:
            parser.error("hmmlearn has no n_threads: --n-threads must be 1")
        if args.load_pickles is not None:
            refusal = _load_pickles_refusal(args.load_pickles)
            if refusal:
                parser.error(refusal)
        return dump(args.package, args.out, args.load_pickles, args.n_threads)
    allow = [a for a in args.allow.split(",") if a]
    unknown = [a for a in allow if a not in EXCEPTIONS]
    if unknown:
        parser.error(f"unknown exception id(s): {unknown}")
    result = compare_dumps(args.ref, args.fork, allow)
    print(format_result(result))
    return result.code


if __name__ == "__main__":
    sys.exit(main())
