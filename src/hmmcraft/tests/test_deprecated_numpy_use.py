"""
The package must not use numpy or scipy API that numpy or scipy has
deprecated.

Assigning to ``ndarray.shape`` warns from numpy 2.5 on; ``reshape`` replaces
it. The source is scanned for such assignments, and the one-feature
initialisation of the models that once gave a 0-d covariance a ``(1, 1)``
shape this way runs with a ``DeprecationWarning`` from the package turned
into an error.

``scipy.linalg`` warns from scipy 1.18 on for a float16 or long double
array, which it converts to float32 or float64 before LAPACK; the package
converts such arrays itself. The ``full`` and ``tied`` models and the
stationary distribution run with these dtypes and a ``DeprecationWarning``
turned into an error, and give what they give when scipy is given these
arrays converted by hand as scipy converts them. Under each numpy error
state, scipy's calls report what they reported on the array as given: a
long double array holding a NaN or an infinity reaches scipy unconverted.
"""

import ast
import warnings
from pathlib import Path

import numpy as np
import pytest
from scipy import linalg

from .. import _utils, hmm, stats
from . import (
    make_covar_matrix,
    normalized,
    scipy_linalg_converting_by_hand,
    value_bytes,
)


def _assignment_targets(node):
    """Expressions a statement or comprehension clause binds to."""
    if isinstance(node, ast.Assign):
        return node.targets
    if isinstance(
        node,
        (
            ast.AugAssign,
            ast.AnnAssign,
            ast.For,
            ast.AsyncFor,
            ast.comprehension,
        ),
    ):
        return [node.target]
    if isinstance(node, (ast.With, ast.AsyncWith)):
        return [
            item.optional_vars
            for item in node.items
            if item.optional_vars is not None
        ]
    return []


def _leaves(target):
    """The names and attributes inside a tuple, list or starred target."""
    if isinstance(target, (ast.Tuple, ast.List)):
        for element in target.elts:
            yield from _leaves(element)
    elif isinstance(target, ast.Starred):
        yield from _leaves(target.value)
    else:
        yield target


def _is_setattr_of_shape(node):
    return (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "setattr"
        and len(node.args) >= 2
        and isinstance(node.args[1], ast.Constant)
        and node.args[1].value == "shape"
    )


def _shape_assignments_in(source):
    """Line numbers of the assignments to a ``.shape`` attribute in source."""
    found = []
    for node in ast.walk(ast.parse(source)):
        for target in _assignment_targets(node):
            found += [
                leaf.lineno
                for leaf in _leaves(target)
                if isinstance(leaf, ast.Attribute) and leaf.attr == "shape"
            ]
        if _is_setattr_of_shape(node):
            assert isinstance(node, ast.Call)
            found.append(node.lineno)
    return sorted(found)


def _shape_assignments():
    found = []
    for path in sorted(Path(hmm.__file__).parent.glob("*.py")):
        found += [
            f"{path.name}:{line}"
            for line in _shape_assignments_in(path.read_text())
        ]
    return found


@pytest.mark.parametrize(
    "source",
    [
        "a.shape = (2, 3)",
        "a.shape += (1,)",
        "a.shape: tuple = (2, 3)",
    ],
    ids=["assign", "augmented", "annotated"],
)
def test_scan_finds_a_plain_shape_assignment(source):
    assert _shape_assignments_in(source) == [1]


@pytest.mark.parametrize(
    "source",
    [
        "a.shape, b = (2, 3), 1",
        "[a.shape, b] = (2, 3), 1",
        "(b, (a.shape, c)) = 1, ((2, 3), 2)",
        "b, *a.shape = 1, 2, 3",
        "for a.shape in [(2, 3)]: pass",
        "with open('f') as a.shape: pass",
        "setattr(a, 'shape', (2, 3))",
        'setattr(self.cv, "shape", (1, 1))',
    ],
    ids=[
        "tuple",
        "list",
        "nested",
        "starred",
        "for",
        "with",
        "setattr",
        "setattr_attribute",
    ],
)
def test_scan_finds_an_unpacking_or_setattr_shape_assignment(source):
    assert _shape_assignments_in(source) == [1]


@pytest.mark.parametrize(
    "source",
    [
        "a.reshape(2, 3)",
        "a, b = x.shape",
        "setattr(a, 'size', 3)",
        "setattr(a, name, 3)",
        "shape = (2, 3)",
    ],
    ids=["reshape", "read", "other_attribute", "dynamic_name", "local_name"],
)
def test_scan_ignores_code_that_does_not_assign_a_shape(source):
    assert _shape_assignments_in(source) == []


def test_no_module_assigns_to_an_array_shape():
    assert _shape_assignments() == []


@pytest.mark.parametrize(
    "covariance_type", ["spherical", "diag", "full", "tied"]
)
@pytest.mark.parametrize(
    "model_class, kwargs",
    [(hmm.GaussianHMM, {}), (hmm.GMMHMM, {"n_mix": 2})],
    ids=["GaussianHMM", "GMMHMM"],
)
def test_one_feature_init_assigns_no_shape(
    model_class, kwargs, covariance_type
):
    X = np.random.RandomState(0).normal(size=(40, 1))
    model = model_class(
        2, covariance_type=covariance_type, n_iter=1, random_state=0, **kwargs
    )
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "error", category=DeprecationWarning, module=r"hmmcraft\..*"
        )
        model.fit(X)
    assert np.isfinite(model.score(X))


class _Subclass(np.ndarray):
    pass


def _finite_beyond_float64():
    return np.array([[1.0, np.longdouble("1e400")]], dtype=np.longdouble)


_NEEDS_WIDER_LONG_DOUBLE = pytest.mark.skipif(
    bool(np.finfo(np.longdouble).max <= np.finfo(np.float64).max),
    reason="long double is float64 on this platform",
)


@pytest.mark.parametrize(
    "build, dtype",
    [
        (lambda: np.array([[1.5, -2.0], [3.0, 4.0]], np.float16), np.float32),
        (
            lambda: np.asfortranarray(
                np.arange(6.0, dtype=np.float16)
            ).reshape(2, 3, order="F"),
            np.float32,
        ),
        (
            lambda: np.array([[1.5, 0.1], [0.1, 4.0]], np.longdouble),
            np.float64,
        ),
        (
            # Converted after the division: where long double is double,
            # dividing a long double array can return float64.
            lambda: (np.arange(6.0).reshape(2, 3, order="F") / 3).astype(
                np.longdouble
            ),
            np.float64,
        ),
        (lambda: np.array([np.inf, np.nan], np.float16), np.float32),
        (
            lambda: np.array(
                [np.finfo(np.float64).max, -np.finfo(np.float64).max],
                np.longdouble,
            ),
            np.float64,
        ),
    ],
    ids=[
        "float16 C order",
        "float16 F order",
        "long double C order",
        "long double F order",
        "float16 inf and NaN",
        "long double at float64's largest value",
    ],
)
def test_as_lapack_dtype_converts_float16_and_long_double(build, dtype):
    """A float16 array comes back as ``astype(float32)``, a finite long
    double one within float64's range (float64's largest value included) as
    ``astype(float64)``: the same bytes, dtype and memory order, as a new
    array, with no floating-point report."""
    a = build()
    handled = []
    with np.errstate(all="call", call=lambda kind, flag: handled.append(kind)):
        got = _utils.as_lapack_dtype(a)
    want = a.astype(dtype)
    assert got is not a
    assert handled == []
    assert (got.dtype, got.shape, got.strides, got.tobytes()) == (
        want.dtype,
        want.shape,
        want.strides,
        want.tobytes(),
    )
    assert got.flags.f_contiguous == a.flags.f_contiguous


@pytest.mark.parametrize(
    "build",
    [
        lambda: np.eye(2),
        lambda: np.eye(2, dtype=np.float32),
        lambda: np.arange(4).reshape(2, 2),
        lambda: np.eye(2, dtype=bool),
        lambda: np.eye(2, dtype=np.complex128),
        lambda: np.eye(2, dtype=np.clongdouble),
        lambda: [[1.0, 0.0], [0.0, 1.0]],
        lambda: np.eye(2, dtype=np.float16).view(_Subclass),
        lambda: np.array([np.nan, 1.0], np.longdouble),
        lambda: np.array([np.inf, -np.inf], np.longdouble),
        pytest.param(_finite_beyond_float64, marks=_NEEDS_WIDER_LONG_DOUBLE),
    ],
    ids=[
        "float64",
        "float32",
        "int64",
        "bool",
        "complex128",
        "complex long double",
        "list",
        "ndarray subclass",
        "long double NaN",
        "long double infinities",
        "long double beyond float64",
    ],
)
def test_as_lapack_dtype_returns_other_inputs_as_given(build):
    """Every other input is returned itself, with no floating-point report:
    other dtypes, objects that are not a plain ndarray, and a long double
    array holding a NaN, an infinity or a finite value beyond float64's
    range, which scipy tests for finiteness before it converts it."""
    a = build()
    handled = []
    with np.errstate(all="call", call=lambda kind, flag: handled.append(kind)):
        got = _utils.as_lapack_dtype(a)
    assert got is a
    assert handled == []


def _array(a):
    a = np.asarray(a)
    return (a.dtype.str, a.shape, a.flags.c_contiguous, value_bytes(a))


def _outcome(function):
    """The arrays *function* returns, as dtype, shape, order and bytes, or
    the error it raises, with every warning but a ``DeprecationWarning``,
    which is raised."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        warnings.simplefilter("error", DeprecationWarning)
        try:
            outcome = ("ok", function())
        except (
            ValueError,
            TypeError,
            FloatingPointError,
            np.linalg.LinAlgError,
        ) as error:
            outcome = ("error", type(error).__name__, str(error))
    return outcome, [(w.category.__name__, str(w.message)) for w in caught]


def _as_scipy_converts(monkeypatch, function):
    """``_outcome(function)`` with the package's conversion turned off and
    scipy given the arrays it would convert, converted by hand."""
    monkeypatch.setattr(_utils, "as_lapack_dtype", lambda a: a, raising=False)
    scipy_linalg_converting_by_hand(monkeypatch)
    return _outcome(function)


def _in_error_state(state, function):
    """What *function* gives under the numpy error *state*: its arrays or
    its error, every warning, ``DeprecationWarning`` included, and the error
    handler's calls."""
    handled = []
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with np.errstate(
            call=lambda kind, flag: handled.append(kind), **state
        ):
            try:
                result = function()
            except (
                ValueError,
                FloatingPointError,
                np.linalg.LinAlgError,
            ) as error:
                outcome = ("error", *_report(error))
            else:
                results = result if isinstance(result, tuple) else (result,)
                outcome = ("ok", [_array(r) for r in results])
    warned = [(w.category.__name__, str(w.message)) for w in caught]
    return outcome, warned, handled


def _report(error):
    """The type name and text of *error*, or of its cause when both are a
    ``FloatingPointError``: the error numpy raised under a wrapper that
    words it itself, as the LAPACK wrappers of some scipy wheels do."""
    cause = error.__cause__
    if type(error) is FloatingPointError and type(cause) is FloatingPointError:
        error = cause
    return type(error).__name__, str(error)


def _raised(error, cause=None, context=None):
    """*error* as ``raise error from cause`` leaves it, or as raised with no
    cause while *context* is handled."""
    error.__cause__ = cause
    error.__context__ = cause if context is None else context
    error.__suppress_context__ = cause is not None
    return error


_CAST = "underflow encountered in cast"
_WRAPPED = (
    "failed in converting 1st argument `a' of _flapack.dpotrf to C/Fortran"
    " array"
)
_REPORTS = {
    "a plain error": (
        _raised(FloatingPointError(_CAST)),
        ("FloatingPointError", _CAST),
    ),
    "an error wrapping numpy's": (
        _raised(FloatingPointError(_WRAPPED), FloatingPointError(_CAST)),
        ("FloatingPointError", _CAST),
    ),
    "another type with a cause": (
        _raised(ValueError(_WRAPPED), FloatingPointError(_CAST)),
        ("ValueError", _WRAPPED),
    ),
    "a cause of another type": (
        _raised(FloatingPointError(_WRAPPED), ValueError(_CAST)),
        ("FloatingPointError", _WRAPPED),
    ),
    "a context and no cause": (
        _raised(
            FloatingPointError(_WRAPPED), context=FloatingPointError(_CAST)
        ),
        ("FloatingPointError", _WRAPPED),
    ),
}


@pytest.mark.parametrize("name", list(_REPORTS))
def test_a_wrapped_floating_point_error_is_recorded_as_its_cause(
    name,
):
    """A ``FloatingPointError`` raised from a ``FloatingPointError`` is
    recorded as its cause, type and text; any other error, a cause of
    another type or an error only raised while another was handled, as
    itself."""
    error, report = _REPORTS[name]
    assert _report(error) == report


def _beside_a_tiny_value(value, tiny):
    """A symmetric long double array holding *value* and, off the diagonal,
    *tiny*, a value below float64's normal range."""
    tiny = np.longdouble(tiny)
    return np.array([[value, tiny], [tiny, 1.0]], dtype=np.longdouble)


# The scipy.linalg calls the package makes, the array as the right-hand side
# of solve_triangular, as the densities give it.
_LINALG_CALLS = {
    "cholesky": lambda a: linalg.cholesky(a, lower=True),
    "solve_triangular": lambda a: linalg.solve_triangular(
        np.eye(2), a, lower=True
    ),
    "eigvalsh": lambda a: linalg.eigvalsh(a),
    "eigh": lambda a: linalg.eigh(a),
    "eig": lambda a: linalg.eig(a),
}


@pytest.mark.parametrize("state", ["raise", "warn", "ignore", "call"])
@pytest.mark.parametrize("call", list(_LINALG_CALLS))
@pytest.mark.parametrize(
    "value, tiny",
    [
        pytest.param(np.nan, "1e-4000", id="NaN and 1e-4000"),
        pytest.param(np.inf, "1e-4000", id="inf and 1e-4000"),
        pytest.param(np.nan, "-1e-310", id="NaN and -1e-310"),
        pytest.param(-np.inf, "1e-310", id="-inf and 1e-310"),
    ],
)
@_NEEDS_WIDER_LONG_DOUBLE
def test_scipy_linalg_refuses_a_non_finite_long_double_as_before(
    value, tiny, call, state
):
    """A long double array holding a NaN or an infinity beside a value below
    float64's normal range reaches scipy as it is: in every error state
    scipy raises its ``ValueError`` with the warnings and the error
    handler's calls of the call on the array itself, and no conversion
    reports the underflow of the small value before it."""
    a = _beside_a_tiny_value(value, tiny)
    function = _LINALG_CALLS[call]
    state = {"all": state}
    got = _in_error_state(state, lambda: function(_utils.as_lapack_dtype(a)))
    want = _in_error_state(state, lambda: function(a))
    assert want[0][:2] == ("error", "ValueError"), want
    assert got == want


@pytest.mark.parametrize("state", ["raise", "warn", "ignore", "call"])
@pytest.mark.parametrize("call", list(_LINALG_CALLS))
@pytest.mark.parametrize("tiny", ["1e-4000", "-1e-310"])
@_NEEDS_WIDER_LONG_DOUBLE
def test_scipy_linalg_given_a_converted_long_double_reports_as_before(
    tiny, call, state
):
    """A finite long double array holding a value below float64's normal
    range is converted before scipy: in every error state the call gives
    the result or the error, the warnings and the error handler's calls of
    the call on the array itself, which scipy converts, but no
    ``DeprecationWarning``. Under ``all="raise"`` the error is numpy's, of
    the conversion; a scipy wrapper that raises its own
    ``FloatingPointError`` from it is compared by that cause."""
    a = _beside_a_tiny_value(1.0, tiny)
    function = _LINALG_CALLS[call]
    state = {"all": state}
    got = _in_error_state(state, lambda: function(_utils.as_lapack_dtype(a)))
    outcome, warned, handled = _in_error_state(state, lambda: function(a))
    warned = [w for w in warned if w[0] != "DeprecationWarning"]
    assert got == (outcome, warned, handled)


_L, _H, _D = np.longdouble, np.float16, np.float64
_DTYPES = [(_L, _L), (_L, _H), (_L, _D), (_D, _L), (_D, _H), (_H, _D)]


def _fixed_start(model_class, covariance_type, covars_dtype, **kwargs):
    """A model with upstream's test values for a fixed start (three states,
    three features, ``RandomState(10)``) and 100 samples drawn from it with
    ``random_state=0``; ``covars_`` then set in *covars_dtype*."""
    prng = np.random.RandomState(10)
    nc, nf, nm = 3, 3, 2
    model = model_class(
        nc,
        covariance_type=covariance_type,
        init_params="",
        n_iter=3,
        **kwargs,
    )
    model.startprob_ = normalized(prng.rand(nc))
    model.transmat_ = normalized(prng.rand(nc, nc), axis=1)
    if model_class is hmm.GaussianHMM:
        model.means_ = prng.randint(-20, 20, (nc, nf))
        covars = make_covar_matrix(covariance_type, nc, nf, random_state=prng)
    else:
        model.means_ = prng.randint(-20, 20, (nc, nm, nf))
        if covariance_type == "tied":
            covars = make_covar_matrix("full", nc, nf, random_state=prng)
        else:
            covars = np.array(
                [
                    make_covar_matrix("full", nm, nf, random_state=prng)
                    for _ in range(nc)
                ]
            )
        model.weights_ = normalized(prng.rand(nc, nm), axis=1)
    model.covars_ = covars
    X, _ = model.sample(100, random_state=0)
    model.covars_ = np.asarray(covars).astype(covars_dtype)
    return model, X


def _fit_and_score(build, X_dtype):
    def run():
        model, X = build()
        # The samples plus a third, computed in long double, so that a long
        # double X holds bits float64 cannot hold.
        X = (X.astype(np.longdouble) + np.longdouble(1) / 3).astype(X_dtype)
        got = [_array(model.score(X)), _array(model.predict_proba(X))]
        model.fit(X)
        got += [
            _array(getattr(model, name))
            for name in ("startprob_", "transmat_", "means_", "covars_")
        ]
        if hasattr(model, "weights_"):
            got.append(_array(model.weights_))
        got += [_array(list(model.monitor_.history)), _array(model.score(X))]
        for algorithm in ("viterbi", "map"):
            got += [_array(a) for a in model.decode(X, algorithm=algorithm)]
        return got

    return run


_DTYPE_NAMES = {_L: "long double", _H: "float16", _D: "float64"}


def _dtype_id(X_dtype, covars_dtype):
    return f"X {_DTYPE_NAMES[X_dtype]}, covars_ {_DTYPE_NAMES[covars_dtype]}"


_MODEL_ROWS = [
    pytest.param(
        hmm.GaussianHMM, {}, X_dtype, covars_dtype, id=f"GaussianHMM-{i}"
    )
    for X_dtype, covars_dtype in _DTYPES
    for i in [_dtype_id(X_dtype, covars_dtype)]
] + [
    pytest.param(
        hmm.GMMHMM, {"n_mix": 2}, X_dtype, covars_dtype, id=f"GMMHMM-{i}"
    )
    for X_dtype, covars_dtype in _DTYPES
    for i in [_dtype_id(X_dtype, covars_dtype)]
]


@pytest.mark.parametrize("covariance_type", ["full", "tied"])
@pytest.mark.parametrize(
    "model_class, kwargs, X_dtype, covars_dtype", _MODEL_ROWS
)
def test_float16_and_long_double_reach_scipy_linalg_as_scipy_converts_them(
    monkeypatch, model_class, kwargs, X_dtype, covars_dtype, covariance_type
):
    """A ``full`` or ``tied`` model with float16 or long double ``X`` or
    ``covars_`` scores, fits and decodes with no ``DeprecationWarning`` from
    scipy, and gives the arrays, dtypes and warnings it gives when scipy is
    given these arrays converted by hand as scipy converts them."""

    def build():
        return _fixed_start(
            model_class, covariance_type, covars_dtype, **kwargs
        )

    got = _outcome(_fit_and_score(build, X_dtype))
    want = _as_scipy_converts(monkeypatch, _fit_and_score(build, X_dtype))
    assert got[0][0] == "ok", got
    assert got == want


@pytest.mark.parametrize("covariance_type", ["full", "tied"])
def test_covariance_floor_of_long_double_covariances_as_scipy_converts_them(
    monkeypatch, covariance_type
):
    """With ``covars_floor`` and a long double ``covars_prior``, the
    covariances reach the floor's eigendecomposition in long double; the
    fit gives no ``DeprecationWarning`` from scipy and the results it gives
    when scipy is given these arrays converted by hand as scipy converts
    them."""
    shape = (3, 3, 3) if covariance_type == "full" else (3, 3)
    kwargs = {
        "covars_floor": 1e-3,
        "covars_prior": np.full(shape, 1e-2, dtype=np.longdouble),
    }

    def build():
        return _fixed_start(
            hmm.GaussianHMM, covariance_type, np.float64, **kwargs
        )

    got = _outcome(_fit_and_score(build, np.float64))
    want = _as_scipy_converts(monkeypatch, _fit_and_score(build, np.float64))
    assert got[0][0] == "ok", got
    assert got == want


@pytest.mark.parametrize(
    "dtype", [np.longdouble, np.float16], ids=["long double", "float16"]
)
def test_a_singular_covariance_factored_with_min_covar_as_scipy_converts_it(
    monkeypatch, dtype
):
    """A singular ``full`` covariance in float16 or long double, which
    factors only once the density adds ``min_covar`` to its diagonal, gives
    a density with no ``DeprecationWarning`` from any frame, scipy's own
    included, and, under ``all="warn"``, the density, the warnings and the
    error handler's calls it gives when scipy is given these arrays
    converted by hand as scipy converts them."""
    X = np.random.RandomState(0).standard_normal((10, 2))
    means = np.zeros((1, 2))
    covars = np.ones((1, 2, 2), dtype=dtype)
    factored = []
    real_cholesky = linalg.cholesky

    def cholesky(*args, **kwargs):
        try:
            factor = real_cholesky(*args, **kwargs)
        except linalg.LinAlgError:
            factored.append(False)
            raise
        factored.append(True)
        return factor

    monkeypatch.setattr(linalg, "cholesky", cholesky)

    def density():
        return stats.log_multivariate_normal_density(X, means, covars, "full")

    state = {"all": "warn"}
    got = _in_error_state(state, density)
    assert factored == [False, True]
    assert got[0][0] == "ok", got
    assert [w for w in got[1] if w[0] == "DeprecationWarning"] == []
    monkeypatch.setattr(_utils, "as_lapack_dtype", lambda a: a, raising=False)
    scipy_linalg_converting_by_hand(monkeypatch)
    assert _in_error_state(state, density) == got


@pytest.mark.parametrize(
    "dtype", [np.longdouble, np.float16], ids=["long double", "float16"]
)
def test_stationary_distribution_of_a_transmat_as_scipy_converts_it(
    monkeypatch, dtype
):
    """``get_stationary_distribution`` of a float16 or long double
    ``transmat_`` gives no ``DeprecationWarning`` from scipy and the array
    it gives when scipy is given ``transmat_`` converted by hand as scipy
    converts it."""
    model = hmm.GaussianHMM(3)
    prng = np.random.RandomState(10)
    model.transmat_ = normalized(prng.rand(3, 3), axis=1).astype(dtype)

    def run():
        return [_array(model.get_stationary_distribution())]

    got = _outcome(run)
    want = _as_scipy_converts(monkeypatch, run)
    assert got[0][0] == "ok", got
    assert got == want
