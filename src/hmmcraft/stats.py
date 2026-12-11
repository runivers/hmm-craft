"""Log densities of the multivariate normal for each covariance type."""

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar

import numpy as np
from scipy import linalg

from . import (
    _emissionsc,  # pyright: ignore[reportAttributeAccessIssue] C++
    _utils,
)
from .exceptions import NumericalError

_FLOAT64 = np.dtype(np.float64)
# What the full and tied densities add to the diagonal of a covariance that
# cannot be factored, before factoring it again.
_RETRY_MIN_COVAR = 1.0e-7


class _Regularized:
    """
    The covariance matrices factored with ``_RETRY_MIN_COVAR`` added.

    ``seen`` holds their keys: ``prefix`` (a mixture's state, or empty)
    followed by the matrix's index in the call (``tied``: 0). ``prediction``
    says whether a prediction installed it (``base._logs_regularized``).
    """

    __slots__ = ("prediction", "prefix", "seen")

    def __init__(self, prediction=False):
        self.seen: set[tuple[int, ...]] = set()
        self.prefix: tuple[int, ...] = ()
        self.prediction = prediction


# The collector of the running fit E-step or prediction, or None. A context
# variable: each thread has its own, and a nested call puts back the outer.
_REGULARIZED: ContextVar["_Regularized | None"] = ContextVar(
    "_REGULARIZED", default=None
)


@contextmanager
def _counting(prediction=False) -> Iterator[_Regularized]:
    """
    Record into a new collector, active until the block ends.

    It holds the covariances factored with ``_RETRY_MIN_COVAR`` added.
    """
    collector = _Regularized(prediction)
    token = _REGULARIZED.set(collector)
    try:
        yield collector
    finally:
        _REGULARIZED.reset(token)


@contextmanager
def _matrices_of(state) -> Iterator[None]:
    """
    Key the covariances recorded in the block by a mixture's ``state``.

    Without an active collector, nothing is done.
    """
    collector = _REGULARIZED.get()
    if collector is None:
        yield
        return
    before = collector.prefix
    collector.prefix = (state,)
    try:
        yield
    finally:
        collector.prefix = before


@contextmanager
def _uncounted() -> Iterator[None]:
    """Record nothing in the block, whatever collector is active."""
    token = _REGULARIZED.set(None)
    try:
        yield
    finally:
        _REGULARIZED.reset(token)


def log_multivariate_normal_density(X, means, covars, covariance_type="diag"):
    """
    Compute the log probability under a multivariate Gaussian distribution.

    Parameters
    ----------
    X : array_like, shape (n_samples, n_features)
        List of n_features-dimensional data points. Each row corresponds to a
        single data point.

    means : array_like, shape (n_components, n_features)
        List of n_features-dimensional mean vectors for n_components Gaussians.
        Each row corresponds to a single mean vector.

    covars : array_like
        List of n_components covariance parameters for each Gaussian. The shape
        depends on `covariance_type`:

        * (n_components, )                        if "spherical",
        * (n_components, n_features)              if "diag",
        * (n_components, n_features, n_features)  if "full",
        * (n_features, n_features)                if "tied".

    covariance_type : {"spherical", "diag", "full", "tied"}, optional
        The type of the covariance parameters.  Defaults to 'diag'.

    Returns
    -------
    lpr : array_like, shape (n_samples, n_components)
        Array containing the log probabilities of each data point in
        X under each of the n_components multivariate Gaussian distributions.

    Raises
    ------
    hmmcraft.exceptions.NumericalError
        If a "full" or "tied" covariance cannot be factored (Cholesky), even
        after ``1e-7`` is added to its diagonal.
    """
    log_multivariate_normal_density_dict = {
        "spherical": _log_multivariate_normal_density_spherical,
        "tied": _log_multivariate_normal_density_tied,
        "diag": _log_multivariate_normal_density_diag,
        "full": _log_multivariate_normal_density_full,
    }
    return log_multivariate_normal_density_dict[covariance_type](
        X, means, covars
    )


def _read_as_is(a, ndim, dtype: np.dtype = _FLOAT64):
    """Whether ``a`` is read as it is: a plain C-ordered ``dtype`` array.

    The dtype must be ``dtype`` itself, not one that compares equal to it:
    where ``long double`` is ``double`` (macOS arm64, Windows),
    ``np.longdouble`` equals ``np.float64``, but numpy computes it with
    other loops, so its expression's bytes are not the ones the loop
    repeats.
    """
    return (
        type(a) is np.ndarray
        and a.dtype == dtype
        and a.dtype.char == dtype.char
        and a.ndim == ndim
        and a.flags.c_contiguous
        and a.flags.aligned
        and a.size > 0
    )


def _log_multivariate_normal_density_diag(X, means, covars):
    """Compute Gaussian log-density at X for a diagonal model."""
    # X: (ns, nf); means: (nc, nf); covars: (nc, nf) -> (ns, nc)
    _, nf = means.shape
    # Avoid 0 log 0 = nan in degenerate covariance case.
    covars = np.maximum(covars, np.finfo(float).tiny)
    # The C++ loop gives the values of the expression below without its
    # three (ns, nc, nf) temporaries, for the inputs the tests compare as
    # bytes: plain float64 arrays in C order (numpy adds the features in
    # another order for other layouts, and can add a row longer than its
    # buffer in pieces), with no report of underflow asked for (the loop
    # gives none). The term with numpy's log stays here.
    if (
        _read_as_is(X, 2)
        and _read_as_is(means, 2)
        and _read_as_is(covars, 2)
        and X.shape[1] == nf
        and covars.shape == means.shape
        and nf <= np.getbufsize()
        and np.geterr()["under"] == "ignore"
    ):
        with np.errstate(all="ignore"):
            head = nf * np.log(2 * np.pi) + np.log(covars).sum(axis=-1)
        log_prob = _emissionsc.log_density_diag(X, means, covars, head)
        # None: a value is not finite. The expression below then gives
        # numpy's values, warnings and errors.
        if log_prob is not None:
            return log_prob
    with np.errstate(over="ignore"):
        return -0.5 * (
            nf * np.log(2 * np.pi)
            + np.log(covars).sum(axis=-1)
            + ((X[:, None, :] - means) ** 2 / covars).sum(axis=-1)
        )


def _log_multivariate_normal_density_spherical(X, means, covars):
    """Compute Gaussian log-density at X for a spherical model."""
    nc, nf = means.shape
    if covars.ndim == 1:
        covars = covars[:, np.newaxis]
    covars = np.broadcast_to(covars, (nc, nf))
    return _log_multivariate_normal_density_diag(X, means, covars)


def _log_multivariate_normal_density_tied(X, means, covars, factors=None):
    """Compute Gaussian log-density at X for a tied model."""
    nc, nf = means.shape
    cv = np.broadcast_to(covars, (nc, nf, nf))
    return _log_multivariate_normal_density_full(
        X, means, cv, factors=factors, shared=True
    )


def _cholesky_log_det(cv, nf, min_covar, *, index=None):
    """
    Return the lower Cholesky factor and the log-determinant of ``cv``.

    The factor is as ``linalg.cholesky`` returns it. When ``cv`` is factored
    only with ``min_covar`` added, its ``index`` is recorded in the active
    collector, if any (``_counting``).
    """
    try:
        cv_chol = linalg.cholesky(_utils.as_lapack_dtype(cv), lower=True)
    except linalg.LinAlgError:
        # The model is most probably stuck in a component with too
        # few observations, we need to reinitialize this components
        try:
            cv_chol = linalg.cholesky(
                _utils.as_lapack_dtype(cv + min_covar * np.eye(nf)), lower=True
            )
        except linalg.LinAlgError as err:
            raise NumericalError(
                "'covars' must be symmetric, positive-definite"
            ) from err
        # A set insert, no arithmetic: the factor and every report are as
        # without a collector.
        collector = _REGULARIZED.get()
        if collector is not None and index is not None:
            collector.seen.add((*collector.prefix, index))

    # In place on a copy: numpy < 2.0.2 with AVX-512 picks its log loop by
    # where the output lies near the input, unless the two coincide.
    cv_diag = np.diagonal(cv_chol).copy()
    cv_log_det = 2 * np.sum(np.log(cv_diag, out=cv_diag))
    return cv_chol, cv_log_det


def _log_multivariate_normal_density_full(
    X, means, covars, min_covar=_RETRY_MIN_COVAR, factors=None, *, shared=False
):
    """Log probability for full covariance matrices.

    ``factors``, when given, holds ``_cholesky_log_det``'s pair for each
    state, computed from ``covars`` (``_covar_factors``). ``shared``: every
    state reads one matrix (``tied``), recorded as matrix 0.
    """
    _, nf = means.shape
    log_prob = []
    for c, (mu, cv) in enumerate(zip(means, covars, strict=False)):
        if factors is not None:
            cv_chol, cv_log_det = factors[c]
        else:
            cv_chol, cv_log_det = _cholesky_log_det(
                cv, nf, min_covar, index=0 if shared else c
            )
        cv_sol = linalg.solve_triangular(
            cv_chol, _utils.as_lapack_dtype((X - mu).T), lower=True
        ).T
        log_prob.append(
            -0.5
            * (nf * np.log(2 * np.pi) + (cv_sol**2).sum(axis=1) + cv_log_det)
        )

    return np.transpose(log_prob)


def _covar_factors(means, covars, covariance_type, min_covar=_RETRY_MIN_COVAR):
    """
    Return the Cholesky factor and log-determinant of each state's covariance.

    Each is computed as the ``full`` and ``tied`` log-densities compute it, or
    None.

    Return a list of ``_cholesky_log_det`` pairs, one per state (``tied``:
    the one pair for every state), to be given to the density with the
    same ``means`` and ``covars``. None for another covariance type, for
    covariances that are not a plain C-ordered float64 array of the shape
    the means imply, and when a covariance cannot be factored or a
    floating-point report is raised: the density then factors at each call
    and raises, warns and reports as it does without factors.
    """
    # Comparisons only: scipy's cholesky may warn at each call for another
    # dtype, and its factor's memory order, which picks solve_triangular's
    # LAPACK call, is only known for a plain float64 input.
    if not (type(means) is np.ndarray and means.ndim == 2):
        return None
    nc, nf = means.shape
    if covariance_type == "full":
        if not (_read_as_is(covars, 3) and covars.shape == (nc, nf, nf)):
            return None
        slices = covars
    elif covariance_type == "tied":
        if not (_read_as_is(covars, 2) and covars.shape == (nf, nf)):
            return None
        # State 0's slice as the tied density reads it: a read-only view
        # with the strides of covars.
        slices = np.broadcast_to(covars, (nc, nf, nf))[:1]
    else:
        return None
    try:
        with np.errstate(all="raise"):
            factors = [
                _cholesky_log_det(cv, nf, min_covar, index=c)
                for c, cv in enumerate(slices)
            ]
    except (ValueError, FloatingPointError):
        return None
    if covariance_type == "tied":
        factors = factors * nc
    return factors
