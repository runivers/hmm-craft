"""Private utilities."""

import warnings
from collections.abc import Mapping
from typing import Any

import numpy as np


def logdet(a):
    sign, logdet = np.linalg.slogdet(a)
    if (sign < 0).any():
        warnings.warn(
            "invalid value encountered in log", RuntimeWarning, stacklevel=1
        )
        return np.where(sign < 0, np.nan, logdet)
    return logdet


def split_X_lengths(X, lengths):
    if lengths is None:
        return [X]
    lengths = np.asarray(lengths)
    if (
        lengths.ndim != 1
        or lengths.size == 0
        or not np.issubdtype(lengths.dtype, np.integer)
        or np.any(lengths <= 0)
    ):
        raise ValueError(
            "lengths must be a non-empty array of positive integers"
        )
    n_samples = len(X)
    if sum(int(length) for length in lengths) != n_samples:
        raise ValueError(
            f"lengths array {lengths} doesn't sum to {n_samples} samples"
        )
    cs = np.cumsum(lengths, dtype=np.intp)
    return np.split(X, cs)[:-1]


def kmeans_options(kmeans_params):
    """
    Return the keyword arguments of the ``KMeans`` that start a model.

    The arguments, other than ``n_clusters`` and ``random_state``, are
    ``n_init=10`` updated with *kmeans_params*, in a new dict. Raise ValueError
    if *kmeans_params* is neither None nor a mapping, or holds ``n_clusters``
    or ``random_state``, which the model sets.
    """
    # n_init is given, as hmmlearn 0.3.3 gives it: scikit-learn 1.2 and 1.3
    # warn when it is not, and 1.4 changed its default to "auto".
    options: dict[str, Any] = {"n_init": 10}
    if kmeans_params is None:
        return options
    if not isinstance(kmeans_params, Mapping):
        # ValueError for every invalid value, as the parameter documents.
        raise ValueError(  # noqa: TRY004
            f"kmeans_params must be None or a dict, got {kmeans_params!r}"
        )
    for key in ("n_clusters", "random_state"):
        if key in kmeans_params:
            raise ValueError(
                f"kmeans_params cannot contain {key!r}: the model sets it"
            )
    options.update(kmeans_params)
    return options


# scipy.linalg calls LAPACK in float32 or float64 and converts a float16 or
# long double array itself (scipy 1.18 deprecates it, 1.20 refuses it): to
# float32 and float64, as scipy.linalg.find_best_blas_type chooses.
_LAPACK_DTYPES = {"e": np.dtype(np.float32), "g": np.dtype(np.float64)}


def as_lapack_dtype(a):
    """
    Return *a* converted as scipy.linalg converts it before LAPACK.

    It is converted when its dtype is float16, or long double with every value
    finite and within float64's range; any other input unchanged.

    scipy tests that an array is finite before it converts it. Converted
    first, a long double value beyond float64's range would become infinite
    and be refused, and a value below float64's normal range would report
    its underflow before scipy refuses a NaN or an infinity beside it.
    """
    if type(a) is not np.ndarray:
        return a
    dtype = _LAPACK_DTYPES.get(a.dtype.char)
    if dtype is None:
        return a
    # Tests and comparisons only: they raise no floating-point report.
    if a.dtype.char == "g" and (
        not np.isfinite(a).all()
        or (np.abs(a) > np.finfo(np.float64).max).any()
    ):
        return a
    return a.astype(dtype)  # order "K", as scipy 1.18 converts


# Copied from scikit-learn 0.19.
def _validate_covars(covars, covariance_type, n_components):
    """Do basic checks on matrix covariance sizes and values."""
    from scipy import linalg

    if covariance_type == "spherical":
        if len(covars) != n_components:
            raise ValueError("'spherical' covars have length n_components")
        if np.any(covars <= 0):
            raise ValueError("'spherical' covars must be positive")
        # One variance per state: a row of an (n_components, n_dim) array
        # holds it once per feature.
        if covars.ndim == 2 and not _same_values(covars, covars[:, :1]).all():
            raise ValueError(
                "'spherical' covars of shape (n_components, n_dim) must "
                "hold one value in each row"
            )
    elif covariance_type == "tied":
        if covars.shape[0] != covars.shape[1]:
            raise ValueError("'tied' covars must have shape (n_dim, n_dim)")
        if not np.allclose(covars, covars.T) or np.any(
            linalg.eigvalsh(as_lapack_dtype(covars)) <= 0
        ):
            raise ValueError(
                "'tied' covars must be symmetric, positive-definite"
            )
    elif covariance_type == "diag":
        if len(covars.shape) != 2:
            raise ValueError(
                "'diag' covars must have shape (n_components, n_dim)"
            )
        if np.any(covars <= 0):
            raise ValueError("'diag' covars must be positive")
    elif covariance_type == "full":
        if len(covars.shape) != 3 or covars.shape[1] != covars.shape[2]:
            raise ValueError(
                "'full' covars must have shape (n_components, n_dim, n_dim)"
            )
        for n, cv in enumerate(covars):
            if not np.allclose(cv, cv.T) or np.any(
                linalg.eigvalsh(as_lapack_dtype(cv)) <= 0
            ):
                raise ValueError(
                    f"component {n} of 'full' covars must be "
                    "symmetric, positive-definite"
                )
    else:
        raise ValueError(
            "covariance_type must be one of "
            + "'spherical', 'tied', 'diag', 'full'"
        )


def _same_values(a, b):
    """Elementwise: ``a`` equals ``b``, or both are NaN. Comparisons only."""
    return (a == b) | (np.not_equal(a, a) & np.not_equal(b, b))


_FORMS = {
    "spherical": "multiples of the identity",
    "diag": "diagonal",
    "tied": "the same matrix for every state",
}


def _one_matrix_per_state(covars, covariance_type, n_components):
    """
    Whether *covars* has the shape ``covars_`` returns.

    Given to a type other than ``full``, that shape is ``(n_components, n_dim,
    n_dim)``, ``n_dim`` at least 1.
    """
    return (
        covariance_type in _FORMS
        and covars.ndim == 3
        and covars.shape[0] == n_components
        and covars.shape[1] == covars.shape[2] >= 1
    )


def _covars_from_full(covars, covariance_type, n_components):
    """
    Return the covariances *covars* in the layout ``covariance_type`` stores.

    *covars* is one full matrix per state, as ``covars_`` returns them. The
    result is None if they are not of that shape or do not have the type's
    form.

    The form is tested exactly, by comparisons: off the diagonal every
    entry is zero (``spherical``, ``diag``), the diagonal of each matrix
    holds one value (``spherical``), every state holds the same matrix
    (``tied``); a NaN matches only a NaN. The entries returned are those
    of *covars*, of its dtype, in a writeable C-ordered copy, so that
    ``covars_`` reads back the same bytes.
    """
    if not _one_matrix_per_state(covars, covariance_type, n_components):
        return None
    if covariance_type == "tied":
        if not _same_values(covars, covars[:1]).all():
            return None
        return covars[0].copy()
    off_diagonal = ~np.eye(covars.shape[1], dtype=bool)
    if not (covars[:, off_diagonal] == 0).all():
        return None
    diagonal = np.diagonal(covars, axis1=1, axis2=2)
    if covariance_type == "diag":
        return diagonal.copy()
    if not _same_values(diagonal, diagonal[:, :1]).all():
        return None
    return diagonal[:, 0].copy()


def _covars_to_store(covars, covariance_type, n_components):
    """
    Return the array the ``covars_`` setter stores for *covars*, or raise.

    The array is one the setter owns; the error raised is a ValueError.

    One full matrix per state, as ``covars_`` returns them, is stored in
    the type's layout when it has the type's form (``_covars_from_full``);
    anything else is tested by ``_validate_covars`` and stored as given.
    Such matrices that test refuses raise naming the form. A reduced
    matrix that test refuses is tested as given instead, and stored as
    given when that test accepts it (a ``tied`` stack of a matrix that is
    not symmetric, with constant rows); otherwise the reduced matrix's
    error is raised.
    """
    stored = _covars_from_full(covars, covariance_type, n_components)
    if stored is not None:
        try:
            _validate_covars(stored, covariance_type, n_components)
        except ValueError as reduced_error:
            try:
                _validate_covars(covars, covariance_type, n_components)
            except ValueError:
                raise reduced_error from None
            return covars
        return stored
    try:
        _validate_covars(covars, covariance_type, n_components)
    except ValueError:
        if _one_matrix_per_state(covars, covariance_type, n_components):
            raise ValueError(
                f"'{covariance_type}' covars of shape (n_components, "
                f"n_dim, n_dim) must be {_FORMS[covariance_type]}"
            ) from None
        raise
    return covars


# Copied from scikit-learn 0.19.
def distribute_covar_matrix_to_match_covariance_type(
    tied_cv, covariance_type, n_components
):
    """Create all the covariance matrices from a given template."""
    if covariance_type == "spherical":
        cv = np.tile(
            tied_cv.mean() * np.ones(tied_cv.shape[1]), (n_components, 1)
        )
    elif covariance_type == "tied":
        cv = tied_cv
    elif covariance_type == "diag":
        cv = np.tile(np.diag(tied_cv), (n_components, 1))
    elif covariance_type == "full":
        cv = np.tile(tied_cv, (n_components, 1, 1))
    else:
        raise ValueError(
            "covariance_type must be one of "
            + "'spherical', 'tied', 'diag', 'full'"
        )
    return cv
