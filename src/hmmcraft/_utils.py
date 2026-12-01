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
    Return the keyword arguments of the ``KMeans`` that start a model,
    other than ``n_clusters`` and ``random_state``: ``n_init=10`` updated
    with *kmeans_params*, in a new dict. Raise ValueError if
    *kmeans_params* is neither None nor a mapping, or holds ``n_clusters``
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
    Return the array *a* converted as scipy.linalg converts it before LAPACK
    when its dtype is float16, or long double with every value finite and
    within float64's range; any other input unchanged.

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
