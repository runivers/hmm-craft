import warnings

import numpy as np
import pytest
from numpy.testing import assert_allclose

from hmmcraft._utils import _covars_from_full
from hmmcraft.utils import fill_covars, normalize

from . import value_bytes


def test_normalize():
    A = np.random.normal(42.0, size=128)
    A[np.random.choice(len(A), size=16)] = 0.0
    assert (A == 0.0).any()
    normalize(A)
    assert_allclose(A.sum(), 1.0)


def test_normalize_along_axis():
    A = np.random.normal(42.0, size=(128, 4))
    for axis in range(A.ndim):
        A[np.random.choice(len(A), size=16), axis] = 0.0
        assert (A[:, axis] == 0.0).any()
        normalize(A, axis=axis)
        assert_allclose(A.sum(axis=axis), 1.0)


def test_normalize_along_axis_no_shape_assignment():
    # numpy 2.5 deprecates assigning to ndarray.shape; normalize must not.
    A = np.random.normal(42.0, size=(3, 4, 5))
    expected = A / A.sum(axis=1, keepdims=True)
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        normalize(A, axis=1)
    assert A.shape == (3, 4, 5)
    assert_allclose(A, expected)


@pytest.mark.parametrize(
    "shape, axis",
    [
        ((2, 3), 0),
        ((2, 3), 1),
        ((2, 3), -2),
        ((2, 3), -1),
        ((2, 3, 4), 0),
        ((2, 3, 4), 1),
        ((2, 3, 4), 2),
        ((2, 3, 4), -3),
        ((2, 3, 4), -2),
        ((2, 3, 4), -1),
    ],
)
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_normalize_zero_sums(shape, axis, dtype):
    a = np.arange(1, np.prod(shape) + 1, dtype=dtype).reshape(shape)
    zero_slice = [slice(None)] * a.ndim
    zero_slice[(axis + 1) % a.ndim] = 0
    a[tuple(zero_slice)] = 0
    zero_mask = a == 0
    nonzero_sums = a.sum(axis=axis) != 0

    with np.errstate(divide="raise", invalid="raise"):
        assert normalize(a, axis=axis) is None

    assert a.shape == shape
    assert np.isfinite(a).all()
    assert_allclose(a[zero_mask], 0)
    assert_allclose(a.sum(axis=axis)[nonzero_sums], 1, atol=1e-7)
    assert_allclose(a.sum(axis=axis)[~nonzero_sums], 0)


@pytest.mark.parametrize("axis", [0, 1, -2, -1])
def test_normalize_all_zero(axis):
    a = np.zeros((2, 3))

    with np.errstate(divide="raise", invalid="raise"):
        assert normalize(a, axis=axis) is None

    assert_allclose(a, np.zeros((2, 3)))


def test_fill_covars():
    full = np.arange(12).reshape(3, 2, 2) + 1
    np.testing.assert_equal(fill_covars(full, "full", 3, 2), full)

    diag = np.arange(6).reshape(3, 2) + 1
    expected = np.array([[[1, 0], [0, 2]], [[3, 0], [0, 4]], [[5, 0], [0, 6]]])
    np.testing.assert_equal(fill_covars(diag, "diag", 3, 2), expected)

    tied = np.arange(4).reshape(2, 2) + 1
    expected = np.array([[[1, 2], [3, 4]], [[1, 2], [3, 4]], [[1, 2], [3, 4]]])
    np.testing.assert_equal(fill_covars(tied, "tied", 3, 2), expected)

    spherical = np.array([1, 2, 3])
    expected = np.array([[[1, 0], [0, 1]], [[2, 0], [0, 2]], [[3, 0], [0, 3]]])
    np.testing.assert_equal(
        fill_covars(spherical, "spherical", 3, 2), expected
    )


def test_fill_covars_unknown_type_raises():
    """A ``covariance_type`` other than the four raises ``ValueError``."""
    with pytest.raises(
        ValueError,
        match="covariance_type must be one of 'spherical', 'tied', 'diag', "
        "'full'",
    ):
        fill_covars(np.ones((3, 2)), "bad", 3, 2)


def test_fill_covars_spherical_start_layout_is_exact():
    # One variance repeated over the features is that variance, not the mean
    # of the copies, which can differ from it in the last bit.
    variance = np.full((2, 3), 0.1)
    assert variance.mean(axis=1)[0] != 0.1
    expected = np.array([0.1 * np.eye(3), 0.1 * np.eye(3)])
    np.testing.assert_array_equal(
        fill_covars(variance, "spherical", 2, 3), expected
    )


def test_fill_covars_spherical_rows_that_differ_are_averaged():
    covars = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    expected = fill_covars(np.array([2.0, 5.0]), "spherical", 2, 3)
    np.testing.assert_array_equal(
        fill_covars(covars, "spherical", 2, 3), expected
    )


_EYE = np.eye(2)
_TIED = [[2.0, 0.5], [0.5, 1.0]]
_TIED_NAN = [[np.nan, 0.5], [0.5, 1.0]]


@pytest.mark.parametrize(
    "covars, covariance_type, n_components, expected",
    [
        pytest.param(
            [2.0 * _EYE, 3.0 * _EYE],
            "spherical",
            2,
            [2.0, 3.0],
            id="spherical",
        ),
        pytest.param(
            np.array([2.0 * _EYE, 3.0 * _EYE], dtype=np.float32),
            "spherical",
            2,
            np.array([2.0, 3.0], dtype=np.float32),
            id="spherical-float32",
        ),
        pytest.param(
            [[[2.0]], [[3.0]]], "spherical", 2, [2.0, 3.0], id="one-feature"
        ),
        pytest.param(
            [[[2.0, -0.0], [-0.0, 2.0]], 3.0 * _EYE],
            "spherical",
            2,
            [2.0, 3.0],
            id="minus-zero-off-diagonal",
        ),
        pytest.param(
            [np.diag([np.nan, np.nan]), 3.0 * _EYE],
            "spherical",
            2,
            [np.nan, 3.0],
            id="spherical-nan-diagonal",
        ),
        pytest.param(
            [np.diag([1.0, 2.0]), np.diag([3.0, 4.0])],
            "diag",
            2,
            [[1.0, 2.0], [3.0, 4.0]],
            id="diag",
        ),
        pytest.param(
            np.array(
                [np.diag([1.0, 2.0]), np.diag([3.0, 4.0])], dtype=np.longdouble
            ),
            "diag",
            2,
            np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.longdouble),
            id="diag-longdouble",
        ),
        pytest.param(
            [np.diag([np.nan, 2.0]), np.diag([3.0, 4.0])],
            "diag",
            2,
            [[np.nan, 2.0], [3.0, 4.0]],
            id="diag-nan-diagonal",
        ),
        pytest.param([_TIED, _TIED], "tied", 2, _TIED, id="tied"),
        pytest.param(
            np.array([_TIED, _TIED], dtype=np.longdouble),
            "tied",
            2,
            np.array(_TIED, dtype=np.longdouble),
            id="tied-longdouble",
        ),
        pytest.param(
            [_TIED_NAN, _TIED_NAN], "tied", 2, _TIED_NAN, id="tied-nan"
        ),
        pytest.param(
            [[[2.0, 0.5], [0.5, 2.0]], 3.0 * _EYE],
            "spherical",
            2,
            None,
            id="spherical-off-diagonal",
        ),
        pytest.param(
            [np.diag([1.0, 2.0]), 3.0 * _EYE],
            "spherical",
            2,
            None,
            id="spherical-unequal-diagonal",
        ),
        pytest.param(
            [[[1.0, 0.5], [0.5, 2.0]], np.diag([3.0, 4.0])],
            "diag",
            2,
            None,
            id="diag-off-diagonal",
        ),
        pytest.param(
            [[[1.0, np.nan], [np.nan, 2.0]], np.diag([3.0, 4.0])],
            "diag",
            2,
            None,
            id="diag-nan-off-diagonal",
        ),
        pytest.param(
            [_TIED, 2.0 * np.array(_TIED)],
            "tied",
            2,
            None,
            id="tied-unequal-states",
        ),
        pytest.param([_TIED, _TIED], "full", 2, None, id="full"),
        pytest.param(
            [[1.0, 2.0], [3.0, 4.0]], "diag", 2, None, id="two-dimensional"
        ),
        pytest.param([_TIED, _TIED, _TIED], "tied", 2, None, id="more-states"),
        pytest.param(np.ones((2, 2, 3)), "diag", 2, None, id="not-square"),
        pytest.param(
            np.ones((2, 0, 0)), "spherical", 2, None, id="no-feature"
        ),
    ],
)
def test_covars_from_full(covars, covariance_type, n_components, expected):
    """
    One full matrix per state with the form of ``covariance_type`` (zero
    off the diagonal for ``spherical`` and ``diag``, one value on the
    diagonal for ``spherical``, the same matrix in every state for ``tied``;
    a NaN matches only a NaN) gives the entries of that type's layout, of
    the input's dtype, in a writeable C-ordered copy. Anything else gives
    None.
    """
    covars = np.asarray(covars)
    before = covars.copy()
    stored = _covars_from_full(covars, covariance_type, n_components)
    if expected is None:
        assert stored is None
        return
    assert stored is not None
    expected = np.asarray(expected)
    assert (stored.dtype, stored.shape, value_bytes(stored)) == (
        expected.dtype,
        expected.shape,
        value_bytes(expected),
    )
    assert stored.flags["C_CONTIGUOUS"]
    assert stored.flags["WRITEABLE"]
    stored[...] = 0
    assert value_bytes(covars) == value_bytes(before)


@pytest.mark.parametrize(
    "covars, covariance_type",
    [
        ([np.diag([np.inf, np.inf]), np.diag([np.nan, np.nan])], "spherical"),
        ([np.diag([np.inf, -np.inf]), np.full((2, 2), np.nan)], "spherical"),
        ([[[np.inf, np.nan], [np.nan, -np.inf]]] * 2, "diag"),
        ([np.diag([np.inf, np.nan])] * 2, "diag"),
        ([[[np.nan, np.inf], [np.inf, np.nan]]] * 2, "tied"),
    ],
    ids=["spherical", "spherical-no-form", "diag-no-form", "diag", "tied"],
)
def test_covars_from_full_raises_no_floating_point_report(
    covars, covariance_type
):
    """
    NaN and infinite entries are compared, never computed with: under
    ``np.errstate(all="raise")`` the result is the one under
    ``np.errstate(all="ignore")``.
    """
    covars = np.asarray(covars)
    with np.errstate(all="ignore"):
        expected = _covars_from_full(covars, covariance_type, 2)
    with np.errstate(all="raise"):
        got = _covars_from_full(covars, covariance_type, 2)
    if expected is None:
        assert got is None
    else:
        assert got is not None
        assert got.tobytes() == expected.tobytes()
