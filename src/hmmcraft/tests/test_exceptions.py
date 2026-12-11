"""
The class of the errors the package raises on a numerical failure.

``NumericalError`` is raised where a computation fails on values that
passed every check; an argument or a model refused before that raises
``ValueError`` itself.
"""

import re

import numpy as np
import pytest
from scipy import linalg

from hmmcraft import exceptions, hmm
from hmmcraft.exceptions import NumericalError

X = np.random.RandomState(0).normal(size=(20, 1))


def test_numerical_error_is_a_value_error_and_nothing_else():
    """``except ValueError`` catches it; it has no other base."""
    assert NumericalError.__mro__ == (
        NumericalError,
        ValueError,
        Exception,
        BaseException,
        object,
    )
    assert NumericalError.__module__ == "hmmcraft.exceptions"
    assert exceptions.__all__ == ["NumericalError"]


def _gaussian(covariance_type, n_iter, **kwargs):
    """A two-state, one-feature GaussianHMM with an explicit start."""
    model = hmm.GaussianHMM(
        2, covariance_type, init_params="", n_iter=n_iter, **kwargs
    )
    model.startprob_ = np.array([0.5, 0.5])
    model.transmat_ = np.full((2, 2), 0.5)
    model.means_ = np.array([[-1.0], [1.0]])
    if covariance_type == "tied":
        model.covars_ = np.ones((1, 1))
    else:
        model.covars_ = np.ones((2, 1, 1))
    return model


def _fitted_once(covariance_type):
    """
    The model after one M-step with ``covars_prior=-1e3``.

    Its covariances are finite and negative, and the fit returns.
    """
    return _gaussian(covariance_type, 1, covars_prior=-1e3).fit(X)


DOES_NOT_FACTOR = {
    "full-fit": lambda: _gaussian("full", 2, covars_prior=-1e3).fit(X),
    "tied-fit": lambda: _gaussian("tied", 2, covars_prior=-1e3).fit(X),
    "full-score": lambda: _fitted_once("full").score(X),
    "tied-score": lambda: _fitted_once("tied").score(X),
    "full-predict_proba": lambda: _fitted_once("full").predict_proba(X),
}


@pytest.mark.parametrize(
    "call", DOES_NOT_FACTOR.values(), ids=DOES_NOT_FACTOR.keys()
)
def test_a_covariance_that_does_not_factor_raises_numerical_error(call):
    """
    A covariance that cannot be factored raises ``NumericalError``.

    A negative ``covars_prior`` leaves, after one M-step, ``full`` and
    ``tied`` covariances that are finite and negative: the second E-step
    of ``fit``, and a prediction after a fit of one iteration, raise
    ``NumericalError``, a ``ValueError``, with SciPy's ``LinAlgError`` as
    its cause. Error state ``all="ignore"``.
    """
    with (
        np.errstate(all="ignore"),
        pytest.raises(
            NumericalError,
            match=r"^'covars' must be symmetric, positive-definite$",
        ) as raised,
    ):
        call()
    assert type(raised.value) is NumericalError
    assert isinstance(raised.value, ValueError)
    assert isinstance(raised.value.__cause__, linalg.LinAlgError)


def _categorical():
    """
    A two-state model over three symbols, under ``"scaling"``.

    Symbol 2 has probability zero under it.
    """
    model = hmm.CategoricalHMM(2, init_params="", implementation="scaling")
    model.startprob_ = np.array([0.5, 0.5])
    model.transmat_ = np.array([[0.7, 0.3], [0.3, 0.7]])
    model.emissionprob_ = np.array([[0.5, 0.5, 0.0], [0.4, 0.6, 0.0]])
    return model


def _set_covars(model, covars):
    model.covars_ = covars


def _fit_with_rows_not_summing_to_1():
    model = _categorical()
    model.transmat_ = np.array([[0.5, 0.4], [0.3, 0.7]])
    model.fit(np.tile([[0], [1]], (10, 1)))


ARGUMENT_ERRORS = {
    "fit-covars_prior-of-another-shape": (
        lambda: _gaussian("full", 2, covars_prior=np.ones((3, 3))).fit(X),
        "covars_prior must broadcast to shape (2, 1, 1), actual shape: (3, 3)",
    ),
    "fit-X-of-another-width": (
        lambda: _gaussian("full", 2).fit(np.zeros((5, 2))),
        "X must have n_features=1 columns, got 2",
    ),
    "score-X-of-another-width": (
        lambda: _gaussian("full", 2).score(np.zeros((5, 2))),
        "X must have n_features=1 columns, got 2",
    ),
    "covars_-assigned-not-positive-definite": (
        lambda: _set_covars(_gaussian("full", 2), -np.ones((2, 1, 1))),
        "component 0 of 'full' covars must be symmetric, positive-definite",
    ),
    "fit-lengths-that-do-not-add-up": (
        lambda: _gaussian("full", 2).fit(X, [5, 5]),
        "lengths array [5 5] doesn't sum to 20 samples",
    ),
    "scaling-score-symbol-out-of-range": (
        lambda: _categorical().score(np.array([[0], [3]])),
        "X must contain symbols, whole numbers from 0 to 2, got 3",
    ),
    "scaling-fit-transmat_-rows-not-summing-to-1": (
        _fit_with_rows_not_summing_to_1,
        "transmat_ rows must sum to 1 (got row sums of [0.9 1. ])",
    ),
}


@pytest.mark.parametrize(
    "call, message",
    ARGUMENT_ERRORS.values(),
    ids=ARGUMENT_ERRORS.keys(),
)
def test_an_argument_error_on_the_same_calls_is_a_plain_value_error(
    call, message
):
    """
    An argument or a model refused before computing raises ``ValueError``.

    Not ``NumericalError``, on the calls above: a prior of a shape the
    constructor does not document, ``X`` of another number of features or
    a symbol out of range, a covariance assigned that is not positive
    definite, ``lengths`` that do not add up to the samples, and
    transition rows that do not sum to 1, on the model whose sequences of
    an impossible symbol have probability zero.
    """
    with pytest.raises(ValueError, match=f"^{re.escape(message)}$") as raised:
        call()
    assert type(raised.value) is ValueError
