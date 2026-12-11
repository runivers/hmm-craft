"""
The count of the covariances the density factored only after ``1e-7`` was
added to their diagonal: ``n_covars_regularized_`` after ``fit`` and the
records of ``fit`` and of the predictions.

The singular covariance is a matrix of zeros, which every LAPACK treats
alike: the plain factorization stops at the zero pivot and the matrix with
``1e-7`` added factors exactly. It is assigned past the setter, which would
refuse it; ``params="st"`` leaves the covariances as assigned, so the count
is the number of E-steps times the number of zero matrices.
"""

import numpy as np
import pytest
from scipy import linalg

from hmmcraft import hmm, stats, vhmm
from hmmcraft.exceptions import NumericalError

from .test_gaussian_hmm_min_covar import _duplicated_features

# numpy's default error state; this test package sets every report to "warn".
DEFAULT_STATE = {
    "divide": "warn",
    "over": "warn",
    "under": "ignore",
    "invalid": "warn",
}
ERROR_STATES = [DEFAULT_STATE, {"all": "ignore"}]
ERROR_STATE_IDS = ["default", "all=ignore"]
LENGTHS = [20, 40]
N_ITER = 4
NOT_POSITIVE_DEFINITE = [[1.0, 2.0], [2.0, 1.0]]


def _fit_text(n):
    return (
        f"fit: {n} times a covariance matrix could not be factored and was "
        "used with 1e-07 added to its diagonal (once per matrix and "
        "E-step); see n_covars_regularized_."
    )


def _prediction_text(n):
    return (
        f"{n} of the model's covariance matrices could not be factored and "
        "were used with 1e-07 added to their diagonal."
    )


def _data():
    """Seeded samples of two features around (0, 0) and (3, 3)."""
    rs = np.random.RandomState(0)
    return rs.normal(size=(sum(LENGTHS), 2)) + 3 * rs.randint(
        0, 2, (sum(LENGTHS), 1)
    )


def _records(caplog):
    """The records of ``hmmcraft.base`` about a covariance factored with
    ``1e-7`` added, as (level, message)."""
    return [
        (r.levelname, r.getMessage())
        for r in caplog.records
        if r.name == "hmmcraft.base" and "could not be factored" in r.message
    ]


GOOD_COVARS = {
    "spherical": [1.0, 0.5],
    "diag": [[1.0, 1.0], [0.5, 0.5]],
    "full": [[[1.0, 0.3], [0.3, 1.0]], [[0.5, 0.0], [0.0, 0.5]]],
    "tied": [[1.0, 0.3], [0.3, 1.0]],
}


def _gaussian(covariance_type, zero_states=(1,), cls=hmm.GaussianHMM):
    """A two-state model with a fixed start whose covariances of
    ``zero_states`` (tied: the covariance, if any is named) are zeros."""
    model = cls(
        2,
        covariance_type,
        n_iter=N_ITER,
        tol=-np.inf,
        init_params="",
        params="st",
        random_state=0,
    )
    model.startprob_ = [0.6, 0.4]
    model.transmat_ = [[0.7, 0.3], [0.4, 0.6]]
    model.means_ = [[0.0, 0.0], [3.0, 3.0]]
    model.covars_ = GOOD_COVARS[covariance_type]
    covars = model._covars_.copy()
    for state in zero_states:
        if covariance_type == "tied":
            covars[...] = 0.0
        else:
            covars[state] = 0.0
    model._covars_ = covars
    return model


def _mixture(covariance_type, zeros):
    """A two-state GMMHMM of two components with a fixed start; each
    ``(state, component)`` of ``zeros`` (tied: each state) has a covariance
    of zeros."""
    model = hmm.GMMHMM(
        2,
        n_mix=2,
        covariance_type=covariance_type,
        n_iter=N_ITER,
        tol=-np.inf,
        init_params="",
        params="st",
        random_state=0,
    )
    model.startprob_ = [0.6, 0.4]
    model.transmat_ = [[0.7, 0.3], [0.4, 0.6]]
    model.weights_ = [[0.4, 0.6], [0.5, 0.5]]
    model.means_ = [[[0.0, 0.0], [1.0, -1.0]], [[3.0, 3.0], [4.0, 2.0]]]
    model.n_features = 2
    covars = np.array([[[1.0, 0.5], [0.5, 1.0]], [[2.0, 0.0], [0.0, 1.0]]])
    if covariance_type == "full":
        covars = np.stack([covars, covars[::-1]])
        for state, component in zeros:
            covars[state, component] = 0.0
    else:
        for state in zeros:
            covars[state] = 0.0
    model.covars_ = covars
    return model


def _fit(model, caplog, state=DEFAULT_STATE, lengths=LENGTHS):
    with (
        caplog.at_level("WARNING", logger="hmmcraft.base"),
        np.errstate(**state),
    ):
        model.fit(_data(), lengths)
    return _records(caplog)


@pytest.mark.parametrize("state", ERROR_STATES, ids=ERROR_STATE_IDS)
@pytest.mark.parametrize(
    "covariance_type, zero_states, per_e_step",
    [
        ("full", (1,), 1),
        ("full", (0, 1), 2),
        ("tied", (0,), 1),
    ],
    ids=["full-one-state", "full-two-states", "tied"],
)
def test_gaussian_fit_counts_each_regularized_matrix_once_per_e_step(
    caplog, covariance_type, zero_states, per_e_step, state
):
    """
    ``n_covars_regularized_`` is a Python int: the number of E-steps times
    the number of covariance matrices factored with ``1e-7`` added (a tied
    model's one matrix once, though every state reads it), and the fit
    logs it once, in numpy's default error state and in ``all="ignore"``.
    """
    model = _gaussian(covariance_type, zero_states)
    records = _fit(model, caplog, state)
    n = model.n_covars_regularized_
    assert type(n) is int
    assert model.monitor_.iter == N_ITER
    assert n == per_e_step * N_ITER
    assert records == [("WARNING", _fit_text(n))]


@pytest.mark.parametrize("covariance_type", sorted(GOOD_COVARS))
def test_a_fit_that_factors_every_covariance_counts_zero(
    caplog, covariance_type
):
    """A fit whose covariances all factor, and every spherical or diagonal
    fit, whose density factors nothing, gives 0 and logs nothing."""
    model = _gaussian(covariance_type, zero_states=())
    assert _fit(model, caplog) == []
    assert model.n_covars_regularized_ == 0
    assert type(model.n_covars_regularized_) is int


@pytest.mark.parametrize(
    "covariance_type, zeros, per_e_step",
    [
        ("full", [(0, 1)], 1),
        ("full", [(1, 0), (1, 1)], 2),
        ("full", [(0, 1), (1, 1)], 2),
        ("tied", [1], 1),
    ],
    ids=[
        "full-one-component",
        "full-two-components-of-a-state",
        "full-one-component-in-two-states",
        "tied-one-state",
    ],
)
def test_mixture_fit_counts_each_regularized_matrix_once_per_e_step(
    caplog, covariance_type, zeros, per_e_step
):
    """
    A GMMHMM counts each matrix of each state: a full model one per state
    and component, so the same component in two states counts twice; a
    tied model one per state.
    """
    model = _mixture(covariance_type, zeros)
    records = _fit(model, caplog)
    assert model.monitor_.iter == N_ITER
    assert model.n_covars_regularized_ == per_e_step * N_ITER
    assert records == [("WARNING", _fit_text(per_e_step * N_ITER))]


class _Recount(hmm.GaussianHMM):
    """Counts, at each M-step's entry, the covariance matrices whose plain
    Cholesky factorization fails: the E-step before it read them."""

    def fit(self, X, lengths=None):
        self.unfactored = 0
        return super().fit(X, lengths)

    def _do_mstep(self, stats):
        covars = self._covars_
        for cv in covars if self.covariance_type == "full" else [covars]:
            try:
                linalg.cholesky(cv, lower=True)
            except linalg.LinAlgError:
                self.unfactored += 1
        super()._do_mstep(stats)


@pytest.mark.parametrize("covariance_type", ["full", "tied"])
def test_the_count_equals_a_recount_at_each_m_step(caplog, covariance_type):
    """
    With the covariances updated from data whose second feature copies the
    first, the count equals the matrices whose plain factorization fails,
    counted at the entry of each M-step from the covariances its E-step
    read.
    """
    X, lengths = _duplicated_features()
    model = _Recount(2, covariance_type, n_iter=10, random_state=0)
    with caplog.at_level("WARNING", logger="hmmcraft.base"):
        model.fit(X, lengths)
    assert model.n_covars_regularized_ == model.unfactored
    n = model.unfactored
    assert _records(caplog) == ([("WARNING", _fit_text(n))] if n else [])


def test_a_refit_replaces_the_count(caplog):
    """A second fit writes its own count."""
    model = _gaussian("full")
    _fit(model, caplog)
    assert model.n_covars_regularized_ == N_ITER
    model.covars_ = GOOD_COVARS["full"]
    _fit(model, caplog)
    assert model.n_covars_regularized_ == 0


def test_a_fit_refused_after_its_arguments_leaves_no_count(caplog):
    """A fit refused once it has accepted ``X`` (here by the model, for its
    number of features) removes an earlier fit's count."""
    model = _gaussian("full")
    _fit(model, caplog)
    assert model.n_covars_regularized_ == N_ITER
    with pytest.raises(ValueError, match="got 3 but expected 2"):
        model.fit(np.zeros((5, 3)))
    assert "n_covars_regularized_" not in vars(model)


def test_a_fit_that_raises_leaves_no_count_and_logs_none(caplog):
    """A covariance no retry factors makes the fit raise; it removes an
    earlier count and logs no fit record."""
    model = _gaussian("full", zero_states=())
    _fit(model, caplog)
    assert model.n_covars_regularized_ == 0
    model._covars_ = model._covars_.copy()
    model._covars_[1] = NOT_POSITIVE_DEFINITE
    with pytest.raises(NumericalError):
        _fit(model, caplog)
    assert "n_covars_regularized_" not in vars(model)
    assert _records(caplog) == []


def test_models_without_the_count_set_none():
    """The variational Gaussian and the Poisson models set no count."""
    variational = vhmm.VariationalGaussianHMM(
        2, "full", n_iter=3, random_state=0
    )
    variational.fit(_data(), LENGTHS)
    counts = np.random.RandomState(0).poisson(3, (30, 2))
    poisson = hmm.PoissonHMM(2, n_iter=3, random_state=0).fit(counts)
    assert "n_covars_regularized_" not in vars(variational)
    assert "n_covars_regularized_" not in vars(poisson)


PREDICTIONS = {
    "score": lambda m, X, lengths: m.score(X, lengths),
    "score_samples": lambda m, X, lengths: m.score_samples(X, lengths),
    "predict_proba": lambda m, X, lengths: m.predict_proba(X, lengths),
    "predict_proba-filtered": lambda m, X, lengths: m.predict_proba(
        X, lengths, filtered=True
    ),
    "decode-viterbi": lambda m, X, lengths: m.decode(X, lengths, "viterbi"),
    "decode-map": lambda m, X, lengths: m.decode(X, lengths, "map"),
    "predict": lambda m, X, lengths: m.predict(X, lengths),
    "aic": lambda m, X, lengths: m.aic(X, lengths),
    "bic": lambda m, X, lengths: m.bic(X, lengths),
}


def _predict(model, name, caplog, lengths=LENGTHS):
    with caplog.at_level("WARNING", logger="hmmcraft.base"):
        PREDICTIONS[name](model, _data(), lengths)
    return _records(caplog)


@pytest.mark.parametrize("lengths", [None, LENGTHS], ids=["one", "two"])
@pytest.mark.parametrize(
    "zero_states", [(), (1,), (0, 1)], ids=["none", "one", "two"]
)
@pytest.mark.parametrize("name", list(PREDICTIONS))
def test_a_prediction_logs_once_and_writes_nothing(
    caplog, name, zero_states, lengths
):
    """
    Each prediction that factored covariances with ``1e-7`` added logs one
    record naming how many, whatever the number of sequences and the
    predictions it calls; one that factored none logs nothing. No
    attribute is set, replaced or removed on the model.
    """
    model = _gaussian("full", zero_states)
    before = dict(vars(model))
    records = _predict(model, name, caplog, lengths)
    n = len(zero_states)
    assert records == ([("WARNING", _prediction_text(n))] if n else [])
    after = vars(model)
    assert after.keys() == before.keys()
    assert all(after[key] is value for key, value in before.items())


@pytest.mark.parametrize("name", list(PREDICTIONS))
def test_a_prediction_whose_retry_fails_raises_and_logs_nothing(caplog, name):
    """A covariance no retry factors raises, logs nothing and leaves no
    collector behind: the next prediction logs its own record."""
    model = _gaussian("full")
    model._covars_[0] = NOT_POSITIVE_DEFINITE
    with pytest.raises(NumericalError):
        _predict(model, name, caplog)
    assert _records(caplog) == []
    assert stats._REGULARIZED.get() is None
    records = _predict(_gaussian("full"), name, caplog)
    assert records == [("WARNING", _prediction_text(1))]


def test_a_variational_prediction_logs_too(caplog):
    """A VariationalGaussianHMM sets no count, but its predictions read the
    same density and log as the others."""
    model = vhmm.VariationalGaussianHMM(2, "full", n_iter=2, random_state=0)
    model.fit(_data(), LENGTHS)
    model._covars_ = model._covars_.copy()
    model._covars_[1] = 0.0
    assert _predict(model, "score", caplog) == [
        ("WARNING", _prediction_text(1))
    ]


class _ScoresInMStep(hmm.GaussianHMM):
    def _do_mstep(self, stats):
        self.score(_data(), LENGTHS)
        super()._do_mstep(stats)


class _ScoresInEStep(hmm.GaussianHMM):
    other: hmm.GaussianHMM

    def _estep_begin(self):
        super()._estep_begin()
        self.other.score(_data(), LENGTHS)


def test_a_prediction_inside_fit_logs_its_own_record(caplog):
    """
    A prediction called from a subclass's M-step, or from its E-step on
    another model, logs its own record at each call; the fit's count is
    its own covariances' alone.
    """
    in_mstep = _gaussian("full", cls=_ScoresInMStep)
    records = _fit(in_mstep, caplog)
    assert in_mstep.n_covars_regularized_ == N_ITER
    assert records == [("WARNING", _prediction_text(1))] * N_ITER + [
        ("WARNING", _fit_text(N_ITER))
    ]
    caplog.clear()
    in_estep = _gaussian("full", cls=_ScoresInEStep)
    assert isinstance(in_estep, _ScoresInEStep)
    in_estep.other = _gaussian("full", zero_states=(0, 1))
    records = _fit(in_estep, caplog)
    assert in_estep.n_covars_regularized_ == N_ITER
    assert records == [("WARNING", _prediction_text(2))] * N_ITER + [
        ("WARNING", _fit_text(N_ITER))
    ]
