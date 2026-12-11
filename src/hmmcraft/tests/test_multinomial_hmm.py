import copy
import logging
import pickle
import re
import warnings

import numpy as np
import pytest
import scipy.stats
from numpy.testing import assert_allclose
from sklearn.base import clone

from hmmcraft import hmm

from . import assert_log_likelihood_increasing, normalized


class TestMultinomialHMM:
    n_components = 2
    n_features = 4
    n_trials = 5

    def new_hmm(self, impl):
        h = hmm.MultinomialHMM(
            n_components=self.n_components,
            n_trials=self.n_trials,
            implementation=impl,
        )
        h.startprob_ = np.array([0.6, 0.4])
        h.transmat_ = np.array([[0.8, 0.2], [0.2, 0.8]])
        h.emissionprob_ = np.array(
            [[0.5, 0.3, 0.1, 0.1], [0.1, 0.1, 0.4, 0.4]]
        )
        return h

    @pytest.mark.parametrize("implementation", ["scaling", "log"])
    def test_attributes(self, implementation):
        h = self.new_hmm(implementation)
        h.emissionprob_ = []
        with pytest.raises(
            ValueError,
            match=re.escape(
                "emissionprob_ must have shape (n_components, n_features)"
            ),
        ):
            h._check()
        h.emissionprob_ = np.zeros((self.n_components - 2, self.n_features))
        with pytest.raises(
            ValueError,
            match=re.escape(
                "emissionprob_ must have shape (n_components, n_features)"
            ),
        ):
            h._check()
        for row in (
            [np.nan, 0.5, 0.25, 0.25],
            [1.2, -0.2, 0.0, 0.0],
            [0.3, 0.3, 0.2, 0.1],
        ):
            h = self.new_hmm(implementation)
            h.emissionprob_ = np.array([row, [0.1, 0.1, 0.4, 0.4]])
            with pytest.raises(ValueError, match="emissionprob_"):
                h._check()

    def test_check_accepts_object_emissionprob(self):
        # The sum test judges the values: an object array of numbers that
        # sum to 1 passes, and the check leaves the array as it was set.
        h = self.new_hmm("log")
        h.emissionprob_ = np.array(
            [[0.1, 0.2, 0.3, 0.4], [0.4, 0.3, 0.2, 0.1]], dtype=object
        )
        h._check()
        assert h.emissionprob_.dtype == object

    @pytest.mark.parametrize("implementation", ["scaling", "log"])
    def test_score_samples(self, implementation):
        X = np.array(
            [
                [1, 1, 3, 0],
                [3, 1, 1, 0],
                [3, 0, 2, 0],
                [2, 2, 0, 1],
                [2, 2, 0, 1],
                [0, 1, 1, 3],
                [1, 0, 3, 1],
                [2, 0, 1, 2],
                [0, 2, 1, 2],
                [1, 0, 1, 3],
            ]
        )
        n_samples = X.shape[0]
        h = self.new_hmm(implementation)

        _ll, posteriors = h.score_samples(X)
        assert posteriors.shape == (n_samples, self.n_components)
        assert_allclose(posteriors.sum(axis=1), np.ones(n_samples))

    @pytest.mark.parametrize("implementation", ["scaling", "log"])
    @pytest.mark.parametrize(
        "X, match",
        [
            ([[1.5, 0.5, 3, 0], [3, 1, 1, 0]], "X must contain counts"),
            ([[-1, 2, 4, 0], [3, 1, 1, 0]], "X must contain counts"),
            ([[1, 1, 3], [3, 1, 1]], "X must have n_features=4"),
            ([[1, 1, 3, 0, 0], [3, 1, 1, 0, 0]], "X must have n_features=4"),
        ],
        ids=["fraction", "negative", "one-column-fewer", "one-column-more"],
    )
    def test_score_refuses_X_that_is_not_counts(
        self, X, match, implementation
    ):
        """
        ``score`` refuses, naming ``X``, a count that is negative or not a
        whole number (scored as impossible otherwise) and ``X`` of another
        number of columns (refused by SciPy otherwise).
        """
        h = self.new_hmm(implementation)
        with np.errstate(all="ignore"), pytest.raises(ValueError, match=match):
            h.score(np.array(X))

    @pytest.mark.parametrize("implementation", ["scaling", "log"])
    @pytest.mark.parametrize("dtype", [float, bool, object])
    def test_counts_of_any_dtype_score_as_integers(
        self, dtype, implementation
    ):
        """
        Counts held as whole floats, booleans or objects score as the same
        counts held as integers.
        """
        h = self.new_hmm(implementation)
        X = np.array([[1, 1, 0, 0], [0, 1, 1, 0], [1, 0, 0, 1]])
        assert h.score(X.astype(dtype)) == h.score(X)

    @pytest.mark.parametrize("implementation", ["scaling", "log"])
    def test_rows_off_n_trials_score_with_their_own_total(
        self, implementation
    ):
        """
        Rows whose counts do not add up to ``n_trials``, the count 0
        included, still score: each row with its own total.
        """
        h = self.new_hmm(implementation)
        X = np.array([[1, 1, 0, 0], [0, 0, 0, 7], [2, 0, 1, 0]])
        assert np.isfinite(h.score(X))

    @pytest.mark.parametrize("implementation", ["scaling", "log"])
    def test_sample(self, implementation):
        n_samples = 1000
        h = self.new_hmm(implementation)
        X, state_sequence = h.sample(n_samples)
        assert X.ndim == 2
        assert len(X) == len(state_sequence) == n_samples
        assert len(np.unique(X)) == self.n_trials + 1
        assert (X.sum(axis=1) == self.n_trials).all()
        h.n_trials = None
        with pytest.raises(ValueError, match="n_trials must be set"):
            h.sample(n_samples)

    @pytest.mark.parametrize("implementation", ["scaling", "log"])
    def test_sample_with_several_n_trials_raises_from_the_unpacking_error(
        self, implementation
    ):
        """Sampling with one trial count per sequence is refused with a
        ValueError caused by the failed unpacking of the counts."""
        h = self.new_hmm(implementation)
        h.n_trials = [1, 2, 3]
        with pytest.raises(
            ValueError,
            match=r"^For sampling, a single n_trials must be given$",
        ) as raised:
            h.sample(1000)
        assert isinstance(raised.value.__cause__, ValueError)
        assert raised.value.__context__ is raised.value.__cause__

    @pytest.mark.parametrize("implementation", ["scaling", "log"])
    def test_fit(self, implementation):
        self._check_fit(implementation, "ste")

    def _check_fit(self, implementation, params, n_iter=5):
        h = self.new_hmm(implementation)
        h.params = params

        lengths = np.array([10] * 10)
        X, _state_sequence = h.sample(lengths.sum())

        # Mess up the parameters and see if we can re-learn them.
        h.startprob_ = normalized(np.random.random(self.n_components))
        h.transmat_ = normalized(
            np.random.random((self.n_components, self.n_components)), axis=1
        )
        h.emissionprob_ = normalized(
            np.random.random((self.n_components, self.n_features)), axis=1
        )
        # Also mess up trial counts.
        h.n_trials = None
        X[::2] *= 2

        assert_log_likelihood_increasing(h, X, lengths, n_iter)

    @pytest.mark.parametrize("implementation", ["scaling", "log"])
    def test_fit_emissionprob(self, implementation):
        self._check_fit(implementation, "e")

    @pytest.mark.parametrize("implementation", ["scaling", "log"])
    def test_fit_with_init(self, implementation):
        params = "ste"
        n_iter = 5
        lengths = [10] * 10
        h = self.new_hmm(implementation)
        X, _state_sequence = h.sample(sum(lengths))

        # use init_function to initialize paramerters
        h = hmm.MultinomialHMM(
            n_components=self.n_components,
            n_trials=self.n_trials,
            params=params,
            init_params=params,
        )
        h._init(X, lengths)

        assert_log_likelihood_increasing(h, X, lengths, n_iter)

    @pytest.mark.parametrize("init_params", ["", "st"])
    def test_fit_starts_emissionprob_not_set(self, init_params):
        """
        ``fit`` starts an ``emissionprob_`` that is not set, as with ``"e"``
        in ``init_params``: the same draws from ``random_state``.
        """
        X = self.new_hmm("log").sample(20, random_state=10)[0]

        def started(init_params):
            h = hmm.MultinomialHMM(
                self.n_components,
                self.n_trials,
                n_iter=0,
                init_params=init_params,
                random_state=0,
            )
            return h.fit(X)

        h, reference = started(init_params), started("ste")
        for name in ("startprob_", "transmat_", "emissionprob_"):
            assert getattr(h, name).tobytes() == (
                getattr(reference, name).tobytes()
            )

    def test_init_keeps_emissionprob_set(self):
        """An ``emissionprob_`` set and not in ``init_params`` stays."""
        h = self.new_hmm("log")
        h.init_params = "st"
        emissionprob = h.emissionprob_
        expected = emissionprob.tobytes()
        h._init(h.sample(20, random_state=10)[0])
        assert h.emissionprob_ is emissionprob
        assert h.emissionprob_.tobytes() == expected

    def test_init_warns_emissionprob_overwritten(self, caplog):
        """
        ``"e"`` in ``init_params`` with ``emissionprob_`` set logs that it is
        overwritten, as for every other model.
        """
        h = self.new_hmm("log")
        X = h.sample(20, random_state=10)[0]
        with caplog.at_level(logging.WARNING):
            h._init(X)
        assert any(
            "'emissionprob_' attribute is set" in r.getMessage()
            for r in caplog.records
        )

    def test_construct_and_clone_log_nothing(self, caplog):
        """Building or cloning a ``MultinomialHMM`` logs nothing."""
        with caplog.at_level(logging.WARNING):
            h = hmm.MultinomialHMM(self.n_components, self.n_trials)
            clone(h)
        assert caplog.records == []

    @pytest.mark.parametrize("implementation", ["scaling", "log"])
    def test__check_and_set_multinomial_n_features_n_trials(
        self, implementation
    ):
        """
        Without ``n_trials`` the totals of ``X`` are not compared with
        those of an earlier ``X``, and ``n_trials`` stays ``None``; with
        ``n_trials`` set, a row whose counts do not add up to it raises.
        Another width, fractional and negative counts raise either way.
        """
        h = hmm.MultinomialHMM(
            n_components=2, n_trials=None, implementation=implementation
        )
        h._check_and_set_n_features(np.array([[0, 2, 3, 0], [1, 0, 2, 2]]))
        assert h.n_trials is None
        h._check_and_set_n_features(np.array([[0, 0, 1, 1], [3, 1, 1, 0]]))
        assert h.n_trials is None
        with pytest.raises(
            ValueError, match="Unexpected number of dimensions"
        ):  # wrong dimensions
            h._check_and_set_n_features(np.array([[0, 0, 2, 1, 3, 1, 1]]))
        h.n_trials = 5
        h._check_and_set_n_features(np.array([[0, 2, 3, 0], [1, 0, 2, 2]]))
        with pytest.raises(ValueError, match="add up to the number of trials"):
            h._check_and_set_n_features(np.array([[0, 0, 1, 1], [3, 1, 1, 0]]))
        with pytest.raises(
            ValueError, match="Symbol counts should be nonnegative integers"
        ):  # non-integral
            h._check_and_set_n_features(
                np.array([[0.0, 2.0, 0.0, 3.0], [0.0, 2.5, 2.5, 0.0]])
            )
        with pytest.raises(
            ValueError, match="Symbol counts should be nonnegative integers"
        ):  # negative integers
            h._check_and_set_n_features(
                np.array([[0, -2, 1, 6], [5, 6, -6, 0]])
            )

    @pytest.mark.parametrize("implementation", ["scaling", "log"])
    def test_compare_with_categorical_hmm(self, implementation):
        n_components = 2  # ['Rainy', 'Sunny']
        n_trials = 1
        startprob = np.array([0.6, 0.4])
        transmat = np.array([[0.7, 0.3], [0.4, 0.6]])
        # The symbols are walk, shop and clean.
        emissionprob = np.array([[0.1, 0.4, 0.5], [0.6, 0.3, 0.1]])
        h1 = hmm.MultinomialHMM(
            n_components=n_components,
            n_trials=n_trials,
            implementation=implementation,
        )
        h2 = hmm.CategoricalHMM(
            n_components=n_components, implementation=implementation
        )

        h1.startprob_ = startprob
        h2.startprob_ = startprob

        h1.transmat_ = transmat
        h2.transmat_ = transmat

        h1.emissionprob_ = emissionprob
        h2.emissionprob_ = emissionprob

        X1 = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1]])
        X2 = [[0], [1], [2]]  # different input format for CategoricalHMM
        log_prob1, state_sequence1 = h1.decode(X1, algorithm="viterbi")
        log_prob2, state_sequence2 = h2.decode(X2, algorithm="viterbi")
        assert round(np.exp(log_prob1), 5) == 0.01344
        assert round(np.exp(log_prob2), 5) == 0.01344

        assert_allclose(state_sequence1, [1, 0, 0])
        assert_allclose(state_sequence2, [1, 0, 0])

        posteriors1 = h1.predict_proba(X1)
        assert_allclose(
            posteriors1,
            [
                [0.23170303, 0.76829697],
                [0.62406281, 0.37593719],
                [0.86397706, 0.13602294],
            ],
            rtol=0,
            atol=1e-6,
        )

        posteriors2 = h2.predict_proba(X2)
        assert_allclose(
            posteriors2,
            [
                [0.23170303, 0.76829697],
                [0.62406281, 0.37593719],
                [0.86397706, 0.13602294],
            ],
            rtol=0,
            atol=1e-6,
        )


def _counts_four_then_three_symbols():
    """50 rows of counts over four symbols, then 50 over three: 5 each."""
    rs = np.random.RandomState(0)
    wrong = rs.multinomial(5, [0.25] * 4, size=50)
    right = rs.multinomial(5, [0.2, 0.3, 0.5], size=50)
    return wrong, right


EMISSIONPROB = [[0.1, 0.4, 0.5], [0.6, 0.3, 0.1]]


def _without_n_trials(emissionprob):
    """A model without ``n_trials`` that keeps *emissionprob*."""
    model = hmm.MultinomialHMM(
        2, n_trials=None, init_params="st", random_state=0
    )
    model.emissionprob_ = np.array(emissionprob)
    return model


def _by_hand(model):
    """A model with ``n_trials=5`` and the parameters of *model*."""
    h = hmm.MultinomialHMM(2, n_trials=5)
    h.startprob_ = model.startprob_
    h.transmat_ = model.transmat_
    h.emissionprob_ = model.emissionprob_
    return h


def _refused_on_a_row(right):
    """
    A model without ``n_trials`` whose ``fit`` on *right* was refused on
    an ``emissionprob_`` row that does not sum to 1, then repaired.
    """
    model = _without_n_trials([[0.1, 0.4, 0.6], [0.6, 0.3, 0.1]])
    with pytest.raises(ValueError, match="emissionprob_"):
        model.fit(right)
    assert model.n_trials is None
    assert model.n_features == 3
    model.emissionprob_ = np.array(EMISSIONPROB)
    return model


def _refused_in_the_first_estep():
    """
    A model without ``n_trials`` whose ``fit`` on rows of 5 trials was
    refused in its first E-step on an unknown ``implementation``, then
    completed by hand; with those rows.
    """
    X = np.array([[1, 2, 2], [0, 5, 0], [3, 0, 2]])
    model = hmm.MultinomialHMM(
        2, n_trials=None, implementation="unknown", random_state=0
    )
    with pytest.raises(
        ValueError,
        match=r"^implementation must be 'log' or 'scaling', got 'unknown'$",
    ):
        model.fit(X)
    model.startprob_ = np.array([0.6, 0.4])
    model.transmat_ = np.array([[0.8, 0.2], [0.2, 0.8]])
    model.emissionprob_ = np.array(EMISSIONPROB)
    model.implementation = "log"
    return model, X


def _refused_by_missing_estimates():
    """
    A model without ``n_trials`` whose ``fit`` was refused by a
    ``_set_missing_estimates`` that raises; with the rows it was given.
    """
    _, right = _counts_four_then_three_symbols()
    model = _without_n_trials(EMISSIONPROB)

    class RaisingMissingEstimates(hmm.MultinomialHMM):
        def _set_missing_estimates(self, mstep_runs):
            """Raise before the first iteration."""
            raise ValueError("no estimates")

    model.__class__ = RaisingMissingEstimates
    with pytest.raises(ValueError, match=r"^no estimates$"):
        model.fit(right)
    model.__class__ = hmm.MultinomialHMM
    return model, right


def _refused_at_the_start():
    """``_refused_on_a_row`` with the rows it was given."""
    _, right = _counts_four_then_three_symbols()
    return _refused_on_a_row(right), right


@pytest.mark.parametrize(
    "refused",
    [
        _refused_at_the_start,
        _refused_by_missing_estimates,
        _refused_in_the_first_estep,
    ],
    ids=["start", "missing-estimates", "first-estep"],
)
def test_a_refused_fit_leaves_no_row_totals(refused):
    """
    A ``fit`` refused before its first M-step, of a model built with
    ``n_trials=None`` that held no row totals, leaves none: ``score`` and
    ``sample`` raise that ``n_trials`` must be set, as on a new model.
    With ``n_trials`` set to the 5 trials of the rows, ``score`` and
    ``sample`` equal those of a model built by hand with the same
    parameters.
    """
    model, X = refused()
    assert model.n_trials is None
    with pytest.raises(ValueError, match=r"^n_trials must be set$"):
        model.score(X)
    with pytest.raises(ValueError, match=r"^n_trials must be set$"):
        model.sample(10, random_state=0)
    model.n_trials = 5
    assert model.score(X) == _by_hand(model).score(X)
    X_drawn, states = model.sample(10, random_state=0)
    X_hand, states_hand = _by_hand(model).sample(10, random_state=0)
    assert X_drawn.tobytes() == X_hand.tobytes()
    assert X_drawn.dtype == X_hand.dtype
    assert states.tobytes() == states_hand.tobytes()


def test_score_after_a_width_refusal_and_a_wider_emissionprob():
    """
    After a ``fit`` refused on ``X`` of another width, an ``emissionprob_``
    of that width set by hand is accepted: ``score`` asks for ``n_trials``,
    and with it set scores ``X`` as a model built by hand.
    """
    wrong, _ = _counts_four_then_three_symbols()
    model = _without_n_trials(EMISSIONPROB)
    with pytest.raises(
        ValueError,
        match=re.escape(
            "emissionprob_ must have shape (n_components, n_features)"
        ),
    ):
        model.fit(wrong)
    model.emissionprob_ = np.array(
        [[0.1, 0.4, 0.3, 0.2], [0.6, 0.2, 0.1, 0.1]]
    )
    with pytest.raises(ValueError, match=r"^n_trials must be set$"):
        model.score(wrong)
    model.n_trials = 5
    assert model.score(wrong) == _by_hand(model).score(wrong)


def _fitted_state(model):
    """Every fitted array of *model* as bytes, and its monitor's history."""
    arrays = {
        k: (np.asarray(v).dtype.str, np.shape(v), np.asarray(v).tobytes())
        for k, v in vars(model).items()
        if k.endswith("_") and k != "monitor_"
    }
    return arrays, np.array(model.monitor_.history).tobytes()


def _five_and_four_trials():
    """
    50 rows of counts over three symbols in 5 trials, 50 in 4, and 50 over
    four symbols in 5.
    """
    rs = np.random.RandomState(0)
    five = rs.multinomial(5, [0.2, 0.3, 0.5], size=50)
    four = rs.multinomial(4, [0.2, 0.3, 0.5], size=50)
    return five, four, rs.multinomial(5, [0.25] * 4, size=50)


def _seeded(**kwargs):
    """A two-state model without ``n_trials``, seed 0, five iterations."""
    return hmm.MultinomialHMM(
        n_components=2, n_iter=5, random_state=0, **kwargs
    )


def test_fit_without_n_trials_leaves_it_none():
    """
    ``fit`` of a model built without ``n_trials`` leaves it ``None``, in
    ``get_params()`` too, and ``sample`` draws as many trials per row as
    the rows of ``X`` hold.
    """
    counts = np.random.RandomState(10).multinomial(
        5, [0.2, 0.3, 0.5], size=100
    )
    model = _seeded().fit(counts)
    assert model.n_trials is None
    assert model.get_params()["n_trials"] is None
    X, _ = model.sample(10, random_state=0)
    assert (X.sum(axis=1) == 5).all()


def test_refit_on_other_totals_fits_as_a_new_model():
    """
    A model fitted on rows of 5 trials and then on rows of 4 holds, byte
    for byte, a new model's fit on the rows of 4, and samples 4 trials.
    """
    five, four, _ = _five_and_four_trials()
    model = _seeded().fit(five).fit(four)
    new = _seeded().fit(four)
    assert _fitted_state(model) == _fitted_state(new)
    assert model.score(four) == new.score(four)
    X, _ = model.sample(10, random_state=0)
    assert (X.sum(axis=1) == 4).all()


def test_a_clone_fits_another_number_of_rows():
    """
    A ``clone`` of a model fitted on 100 rows fits 50 of them as a new
    model does, byte for byte.
    """
    counts = np.random.RandomState(10).multinomial(
        5, [0.2, 0.3, 0.5], size=100
    )
    model = _seeded().fit(counts)
    cloned = clone(model)
    assert isinstance(cloned, hmm.MultinomialHMM)
    cloned.fit(counts[:50])
    assert _fitted_state(cloned) == _fitted_state(_seeded().fit(counts[:50]))


def test_fit_after_a_refused_fit_reads_the_totals_of_its_own_X():
    """
    After a ``fit`` refused on rows of four symbols in 5 trials, a ``fit``
    on rows of three symbols in 4 trials fits as a new model does, byte for
    byte, and ``sample`` draws 4 trials.
    """
    _, four, wide = _five_and_four_trials()

    def model():
        h = hmm.MultinomialHMM(
            n_components=2, init_params="st", random_state=0
        )
        h.emissionprob_ = np.array(EMISSIONPROB)
        return h

    h = model()
    with pytest.raises(ValueError, match="emissionprob_ must have shape"):
        h.fit(wide)
    h.fit(four)
    assert _fitted_state(h) == _fitted_state(model().fit(four))
    X, _ = h.sample(10, random_state=0)
    assert (X.sum(axis=1) == 4).all()


@pytest.mark.parametrize(
    "name, refused, match",
    [
        (
            "emissionprob_",
            np.array([[0.1, 0.4, 0.6], [0.6, 0.3, 0.1]]),
            "emissionprob_",
        ),
        ("implementation", "unknown", "^implementation must be"),
    ],
    ids=["start", "first-estep"],
)
def test_a_refused_fit_puts_back_the_totals_of_the_last_fit(
    name, refused, match
):
    """
    A ``fit`` on rows of 4 trials refused before its first M-step, at the
    start on an ``emissionprob_`` row or in the first E-step on an unknown
    ``implementation``, leaves the totals of the last ``fit``, on rows of
    5: with the value repaired, ``sample`` draws 5 trials.
    """
    five, four, _ = _five_and_four_trials()
    model = _without_n_trials(EMISSIONPROB)
    model.fit(five)
    fitted = getattr(model, name)
    setattr(model, name, refused)
    with pytest.raises(ValueError, match=match):
        model.fit(four)
    setattr(model, name, fitted)
    X, _ = model.sample(10, random_state=0)
    assert (X.sum(axis=1) == 5).all()


class _RaisingSecondEStep(hmm.MultinomialHMM):
    def _do_estep(self, X, lengths):
        """Raise on the second call, after the first M-step."""
        vars(self)["calls"].append(None)
        if len(vars(self)["calls"]) == 2:
            raise ValueError("raised")
        return super()._do_estep(X, lengths)


class _RaisingFirstMStep(hmm.MultinomialHMM):
    def _do_mstep(self, stats):
        """Raise on the first call, inside the first M-step."""
        vars(self)["calls"].append(None)
        raise ValueError("raised")


@pytest.mark.parametrize(
    "raising, calls",
    [(_RaisingSecondEStep, 2), (_RaisingFirstMStep, 1)],
    ids=["second-estep", "first-mstep"],
)
def test_a_fit_raising_in_or_after_its_first_mstep_keeps_the_totals_of_its_X(
    raising, calls
):
    """
    A ``fit`` without ``n_trials`` on rows of 4 trials that raises in its
    first M-step or after it keeps the totals of its ``X``: ``n_trials``
    stays ``None`` and ``sample`` draws 4 trials.
    """
    _, four, _ = _five_and_four_trials()
    model = _seeded()
    vars(model)["calls"] = []
    model.__class__ = raising
    with pytest.raises(ValueError, match=r"^raised$"):
        model.fit(four)
    model.__class__ = hmm.MultinomialHMM
    assert len(vars(model).pop("calls")) == calls
    assert model.n_trials is None
    X, _ = model.sample(10, random_state=0)
    assert (X.sum(axis=1) == 4).all()


def test_n_trials_given_drops_the_totals_an_earlier_fit_kept():
    """
    A ``fit`` with ``n_trials`` set drops the totals an earlier ``fit``
    without it kept: set back to ``None``, ``score`` raises that
    ``n_trials`` must be set, as for a model never fitted.
    """
    five, _, _ = _five_and_four_trials()
    model = _seeded().fit(five)
    model.n_trials = 5
    model.fit(five)
    model.n_trials = None
    with pytest.raises(ValueError, match=r"^n_trials must be set$"):
        model.score(five)


def test_a_state_holding_the_totals_in_n_trials_loads_and_refits_as_before():
    """
    A fitted model pickled with the row totals in ``n_trials`` and a
    generator in ``random_state``, as earlier versions stored them, loads
    with both: it samples those totals, refits on rows with the same totals
    as a model given that array and a copy of that generator does, and
    refuses rows with other totals.
    """
    five, four, _ = _five_and_four_trials()
    fitted = _seeded().fit(five)
    state = pickle.loads(pickle.dumps(fitted)).__getstate__()
    state.pop("_n_trials_from_X", None)
    state["n_trials"] = five.sum(axis=1)
    generator = np.random.RandomState(7)
    generator.rand(3)
    state["random_state"] = copy.deepcopy(generator)
    loaded = hmm.MultinomialHMM.__new__(hmm.MultinomialHMM)
    loaded.__setstate__(state)
    assert loaded.n_trials is not None
    assert loaded.n_trials.tobytes() == five.sum(axis=1).tobytes()
    X, _ = loaded.sample(10, random_state=0)
    assert (X.sum(axis=1) == 5).all()
    loaded.fit(five)
    given = hmm.MultinomialHMM(
        n_components=2,
        n_trials=five.sum(axis=1),
        n_iter=5,
        random_state=generator,
    ).fit(five)
    assert _fitted_state(loaded) == _fitted_state(given)
    with pytest.raises(ValueError, match="add up to the number of trials"):
        loaded.fit(four)


def _off_1_by_1e_9(implementation, set_by_hand):
    """A model one of whose ``emissionprob_`` rows sums to 1 + 1e-9, or,
    *set_by_hand*, its twin whose row ends in 1 minus its other entries;
    and the ``emissionprob_`` array set."""
    model = hmm.MultinomialHMM(
        n_components=2,
        n_trials=3,
        implementation=implementation,
        init_params="",
        n_iter=3,
    )
    model.startprob_ = np.array([0.6, 0.4])
    model.transmat_ = np.array([[0.7, 0.3], [0.4, 0.6]])
    emissionprob = np.array([[1 / 3 + 1e-9, 1 / 3, 1 / 3], [0.2, 0.5, 0.3]])
    if set_by_hand:
        emissionprob[0, -1] = 1.0 - emissionprob[0, :-1].sum()
    model.emissionprob_ = emissionprob
    return model, emissionprob


@pytest.mark.parametrize("implementation", ["scaling", "log"])
def test_a_row_off_1_scores_as_with_its_last_entry_set_by_hand(
    implementation,
):
    """
    An ``emissionprob_`` row whose sum is within the check's tolerance of 1
    but further from it than scipy.stats.multinomial's is scored, decoded,
    sampled and fitted as the row whose last entry is 1 minus the others,
    the row older scipy computes itself; ``emissionprob_`` keeps its values.
    """
    X = np.array([[1, 1, 1], [0, 3, 0], [2, 0, 1]])
    row = np.array([1 / 3 + 1e-9, 1 / 3, 1 / 3])
    row_by_hand = row.copy()
    row_by_hand[-1] = 1.0 - row[:-1].sum()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        given = np.asarray(scipy.stats.multinomial.logpmf(X, 3, row))
    by_hand = np.asarray(scipy.stats.multinomial.logpmf(X, 3, row_by_hand))
    # Newer scipy refuses the row; older scipy computes the row by hand, and
    # scipy 1.17 does so and warns that newer scipy refuses it.
    assert np.isfinite(by_hand).all()
    assert np.isnan(given).all() or given.tobytes() == by_hand.tobytes()
    assert all(w.category is FutureWarning for w in caught)
    assert not (caught and np.isnan(given).any())

    model, emissionprob = _off_1_by_1e_9(implementation, set_by_hand=False)
    twin, _ = _off_1_by_1e_9(implementation, set_by_hand=True)
    emissionprob_bytes = emissionprob.tobytes()
    score = model.score(X)
    assert np.isfinite(score)
    assert np.float64(score).tobytes() == np.float64(twin.score(X)).tobytes()
    assert model.predict(X).tolist() == [0, 0, 0]
    assert model.predict(X).tobytes() == twin.predict(X).tobytes()
    sample, states = model.sample(3, random_state=0)
    sample_twin, states_twin = twin.sample(3, random_state=0)
    assert sample.tobytes() == sample_twin.tobytes()
    assert states.tobytes() == states_twin.tobytes()
    assert model.emissionprob_ is emissionprob
    assert emissionprob.tobytes() == emissionprob_bytes

    model.fit(X)
    twin.fit(X)
    for name in ("startprob_", "transmat_", "emissionprob_"):
        assert getattr(model, name).tobytes() == getattr(twin, name).tobytes()
    history = np.array(model.monitor_.history)
    assert history.tobytes() == np.array(twin.monitor_.history).tobytes()
