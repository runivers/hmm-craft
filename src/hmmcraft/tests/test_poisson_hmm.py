import re
from fractions import Fraction
from typing import cast

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from scipy import special
from scipy.stats import poisson
from sklearn.utils import check_random_state

from hmmcraft import hmm

from . import assert_log_likelihood_increasing, normalized


class TestPoissonHMM:
    n_components = 2
    n_features = 3

    def new_hmm(self, impl):
        h = hmm.PoissonHMM(
            self.n_components, implementation=impl, random_state=0
        )
        h.startprob_ = np.array([0.6, 0.4])
        h.transmat_ = np.array([[0.7, 0.3], [0.4, 0.6]])
        h.lambdas_ = np.array([[3.1, 1.4, 4.5], [1.6, 5.3, 0.1]])
        return h

    @pytest.mark.parametrize("implementation", ["scaling", "log"])
    def test_attributes(self, implementation):
        h = self.new_hmm(implementation)
        h.lambdas_ = []
        with pytest.raises(
            ValueError,
            match=re.escape(
                "lambdas_ must have shape (n_components, n_features)"
            ),
        ):
            h._check()
        h.lambdas_ = np.zeros((self.n_components - 2, self.n_features))
        with pytest.raises(
            ValueError,
            match=re.escape(
                "lambdas_ must have shape (n_components, n_features)"
            ),
        ):
            h._check()
        for value in (np.nan, np.inf, -1.4):
            h = self.new_hmm(implementation)
            h.lambdas_ = np.array([[3.1, value, 4.5], [1.6, 5.3, 0.1]])
            with pytest.raises(ValueError, match="lambdas_"):
                h._check()

    @pytest.mark.parametrize("implementation", ["scaling", "log"])
    def test_zero_lambdas_score(self, implementation):
        """
        A rate of exactly 0 is valid: the score equals a forward pass over
        the Poisson log-probabilities, where a count above 0 is impossible.
        """
        h = self.new_hmm(implementation)
        h.lambdas_ = np.array([[3.1, 0.0, 4.5], [1.6, 5.3, 0.0]])
        X = np.array([[2, 0, 5], [4, 0, 3], [1, 6, 0], [3, 4, 0]])
        log_frameprob = poisson.logpmf(X[:, None, :], h.lambdas_[None]).sum(
            axis=-1
        )
        log_alpha = np.log(h.startprob_) + log_frameprob[0]
        for t in range(1, len(X)):
            log_alpha = log_frameprob[t] + special.logsumexp(
                log_alpha[:, None] + np.log(h.transmat_), axis=0
            )
        expected = cast(float, special.logsumexp(log_alpha))
        assert_allclose(h.score(X), expected, rtol=1e-12)

    def _counts(self):
        """200 counts sampled from the model of ``new_hmm``."""
        return self.new_hmm("log").sample(200, random_state=0)[0]

    @pytest.mark.parametrize("implementation", ["scaling", "log"])
    @pytest.mark.parametrize(
        "transform",
        [
            lambda counts: counts / 2,
            lambda counts: counts - 1,
        ],
        ids=["halved", "minus-one"],
    )
    def test_fit_refuses_X_that_is_not_counts(self, transform, implementation):
        """
        ``fit`` refuses counts that are not whole numbers or are negative,
        naming ``X``, instead of fitting every rate to NaN.
        """
        h = hmm.PoissonHMM(
            self.n_components,
            n_iter=5,
            random_state=0,
            implementation=implementation,
        )
        with (
            np.errstate(all="ignore"),
            pytest.raises(ValueError, match="X must contain counts"),
        ):
            h.fit(transform(self._counts()))

    @pytest.mark.parametrize("implementation", ["scaling", "log"])
    @pytest.mark.parametrize(
        "X, match",
        [
            ([[2, 1.5, 3], [1, 0, 4]], "X must contain counts"),
            ([[2, -1, 3], [1, 0, 4]], "X must contain counts"),
            ([[2], [1]], "X must have n_features=3"),
        ],
        ids=["fraction", "negative", "one-column"],
    )
    def test_score_refuses_X_that_is_not_counts(
        self, X, match, implementation
    ):
        """
        ``score`` refuses, naming ``X``, a count that is negative or not a
        whole number, and ``X`` of another number of columns.
        """
        h = self.new_hmm(implementation)
        with np.errstate(all="ignore"), pytest.raises(ValueError, match=match):
            h.score(np.array(X))

    @pytest.mark.parametrize("implementation", ["scaling", "log"])
    def test_whole_float_counts_fit_as_integers(self, implementation):
        """
        Counts held as whole floats fit and score as the same counts held
        as integers.
        """
        counts = self._counts()

        def fitted(X):
            return hmm.PoissonHMM(
                self.n_components,
                n_iter=5,
                random_state=0,
                implementation=implementation,
            ).fit(X)

        expected, h = fitted(counts), fitted(counts * 1.0)
        assert_array_equal(h.lambdas_, expected.lambdas_)
        assert h.score(counts) == expected.score(counts)

    @pytest.mark.parametrize("implementation", ["scaling", "log"])
    def test_boolean_counts_fit_and_score(self, implementation):
        """Counts of 0 and 1 held as booleans fit and score finitely."""
        X = self._counts() > 2
        h = hmm.PoissonHMM(
            self.n_components,
            n_iter=5,
            random_state=0,
            implementation=implementation,
        ).fit(X)
        assert np.isfinite(h.score(X))

    @staticmethod
    def _statistics(start, X, lengths):
        """
        Each state's expected number of samples ``N`` and posterior-weighted
        sum of counts ``S`` under the parameters of ``start``, summed one
        sequence at a time in the order of ``lengths``.
        """
        post = start.predict_proba(X, lengths)
        N = np.zeros(start.n_components)
        S = np.zeros((start.n_components, X.shape[1]))
        ends = np.cumsum(lengths if lengths is not None else [len(X)])
        for i, j in zip(ends - np.diff(ends, prepend=0), ends, strict=True):
            N += post[i:j].sum(axis=0)
            S += post[i:j].T @ X[i:j]
        return N, S

    @pytest.mark.parametrize("implementation", ["scaling", "log"])
    @pytest.mark.parametrize(
        "lengths", [None, [100, 100]], ids=["one-sequence", "two-sequences"]
    )
    @pytest.mark.parametrize(
        "alpha, beta",
        [
            (2.0, 2.0),
            (2.0, 0.0),
            (0.0, 2.0),
            (np.array([[1.0], [2.0]]), np.array([[2.0], [0.5]])),
            (np.array([[1.0, 2.0, 0.5]]), np.array([[2.0, 0.5, 1.0]])),
            (
                np.array([[1.0, 2.0, 0.5], [0.5, 1.0, 2.0]]),
                np.array([[2.0, 0.5, 1.0], [1.0, 2.0, 0.5]]),
            ),
            (np.array([1.0, 2.0, 0.5]), np.array([2.0, 0.5, 1.0])),
            (np.array([2.0]), np.array([[2.0]])),
            (2, 1),
        ],
        ids=[
            "both",
            "prior-only",
            "weight-only",
            "per-state",
            "row",
            "per-state-and-feature",
            "three-entries",
            "one-element",
            "int",
        ],
    )
    def test_fit_with_a_prior_updates_each_state_with_its_own_mass(
        self, alpha, beta, lengths, implementation
    ):
        """
        With a non-zero ``lambdas_prior`` (alpha) or ``lambdas_weight``
        (beta), one M-step sets the rates of each state to
        ``(alpha + S) / (beta + N)``, with ``N`` and ``S`` that state's own
        expected number of samples and weighted sum of counts. A number
        (an int too), an array of one element, a two-dimensional prior, and
        a one-dimensional one whose length is not ``n_components``, enter
        the expression as numpy broadcasts them.
        """
        X = self._counts()
        N, S = self._statistics(self.new_hmm(implementation), X, lengths)
        h = self.new_hmm(implementation)
        h.set_params(
            n_iter=1, init_params="", lambdas_prior=alpha, lambdas_weight=beta
        )
        h.fit(X, lengths)
        assert_array_equal(h.lambdas_, (alpha + S) / (beta + N[:, None]))

    @pytest.mark.parametrize("implementation", ["scaling", "log"])
    def test_state_without_mass_takes_the_prior_mean(self, implementation):
        """
        A state that gets no posterior mass takes the prior mean
        ``alpha / beta`` in every feature. The fit runs under
        ``np.errstate(all="ignore")``, so the test reads the fitted value
        and not a floating-point warning.
        """
        h = self.new_hmm(implementation)
        h.set_params(
            n_iter=1,
            init_params="",
            params="l",
            lambdas_prior=2.0,
            lambdas_weight=2.0,
        )
        h.startprob_ = np.array([1.0, 0.0])
        h.transmat_ = np.eye(2)
        with np.errstate(all="ignore"):
            h.fit(self._counts())
        assert_array_equal(np.asarray(h.lambdas_)[1], np.ones(self.n_features))

    @pytest.mark.parametrize("implementation", ["scaling", "log"])
    @pytest.mark.parametrize(
        "n_features",
        [3, 2, 1],
        ids=["three-features", "as-many-features-as-states", "one-feature"],
    )
    @pytest.mark.parametrize(
        "alpha, beta",
        [
            (np.array([1.0, 2.0]), np.array([2.0, 0.5])),
            (np.array([2.0, 2.0]), np.array([2.0, 2.0])),
            (np.array([1.0, 2.0]), 2.0),
            (2.0, np.array([2.0, 0.5])),
            ([1.0, 2.0], [2.0, 0.5]),
            (np.array([1.0, 2.0]), np.array([[2.0], [0.5]])),
        ],
        ids=[
            "both",
            "equal-entries",
            "prior-with-a-number",
            "weight-with-a-number",
            "lists",
            "prior-with-a-column",
        ],
    )
    def test_prior_of_n_components_entries_is_read_per_state(
        self, alpha, beta, n_features, implementation
    ):
        """
        A one-dimensional ``lambdas_prior`` or ``lambdas_weight`` with
        ``n_components`` entries holds one entry per state, whatever the
        number of features: one M-step gives, to the bit, the rates of the
        same entries held as an ``(n_components, 1)`` column.
        """

        def start():
            h = self.new_hmm(implementation)
            h.lambdas_ = np.asarray(h.lambdas_)[:, :n_features]
            return h

        def column(value):
            return np.reshape(value, (-1, 1)) if np.ndim(value) else value

        X = self._counts()[:, :n_features]
        lengths = [100, 100]
        N, S = self._statistics(start(), X, lengths)
        h = start()
        h.set_params(
            n_iter=1, init_params="", lambdas_prior=alpha, lambdas_weight=beta
        )
        h.fit(X, lengths)
        assert_array_equal(
            h.lambdas_, (column(alpha) + S) / (column(beta) + N[:, None])
        )

    def test_prior_of_n_components_entries_fits_two_features(self):
        """
        With three states, two features and ``np.ones(3)`` for both
        priors, ``fit`` returns finite rates, and one M-step from the
        start of the fit sets them to ``(1 + S) / (1 + N)``, to the bit.
        """
        X = np.random.default_rng(0).poisson(3.0, size=(100, 2))
        prior = {"lambdas_prior": np.ones(3), "lambdas_weight": np.ones(3)}

        def model(**kwargs):
            return hmm.PoissonHMM(n_components=3, random_state=0, **kwargs)

        rates = np.asarray(model(**prior).fit(X).lambdas_)
        assert rates.shape == (3, 2)
        assert np.isfinite(rates).all()
        N, S = self._statistics(model(n_iter=0).fit(X), X, None)
        h = model(n_iter=1, **prior).fit(X)
        assert_array_equal(h.lambdas_, (1.0 + S) / (1.0 + N[:, None]))

    @pytest.mark.parametrize("implementation", ["scaling", "log"])
    @pytest.mark.parametrize(
        "zero",
        [
            0.0,
            0,
            -0.0,
            np.zeros((2, 1)),
            np.zeros(60),
            [0.0] * 60,
            np.zeros(2),
        ],
        ids=[
            "default",
            "int",
            "negative-zero",
            "column",
            "per-feature",
            "list",
            "per-state",
        ],
    )
    def test_fit_without_a_prior_keeps_the_total_mass_expression(
        self, zero, implementation
    ):
        """
        With ``lambdas_prior`` and ``lambdas_weight`` zero in any form, one
        M-step computes ``(0 + n * S / N) / (0 + n)``, ``n`` the number of
        all samples, to the bit. That expression differs from ``S / N`` in
        the last bit of some entries, which the test asserts too.
        """
        lambdas = np.tile(np.asarray(self.new_hmm("log").lambdas_), (1, 20))

        def start():
            h = self.new_hmm(implementation)
            h.lambdas_ = lambdas
            return h

        X = start().sample(200, random_state=0)[0]
        lengths = [100, 100]
        N, S = self._statistics(start(), X, lengths)
        n = N.sum()
        old_line = (0.0 + n * (S / N[:, None])) / (0.0 + n)
        assert (old_line != S / N[:, None]).any()
        h = start()
        h.set_params(
            n_iter=1, init_params="", lambdas_prior=zero, lambdas_weight=zero
        )
        h.fit(X, lengths)
        assert_array_equal(h.lambdas_, old_line)

    def _assert_fit_refuses(self, name, value, n_iter, message):
        """
        ``fit`` with *value* as the prior *name* raises a plain ValueError
        whose message starts with *message*.
        """
        h = self.new_hmm("log")
        h.set_params(n_iter=n_iter, init_params="", **{name: value})
        with pytest.raises(ValueError, match=re.escape(message)) as error:
            h.fit(self._counts())
        assert error.type is ValueError

    @pytest.mark.parametrize("n_iter", [0, 1])
    @pytest.mark.parametrize("name", ["lambdas_prior", "lambdas_weight"])
    @pytest.mark.parametrize(
        "value",
        [
            None,
            "2.0",
            b"2",
            1j,
            np.array([1.0, None], dtype=object),
            [1.0, "a"],
            [[1.0], [1.0, 2.0]],
        ],
        ids=[
            "none",
            "string",
            "bytes",
            "complex",
            "object-array-with-none",
            "list-with-a-string",
            "ragged",
        ],
    )
    def test_fit_refuses_a_prior_that_is_not_numbers(
        self, value, name, n_iter
    ):
        """
        With ``"l"`` in ``params``, ``fit`` raises ValueError naming a prior
        that is not a number or an array of numbers, before any iteration:
        with ``n_iter=0`` too. Float conversion alone would read ``None`` as
        NaN and ``"2.0"`` as 2.
        """
        self._assert_fit_refuses(
            name,
            value,
            n_iter,
            f"{name} must be a number or an array of numbers, got ",
        )

    @pytest.mark.parametrize("n_iter", [0, 1])
    @pytest.mark.parametrize("name", ["lambdas_prior", "lambdas_weight"])
    @pytest.mark.parametrize(
        "shape",
        [(4,), (0,), (3, 1), (2, 2), (1, 2), (2, 3, 1), (1, 2, 3), (1, 1, 1)],
        ids=[
            "four-entries",
            "empty",
            "three-rows",
            "two-columns",
            "row-of-two",
            "three-axes",
            "added-axis",
            "added-axis-one-element",
        ],
    )
    def test_fit_refuses_a_prior_that_does_not_broadcast_to_the_rates(
        self, shape, name, n_iter
    ):
        """
        ``fit`` raises ValueError naming a prior that does not broadcast to
        the shape of ``lambdas_``, (2, 3) here, without an added axis, and
        is not of shape ``(n_components,)``.
        """
        self._assert_fit_refuses(
            name,
            np.ones(shape),
            n_iter,
            f"{name} must broadcast to shape (2, 3), actual shape: {shape}",
        )

    @pytest.mark.parametrize("n_iter", [0, 1])
    @pytest.mark.parametrize("name", ["lambdas_prior", "lambdas_weight"])
    @pytest.mark.parametrize(
        "value, message",
        [
            (-2.0, "must not have negative entries, got a minimum of -2"),
            (np.nan, "must contain only finite values"),
            (np.inf, "must contain only finite values"),
            (-np.inf, "must contain only finite values"),
            (
                np.array([1.0, -1.0]),
                "must not have negative entries, got a minimum of -1",
            ),
            (np.array([[np.nan], [1.0]]), "must contain only finite values"),
        ],
        ids=["negative", "nan", "inf", "minus-inf", "per-state", "column"],
    )
    def test_fit_refuses_a_prior_not_finite_or_negative(
        self, value, message, name, n_iter
    ):
        """
        ``fit`` raises ValueError naming a prior with NaN, an infinity or a
        negative entry; finiteness is tested first.
        """
        self._assert_fit_refuses(name, value, n_iter, f"{name} {message}")

    @pytest.mark.parametrize("name", ["lambdas_prior", "lambdas_weight"])
    def test_fit_without_l_in_params_does_not_test_the_priors(self, name):
        """
        Without ``"l"`` in ``params`` the M-step reads neither prior, and
        ``fit`` does not test them: a prior of ``None`` fits.
        """
        h = self.new_hmm("log")
        h.set_params(n_iter=1, init_params="", params="st", **{name: None})
        h.fit(self._counts())
        assert getattr(h, name) is None

    @pytest.mark.parametrize("name", ["lambdas_prior", "lambdas_weight"])
    @pytest.mark.parametrize(
        "value",
        [[1.0, 2.0], np.array([1.0, 2.0], dtype=object)],
        ids=["list", "object-array"],
    )
    def test_fit_keeps_the_priors_as_passed(self, value, name):
        """
        ``fit`` tests a prior without replacing it: the model holds the
        object passed, of the same type and dtype.
        """
        dtype = np.asarray(value).dtype
        h = self.new_hmm("log")
        h.set_params(n_iter=0, init_params="", **{name: value})
        h.fit(self._counts())
        assert getattr(h, name) is value
        assert np.asarray(getattr(h, name)).dtype == dtype

    @pytest.mark.parametrize("implementation", ["scaling", "log"])
    def test_score_samples(self, implementation):
        n_samples = 1000
        h = self.new_hmm(implementation)
        X, state_sequence = h.sample(n_samples)
        assert X.ndim == 2
        assert len(X) == len(state_sequence) == n_samples

        _ll, posteriors = h.score_samples(X)
        assert posteriors.shape == (n_samples, self.n_components)
        assert_allclose(posteriors.sum(axis=1), np.ones(n_samples))

    @pytest.mark.parametrize("implementation", ["scaling", "log"])
    def test_fit(self, implementation):
        self._check_fit(implementation, "stl")

    def _check_fit(self, implementation, params, n_iter=5):

        h = self.new_hmm(implementation)
        h.params = params

        lengths = np.array([10] * 10)
        X, _state_sequence = h.sample(lengths.sum())

        # Mess up the parameters and see if we can re-learn them.
        np.random.seed(0)
        h.startprob_ = normalized(np.random.random(self.n_components))
        h.transmat_ = normalized(
            np.random.random((self.n_components, self.n_components)), axis=1
        )
        h.lambdas_ = np.random.gamma(
            shape=2, size=(self.n_components, self.n_features)
        )

        assert_log_likelihood_increasing(h, X, lengths, n_iter)

    @pytest.mark.parametrize("implementation", ["scaling", "log"])
    def test_fit_lambdas(self, implementation):
        self._check_fit(implementation, "l")

    @pytest.mark.parametrize("implementation", ["scaling", "log"])
    def test_fit_with_init(self, implementation):
        params = "stl"
        n_iter = 5
        lengths = [10] * 10
        h = self.new_hmm(implementation)
        X, _state_sequence = h.sample(sum(lengths))

        # use init_function to initialize paramerters
        h = hmm.PoissonHMM(
            self.n_components, params=params, init_params=params
        )
        h._init(X, lengths)

        assert_log_likelihood_increasing(h, X, lengths, n_iter)

    @pytest.mark.parametrize("implementation", ["scaling", "log"])
    def test_criterion(self, implementation):
        random_state = check_random_state(412)
        m1 = self.new_hmm(implementation)
        X, _ = m1.sample(2000, random_state=random_state)

        aic = []
        bic = []
        ns = [2, 3, 4]
        for n in ns:
            h = hmm.PoissonHMM(
                n,
                n_iter=500,
                random_state=random_state,
                implementation=implementation,
            )
            h.fit(X)
            aic.append(h.aic(X))
            bic.append(h.bic(X))

        assert np.all(np.asarray(aic) > 0)
        assert np.all(np.asarray(bic) > 0)
        # AIC and BIC pick the true number of states only now and then
        # here, so which one they pick is not checked.


@pytest.mark.parametrize(
    "value, dtype",
    [
        (True, np.bool_),
        (2, np.int_),
        (np.longdouble(2.0), np.longdouble),
        (np.array([1, 2], dtype=object), np.float64),
        (np.array([Fraction(1, 2), np.float32(2)], dtype=object), np.float64),
    ],
    ids=["bool", "int", "longdouble", "object-ints", "object-numbers"],
)
def test_prior_numbers_returns_numbers_uncast_or_as_floats(value, dtype):
    """
    A boolean, integer or float prior comes back with its own dtype, so no
    cast can overflow; an object array of numbers comes back as floats.
    """
    values = hmm._prior_numbers("p", value)
    assert values.dtype == dtype
    assert_array_equal(values, np.asarray(value, dtype=float))


@pytest.mark.parametrize(
    "value",
    [
        np.array([10**400], dtype=object),
        np.array([1.0, np.complex64(1j)], dtype=object),
        np.array([1.0, b"2"], dtype=object),
        np.array([[1.0, 2.0], 3.0], dtype=object),
        np.datetime64("2000-01-01"),
        np.array([1.0, np.array("2")], dtype=object),
        np.array([1.0, np.array(1j)], dtype=object),
        np.array([1.0, np.datetime64("2000-01-01")], dtype=object),
        np.array([1.0, np.timedelta64(3, "D")], dtype=object),
    ],
    ids=[
        "huge-int",
        "complex64",
        "bytes",
        "nested-array",
        "datetime",
        "string-array-element",
        "complex-array-element",
        "datetime-element",
        "timedelta-element",
    ],
)
def test_prior_numbers_refuses_what_is_not_a_number(value):
    """
    An object array holding an int too large for a float, a sequence, or a
    complex, bytes, string, datetime or timedelta element (a scalar or a
    0-d array), and a non-numeric dtype, raise ValueError naming the prior,
    never a TypeError, an OverflowError or a warning.
    """
    message = "p must be a number or an array of numbers, got "
    with pytest.raises(ValueError, match=re.escape(message)):
        hmm._prior_numbers("p", value)
