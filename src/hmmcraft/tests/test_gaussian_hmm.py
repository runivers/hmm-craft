from typing import Any

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from sklearn.utils import check_random_state

from .. import _utils, hmm
from . import (
    assert_log_likelihood_increasing,
    make_covar_matrix,
    normalized,
    value_bytes,
)


class _MStepAsWritten(hmm.GaussianHMM):
    """
    The M-step with every division taken as written, whatever the mass of a
    state: the reference for fits in which every state has mass, and for
    the results a state without mass gets where its mean is not 0 / 0.
    """

    def _non_finite_mstep_value(self):
        """As written: hmmlearn 0.3.3 read nothing after an M-step."""

    def _do_mstep(self, stats):
        super(hmm.GaussianHMM, self)._do_mstep(stats)
        means_prior = self.means_prior
        means_weight = self.means_weight
        denom = stats["post"][:, None]
        if "m" in self.params:
            self.means_ = (means_weight * means_prior + stats["obs"]) / (
                means_weight + denom
            )
        if "c" in self.params:
            covars_prior = self.covars_prior
            covars_weight = self.covars_weight
            meandiff = self.means_ - means_prior
            if self.covariance_type in ("spherical", "diag"):
                c_n = (
                    means_weight * meandiff**2
                    + stats["obs**2"]
                    - 2 * self.means_ * stats["obs"]
                    + self.means_**2 * denom
                )
                c_d = max(covars_weight - 1, 0) + denom
                self._covars_ = (covars_prior + c_n) / np.maximum(c_d, 1e-5)
                if self.covariance_type == "spherical":
                    self._covars_ = self._covars_.mean(1)
            else:
                c_n = np.empty(
                    (self.n_components, self.n_features, self.n_features)
                )
                for c in range(self.n_components):
                    obsmean = np.outer(stats["obs"][c], self.means_[c])
                    c_n[c] = (
                        means_weight * np.outer(meandiff[c], meandiff[c])
                        + stats["obs*obs.T"][c]
                        - obsmean
                        - obsmean.T
                        + np.outer(self.means_[c], self.means_[c])
                        * stats["post"][c]
                    )
                cvweight = max(covars_weight - self.n_features, 0)
                if self.covariance_type == "tied":
                    self._covars_ = (covars_prior + c_n.sum(axis=0)) / (
                        cvweight + stats["post"].sum()
                    )
                else:
                    self._covars_ = (covars_prior + c_n) / (
                        cvweight + stats["post"][:, None, None]
                    )


def _same_bytes(a, b):
    """Assert that two arrays have the same dtype, shape and bytes."""
    a, b = np.asarray(a), np.asarray(b)
    assert a.dtype == b.dtype
    assert a.shape == b.shape
    assert a.tobytes() == b.tobytes()


def _dtype_shape_bytes(a):
    """The dtype, shape and value bytes (``value_bytes``) of an array."""
    a = np.asarray(a)
    return a.dtype, a.shape, value_bytes(a)


class GaussianHMMTestMixin:
    covariance_type: str  # set by subclasses

    @pytest.fixture(autouse=True)
    def setup(self):
        self.prng = prng = np.random.RandomState(10)
        self.n_components = n_components = 3
        self.n_features = n_features = 3
        self.startprob = normalized(prng.rand(n_components))
        self.transmat = normalized(
            prng.rand(n_components, n_components), axis=1
        )
        self.means = prng.randint(-20, 20, (n_components, n_features))
        self.covars = make_covar_matrix(
            self.covariance_type, n_components, n_features, random_state=prng
        )

    @pytest.mark.parametrize("implementation", ["scaling", "log"])
    def test_bad_covariance_type(self, implementation):
        with pytest.raises(ValueError):
            h = hmm.GaussianHMM(
                20,
                implementation=implementation,
                covariance_type="badcovariance_type",
            )
            h.means_ = self.means
            h.covars_ = []
            h.startprob_ = self.startprob
            h.transmat_ = self.transmat
            h._check()

    @pytest.mark.parametrize("method", ["score", "decode", "sample", "fit"])
    @pytest.mark.parametrize(
        "means",
        [
            lambda m: m[:, 0],
            lambda m: m[:2],
            lambda m: m[:1],
            lambda m: m[None],
        ],
        ids=["1-D", "too-few-rows", "one-row", "3-D"],
    )
    def test_means_of_wrong_shape_raise(self, means, method):
        """
        A ``means_`` not of shape ``(n_components, n_features)`` is refused,
        whatever reads it, and the message names it.
        """
        h = hmm.GaussianHMM(
            self.n_components, self.covariance_type, init_params=""
        )
        h.startprob_ = self.startprob
        h.transmat_ = self.transmat
        h.means_ = means(self.means)
        h.covars_ = self.covars
        X = self.prng.randn(10, self.n_features)
        call = {
            "score": lambda: h.score(X),
            "decode": lambda: h.decode(X),
            "sample": lambda: h.sample(5),
            "fit": lambda: h.fit(X),
        }[method]
        with pytest.raises(
            ValueError,
            match=r"means_ must have shape \(n_components, n_features\)",
        ):
            call()

    def test_covars_before_n_features(self):
        """
        ``covars_`` before ``n_features`` is known: ``diag``, ``full`` and
        ``tied`` need no feature count; ``spherical`` takes it from
        ``means_``, and without ``means_`` the message names both.
        """

        def new(**attrs):
            h = hmm.GaussianHMM(self.n_components, self.covariance_type)
            h.covars_ = self.covars
            for name, value in attrs.items():
                setattr(h, name, value)
            return h

        expected = new(n_features=self.n_features).covars_
        if self.covariance_type == "spherical":
            assert new(means_=self.means).covars_.tobytes() == (
                expected.tobytes()
            )
            with pytest.raises(ValueError, match="n_features"):
                _ = new().covars_
        else:
            assert new().covars_.tobytes() == expected.tobytes()
        h = hmm.GaussianHMM(self.n_components, self.covariance_type)
        assert not hasattr(h, "covars_")

    @pytest.mark.parametrize(
        "dtype",
        [np.float16, np.float32, np.float64, np.longdouble],
        ids=["float16", "float32", "float64", "longdouble"],
    )
    def test_covars_returned_can_be_assigned_back(self, dtype):
        """
        The matrices ``covars_`` returns, assigned to a model of the same
        type, give the same ``covars_``, dtype and bytes; the model stores
        the source's layout and values, in the dtype ``covars_`` returns.
        """
        covars = self.covars
        assert covars is not None
        source = self._built()
        source.covars_ = covars.astype(dtype)
        target = hmm.GaussianHMM(self.n_components, source.covariance_type)
        target.means_ = source.means_
        target.covars_ = source.covars_
        assert _dtype_shape_bytes(target.covars_) == _dtype_shape_bytes(
            source.covars_
        )
        stored = np.asarray(source._covars_, dtype=source.covars_.dtype)
        assert _dtype_shape_bytes(target._covars_) == _dtype_shape_bytes(
            stored
        )

    def _built(self):
        """A model with every parameter set by hand, started from them."""
        h = hmm.GaussianHMM(
            self.n_components, self.covariance_type, init_params=""
        )
        h.startprob_ = self.startprob
        h.transmat_ = self.transmat
        h.means_ = self.means.astype(float)
        h.covars_ = self.covars
        return h

    def _raises_naming(self, h, method, name):
        """``method`` on ``h`` raises a ``ValueError`` naming ``name``."""
        X = self.prng.randn(10, self.n_features)
        call = {
            "score": lambda: h.score(X),
            "decode": lambda: h.decode(X),
            "predict": lambda: h.predict(X),
            "sample": lambda: h.sample(5, random_state=0),
            "fit": lambda: h.fit(X),
        }[method]
        # Without the check the arithmetic on the parameter would warn;
        # ignoring it lets a missing refusal show as one.
        with np.errstate(all="ignore"), pytest.raises(ValueError, match=name):
            call()

    @pytest.mark.parametrize("method", ["score", "decode", "sample", "fit"])
    @pytest.mark.parametrize(
        "value", [np.nan, np.inf, -np.inf], ids=["nan", "inf", "-inf"]
    )
    def test_nonfinite_means_raise(self, value, method):
        """A ``means_`` entry that is NaN or infinite is refused, naming it."""
        h = self._built()
        h.means_[1, 0] = value
        self._raises_naming(h, method, "means_")

    # Not inf with sample: without the check, sampling from an infinite
    # variance can hang in the SVD (seen with NumPy 1.26), and a missing
    # refusal must fail, not stall the suite.
    @pytest.mark.parametrize(
        "value, method",
        [
            (np.nan, "score"),
            (np.nan, "decode"),
            (np.nan, "predict"),
            (np.nan, "sample"),
            (np.nan, "fit"),
            (np.inf, "score"),
            (np.inf, "decode"),
            (np.inf, "predict"),
            (np.inf, "fit"),
        ],
        ids=[
            "nan-score",
            "nan-decode",
            "nan-predict",
            "nan-sample",
            "nan-fit",
            "inf-score",
            "inf-decode",
            "inf-predict",
            "inf-fit",
        ],
    )
    @pytest.mark.parametrize("via", ["fitted", "setter"])
    def test_nonfinite_covars_raise(self, via, value, method):
        """
        A covariance holding NaN or infinity is refused when the model is
        used or fitted from it, naming ``covars_``, whether a fit stored it
        or it was set.
        """
        h = self._built()
        if via == "fitted":
            # The M-step stores _covars_ directly, without the setter.
            covars = h._covars_.astype(float)
            covars.flat[0] = value
            h._covars_ = covars
        elif self.covariance_type in ("spherical", "diag"):
            assert self.covars is not None
            covars = self.covars.astype(float)
            covars.flat[0] = value
            h.covars_ = covars
        else:
            pytest.skip(
                "the setter refuses a non-finite full or tied matrix itself"
            )
        self._raises_naming(h, method, "covars_")

    @pytest.mark.parametrize("method", ["score", "decode", "sample", "fit"])
    def test_negative_startprob_raises(self, method):
        """
        A ``startprob_`` that sums to 1 with a negative entry is refused,
        naming it.
        """
        h = self._built()
        h.startprob_ = np.array([1.5, -0.5, 0.0])
        self._raises_naming(h, method, "startprob_")

    @pytest.mark.parametrize(
        "method",
        ["score", "score_samples", "decode", "predict", "predict_proba"],
    )
    @pytest.mark.parametrize("n_columns", [1, 4])
    def test_prediction_refuses_X_of_another_n_features(
        self, n_columns, method
    ):
        """
        ``X`` whose number of columns is not the model's number of features
        is refused, naming ``X``, instead of being broadcast against
        ``means_``.
        """
        h = self._built()
        X = self.prng.randn(10, n_columns)
        with (
            np.errstate(all="ignore"),
            pytest.raises(ValueError, match="X must have"),
        ):
            getattr(h, method)(X)

    @pytest.mark.parametrize("n_columns", [1, 4])
    def test_fit_refuses_X_of_another_width_than_kept_means(self, n_columns):
        """
        ``fit`` with ``means_`` kept (``"m"`` not in ``init_params``) and
        ``n_features`` unset refuses ``X`` of another number of columns,
        naming ``X``, instead of fitting ``means_`` from a broadcast.
        """
        h = hmm.GaussianHMM(
            self.n_components,
            self.covariance_type,
            init_params="stc",
            n_iter=3,
            random_state=0,
        )
        h.means_ = self.means.astype(float)
        X = self.prng.randn(30, n_columns)
        with (
            np.errstate(all="ignore"),
            pytest.raises(ValueError, match="X must have"),
        ):
            h.fit(X)

    @pytest.mark.parametrize("implementation", ["scaling", "log"])
    def test_score_samples_and_decode(self, implementation):
        h = hmm.GaussianHMM(
            self.n_components,
            self.covariance_type,
            init_params="st",
            implementation=implementation,
        )
        h.means_ = self.means
        h.covars_ = self.covars

        # Make sure the means are far apart so posteriors.argmax()
        # picks the actual component used to generate the observations.
        h.means_ = 20 * h.means_

        gaussidx = np.repeat(np.arange(self.n_components), 5)
        n_samples = len(gaussidx)
        X = self.prng.randn(n_samples, self.n_features) + h.means_[gaussidx]
        h._init(X, [n_samples])
        _ll, posteriors = h.score_samples(X)
        assert posteriors.shape == (n_samples, self.n_components)
        assert_allclose(posteriors.sum(axis=1), np.ones(n_samples))

        _viterbi_ll, stateseq = h.decode(X)
        assert_allclose(stateseq, gaussidx)

    @pytest.mark.parametrize("implementation", ["scaling", "log"])
    def test_sample(self, implementation, n=1000):
        h = hmm.GaussianHMM(
            self.n_components,
            self.covariance_type,
            implementation=implementation,
        )
        h.startprob_ = self.startprob
        h.transmat_ = self.transmat
        # Make sure the means are far apart so posteriors.argmax()
        # picks the actual component used to generate the observations.
        h.means_ = 20 * self.means
        h.covars_ = np.maximum(self.covars, 0.1)

        X, state_sequence = h.sample(n, random_state=self.prng)
        assert X.shape == (n, self.n_features)
        assert len(state_sequence) == n

    @pytest.mark.parametrize("implementation", ["scaling", "log"])
    def test_fit(self, implementation, params="stmc", n_iter=5, **kwargs):
        h = hmm.GaussianHMM(
            self.n_components,
            self.covariance_type,
            implementation=implementation,
        )
        h.startprob_ = self.startprob
        h.transmat_ = normalized(
            self.transmat + np.diag(self.prng.rand(self.n_components)), 1
        )
        h.means_ = 20 * self.means
        h.covars_ = self.covars

        lengths = [10] * 10
        X, _state_sequence = h.sample(sum(lengths), random_state=self.prng)

        # Mess up the parameters and see if we can re-learn them.
        # TODO: change the params and uncomment the check
        h.fit(X, lengths=lengths)
        # assert_log_likelihood_increasing(h, X, lengths, n_iter)

    @pytest.mark.parametrize("implementation", ["scaling", "log"])
    def test_criterion(self, implementation):
        random_state = check_random_state(42)
        m1 = hmm.GaussianHMM(
            self.n_components,
            init_params="",
            covariance_type=self.covariance_type,
        )
        m1.startprob_ = self.startprob
        m1.transmat_ = self.transmat
        m1.means_ = self.means * 10
        m1.covars_ = self.covars

        X, _ = m1.sample(2000, random_state=random_state)

        aic = []
        bic = []
        ns = [2, 3, 4]
        for n in ns:
            h = hmm.GaussianHMM(
                n,
                self.covariance_type,
                n_iter=500,
                random_state=random_state,
                implementation=implementation,
            )
            h.fit(X)
            aic.append(h.aic(X))
            bic.append(h.bic(X))

        # The log-likelihood can be positive here, so the AIC can be negative.
        assert np.all(np.isfinite(aic))
        assert np.all(np.greater(bic, aic))
        # AIC / BIC pick the right model occasionally
        # assert ns[np.argmin(aic)] == self.n_components
        # assert ns[np.argmin(bic)] == self.n_components

    @pytest.mark.parametrize("implementation", ["scaling", "log"])
    def test_fit_ignored_init_warns(self, implementation, caplog):
        # This test occasionally will be flaky in learning the model.
        # What is important here, is that the expected log message is produced
        # We can test convergence properties elsewhere.
        h = hmm.GaussianHMM(
            self.n_components,
            self.covariance_type,
            implementation=implementation,
        )
        h.startprob_ = self.startprob
        h.fit(self.prng.randn(100, self.n_components))
        found = False
        for record in caplog.records:
            if "will be overwritten" in record.getMessage():
                found = True
        assert found, "Did not find expected warning message"

    @pytest.mark.parametrize("implementation", ["scaling", "log"])
    def test_fit_too_little_data(self, implementation, caplog):
        h = hmm.GaussianHMM(
            self.n_components,
            self.covariance_type,
            init_params="",
            implementation=implementation,
        )
        h.startprob_ = self.startprob
        h.transmat_ = self.transmat
        h.means_ = 20 * self.means
        h.covars_ = np.maximum(self.covars, 0.1)
        h._init(self.prng.randn(5, self.n_components), 5)
        assert len(caplog.records) == 1
        assert "degenerate solution" in caplog.records[0].getMessage()

    @pytest.mark.parametrize("implementation", ["scaling", "log"])
    def test_fit_sequences_of_different_length(self, implementation):
        lengths = [3, 4, 5]
        X = self.prng.rand(sum(lengths), self.n_features)

        h = hmm.GaussianHMM(
            self.n_components,
            self.covariance_type,
            implementation=implementation,
        )
        # This shouldn't raise
        # ValueError: setting an array element with a sequence.
        h.fit(X, lengths=lengths)

    @pytest.mark.parametrize("implementation", ["scaling", "log"])
    def test_fit_with_length_one_signal(self, implementation):
        lengths = [10, 8, 1]
        X = self.prng.rand(sum(lengths), self.n_features)

        h = hmm.GaussianHMM(
            self.n_components,
            self.covariance_type,
            implementation=implementation,
        )
        # This shouldn't raise
        # ValueError: zero-size array to reduction operation maximum which
        #             has no identity
        h.fit(X, lengths=lengths)

    @pytest.mark.parametrize("implementation", ["scaling", "log"])
    def test_fit_zero_variance(self, implementation):
        # Example from issue #2 on GitHub.
        X = np.asarray(
            [
                [7.15000000e02, 5.85000000e02, 0.00000000e00, 0.00000000e00],
                [7.15000000e02, 5.20000000e02, 1.04705811e00, -6.03696289e01],
                [7.15000000e02, 4.55000000e02, 7.20886230e-01, -5.27055664e01],
                [
                    7.15000000e02,
                    3.90000000e02,
                    -4.57946777e-01,
                    -7.80605469e01,
                ],
                [7.15000000e02, 3.25000000e02, -6.43127441e00, -5.59954834e01],
                [7.15000000e02, 2.60000000e02, -2.90063477e00, -7.80220947e01],
                [7.15000000e02, 1.95000000e02, 8.45532227e00, -7.03294373e01],
                [7.15000000e02, 1.30000000e02, 4.09387207e00, -5.83621216e01],
                [7.15000000e02, 6.50000000e01, -1.21667480e00, -4.48131409e01],
            ]
        )
        h = hmm.GaussianHMM(
            3, self.covariance_type, implementation=implementation
        )
        h.fit(X)

    @pytest.mark.parametrize("implementation", ["scaling", "log"])
    def test_fit_with_priors(
        self, implementation, init_params="mc", params="stmc", n_iter=20
    ):
        # We have a few options to make this a robust test, such as
        # a. increase the amount of training data to ensure convergence
        # b. Only learn some of the parameters (simplify the problem)
        # c. Increase the number of iterations
        #
        # (c) seems to not affect the ci/cd time too much.
        startprob_prior = 10 * self.startprob + 2.0
        transmat_prior = 10 * self.transmat + 2.0
        means_prior = self.means
        means_weight = 2.0
        covars_weight = 2.0
        if self.covariance_type in ("full", "tied"):
            covars_weight += self.n_features
        covars_prior = self.covars
        h = hmm.GaussianHMM(
            self.n_components,
            self.covariance_type,
            implementation=implementation,
        )
        h.startprob_ = self.startprob
        # Documented as float or array; pyright types them from the defaults.
        untyped: Any = h
        untyped.startprob_prior = startprob_prior
        h.transmat_ = normalized(
            self.transmat + np.diag(self.prng.rand(self.n_components)), 1
        )
        untyped.transmat_prior = transmat_prior
        h.means_ = 20 * self.means
        untyped.means_prior = means_prior
        untyped.means_weight = means_weight
        h.covars_ = self.covars
        untyped.covars_prior = covars_prior
        untyped.covars_weight = covars_weight

        lengths = [200] * 10
        X, _state_sequence = h.sample(sum(lengths), random_state=self.prng)

        # Re-initialize the parameters and check that we can converge to
        # the original parameter values.
        h_learn = hmm.GaussianHMM(
            self.n_components,
            self.covariance_type,
            init_params=init_params,
            params=params,
            implementation=implementation,
            random_state=self.prng,
        )
        # don't use random parameters for testing
        init = 1.0 / h_learn.n_components
        h_learn.startprob_ = np.full(h_learn.n_components, init)
        h_learn.transmat_ = np.full(
            (h_learn.n_components, h_learn.n_components), init
        )

        h_learn.n_iter = 0
        h_learn.fit(X, lengths=lengths)

        assert_log_likelihood_increasing(h_learn, X, lengths, n_iter)

        # Make sure we've converged to the right parameters.
        # In general, to account for state switching,
        # compare sorted values.
        # a) means
        assert_allclose(
            sorted(h.means_.ravel().tolist()),
            sorted(h_learn.means_.ravel().tolist()),
            0.01,
        )
        # b) covars are hard to estimate precisely from a relatively small
        #    sample, thus the large threshold

        # account for how we store the covars_compressed
        orig = np.broadcast_to(h._covars_, h_learn._covars_.shape)
        assert_allclose(
            sorted(orig.ravel().tolist()),
            sorted(h_learn._covars_.ravel().tolist()),
            10,
        )

    def _model(self, cls, implementation, **kw):
        """A model of this covariance type whose start is set by hand."""
        covariance_type = self.covariance_type
        assert covariance_type is not None, "set by the subclass"
        return cls(
            self.n_components,
            covariance_type,
            implementation=implementation,
            init_params="",
            **kw,
        )

    def _first_state_only(self, implementation, cls=hmm.GaussianHMM, **kw):
        """
        A model that starts in its first state and never leaves it: the
        other two states get no posterior mass, whatever the data.
        """
        h = self._model(cls, implementation, **kw)
        h.startprob_ = np.array([1.0, 0.0, 0.0])
        h.transmat_ = np.eye(3)
        h.means_ = self.means.astype(float)
        h.covars_ = self.covars
        return h

    def _around_first_state(self):
        lengths = [10] * 10
        X = self.means[0] + self.prng.randn(sum(lengths), self.n_features)
        return X, lengths

    @pytest.mark.parametrize("implementation", ["scaling", "log"])
    @pytest.mark.parametrize("params", ["stmc", "mc"])
    def test_state_without_mass_keeps_its_mean_and_covariance(
        self, implementation, params
    ):
        """
        After one iteration, a state with no posterior mass has the mean and
        the covariance it started with, to the bit, and the state with mass
        has what the M-step as written gives. A tied model keeps the two
        means and estimates its covariance from the state with mass. The
        fits run under ``np.errstate(all="ignore")``, so the test reads the
        values and not a floating-point warning.
        """
        X, lengths = self._around_first_state()
        h = self._first_state_only(implementation, n_iter=1, params=params)
        ref = self._first_state_only(
            implementation, _MStepAsWritten, n_iter=1, params=params
        )
        start_means = np.asarray(h.means_).copy()
        start_covars = h._covars_.copy()
        with np.errstate(all="ignore"):
            h.fit(X, lengths)
            ref.fit(X, lengths)
        means, ref_means = np.asarray(h.means_), np.asarray(ref.means_)
        _same_bytes(means[1:], start_means[1:])
        _same_bytes(means[0], ref_means[0])
        _same_bytes(h.startprob_, ref.startprob_)
        _same_bytes(h.transmat_, ref.transmat_)
        if self.covariance_type == "tied":
            centred = X - X.mean(axis=0)
            assert_allclose(
                h._covars_,
                (h.covars_prior + centred.T @ centred) / len(X),
                rtol=1e-9,
            )
        else:
            _same_bytes(h._covars_[1:], start_covars[1:])
            _same_bytes(h._covars_[0], ref._covars_[0])

    @pytest.mark.parametrize("implementation", ["scaling", "log"])
    def test_state_without_mass_sets_no_floating_point_flag(
        self, implementation
    ):
        """
        Under ``np.errstate(all="raise")`` a fit in which two states get no
        posterior mass returns, with every parameter finite and the two
        states' means as they started.
        """
        X, lengths = self._around_first_state()
        h = self._first_state_only(implementation, params="mc")
        start_means = np.asarray(h.means_).copy()
        with np.errstate(all="raise"):
            h.fit(X, lengths)
        means = np.asarray(h.means_)
        _same_bytes(means[1:], start_means[1:])
        for value in (means, h._covars_, list(h.monitor_.history)):
            assert np.isfinite(value).all()
        assert np.isfinite(h.score(X, lengths))

    @pytest.mark.parametrize("implementation", ["scaling", "log"])
    @pytest.mark.parametrize("params", ["stmc", "stm", "stc"])
    @pytest.mark.parametrize(
        "priors", [False, True], ids=["default", "priors"]
    )
    def test_fit_with_mass_in_every_state_is_the_m_step_as_written(
        self, implementation, params, priors
    ):
        """
        When every state has posterior mass, the fitted arrays and the
        history equal, to the bit, those of the M-step with every division
        taken as written. The priors are those of ``test_fit_with_priors``.
        """
        kw = {}
        if priors:
            extra = self.n_features * (
                self.covariance_type in ("full", "tied")
            )
            kw = {
                "means_prior": self.means,
                "means_weight": 2.0,
                "covars_prior": self.covars,
                "covars_weight": 2.0 + extra,
            }
            if self.covariance_type == "spherical":
                kw["covars_prior"] = np.asarray(self.covars)[:, None]
        lengths = [10] * 6
        states = np.repeat(np.arange(3), 20)
        X = self.means[states] + self.prng.randn(60, self.n_features)
        fitted = []
        for cls in (hmm.GaussianHMM, _MStepAsWritten):
            h = self._model(
                cls,
                implementation,
                params=params,
                n_iter=5,
                tol=-np.inf,
                **kw,
            )
            h.startprob_ = self.startprob
            h.transmat_ = self.transmat
            h.means_ = self.means.astype(float)
            h.covars_ = self.covars
            fitted.append(h.fit(X, lengths))
        h, ref = fitted
        assert h.monitor_.iter == 5
        assert np.isfinite(h.means_).all()
        for name in ("means_", "_covars_", "startprob_", "transmat_"):
            _same_bytes(getattr(h, name), getattr(ref, name))
        _same_bytes(list(h.monitor_.history), list(ref.monitor_.history))

    @pytest.mark.parametrize("implementation", ["scaling", "log"])
    def test_state_without_mass_takes_a_weighted_prior_mean(
        self, implementation
    ):
        """
        With a ``means_weight`` above zero a state with no posterior mass
        takes ``means_prior``, as the M-step as written gives it.
        """
        X, lengths = self._around_first_state()
        kw = {
            "n_iter": 1,
            "params": "stm",
            "means_prior": self.means[::-1],
            "means_weight": 2.0,
        }
        h = self._first_state_only(implementation, **kw)
        ref = self._first_state_only(implementation, _MStepAsWritten, **kw)
        h.fit(X, lengths)
        ref.fit(X, lengths)
        _same_bytes(h.means_, ref.means_)
        assert_array_equal(np.asarray(h.means_)[1:], self.means[::-1][1:])


class TestGaussianHMMWithSphericalCovars(GaussianHMMTestMixin):
    covariance_type = "spherical"

    @pytest.mark.parametrize("implementation", ["scaling", "log"])
    def test_issue_385(self, implementation):
        model = hmm.GaussianHMM(n_components=2, covariance_type="spherical")
        model.startprob_ = np.array([0.6, 0.4])
        model.transmat_ = np.array([[0.4, 0.6], [0.9, 0.1]])
        model.means_ = np.array([[3.0], [5.0]])
        model.covars_ = np.array([[[[4.0]]], [[[3.0]]]])

        # An n_features set by hand is used; without it, the count comes
        # from means_ (test_covars_before_n_features).
        model.n_features = 1
        _ = model.covars_
        # Make sure covariance is of correct format - the spherical case would
        # throw an exception here.
        model.sample(1000)

    @pytest.mark.parametrize("implementation", ["scaling", "log"])
    def test_fit_startprob_and_transmat(self, implementation):
        self.test_fit(implementation, "st")

    @pytest.mark.parametrize("implementation", ["scaling", "log"])
    def test_underflow_from_scaling(self, implementation):
        # Setup an ill-conditioned dataset
        data1 = self.prng.normal(0, 1, 100).tolist()
        data2 = self.prng.normal(5, 1, 100).tolist()
        data3 = self.prng.normal(0, 1, 100).tolist()
        data4 = self.prng.normal(5, 1, 100).tolist()
        data = np.concatenate([data1, data2, data3, data4])
        # Insert an outlier
        data[40] = 10000
        data2d = data[:, None]
        lengths = [len(data2d)]
        h = hmm.GaussianHMM(
            2,
            n_iter=100,
            verbose=True,
            covariance_type=self.covariance_type,
            implementation=implementation,
            init_params="",
        )
        h.startprob_ = [0.0, 1]
        h.transmat_ = [[0.4, 0.6], [0.6, 0.4]]
        h.means_ = [[0], [5]]
        h.covars_ = [[1], [1]]
        # With "scaling", the iterations whose forward pass underflows on
        # the outlier compute the sequence with the log functions.
        h.fit(data2d, lengths)
        for value in (
            h.startprob_,
            h.transmat_,
            h.means_,
            h.covars_,
            list(h.monitor_.history),
        ):
            assert np.isfinite(value).all()

    @pytest.mark.parametrize("implementation", ["scaling", "log"])
    def test_state_without_mass_keeps_the_variance_of_the_data_start(
        self, implementation
    ):
        """
        The covariance start stores one value per state and feature; a state
        with no posterior mass keeps that value as its one variance.
        """
        X, lengths = self._around_first_state()
        h = hmm.GaussianHMM(
            3,
            "spherical",
            implementation=implementation,
            init_params="c",
            n_iter=1,
        )
        h.startprob_ = np.array([1.0, 0.0, 0.0])
        h.transmat_ = np.eye(3)
        h.means_ = self.means.astype(float)
        with np.errstate(all="ignore"):
            h.fit(X, lengths)
        start = (np.cov(X.T) + h.min_covar * np.eye(3)).mean()
        assert h._covars_.shape == (3,)
        assert_array_equal(h._covars_[1:], [start, start])

    @pytest.mark.parametrize(
        "row", [[0.5, 2.0], [1.0, np.nan]], ids=["unequal", "nan"]
    )
    def test_per_feature_variances_that_differ_raise(self, row):
        """
        A ``covars_`` of shape ``(n_components, n_features)`` with unequal
        values in a row raises ``ValueError``; a NaN equals only a NaN.
        """
        h = hmm.GaussianHMM(2, "spherical")
        with pytest.raises(
            ValueError, match="must hold one value in each row"
        ):
            h.covars_ = np.array([row, row])

    @pytest.mark.parametrize(
        "value", [0.5, np.nan, np.inf], ids=["finite", "nan", "inf"]
    )
    def test_per_feature_variances_that_are_equal_are_kept(self, value):
        """
        A ``covars_`` of shape ``(n_components, n_features)`` whose rows
        each hold one value is stored as given, and ``covars_`` and
        ``score`` are those of the model given one value per state. A row
        of NaN or of infinity is stored too; ``score`` refuses it, naming
        ``covars_``.
        """
        given = np.array([[value, value], [2.0, 2.0]])
        X = np.random.RandomState(3).normal(size=(30, 2))

        def model(covars):
            h = hmm.GaussianHMM(2, "spherical")
            h.startprob_ = np.array([0.6, 0.4])
            h.transmat_ = np.array([[0.7, 0.3], [0.4, 0.6]])
            h.means_ = np.array([[0.0, 0.0], [3.0, 3.0]])
            h.covars_ = covars
            return h

        h = model(given)
        assert _dtype_shape_bytes(h._covars_) == _dtype_shape_bytes(given)
        if np.isfinite(value):
            expected = model(np.array([value, 2.0]))
            assert _dtype_shape_bytes(h.covars_) == _dtype_shape_bytes(
                expected.covars_
            )
            assert _dtype_shape_bytes(h.score(X)) == _dtype_shape_bytes(
                expected.score(X)
            )
        else:
            with (
                np.errstate(all="ignore"),
                pytest.raises(ValueError, match="covars_"),
            ):
                h.score(X)


class TestGaussianHMMWithDiagonalCovars(GaussianHMMTestMixin):
    covariance_type = "diag"

    @pytest.mark.parametrize("implementation", ["scaling", "log"])
    def test_covars_floor_applies_to_a_kept_variance(self, implementation):
        """
        ``covars_floor`` raises the variances a state with no posterior mass
        keeps, as it raises the updated ones.
        """
        X, lengths = self._around_first_state()
        h = self._first_state_only(implementation, n_iter=1, covars_floor=0.5)
        assert (h._covars_ < 0.5).all()
        with np.errstate(all="ignore"):
            h.fit(X, lengths)
        assert_array_equal(h._covars_[1:], np.full((2, 3), 0.5))

    @pytest.mark.parametrize("implementation", ["scaling", "log"])
    def test_covar_is_writeable(self, implementation):
        h = hmm.GaussianHMM(
            n_components=1,
            covariance_type="diag",
            init_params="c",
            implementation=implementation,
        )
        X = self.prng.normal(size=(1000, 5))
        h._init(X, 1000)

        # np.diag returns a read-only view of the array in NumPy 1.9.X.
        # Make sure this doesn't prevent us from fitting an HMM with
        # diagonal covariance matrix. See PR#44 on GitHub for details
        # and discussion.
        assert h._covars_.flags["WRITEABLE"]

    @pytest.mark.parametrize("implementation", ["scaling", "log"])
    def test_fit_left_right(self, implementation):
        transmat = np.zeros((self.n_components, self.n_components))

        # Left-to-right: each state is connected to itself and its
        # direct successor.
        for i in range(self.n_components):
            if i == self.n_components - 1:
                transmat[i, i] = 1.0
            else:
                transmat[i, i] = transmat[i, i + 1] = 0.5

        # Always start in first state
        startprob = np.zeros(self.n_components)
        startprob[0] = 1.0

        lengths = [10, 8, 1]
        X = self.prng.rand(sum(lengths), self.n_features)

        h = hmm.GaussianHMM(
            self.n_components,
            covariance_type="diag",
            params="mct",
            init_params="cm",
            implementation=implementation,
        )
        h.startprob_ = startprob.copy()
        h.transmat_ = transmat.copy()
        h.fit(X)

        assert (h.startprob_[startprob == 0.0] == 0.0).all()
        assert (h.transmat_[transmat == 0.0] == 0.0).all()

        posteriors = h.predict_proba(X)
        assert not np.isnan(posteriors).any()
        assert_allclose(posteriors.sum(axis=1), 1.0)

        score, _state_sequence = h.decode(X, algorithm="viterbi")
        assert np.isfinite(score)


class TestGaussianHMMWithTiedCovars(GaussianHMMTestMixin):
    covariance_type = "tied"


class TestGaussianHMMWithFullCovars(GaussianHMMTestMixin):
    covariance_type = "full"


def _weighted_covariance(model, X, lengths):
    """
    The covariance the M-step formula gives when only covariances are fitted:
    the state posteriors of the start weight the deviations from its means.
    """
    gamma = model.predict_proba(X, lengths)
    centred = X[:, None, :] - model.means_[None]
    mass = gamma.sum(axis=0)
    prior = model.covars_prior
    if model.covariance_type in ("spherical", "diag"):
        spread = np.einsum("tk,tki->ki", gamma, centred**2)
        diag = (prior + spread) / mass[:, None]
        return (
            diag.mean(axis=1)
            if (model.covariance_type == "spherical")
            else diag
        )
    outer = np.einsum("tk,tki,tkj->kij", gamma, centred, centred)
    if model.covariance_type == "full":
        return (prior + outer) / mass[:, None, None]
    return (prior + outer.sum(axis=0)) / mass.sum()


@pytest.mark.parametrize("implementation", ["scaling", "log"])
@pytest.mark.parametrize(
    "covariance_type", ["spherical", "diag", "full", "tied"]
)
def test_covariance_only_fit_is_the_weighted_covariance(
    covariance_type, implementation
):
    rs = np.random.RandomState(3)
    nc, nf = 2, 2
    lengths = [30, 20]
    X = rs.normal(size=(sum(lengths), nf)) + rs.randint(0, 2, (50, 1)) * 3
    model = hmm.GaussianHMM(
        nc,
        covariance_type,
        params="c",
        init_params="",
        n_iter=1,
        implementation=implementation,
    )
    model.startprob_ = np.array([0.6, 0.4])
    model.transmat_ = np.array([[0.7, 0.3], [0.2, 0.8]])
    model.means_ = np.array([[0.0, 0.5], [3.0, 3.5]])
    model.covars_ = {
        "spherical": np.array([1.5, 2.0]),
        "diag": np.array([[1.5, 1.0], [2.0, 0.5]]),
        "full": np.array(
            [[[1.5, 0.2], [0.2, 1.0]], [[2.0, -0.3], [-0.3, 0.5]]]
        ),
        "tied": np.array([[1.5, 0.2], [0.2, 1.0]]),
    }[covariance_type]
    expected = _weighted_covariance(model, X, lengths)

    model.fit(X, lengths)

    fitted = model._covars_
    if covariance_type == "spherical" and fitted.ndim == 2:
        # One variance per state, repeated over the features.
        expected = expected[:, None]
    assert_allclose(
        fitted, np.broadcast_to(expected, fitted.shape), rtol=1e-10
    )


def _first_state_start(covariance_type):
    """
    Means and covariances for three states and three features, and 100
    samples around the first state's mean.
    """
    prng = np.random.RandomState(10)
    means = prng.randint(-20, 20, (3, 3)).astype(float)
    covars = np.asarray(
        make_covar_matrix(covariance_type, 3, 3, random_state=prng)
    )
    X = means[0] + prng.randn(100, 3)
    return means, covars, X


def _first_state_only_fits(covariance_type, implementation, start, **kw):
    """
    One iteration of a model that starts in its first state and never
    leaves it, by the package and by the M-step as written.
    """
    means, covars, X = start
    fitted = []
    for cls in (hmm.GaussianHMM, _MStepAsWritten):
        h = cls(
            3,
            covariance_type,
            implementation=implementation,
            init_params="",
            n_iter=1,
            **kw,
        )
        h.startprob_ = np.array([1.0, 0.0, 0.0])
        h.transmat_ = np.eye(3)
        h.means_ = means
        h.covars_ = covars
        fitted.append(h.fit(X, [10] * 10))
    return fitted


@pytest.mark.parametrize("implementation", ["scaling", "log"])
@pytest.mark.parametrize("covariance_type", ["spherical", "diag"])
def test_mean_entries_without_weight_keep_their_value(
    covariance_type, implementation
):
    """
    ``means_weight`` given per feature, zero for the second: in a state
    with no posterior mass the second mean keeps its value and the others
    take ``means_prior``. A diag model keeps the second variance of that
    state and gives the others what the M-step as written gives; a
    spherical model keeps the state's one variance. The fits run under
    ``np.errstate(all="ignore")``.
    """
    start = _first_state_start(covariance_type)
    means, covars, _ = start
    prior = means[::-1]
    with np.errstate(all="ignore"):
        h, ref = _first_state_only_fits(
            covariance_type,
            implementation,
            start,
            means_prior=prior,
            means_weight=np.array([2.0, 0.0, 2.0]),
        )
    fitted_means = np.asarray(h.means_)
    assert_array_equal(fitted_means[1:, 1], means[1:, 1])
    assert_array_equal(fitted_means[1:, [0, 2]], prior[1:, [0, 2]])
    _same_bytes(fitted_means[0], np.asarray(ref.means_)[0])
    if covariance_type == "diag":
        assert_array_equal(h._covars_[1:, 1], covars[1:, 1])
        _same_bytes(h._covars_[:, [0, 2]], ref._covars_[:, [0, 2]])
    else:
        assert_array_equal(h._covars_[1:], covars[1:])
    _same_bytes(h._covars_[0], ref._covars_[0])


@pytest.mark.parametrize("implementation", ["scaling", "log"])
@pytest.mark.parametrize("covariance_type", ["spherical", "diag", "tied"])
def test_covariance_only_fit_leaves_a_state_without_mass_to_the_update(
    covariance_type, implementation
):
    """
    With ``"c"`` and not ``"m"`` in ``params`` no mean is divided: the
    covariance of a state with no posterior mass is what the M-step as
    written gives, a finite value for these covariance types, and for
    "spherical" and "diag" ``covars_prior`` over the floor of the
    denominator, 1e-5.
    """
    start = _first_state_start(covariance_type)
    means = start[0]
    h, ref = _first_state_only_fits(
        covariance_type, implementation, start, params="stc"
    )
    assert np.isfinite(h._covars_).all()
    _same_bytes(h._covars_, ref._covars_)
    _same_bytes(h.means_, means)
    if covariance_type != "tied":
        expected = h.covars_prior / 1e-5
        assert_array_equal(
            h._covars_[1:], np.broadcast_to(expected, h._covars_[1:].shape)
        )


def test_means_give_n_features_on_every_check():
    """
    ``means_`` gives the number of features on every check: a fitted model
    whose ``means_`` and ``covars_`` are both replaced for another number of
    features scores as a model built with them, and ``aic`` is the same
    before and after a ``score``, which leaves ``n_features`` as it was.
    """
    rs = np.random.RandomState(10)
    X = rs.normal(size=(20, 2))
    fitted = hmm.GaussianHMM(2, "diag", random_state=0).fit(X[:, :1])
    built = hmm.GaussianHMM(2, "diag")
    for model in (fitted, built):
        model.startprob_ = np.array([0.6, 0.4])
        model.transmat_ = np.array([[0.7, 0.3], [0.4, 0.6]])
        model.means_ = np.array([[0.0, 0.0], [3.0, 3.0]])
        model.covars_ = np.ones((2, 2))
    assert fitted.n_features == 1
    aic = fitted.aic(X)
    assert fitted.score(X) == built.score(X)
    assert fitted.n_features == 1
    assert fitted.aic(X) == aic


STALE_COVARS = {
    "spherical": np.array([1.5, 2.0]),
    "diag": np.ones((2, 2)),
    "full": np.array([np.eye(2), np.eye(2)]),
    "tied": np.eye(2),
}


def _stale(covariance_type):
    """
    A model fitted on one feature whose parameters were then replaced for
    two, and ``X`` with two features.
    """
    X = np.random.RandomState(10).normal(size=(20, 2))
    model = hmm.GaussianHMM(2, covariance_type, random_state=0)
    model.fit(X[:, :1])
    model.startprob_ = np.array([0.6, 0.4])
    model.transmat_ = np.array([[0.7, 0.3], [0.4, 0.6]])
    model.means_ = np.array([[0.0, 0.0], [3.0, 3.0]])
    model.covars_ = STALE_COVARS[covariance_type]
    return model, X


@pytest.mark.parametrize(
    "read",
    [
        lambda h, X: h.aic(X),
        lambda h, X: h.bic(X),
        lambda h, X: h.covars_.tobytes(),
    ],
    ids=["aic", "bic", "covars_"],
)
@pytest.mark.parametrize("covariance_type", list(STALE_COVARS))
def test_means_give_n_features_before_any_prediction(covariance_type, read):
    """
    Once ``means_`` is set it gives the number of features, not an
    ``n_features`` left from an earlier fit: ``aic``, ``bic`` and
    ``covars_`` are the same before any prediction and after one, and
    ``sample`` draws as many features as ``means_`` has.
    """
    model, X = _stale(covariance_type)
    before = read(model, X)
    model.score(X)
    assert read(model, X) == before
    model, X = _stale(covariance_type)
    assert model.sample(3, random_state=0)[0].shape == (3, 2)


@pytest.mark.parametrize("covariance_type", list(STALE_COVARS))
def test_fit_after_a_score_refuses_a_stale_width_as_fit_alone(covariance_type):
    """
    A ``score`` leaves nothing for a later ``fit``: a model whose
    ``means_`` and ``covars_`` were replaced for another number of
    features than it was fitted on refuses ``X`` of the new width in
    ``fit``, with or without a ``score`` before it.
    """
    for score_first in (False, True):
        model, X = _stale(covariance_type)
        model.init_params = ""
        if score_first:
            model.score(X)
        with pytest.raises(
            ValueError, match="Unexpected number of dimensions"
        ):
            model.fit(X)


def test_X_check_reads_means_not_a_stale_n_features():
    """
    The check of ``X`` takes the number of features from ``means_``, not
    from an ``n_features`` left from an earlier fit: without ``_check``
    running, ``X`` as wide as ``means_`` passes and ``X`` as wide as the
    stale ``n_features`` is refused.
    """
    X = np.random.RandomState(10).normal(size=(20, 2))
    model = hmm.GaussianHMM(2, "diag")
    model.n_features = 1
    model.means_ = np.array([[0.0, 0.0], [3.0, 3.0]])
    model.covars_ = np.ones((2, 2))
    model._check_X(X)
    with pytest.raises(ValueError, match="X must have"):
        model._check_X(X[:, :1])
    assert model.n_features == 1


def test_prediction_refuses_one_column_after_a_two_feature_fit():
    """
    A model fitted on two features refuses ``X`` with one column, naming
    ``X``, instead of returning states.
    """
    X = np.random.RandomState(10).normal(size=(100, 2))
    model = hmm.GaussianHMM(n_components=2, random_state=0).fit(X)
    with pytest.raises(ValueError, match="X must have n_features=2"):
        model.predict(np.zeros((4, 1)))


@pytest.mark.parametrize("covariance_type", ["spherical", "diag"])
def test_object_means_score_as_float(covariance_type):
    """
    A ``means_`` of object dtype holding numbers scores as the same values
    as floats do. (``full`` and ``tied`` pass ``means_`` to SciPy's
    ``solve_triangular``, which deprecates object arrays.)
    """
    X = np.random.RandomState(10).normal(size=(10, 2))
    h = hmm.GaussianHMM(2, covariance_type)
    h.startprob_ = np.array([0.6, 0.4])
    h.transmat_ = np.array([[0.7, 0.3], [0.4, 0.6]])
    h.means_ = np.array([[0.0, 1.0], [3.0, -2.0]])
    h.covars_ = (
        np.ones(2) if covariance_type == "spherical" else np.ones((2, 2))
    )
    expected = h.score(X)
    h.means_ = np.array([[0, 1], [3, -2]], dtype=object)
    assert h.score(X) == expected


@pytest.mark.parametrize("covariance_type", ["spherical", "diag"])
def test_fit_refuses_overflowing_start_covariance(covariance_type):
    """
    A sample so large that its covariance overflows gives an infinite
    starting ``covars_``: ``fit`` refuses it, naming it, as ``full`` and
    ``tied`` refuse it in the Cholesky factorization.
    """
    X = np.random.RandomState(10).normal(size=(20, 2)) * 1e155
    # means_ set, so k-means (whose distances overflow too) is not run.
    h = hmm.GaussianHMM(2, covariance_type, init_params="stc", random_state=0)
    h.means_ = X[:2]
    with np.errstate(all="ignore"), pytest.raises(ValueError, match="covars_"):
        h.fit(X)


@pytest.mark.parametrize(
    "given",
    [
        lambda h, X: h.fit(X).set_params(n_components=3),
        lambda h, X: setattr(h, "means_", np.zeros(3)) or h,
    ],
    ids=["fitted-then-3-states", "1-D-means_"],
)
@pytest.mark.parametrize("covariance_type", list(STALE_COVARS))
def test_fit_starting_means_replaces_means_of_another_shape(
    covariance_type, given
):
    """
    With ``"m"`` in ``init_params``, ``fit`` replaces a ``means_`` whose
    shape does not fit the model, as after a change of ``n_components``,
    and fits as a model without it.
    """
    X = np.random.RandomState(10).normal(size=(40, 2))
    model = given(
        hmm.GaussianHMM(2, covariance_type, random_state=0, n_iter=5), X
    )
    expected = hmm.GaussianHMM(
        model.n_components, covariance_type, random_state=0, n_iter=5
    ).fit(X)
    model.fit(X)
    assert model.monitor_.history == expected.monitor_.history
    assert model.means_.tobytes() == expected.means_.tobytes()
    assert model._covars_.tobytes() == expected._covars_.tobytes()


@pytest.mark.parametrize(
    "n_features", [2, 1], ids=["two-features", "one-feature"]
)
@pytest.mark.parametrize(
    "covariance_type", ["spherical", "diag", "full", "tied"]
)
def test_model_rebuilt_from_another_predicts_as_it(
    covariance_type, n_features
):
    """
    A model given the ``startprob_``, ``transmat_``, ``means_`` and
    ``covars_`` of a fitted one predicts as it and gives the same score.
    """
    X = np.random.RandomState(10).normal(size=(100, n_features))
    model = hmm.GaussianHMM(3, covariance_type, random_state=0).fit(X)
    copy = hmm.GaussianHMM(3, covariance_type)
    copy.startprob_ = model.startprob_
    copy.transmat_ = model.transmat_
    copy.means_ = model.means_
    copy.covars_ = model.covars_
    assert_array_equal(copy.predict(X), model.predict(X))
    assert _dtype_shape_bytes(copy.score(X)) == _dtype_shape_bytes(
        model.score(X)
    )


@pytest.mark.parametrize(
    "covariance_type, covars, form",
    [
        (
            "spherical",
            [np.diag([1.0, 2.0]), np.diag([1.0, 2.0])],
            "multiples of the identity",
        ),
        (
            "spherical",
            [[[1.0, 0.5], [0.5, 1.0]], np.eye(2)],
            "multiples of the identity",
        ),
        ("diag", [[[1.0, 0.5], [0.5, 1.0]], np.eye(2)], "diagonal"),
        (
            "tied",
            [np.eye(2), 2.0 * np.eye(2)],
            "the same matrix for every state",
        ),
    ],
    ids=[
        "spherical-unequal-diagonal",
        "spherical-off-diagonal",
        "diag-off-diagonal",
        "tied-unequal-states",
    ],
)
def test_full_matrices_without_the_type_form_raise(
    covariance_type, covars, form
):
    """
    Matrices of shape ``(n_components, n_features, n_features)`` given to
    a ``spherical``, ``diag`` or ``tied`` model raise ``ValueError``
    naming the type's form when they do not have it and the test of the
    type's own layout refuses them.
    """
    h = hmm.GaussianHMM(2, covariance_type)
    with pytest.raises(
        ValueError,
        match=rf"'{covariance_type}' covars of shape "
        rf"\(n_components, n_dim, n_dim\) must be {form}",
    ):
        h.covars_ = np.array(covars)


@pytest.mark.parametrize(
    "matrix, means, startprob, transmat",
    [
        ([[2.0]], [[0.0]], [1.0], [[1.0]]),
        (
            [[1.0, 1.0 + 1e-6], [1.0 + 1e-6, 1.0 + 3e-6]],
            [[0.0, 0.0], [2.0, 2.0]],
            [0.6, 0.4],
            [[0.7, 0.3], [0.4, 0.6]],
        ),
    ],
    ids=["one-feature", "rows-nearly-constant"],
)
def test_tied_stack_of_one_matrix_scores_as_the_matrix(
    matrix, means, startprob, transmat
):
    """
    A ``tied`` model with as many states as features, given its matrix once
    per state as ``covars_`` returns it, stores the one matrix, and scores,
    predicts and decodes as the model given the matrix. The matrices are
    ones whose stack the ``tied`` test of a symmetric matrix also accepts.
    """
    matrix = np.array(matrix)
    nc = len(means)

    def model(covars):
        h = hmm.GaussianHMM(nc, "tied", init_params="")
        h.startprob_ = np.array(startprob)
        h.transmat_ = np.array(transmat)
        h.means_ = np.array(means)
        h.covars_ = covars
        return h

    expected = model(matrix)
    X, _ = expected.sample(40, random_state=0)
    h = model(np.tile(matrix, (nc, 1, 1)))
    pairs = [
        (h._covars_, expected._covars_),
        (h.covars_, expected.covars_),
        (h.score(X), expected.score(X)),
        (h.predict_proba(X), expected.predict_proba(X)),
        *zip(h.decode(X), expected.decode(X), strict=True),
        *zip(
            h.decode(X, algorithm="map"),
            expected.decode(X, algorithm="map"),
            strict=True,
        ),
    ]
    for got, want in pairs:
        assert _dtype_shape_bytes(got) == _dtype_shape_bytes(want)


def test_tied_stack_the_tied_test_accepts_is_stored_as_given():
    """
    A stack of one matrix that is not symmetric, given to a ``tied`` model
    with as many states as features, is stored as given and scores as
    before when the ``tied`` test of the stack accepts it (its rows are
    constant, and newer scipy batches the eigenvalues), and raises
    ``ValueError`` when that test refuses it.
    """
    stack = np.tile([[3.0, 3.0], [1.0, 1.0]], (2, 1, 1))
    X = np.random.RandomState(0).normal(size=(20, 2))

    def model():
        h = hmm.GaussianHMM(2, "tied", init_params="")
        h.startprob_ = np.array([0.6, 0.4])
        h.transmat_ = np.array([[0.7, 0.3], [0.4, 0.6]])
        h.means_ = np.zeros((2, 2))
        return h

    h = model()
    try:
        _utils._validate_covars(stack, "tied", 2)
    except ValueError:
        with pytest.raises(
            ValueError, match="'tied' covars must be symmetric, positive-def"
        ):
            h.covars_ = stack
        return
    h.covars_ = stack
    assert _dtype_shape_bytes(h._covars_) == _dtype_shape_bytes(stack)
    # The model as stored before, past the setter.
    expected = model()
    expected._covars_ = stack.copy()
    assert _dtype_shape_bytes(h.score(X)) == _dtype_shape_bytes(
        expected.score(X)
    )


@pytest.mark.parametrize(
    "covariance_type", ["spherical", "diag", "full", "tied"]
)
def test_covars_of_an_unknown_covariance_type_raise(covariance_type):
    """
    A fitted model whose ``covariance_type`` is then set to an unknown value
    raises ``ValueError`` naming the four types on reading ``covars_``,
    ``hasattr`` included; ``score`` raises the type check's ``ValueError``
    and ``fit`` raises ``KeyError``.
    """
    X = np.random.RandomState(10).normal(size=(100, 2))
    model = hmm.GaussianHMM(3, covariance_type, random_state=0).fit(X)
    model.covariance_type = "bad"
    message = "covariance_type must be one of 'spherical', 'tied', 'diag'"
    with pytest.raises(ValueError, match=message):
        _ = model.covars_
    with pytest.raises(ValueError, match=message):
        hasattr(model, "covars_")
    # The type check's message: its set of types prints in a per-process
    # order.
    with pytest.raises(
        ValueError, match="covariance_type must be one of frozenset"
    ):
        model.score(X)
    with pytest.raises(KeyError, match="bad"):
        model.fit(X)
