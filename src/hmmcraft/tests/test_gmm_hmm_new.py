import copy
import itertools
import logging
import warnings
from typing import Any

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_less
from scipy import linalg
from sklearn.utils import check_random_state

from .. import hmm
from ..hmm import GMMHMM
from . import assert_log_likelihood_increasing, normalized
from .test_gmm_hmm import create_random_gmm


def sample_from_parallelepiped(low, high, n_samples, random_state):
    (n_features,) = low.shape
    X = np.zeros((n_samples, n_features))
    for i in range(n_features):
        X[:, i] = random_state.uniform(low[i], high[i], n_samples)
    return X


def prep_params(
    n_comps, n_mix, n_features, covar_type, low, high, random_state
):
    # the idea is to generate ``n_comps`` bounding boxes and then
    # generate ``n_mix`` mixture means in each of them

    dim_lims = np.zeros((n_comps + 1, n_features))

    # this generates a sequence of coordinates, which are then used as
    # vertices of bounding boxes for mixtures
    dim_lims[1:] = np.cumsum(
        random_state.uniform(low, high, (n_comps, n_features)), axis=0
    )

    means = np.zeros((n_comps, n_mix, n_features))
    for i, (left, right) in enumerate(itertools.pairwise(dim_lims)):
        means[i] = sample_from_parallelepiped(left, right, n_mix, random_state)

    startprob = np.zeros(n_comps)
    startprob[0] = 1

    transmat = normalized(
        random_state.uniform(size=(n_comps, n_comps)), axis=1
    )

    if covar_type == "spherical":
        covs = random_state.uniform(0.1, 5, size=(n_comps, n_mix))
    elif covar_type == "diag":
        covs = random_state.uniform(0.1, 5, size=(n_comps, n_mix, n_features))
    elif covar_type == "tied":
        covs = np.zeros((n_comps, n_features, n_features))
        for i in range(n_comps):
            low = random_state.uniform(-2, 2, (n_features, n_features))
            covs[i] = low.T @ low
    elif covar_type == "full":
        covs = np.zeros((n_comps, n_mix, n_features, n_features))
        for i in range(n_comps):
            for j in range(n_mix):
                low = random_state.uniform(
                    -2, 2, size=(n_features, n_features)
                )
                covs[i, j] = low.T @ low
    else:
        raise ValueError(f"unknown covariance type {covar_type!r}")

    weights = normalized(random_state.uniform(size=(n_comps, n_mix)), axis=1)

    return covs, means, startprob, transmat, weights


class _MStepAsWritten(GMMHMM):
    """
    The M-step with every division taken as written, whatever the mass of a
    component: the reference for fits in which every component has mass,
    for the results a component without mass gets where its covariance
    update is not 0 / 0, and for the weight rows that are not clipped.
    """

    def _non_finite_mstep_value(self):
        """As written: hmmlearn 0.3.3 read nothing after an M-step."""

    def _do_mstep(self, stats):
        super(GMMHMM, self)._do_mstep(stats)
        nf = self.n_features
        nm = self.n_mix
        # The priors as fit holds them for the M-step: arrays of the
        # shapes of _prior_shapes.
        prior = self._broadcast_priors
        lambdas, mus = prior["means_weight"], prior["means_prior"]

        if "w" in self.params:
            alphas_minus_one = prior["weights_prior"] - 1
            w_n = stats["post_mix_sum"] + alphas_minus_one
            w_d = (stats["post_sum"] + alphas_minus_one.sum(axis=1))[:, None]
            self.weights_ = w_n / w_d

        if "m" in self.params:
            m_n = stats["m_n"]
            m_d = stats["post_mix_sum"] + lambdas
            m_d[(self.weights_ == 0) & (m_n == 0).all(axis=-1)] = 1
            self.means_ = m_n / m_d[:, :, None]

        if "c" in self.params:
            centered_means = self.means_ - mus

            def outer_f(x):  # Outer product over features.
                return x[..., :, None] * x[..., None, :]

            if self.covariance_type == "full":
                centered_means_dots = outer_f(centered_means)

                psis_t = np.transpose(prior["covars_prior"], axes=(0, 1, 3, 2))
                nus = prior["covars_weight"]

                c_n = psis_t + lambdas[:, :, None, None] * centered_means_dots
                c_n += stats["c_n"]
                c_d = (stats["post_mix_sum"] + 1 + nus + nf + 1)[
                    :, :, None, None
                ]

            elif self.covariance_type == "diag":
                alphas = prior["covars_prior"]
                betas = prior["covars_weight"]
                centered_means2 = centered_means**2

                c_n = lambdas[:, :, None] * centered_means2 + 2 * betas
                c_n += stats["c_n"]
                c_d = stats["post_mix_sum"][:, :, None] + 1 + 2 * (alphas + 1)

            elif self.covariance_type == "spherical":
                centered_means_norm2 = np.einsum(
                    "...i,...i", centered_means, centered_means
                )

                alphas = prior["covars_prior"]
                betas = prior["covars_weight"]

                c_n = lambdas * centered_means_norm2 + 2 * betas
                c_n += stats["c_n"]
                c_d = nf * (stats["post_mix_sum"] + 1) + 2 * (alphas + 1)

            else:
                centered_means_dots = outer_f(centered_means)

                psis_t = np.transpose(prior["covars_prior"], axes=(0, 2, 1))
                nus = prior["covars_weight"]

                c_n = (
                    np.einsum("ij,ijkl->ikl", lambdas, centered_means_dots)
                    + psis_t
                )
                c_n += stats["c_n"]
                c_d = (stats["post_sum"] + nm + nus + nf + 1)[:, None, None]

            self.covars_ = c_n / c_d


FITTED = ("weights_", "means_", "covars_", "startprob_", "transmat_")


def _same_bytes(a, b):
    """Assert that two arrays have the same dtype, shape and bytes."""
    a, b = np.asarray(a), np.asarray(b)
    assert a.dtype == b.dtype
    assert a.shape == b.shape
    assert a.tobytes() == b.tobytes()


def _started(cls, covariance_type, implementation, **kw):
    """
    A model of three states and two mixtures whose start is set by hand
    (the values of ``GMMHMMTestMixin.new_hmm``; two features unless
    ``n_features`` is given), and 60 samples drawn from it in six sequences.
    """
    n_features = kw.pop("n_features", 2)
    prng = np.random.RandomState(14)
    covars, means, startprob, transmat, weights = prep_params(
        3, 2, n_features, covariance_type, 10, 15, prng
    )
    h = cls(
        n_components=3,
        n_mix=2,
        covariance_type=covariance_type,
        implementation=implementation,
        init_params="",
        **kw,
    )
    h.startprob_ = startprob
    h.transmat_ = transmat
    h.weights_ = weights
    h.means_ = means
    h.covars_ = covars
    lengths = [10] * 6
    X, _ = h.sample(sum(lengths), random_state=prng)
    return h, X, lengths


def _pair(covariance_type, implementation, **kw):
    """The model and its reference with the M-step as written."""
    h, X, lengths = _started(GMMHMM, covariance_type, implementation, **kw)
    ref, _, _ = _started(
        _MStepAsWritten, covariance_type, implementation, **kw
    )
    return h, ref, X, lengths


def _no_weight_on_second_component(*models):
    """
    The second mixture component of the first state gets a weight of exactly
    zero, so no posterior mass, whatever the data.
    """
    for h in models:
        weights = np.array(h.weights_)
        weights[0] = [1.0, 0.0]
        h.weights_ = weights


def _first_state_unreachable(*models):
    """No path enters the first state: it gets no posterior mass."""
    for h in models:
        h.startprob_ = np.array([0.0, 1.0, 0.0])
        h.transmat_ = np.array(
            [[0.0, 0.5, 0.5], [0.0, 0.5, 0.5], [0.0, 0.5, 0.5]]
        )


class GMMHMMTestMixin:
    covariance_type: str  # set by subclasses
    n_components = 3
    n_mix = 2
    n_features = 2
    low, high = 10, 15

    def new_hmm(self, implementation):
        prng = np.random.RandomState(14)
        covars, means, startprob, transmat, weights = prep_params(
            self.n_components,
            self.n_mix,
            self.n_features,
            self.covariance_type,
            self.low,
            self.high,
            prng,
        )
        h = GMMHMM(
            n_components=self.n_components,
            n_mix=self.n_mix,
            covariance_type=self.covariance_type,
            random_state=prng,
            implementation=implementation,
        )
        h.startprob_ = startprob
        h.transmat_ = transmat
        h.weights_ = weights
        h.means_ = means
        h.covars_ = covars
        return h

    @pytest.mark.parametrize("implementation", ["scaling", "log"])
    def test_check_bad_covariance_type(self, implementation):
        h = self.new_hmm(implementation)
        h.covariance_type = "bad_covariance_type"
        with pytest.raises(ValueError, match="covariance_type must be one of"):
            h._check()

    @pytest.mark.parametrize("implementation", ["scaling", "log"])
    def test_check_good_covariance_type(self, implementation):
        h = self.new_hmm(implementation)
        h._check()  # should not raise any errors

    @pytest.mark.parametrize(
        "means",
        [
            lambda m: m[:, 0],
            lambda m: m[:, 0, 0],
        ],
        ids=["2-D", "1-D"],
    )
    def test_means_of_wrong_ndim_raise(self, means):
        """
        Without ``n_features``, a ``means_`` that is not 3-D is refused with
        a message naming it, not read for the number of features.
        """
        h = self.new_hmm("log")
        h.means_ = means(h.means_)
        assert not hasattr(h, "n_features")
        with pytest.raises(ValueError, match="means_ must have shape"):
            h._check()

    @pytest.mark.parametrize("implementation", ["scaling", "log"])
    @pytest.mark.parametrize("name", ["means_", "covars_"])
    @pytest.mark.parametrize("bad", [np.nan, np.inf])
    def test_nonfinite_parameter_raises(self, name, implementation, bad):
        """
        A NaN or an infinity in ``means_`` or ``covars_`` is refused, naming
        it, also where hmmlearn 0.3.3 scored an infinite ``spherical`` or
        ``diag`` entry as a component that emits nothing.
        """
        h = self.new_hmm(implementation)
        X, _ = h.sample(10, random_state=0)
        value = getattr(h, name).astype(float)
        value.flat[0] = bad
        setattr(h, name, value)
        # Without the check the NaN arithmetic would warn; ignoring it lets
        # a missing refusal show as one.
        with np.errstate(all="ignore"), pytest.raises(ValueError, match=name):
            h.score(X)

    @pytest.mark.parametrize("implementation", ["scaling", "log"])
    def test_negative_weights_raise(self, implementation):
        """
        ``weights_`` rows that sum to 1 with a negative entry are refused,
        naming it.
        """
        h = self.new_hmm(implementation)
        X, _ = h.sample(10, random_state=0)
        h.weights_[0] = [1.5, -0.5]
        with (
            np.errstate(all="ignore"),
            pytest.raises(ValueError, match="weights_"),
        ):
            h.score(X)

    @pytest.mark.parametrize("method", ["score", "predict"])
    @pytest.mark.parametrize("n_columns", [1, 3])
    def test_prediction_refuses_X_of_another_n_features(
        self, n_columns, method
    ):
        """
        ``X`` with one column fewer or one more than the model's features is
        refused, naming ``X``.
        """
        h = self.new_hmm("log")
        X = np.random.RandomState(10).normal(size=(10, n_columns))
        with (
            np.errstate(all="ignore"),
            pytest.raises(ValueError, match="X must have"),
        ):
            getattr(h, method)(X)

    @pytest.mark.parametrize("implementation", ["scaling", "log"])
    def test_sample(self, implementation):
        n_samples = 1000
        h = self.new_hmm(implementation)
        X, states = h.sample(n_samples)
        assert X.shape == (n_samples, self.n_features)
        assert len(states) == n_samples

    @pytest.mark.parametrize("implementation", ["scaling", "log"])
    def test_init(self, implementation):
        n_samples = 1000
        h = self.new_hmm(implementation)
        X, _states = h.sample(n_samples)
        h._init(X, [n_samples])
        h._check()  # should not raise any errors

    @pytest.mark.parametrize("implementation", ["scaling", "log"])
    def test_score_samples_and_decode(self, implementation):
        n_samples = 1000
        h = self.new_hmm(implementation)
        X, states = h.sample(n_samples)

        _ll, posteriors = h.score_samples(X)
        assert_allclose(np.sum(posteriors, axis=1), np.ones(n_samples))

        _viterbi_ll, decoded_states = h.decode(X)
        assert_allclose(states, decoded_states)

    @pytest.mark.parametrize("implementation", ["scaling", "log"])
    def test_fit(self, implementation):
        n_iter = 5
        n_samples = 1000
        lengths = None
        h = self.new_hmm(implementation)
        X, _state_sequence = h.sample(n_samples)

        # Mess up the parameters and see if we can re-learn them.
        covs0, means0, priors0, trans0, weights0 = prep_params(
            self.n_components,
            self.n_mix,
            self.n_features,
            self.covariance_type,
            self.low,
            self.high,
            np.random.RandomState(15),
        )
        h.covars_ = covs0 * 100
        h.means_ = means0
        h.startprob_ = priors0
        h.transmat_ = trans0
        h.weights_ = weights0
        assert_log_likelihood_increasing(h, X, lengths, n_iter)

    @pytest.mark.parametrize("implementation", ["scaling", "log"])
    def test_fit_sparse_data(self, implementation):
        n_samples = 1000
        h = self.new_hmm(implementation)
        h.means_ *= 1000  # this will put gaussians very far apart
        X, _states = h.sample(n_samples)

        # Neither call may raise a ValueError saying that the array must
        # not contain infs or NaNs.
        h._init(X, [1000])
        h.fit(X)

    @pytest.mark.xfail
    @pytest.mark.parametrize("implementation", ["scaling", "log"])
    def test_fit_zero_variance(self, implementation):
        # Example from issue #2 on GitHub.
        # this data has singular covariance matrix
        X = np.asarray(
            [
                [7.15000000e02, 5.8500000e02, 0.00000000e00, 0.00000000e00],
                [7.15000000e02, 5.2000000e02, 1.04705811e00, -6.03696289e01],
                [7.15000000e02, 4.5500000e02, 7.20886230e-01, -5.27055664e01],
                [7.15000000e02, 3.9000000e02, -4.57946777e-01, -7.80605469e01],
                [7.15000000e02, 3.2500000e02, -6.43127441e00, -5.59954834e01],
                [7.15000000e02, 2.6000000e02, -2.90063477e00, -7.80220947e01],
                [7.15000000e02, 1.9500000e02, 8.45532227e00, -7.03294373e01],
                [7.15000000e02, 1.3000000e02, 4.09387207e00, -5.83621216e01],
                [7.15000000e02, 6.5000000e01, -1.21667480e00, -4.48131409e01],
            ]
        )

        h = self.new_hmm(implementation)
        h.fit(X)

    @pytest.mark.parametrize("implementation", ["scaling", "log"])
    def test_criterion(self, implementation):
        random_state = check_random_state(2013)
        m1 = self.new_hmm(implementation)
        # Spread the means out to make this easier
        m1.means_ *= 10

        X, _ = m1.sample(4000, random_state=random_state)
        aic = []
        bic = []
        ns = [2, 3, 4, 5]
        for n in ns:
            h = GMMHMM(
                n,
                n_mix=2,
                covariance_type=self.covariance_type,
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

    @pytest.mark.parametrize("implementation", ["scaling", "log"])
    @pytest.mark.parametrize("params", ["stmcw", "mc", "c"])
    def test_component_without_mass_keeps_its_covariance(
        self, implementation, params
    ):
        """
        After one iteration, a mixture component with no posterior mass has
        the covariance it started with, to the bit, and every other value
        is what the M-step as written gives: the other covariances, the
        weights, and the means, where the component's is 0 when the means
        are updated. A tied model has no covariance per component: its
        arrays are those of the M-step as written, all finite. The fits run
        under ``np.errstate(all="ignore")``, so the test reads the values
        and not a floating-point warning.
        """
        h, ref, X, lengths = _pair(
            self.covariance_type, implementation, n_iter=1, params=params
        )
        _no_weight_on_second_component(h, ref)
        start = np.array(h.covars_)
        with np.errstate(all="ignore"):
            h.fit(X, lengths)
            ref.fit(X, lengths)
        for name in ("weights_", "means_", "startprob_", "transmat_"):
            _same_bytes(getattr(h, name), getattr(ref, name))
            assert np.isfinite(getattr(h, name)).all()
        covars, ref_covars = np.array(h.covars_), np.array(ref.covars_)
        assert np.isfinite(covars).all()
        if self.covariance_type == "tied":
            _same_bytes(covars, ref_covars)
        else:
            _same_bytes(covars[0, 1], start[0, 1])
            others = np.ones(covars.shape[:2], dtype=bool)
            others[0, 1] = False
            _same_bytes(covars[others], ref_covars[others])
        if "m" in params:
            assert (np.asarray(h.means_)[0, 1] == 0).all()

    @pytest.mark.parametrize("implementation", ["scaling", "log"])
    def test_component_without_mass_reports_no_invalid_value(
        self, implementation
    ):
        """
        Under ``np.errstate(invalid="raise")`` a fit in which a component
        gets no posterior mass returns, with every parameter and the
        history finite, and the model scores. The zero weight's logarithm
        reports a division by zero at every E-step, so that report is
        ignored here.
        """
        h, X, lengths = _started(GMMHMM, self.covariance_type, implementation)
        _no_weight_on_second_component(h)
        with np.errstate(invalid="raise", divide="ignore"):
            h.fit(X, lengths)
            for name in FITTED:
                assert np.isfinite(getattr(h, name)).all()
            assert np.isfinite(list(h.monitor_.history)).all()
            assert np.isfinite(h.score(X, lengths))

    @pytest.mark.parametrize("implementation", ["scaling", "log"])
    @pytest.mark.parametrize("params", ["stmcw", "mc", "c"])
    @pytest.mark.parametrize(
        "priors", ["default", "priors", "weights-prior-below-one"]
    )
    def test_fit_with_mass_in_every_component_is_the_m_step_as_written(
        self, implementation, params, priors
    ):
        """
        When every component has posterior mass, the fitted arrays and the
        history equal, to the bit, those of the M-step with every division
        taken as written. The priors are the numbers of
        ``test_gmm_hmm_prior_shapes``. Under ``weights_prior=0.5`` every
        component has more mass than the 0.5 the prior takes from it, so
        no numerator of the weight update is negative and no weight is.
        """
        kw = {}
        if priors == "priors":
            kw = {
                "weights_prior": 2.0,
                "means_prior": 1.0,
                "means_weight": 2.0,
                "covars_prior": 1.0,
                "covars_weight": 2.0,
            }
        elif priors == "weights-prior-below-one":
            kw = {"weights_prior": 0.5}
        h, ref, X, lengths = _pair(
            self.covariance_type,
            implementation,
            n_iter=5,
            tol=-np.inf,
            params=params,
            **kw,
        )
        h.fit(X, lengths)
        ref.fit(X, lengths)
        assert h.monitor_.iter == 5
        assert (np.asarray(ref.weights_) > 0).all()
        for name in FITTED:
            assert np.isfinite(getattr(h, name)).all()
            _same_bytes(getattr(h, name), getattr(ref, name))
        _same_bytes(list(h.monitor_.history), list(ref.monitor_.history))

    def _m_steps_with_component_mass(self, mass):
        """
        The model and its reference after one M-step on the statistics of
        an E-step in which the share of the second component of the first
        state is scaled down to ``mass``.
        """
        h, ref, X, lengths = _pair(self.covariance_type, "log", n_iter=0)
        h.fit(X, lengths)
        ref.fit(X, lengths)
        stats, _ = h._do_estep(X, lengths)
        factor = mass / stats["post_mix_sum"][0, 1]
        stats["post_sum"][0] -= stats["post_mix_sum"][0, 1] * (1 - factor)
        stats["post_mix_sum"][0, 1] *= factor
        stats["m_n"][0, 1] *= factor
        if self.covariance_type != "tied":
            stats["c_n"][0, 1] *= factor
        h._do_mstep(copy.deepcopy(stats))
        ref._do_mstep(copy.deepcopy(stats))
        return h, ref

    @pytest.mark.parametrize("mass", [1e-10, 1e-3])
    def test_component_with_a_small_mass_gets_the_m_step_as_written(
        self, mass
    ):
        """
        A component whose posterior mass is small but not zero is updated
        by the division as written: every array of the M-step equals the
        reference's, to the bit, and is finite.
        """
        h, ref = self._m_steps_with_component_mass(mass)
        for name in FITTED:
            assert np.isfinite(getattr(h, name)).all()
            _same_bytes(getattr(h, name), getattr(ref, name))

    def test_component_whose_mass_one_absorbs_is_left_to_the_division(self):
        """
        A component whose posterior mass is above zero but so small that
        adding 1 to it gives 1 has, with the default priors, a zero
        denominator under a numerator that is not zero ("spherical" with as
        many features as mixtures, "diag", "full"). That is not 0 / 0:
        every array of the M-step equals the reference's, to the bit, the
        component's infinite covariance included. A tied model divides by
        its state's mass and stays finite. The M-steps run under
        ``np.errstate(all="ignore")``.
        """
        with np.errstate(all="ignore"):
            h, ref = self._m_steps_with_component_mass(1e-300)
        for name in FITTED:
            _same_bytes(getattr(h, name), getattr(ref, name))
        covars = np.asarray(h.covars_)
        if self.covariance_type == "tied":
            assert np.isfinite(covars).all()
        else:
            assert np.isinf(covars[0, 1]).any()

    @pytest.mark.parametrize("implementation", ["scaling", "log"])
    def test_state_without_mass_keeps_its_covariances_when_only_they_update(
        self, implementation
    ):
        """
        With ``params="c"``, a state that no path enters keeps the
        covariances it started with, to the bit (for a tied model, its one
        matrix), and the other states have what the M-step as written
        gives. The fits run under ``np.errstate(all="ignore")``.
        """
        h, ref, X, lengths = _pair(
            self.covariance_type, implementation, n_iter=1, params="c"
        )
        _first_state_unreachable(h, ref)
        start = np.array(h.covars_)
        with np.errstate(all="ignore"):
            h.fit(X, lengths)
            ref.fit(X, lengths)
        covars = np.array(h.covars_)
        assert np.isfinite(covars).all()
        _same_bytes(covars[0], start[0])
        _same_bytes(covars[1:], np.array(ref.covars_)[1:])
        for name in ("weights_", "means_", "startprob_", "transmat_"):
            _same_bytes(getattr(h, name), getattr(ref, name))

    @pytest.mark.parametrize("implementation", ["scaling", "log"])
    @pytest.mark.parametrize("params", ["stmcw", "mcw", "w"])
    def test_component_without_mass_gets_weight_zero_under_a_small_prior(
        self, implementation, params
    ):
        """
        With ``weights_prior=0.5`` a mixture component with no posterior
        mass has a numerator of -0.5 in the weight update. After one
        iteration its weight is exactly 0 and the other weight of its state
        exactly 1, where the M-step as written gives a negative weight; the
        weights of the other states, the start and the transitions are the
        M-step as written's, to the bit, and so are the means and
        covariances of the other components. Every array is finite: the
        component's mean is 0 when the means are updated and, apart from a
        tied model, its covariance is the one it started with. The fits run
        under ``np.errstate(all="ignore")``.
        """
        h, ref, X, lengths = _pair(
            self.covariance_type,
            implementation,
            n_iter=1,
            params=params,
            weights_prior=0.5,
        )
        _no_weight_on_second_component(h, ref)
        start = np.array(h.covars_)
        with np.errstate(all="ignore"):
            h.fit(X, lengths)
            ref.fit(X, lengths)
        weights, ref_weights = np.array(h.weights_), np.array(ref.weights_)
        assert ref_weights[0, 1] < 0
        _same_bytes(weights[0], np.array([1.0, 0.0]))
        _same_bytes(weights[1:], ref_weights[1:])
        for name in ("startprob_", "transmat_"):
            _same_bytes(getattr(h, name), getattr(ref, name))
        for name in FITTED:
            assert np.isfinite(getattr(h, name)).all()
        others = np.ones(weights.shape, dtype=bool)
        others[0, 1] = False
        means, ref_means = np.array(h.means_), np.array(ref.means_)
        _same_bytes(means[others], ref_means[others])
        if "m" in params:
            assert (means[0, 1] == 0).all()
        covars, ref_covars = np.array(h.covars_), np.array(ref.covars_)
        if self.covariance_type == "tied":
            _same_bytes(covars[1:], ref_covars[1:])
        else:
            _same_bytes(covars[0, 1], start[0, 1])
            _same_bytes(covars[others], ref_covars[others])

    @pytest.mark.parametrize("implementation", ["scaling", "log"])
    def test_fit_that_clips_a_weight_reports_no_invalid_value(
        self, implementation
    ):
        """
        Under ``np.errstate(invalid="raise")`` a fit with
        ``weights_prior=0.5`` in which a component gets no posterior mass
        returns: no weight is negative, each row of weights sums to 1,
        every parameter and the history are finite, and the model scores.
        The zero weight's logarithm reports a division by zero at every
        E-step, so that report is ignored here.
        """
        h, X, lengths = _started(
            GMMHMM, self.covariance_type, implementation, weights_prior=0.5
        )
        _no_weight_on_second_component(h)
        with np.errstate(invalid="raise", divide="ignore"):
            h.fit(X, lengths)
            weights = np.asarray(h.weights_)
            assert (weights >= 0).all()
            assert_allclose(weights.sum(axis=1), 1)
            for name in FITTED:
                assert np.isfinite(getattr(h, name)).all()
            assert np.isfinite(list(h.monitor_.history)).all()
            assert np.isfinite(h.score(X, lengths))


class TestGMMHMMWithSphericalCovars(GMMHMMTestMixin):
    covariance_type = "spherical"


class TestGMMHMMWithDiagCovars(GMMHMMTestMixin):
    covariance_type = "diag"


class TestGMMHMMWithTiedCovars(GMMHMMTestMixin):
    covariance_type = "tied"


class TestGMMHMMWithFullCovars(GMMHMMTestMixin):
    covariance_type = "full"


# The free scalars of a GMMHMM with two features, worked out by hand: "s" and
# "t" from the rows that sum to one, "m" one per state, component and
# feature, "c" per covariance type, "w" n_mix - 1 per state.
_FREE_SCALARS = {
    (3, 2): {
        "s": 2,
        "t": 6,
        "m": 12,
        "w": 3,
        "c": {"spherical": 6, "diag": 12, "full": 18, "tied": 9},
    },
    (2, 10): {
        "s": 1,
        "t": 2,
        "m": 40,
        "w": 18,
        "c": {"spherical": 20, "diag": 40, "full": 60, "tied": 6},
    },
    (1, 3): {
        "s": 0,
        "t": 0,
        "m": 6,
        "w": 2,
        "c": {"spherical": 3, "diag": 6, "full": 9, "tied": 3},
    },
    (3, 1): {
        "s": 2,
        "t": 6,
        "m": 6,
        "w": 0,
        "c": {"spherical": 3, "diag": 6, "full": 9, "tied": 9},
    },
}


def _gmm_with_params(n_components, n_mix, covariance_type, **kwargs):
    covars, means, startprob, transmat, weights = prep_params(
        n_components,
        n_mix,
        2,
        covariance_type,
        10,
        15,
        np.random.RandomState(14),
    )
    h = GMMHMM(
        n_components, n_mix=n_mix, covariance_type=covariance_type, **kwargs
    )
    h.startprob_ = startprob
    h.transmat_ = transmat
    h.weights_ = weights
    h.means_ = means
    h.covars_ = covars
    return h


@pytest.mark.parametrize(
    "covariance_type", ["spherical", "diag", "full", "tied"]
)
@pytest.mark.parametrize(
    "n_components, n_mix",
    [(3, 2), (2, 10), (1, 3), (3, 1)],
    ids=[
        "3-states-2-components",
        "2-states-10-components",
        "1-state-3-components",
        "3-states-1-component",
    ],
)
def test_criteria_count_the_free_weights_of_every_state(
    n_components, n_mix, covariance_type
):
    """
    Each state's ``n_mix`` weights sum to one, so a ``GMMHMM`` has
    ``n_components * (n_mix - 1)`` free weights; ``aic`` and ``bic`` add
    them to the other free scalars (three states, two components, two
    features, ``diag``: 35).
    """
    h = _gmm_with_params(n_components, n_mix, covariance_type)
    hand = _FREE_SCALARS[n_components, n_mix]
    expected = dict(hand, c=hand["c"][covariance_type])
    assert h._get_n_fit_scalars_per_param() == expected
    n = sum(expected.values())
    X, _ = h.sample(30, random_state=0)
    assert h.aic(X) == -2 * h.score(X) + 2 * n
    assert h.bic(X) == -2 * h.score(X) + n * np.log(len(X))


_TOO_LITTLE_DATA = (
    "Fitting a model with 35 free scalar parameters with only "
    "34 data points will result in a degenerate solution."
)


@pytest.mark.parametrize(
    "n_samples, messages",
    [(17, [_TOO_LITTLE_DATA]), (18, [])],
    ids=["34-values", "36-values"],
)
def test_too_little_data_warning_counts_the_free_weights_of_every_state(
    caplog, n_samples, messages
):
    """
    ``fit`` warns when ``X`` holds fewer values than the free scalars it
    fits: three states, two components, two features, ``diag``, 35 with
    the weights of every state.
    """
    h = _gmm_with_params(3, 2, "diag", init_params="", random_state=0)
    X = np.random.RandomState(0).randn(n_samples, 2)
    with caplog.at_level("WARNING", logger="hmmcraft"):
        h._init(X)
    assert [r.getMessage() for r in caplog.records] == messages


class TestGMMHMM_KmeansInit:
    @pytest.mark.parametrize("implementation", ["scaling", "log"])
    def test_kmeans(self, implementation):
        # Generate two isolated cluster.
        # The second cluster has no. of points less than n_mix.
        np.random.seed(0)
        data1 = np.random.uniform(low=0, high=1, size=(100, 2))
        data2 = np.random.uniform(low=5, high=6, size=(5, 2))
        data = np.r_[data1, data2]
        model = GMMHMM(
            n_components=2, n_mix=10, n_iter=5, implementation=implementation
        )
        model.fit(data)  # _init() should not fail here
        # test whether the means are bounded by the data lower- and upperbounds
        assert_array_less(0, model.means_)
        assert_array_less(model.means_, 6)

    @pytest.mark.parametrize(
        "covariance_type", ["spherical", "diag", "full", "tied"]
    )
    def test_sparse_cluster_start_does_not_read_numpys_global_generator(
        self, covariance_type
    ):
        """
        With ``random_state=0``, the means drawn for a state whose k-means
        cluster has fewer samples than ``n_mix`` are the same whatever
        ``np.random.seed`` was called with.
        """
        X = _one_far_row()
        np.random.seed(0)
        first = _start_means(X, 0, covariance_type)
        np.random.seed(1)
        second = _start_means(X, 0, covariance_type)
        assert first.tobytes() == second.tobytes()

    @pytest.mark.parametrize(
        "random_state",
        [lambda: 0, lambda: np.random.RandomState(0)],
        ids=["int", "RandomState"],
    )
    def test_sparse_cluster_start_repeats_with_the_same_random_state(
        self, random_state
    ):
        """Two fits with the same seed, one after the other, start alike."""
        X = _one_far_row()
        first = _start_means(X, random_state())
        second = _start_means(X, random_state())
        assert first.tobytes() == second.tobytes()

    @pytest.mark.parametrize(
        "random_state",
        [lambda: 0, lambda: np.random.RandomState(0)],
        ids=["int", "RandomState"],
    )
    @pytest.mark.parametrize("far", [True, False], ids=["sparse", "dense"])
    def test_start_with_a_random_state_leaves_numpys_global_generator(
        self, far, random_state
    ):
        """
        A start given ``random_state`` leaves numpy's global generator where
        it was, with or without a cluster smaller than ``n_mix``.
        """
        X = _one_far_row(far)
        np.random.seed(0)
        before = np.random.get_state()
        _start_means(X, random_state())
        after = np.random.get_state()
        assert before[1].tobytes() == after[1].tobytes()
        assert before[2:] == after[2:]

    def test_sparse_cluster_start_without_random_state_draws_from_numpy(self):
        """
        With ``random_state=None`` the start draws from numpy's global
        ``RandomState``, the generator ``np.random.multivariate_normal``
        draws from, in the order a ``RandomState`` passed in the same state
        is drawn from.
        """
        assert np.random.multivariate_normal.__self__ is check_random_state(
            None
        )
        X = _one_far_row()
        np.random.seed(0)
        from_numpy = _start_means(X, None)
        from_instance = _start_means(X, np.random.RandomState(0))
        assert from_numpy.tobytes() == from_instance.tobytes()

    def test_two_sparse_clusters_get_different_means(self):
        """
        One generator serves the whole start: with an int ``random_state``,
        two states whose clusters are smaller than ``n_mix`` draw different
        means.
        """
        X = _one_far_row()
        X[-2] = -1000
        means = _start_means(X, 0, n_components=3)
        assert len({state.tobytes() for state in means}) == 3


def _one_far_row(far=True):
    """
    40 samples of two features. With ``far``, the last row is moved far from
    the others: a k-means of two clusters gives it a cluster of its own, with
    fewer samples than ``n_mix=2``.
    """
    X = np.random.RandomState(3).normal(size=(40, 2))
    if far:
        X[-1] = 1000
    return X


def _start_means(X, random_state, covariance_type="diag", n_components=2):
    """The ``means_`` ``fit`` starts from, with no iteration."""
    model = GMMHMM(
        n_components,
        n_mix=2,
        covariance_type=covariance_type,
        random_state=random_state,
        n_iter=0,
    )
    model.fit(X)
    return np.asarray(model.means_)


class TestGMMHMM_MultiSequence:
    @pytest.mark.parametrize("covtype", ["diag", "spherical", "tied", "full"])
    def test_chunked(sellf, covtype):
        init_params = "mcw"
        np.random.seed(0)
        gmm: Any = create_random_gmm(3, 2, covariance_type=covtype, prng=0)
        gmm.covariances_ = gmm.covars_
        data = gmm.sample(n_samples=1000)[0]

        model1 = GMMHMM(
            n_components=3,
            n_mix=2,
            covariance_type=covtype,
            random_state=1,
            init_params=init_params,
        )
        model2 = GMMHMM(
            n_components=3,
            n_mix=2,
            covariance_type=covtype,
            random_state=1,
            init_params=init_params,
        )
        # don't use random parameters for testing
        init = 1.0 / model1.n_components
        for model in (model1, model2):
            model.startprob_ = np.full(model.n_components, init)
            model.transmat_ = np.full(
                (model.n_components, model.n_components), init
            )

        model1.fit(data)
        model2.fit(data, lengths=[200] * 5)

        assert_allclose(model1.means_, model2.means_, rtol=0, atol=1e-2)
        assert_allclose(model1.covars_, model2.covars_, rtol=0, atol=1e-3)
        assert_allclose(model1.weights_, model2.weights_, rtol=0, atol=1e-3)
        assert_allclose(model1.transmat_, model2.transmat_, rtol=0, atol=1e-2)


_test_log = logging.getLogger(__name__)
EPS = np.finfo(np.float64).eps
#: The stack decides a matrix of 3 features when its smallest eigenvalue is
#: above this multiple of its largest.
MARGIN_3 = 1024 * 3 * EPS


def _stack(covariance_type, replace, n_features=3):
    """
    Identity covariances of 2 states and 2 mixtures in ``covariance_type``'s
    layout, with ``replace``'s matrices at their positions in the flattened
    stack.
    """
    shape = {"tied": (2,), "full": (2, 2)}[covariance_type]
    covars = np.broadcast_to(
        np.eye(n_features), (*shape, n_features, n_features)
    ).copy()
    flat = covars.reshape(-1, n_features, n_features)
    for position, matrix in replace.items():
        flat[position] = matrix
    return covars


def _gmm_with(covariance_type, covars):
    h = GMMHMM(2, n_mix=2, covariance_type=covariance_type, init_params="")
    h.startprob_ = np.array([0.5, 0.5])
    h.transmat_ = np.array([[0.7, 0.3], [0.4, 0.6]])
    h.weights_ = np.array([[0.5, 0.5], [0.3, 0.7]])
    h.means_ = np.zeros((2, 2, covars.shape[-1]))
    h.covars_ = covars
    return h


def _matrix_names(covariance_type):
    if covariance_type == "tied":
        return ["state #0", "state #1"]
    return [f"state #{i}, mixture #{j}" for i in range(2) for j in range(2)]


def _check_matrix_by_matrix(covariance_type, covars):
    """
    The covariance tests ``GMMHMM._check`` makes one matrix at a time: the
    same calls, in the same order, with the same errors and log messages.
    """
    n_features = covars.shape[-1]
    for name, covar in zip(
        _matrix_names(covariance_type),
        covars.reshape(-1, n_features, n_features),
        strict=False,
    ):
        if not np.allclose(covar, covar.T):
            raise ValueError(f"Covariance of {name} is not symmetric")
        min_eigvalsh = linalg.eigvalsh(covar).min()
        if min_eigvalsh < 0:
            raise ValueError(f"Covariance of {name} is not positive definite")
        if min_eigvalsh == 0:
            _test_log.warning("Covariance of %s has a null eigenvalue.", name)


def _outcome(call, caplog, **errstate):
    """The error, the warnings and the log messages of ``call()``."""
    caplog.clear()
    raised = None
    with (
        caplog.at_level("WARNING", logger="hmmcraft"),
        warnings.catch_warnings(record=True) as caught,
    ):
        warnings.simplefilter("always")
        try:
            with np.errstate(**errstate):
                call()
        except (ValueError, FloatingPointError) as exc:
            raised = type(exc), str(exc)
    return (
        raised,
        [str(w.message) for w in caught],
        [r.getMessage() for r in caplog.records],
    )


def _same_as_matrix_by_matrix(covariance_type, covars, caplog, **errstate):
    h = _gmm_with(covariance_type, covars)
    got = _outcome(h._check, caplog, **errstate)
    expected = _outcome(
        lambda: _check_matrix_by_matrix(covariance_type, covars),
        caplog,
        **errstate,
    )
    return got, expected


def _fitted_gmm(covariance_type):
    rs = np.random.RandomState(7)
    X = rs.normal(size=(40, 2)) + 3 * rs.randint(0, 2, (40, 1))
    return GMMHMM(
        2, 2, covariance_type=covariance_type, n_iter=4, random_state=0
    ).fit(X)


@pytest.mark.parametrize("covariance_type", ["tied", "full"])
def test_check_of_fitted_covariances_does_not_call_scipy(
    monkeypatch, covariance_type
):
    """
    The check of a fitted model tests its float64 covariances on the whole
    stack, without a call to ``scipy.linalg.eigvalsh`` per matrix.
    """
    h = _fitted_gmm(covariance_type)
    calls = []
    eigvalsh = linalg.eigvalsh

    def spy(*args, **kwargs):
        calls.append(args)
        return eigvalsh(*args, **kwargs)

    monkeypatch.setattr(linalg, "eigvalsh", spy)
    h._check()
    assert calls == []


def _rank_2(shift):
    """A seeded rank-2 matrix of 3 features, plus ``shift`` times its
    largest eigenvalue on the diagonal."""
    b = np.random.default_rng(1).normal(size=(3, 2))
    a = b @ b.T
    a = (a + a.T) / 2
    return a + shift * np.abs(np.linalg.eigvalsh(a)).max() * np.eye(3)


# The expected outcome, written out where every eigenvalue routine is exact
# (diagonal matrices, the symmetry test); None: today's two calls decide.
COVARIANCE_CASES = {
    "null-diagonal": (np.diag([1.0, 1.0, 0.0]), "null"),
    "zeros": (np.zeros((3, 3)), "null"),
    "negative-diagonal": (np.diag([1.0, 1.0, -1.0]), "negative"),
    "half-the-margin": (np.diag([1.0, 1.0, MARGIN_3 / 2]), "pass"),
    "twice-the-margin": (np.diag([1.0, 1.0, 2 * MARGIN_3]), "pass"),
    "identity": (np.eye(3), "pass"),
    "identity-1e-320": (np.eye(3) * 1e-320, "pass"),
    "identity-1e300": (np.eye(3) * 1e300, "pass"),
    "asymmetric-within-tolerance": (
        2 * np.eye(3) + np.triu(np.full((3, 3), 1e-9), 1),
        "pass",
    ),
    "asymmetric-beyond-tolerance": (
        np.eye(3) + np.triu(np.full((3, 3), 1e-3), 1),
        "asymmetric",
    ),
    "rank-2": (_rank_2(0), None),
    "rank-2-minus-4-n-eps": (_rank_2(-4 * 3 * EPS), None),
    "rank-2-plus-4-n-eps": (_rank_2(4 * 3 * EPS), None),
    "rank-2-minus-1e-13": (_rank_2(-1e-13), None),
    "rank-2-plus-1e-13": (_rank_2(1e-13), None),
    "rank-2-plus-1e-9": (_rank_2(1e-9), None),
}


@pytest.mark.parametrize("covariance_type", ["tied", "full"])
@pytest.mark.parametrize("position", [0, -1], ids=["first", "last"])
@pytest.mark.parametrize("case", COVARIANCE_CASES)
def test_covariance_check_at_and_near_a_zero_eigenvalue(
    caplog, covariance_type, position, case
):
    """
    A covariance at, just below, just above or well above a zero eigenvalue,
    or not symmetric, among identities, is refused, warned about or passed
    as one matrix at a time decides, naming the matrix.
    """
    matrix, kind = COVARIANCE_CASES[case]
    covars = _stack(covariance_type, {position: matrix})
    got, expected = _same_as_matrix_by_matrix(covariance_type, covars, caplog)
    assert got == expected
    if kind is not None:
        name = _matrix_names(covariance_type)[position]
        refusal = {
            "negative": "not positive definite",
            "asymmetric": "not symmetric",
        }.get(kind)
        raised, _, logged = expected
        assert raised == (
            None
            if refusal is None
            else (ValueError, f"Covariance of {name} is {refusal}")
        )
        assert logged == (
            [f"Covariance of {name} has a null eigenvalue."]
            if kind == "null"
            else []
        )


@pytest.mark.parametrize("covariance_type", ["tied", "full"])
def test_covariance_check_warns_before_it_refuses(caplog, covariance_type):
    """
    A null eigenvalue in the first matrix and a negative one in the last:
    the first is warned about, then the last is refused.
    """
    covars = _stack(
        covariance_type,
        {0: np.diag([1.0, 1.0, 0.0]), -1: np.diag([1.0, 1.0, -1.0])},
    )
    names = _matrix_names(covariance_type)
    first, last = names[0], names[-1]
    got = _outcome(_gmm_with(covariance_type, covars)._check, caplog)
    assert got == (
        (ValueError, f"Covariance of {last} is not positive definite"),
        [],
        [f"Covariance of {first} has a null eigenvalue."],
    )


@pytest.mark.parametrize("covariance_type", ["tied", "full"])
@pytest.mark.parametrize(
    "factor, decided_on_the_stack",
    [(2, True), (0.5, False)],
    ids=["twice", "half"],
)
def test_covariance_margin(
    monkeypatch, covariance_type, factor, decided_on_the_stack
):
    """
    A smallest eigenvalue above ``1024 * n_features * eps`` times the
    largest is decided on the stack; below it, each matrix gets its own
    ``scipy.linalg.eigvalsh`` call.
    """
    covars = _stack(
        covariance_type, {-1: np.diag([1.0, 1.0, factor * MARGIN_3])}
    )
    calls = []
    eigvalsh = linalg.eigvalsh

    def spy(*args, **kwargs):
        calls.append(args)
        return eigvalsh(*args, **kwargs)

    monkeypatch.setattr(linalg, "eigvalsh", spy)
    _gmm_with(covariance_type, covars)._check()
    assert len(calls) == (
        0 if decided_on_the_stack else len(_matrix_names(covariance_type))
    )


def _singular_integer_matrices():
    """
    Seeded exactly singular matrices ``B @ B.T`` of 2 to 4 features, ``B``
    of small integers and one column fewer, times scales from 1e-300 to
    1e300.
    """
    scales = [
        1.0,
        2.0**-40,
        2.0**40,
        1e-150,
        1e150,
        1e-300,
        1e300,
        3.7e-7,
        9.1e11,
    ]
    rng = np.random.default_rng(0)
    for n_features in (2, 3, 4):
        for i in range(40):
            b = rng.integers(-5, 6, size=(n_features, n_features - 1))
            yield (b @ b.T).astype(float) * scales[i % len(scales)]


@pytest.mark.parametrize("covariance_type", ["tied", "full"])
def test_singular_covariances_are_checked_one_matrix_at_a_time(
    caplog, covariance_type
):
    """
    Singular covariances, whose smallest eigenvalue two routines may round
    to opposite signs, get the outcome one matrix at a time gives.
    """
    differ = []
    for matrix in _singular_integer_matrices():
        covars = _stack(covariance_type, {-1: matrix}, len(matrix))
        got, expected = _same_as_matrix_by_matrix(
            covariance_type, covars, caplog
        )
        if got != expected:
            differ.append((matrix, got, expected))
    assert differ == []


def _with_subnormal_pair():
    a = np.eye(3)
    a[0, 1] = a[1, 0] = 1e-310
    return a


def _asymmetric_overflowing():
    a = np.eye(3) * 1e308
    a[0, 1], a[1, 0] = 1e308, -1e308
    return a


# A matrix whose symmetry test underflows or overflows, after one that is
# refused or warned about, or after an identity.
FLAG_CASES = {
    "negative-then-subnormal-identity": (
        np.diag([1.0, 1.0, -1.0]),
        np.eye(3) * 1e-320,
    ),
    "null-then-subnormal-identity": (
        np.diag([1.0, 1.0, 0.0]),
        np.eye(3) * 1e-320,
    ),
    "negative-then-subnormal-entry": (
        np.diag([1.0, 1.0, -1.0]),
        _with_subnormal_pair(),
    ),
    "null-then-subnormal-entry": (
        np.diag([1.0, 1.0, 0.0]),
        _with_subnormal_pair(),
    ),
    "identity-then-subnormal-entry": (np.eye(3), _with_subnormal_pair()),
    "negative-then-overflowing": (
        np.diag([1.0, 1.0, -1.0]),
        _asymmetric_overflowing(),
    ),
}


@pytest.mark.parametrize(
    "errstate",
    [
        {
            "divide": "warn",
            "over": "warn",
            "under": "ignore",
            "invalid": "warn",
        },
        {"all": "warn"},
        {"under": "raise"},
        {"over": "raise"},
        {"all": "raise"},
    ],
    ids=[
        "numpy-default",
        "all-warn",
        "under-raise",
        "over-raise",
        "all-raise",
    ],
)
@pytest.mark.parametrize("covariance_type", ["tied", "full"])
@pytest.mark.parametrize("case", FLAG_CASES)
def test_covariance_check_reports_floating_point_errors_in_order(
    caplog, case, covariance_type, errstate
):
    """
    Under the caller's error state, a matrix whose symmetry test underflows
    or overflows reports it where, and only if, one matrix at a time
    reaches it: the same error, warnings and log messages.
    """
    first, last = FLAG_CASES[case]
    covars = _stack(covariance_type, {0: first, -1: last})
    got, expected = _same_as_matrix_by_matrix(
        covariance_type, covars, caplog, **errstate
    )
    assert got == expected


def test_stack_screen_sets_no_floating_point_flag():
    """
    Covariances with entries at the stack test's bounds pass it without a
    floating-point error.
    """
    covars = np.array(
        [
            np.eye(2) * 1e-280,
            np.eye(2) * 2.0**1022,
            [[1.0, 2.0**-1000], [2.0**-1000, 1.0]],
            [[2.0, -(2.0**-1000)], [-(2.0**-1000), 1.0]],
        ]
    ).reshape(2, 2, 2, 2)
    with np.errstate(all="raise"):
        assert hmm._covars_pass_on_stack(covars)


@pytest.mark.parametrize("covariance_type", ["tied", "full"])
@pytest.mark.parametrize(
    "dtype, expected",
    [
        pytest.param(np.float64, True, id="float64"),
        pytest.param(
            np.dtype(np.float64).newbyteorder(), False, id="float64-non-native"
        ),
        pytest.param(np.longdouble, False, id="long double"),
        pytest.param(np.float32, False, id="float32"),
    ],
)
def test_stack_screen_decides_a_native_float64_stack_alone(
    covariance_type, dtype, expected
):
    """
    The stack test decides only a native float64 stack; every other dtype,
    long double included where it compares equal to float64, is left to the
    tests made one matrix at a time.
    """
    covars = _stack(covariance_type, {}).astype(dtype)
    assert hmm._covars_pass_on_stack(covars) is expected


@pytest.mark.parametrize("covariance_type", ["tied", "full"])
def test_long_double_covariances_score_and_sample_as_float64(covariance_type):
    """
    A model whose covariances are long double scores and samples as the
    same model with float64 covariances.
    """
    covars = _stack(covariance_type, {})
    X = np.random.RandomState(0).normal(size=(10, 3))
    narrow = _gmm_with(covariance_type, covars)
    wide = _gmm_with(covariance_type, covars.astype(np.longdouble))
    assert wide.score(X) == narrow.score(X)
    for got, want in zip(
        wide.sample(5, random_state=0),
        narrow.sample(5, random_state=0),
        strict=True,
    ):
        np.testing.assert_array_equal(got, want)


@pytest.mark.parametrize("implementation", ["scaling", "log"])
@pytest.mark.parametrize("covariance_type", ["spherical", "diag", "tied"])
def test_component_without_mass_under_a_covariance_prior_gets_the_update(
    covariance_type, implementation
):
    """
    With ``covars_prior=1.0`` the covariance update of a component without
    posterior mass is not 0 / 0, and the model is what the M-step as
    written gives, to the bit and finite: for "spherical" and "diag" the
    component's variance is the prior's term over a denominator that is
    not zero.
    """
    h, ref, X, lengths = _pair(
        covariance_type, implementation, n_iter=1, covars_prior=1.0
    )
    _no_weight_on_second_component(h, ref)
    with np.errstate(all="ignore"):
        h.fit(X, lengths)
        ref.fit(X, lengths)
    for name in FITTED:
        assert np.isfinite(getattr(h, name)).all()
        _same_bytes(getattr(h, name), getattr(ref, name))


@pytest.mark.parametrize("implementation", ["scaling", "log"])
def test_spherical_component_without_mass_keeps_a_finite_update(
    implementation,
):
    """
    With three features and two mixtures the default ``covars_prior`` of a
    "spherical" model leaves a denominator that is not zero for a component
    without posterior mass: its variance is the update's 0, as the M-step
    as written gives it, and not the variance it started with.
    """
    h, ref, X, lengths = _pair(
        "spherical", implementation, n_features=3, n_iter=1
    )
    _no_weight_on_second_component(h, ref)
    with np.errstate(all="ignore"):
        h.fit(X, lengths)
        ref.fit(X, lengths)
    for name in FITTED:
        _same_bytes(getattr(h, name), getattr(ref, name))
    assert np.asarray(h.covars_)[0, 1] == 0


@pytest.mark.parametrize("implementation", ["scaling", "log"])
def test_diag_variances_are_kept_entry_by_entry(implementation):
    """
    A "diag" ``covars_prior`` with the default, -1.5, for the first feature
    and 1.0 for the second: in a component without posterior mass the first
    variance is 0 / 0 and keeps its value, to the bit, and the second is
    what the M-step as written gives.
    """
    h, ref, X, lengths = _pair(
        "diag", implementation, n_iter=1, covars_prior=np.array([-1.5, 1.0])
    )
    _no_weight_on_second_component(h, ref)
    start = np.array(h.covars_)
    with np.errstate(all="ignore"):
        h.fit(X, lengths)
        ref.fit(X, lengths)
    covars, ref_covars = np.array(h.covars_), np.array(ref.covars_)
    assert np.isfinite(covars).all()
    _same_bytes(covars[0, 1, 0], start[0, 1, 0])
    _same_bytes(covars[0, 1, 1], ref_covars[0, 1, 1])
    others = np.ones(covars.shape[:2], dtype=bool)
    others[0, 1] = False
    _same_bytes(covars[others], ref_covars[others])
    for name in ("weights_", "means_", "startprob_", "transmat_"):
        _same_bytes(getattr(h, name), getattr(ref, name))


def test_diag_component_far_from_every_sample_keeps_its_covariance():
    """
    A "diag" component whose mean is far from every sample gets no
    posterior mass: after one iteration every covariance is finite, the far
    component's is the one it started with, to the bit, and the others are
    what the M-step as written gives. The fits run under
    ``np.errstate(all="ignore")``.
    """
    X = np.random.RandomState(10).normal(size=(200, 3))
    models = []
    for cls in (GMMHMM, _MStepAsWritten):
        model = cls(n_components=2, n_mix=2, init_params="", n_iter=1)
        model.startprob_ = np.array([0.6, 0.4])
        model.transmat_ = np.array([[0.7, 0.3], [0.4, 0.6]])
        model.weights_ = np.full((2, 2), 0.5)
        model.means_ = np.array(
            [
                [[0.0, 0.0, 0.0], [-40.0, 40.0, 0.0]],
                [[1.0, 1.0, 1.0], [-1.0, -1.0, -1.0]],
            ]
        )
        model.covars_ = np.ones((2, 2, 3))
        with np.errstate(all="ignore"):
            model.fit(X)
        models.append(model)
    model, ref = models
    covars, ref_covars = np.array(model.covars_), np.array(ref.covars_)
    assert np.isfinite(covars).all()
    _same_bytes(covars[0, 1], np.ones(3))
    others = np.ones(covars.shape[:2], dtype=bool)
    others[0, 1] = False
    _same_bytes(covars[others], ref_covars[others])
    for name in ("weights_", "means_", "startprob_", "transmat_"):
        _same_bytes(getattr(model, name), getattr(ref, name))


IGNORE = {"all": "ignore"}


def _weight_updates(weights_prior, mix_mass, errstate):
    """
    The weights of the model and of its reference after one M-step that
    updates only them, on hand-written masses per state and component
    (the mass of a state is their sum), under ``np.errstate(**errstate)``.
    Returns ``(weights, reference weights, warnings, reference
    warnings)``; a ``FloatingPointError`` is returned in place of the
    weights.
    """
    h, ref, X, lengths = _pair(
        "diag", "log", n_iter=0, params="w", weights_prior=weights_prior
    )
    h.fit(X, lengths)
    ref.fit(X, lengths)
    stats, _ = h._do_estep(X, lengths)
    stats["post_mix_sum"] = np.array(mix_mass, dtype=float)
    stats["post_sum"] = stats["post_mix_sum"].sum(axis=1)
    out = []
    for model in (h, ref):
        result = None
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            with np.errstate(**errstate):
                try:
                    model._do_mstep(copy.deepcopy(stats))
                    result = np.array(model.weights_)
                except FloatingPointError as exc:
                    result = exc
        out.append((result, sorted(str(w.message) for w in caught)))
    return out[0][0], out[1][0], out[0][1], out[1][1]


@pytest.mark.parametrize(
    "weights_prior, mix_mass, expected",
    [
        # numerators: [-0.25, 4], [2.5, 4.5], [-0.5, 2]
        (
            0.5,
            [[0.25, 4.5], [3.0, 5.0], [0.0, 2.5]],
            [[0.0, 1.0], [2.5 / 7.0, 4.5 / 7.0], [0.0, 1.0]],
        ),
        # numerators: [-0.375, 0.125] (total -0.25), [2.5, 4.5], [4, 12]
        (
            0.5,
            [[0.125, 0.625], [3.0, 5.0], [4.5, 12.5]],
            [[0.0, 1.0], [2.5 / 7.0, 4.5 / 7.0], [0.25, 0.75]],
        ),
        # numerators: [-0.25, 2], [1.5, 6.5], [-0.5, 2]
        (
            np.array([0.5, 3.0]),
            [[0.25, 0.0], [2.0, 4.5], [0.0, 0.0]],
            [[0.0, 1.0], [0.1875, 0.8125], [0.0, 1.0]],
        ),
    ],
    ids=["total-above-zero", "total-below-zero", "per-component-prior"],
)
def test_negative_weight_numerator_becomes_zero_and_the_row_sums_to_one(
    weights_prior, mix_mass, expected
):
    """
    The weight update divides ``mass + weights_prior - 1`` by the row's
    total. In a row with a numerator below zero and one above, the
    negative numerators become 0 and the row is divided by the sum of the
    others, where the M-step as written returns a negative weight. A row
    with no negative numerator is the division as written, to the bit.
    The expected values are worked out by hand from the masses.
    """
    weights, ref_weights, _, _ = _weight_updates(
        weights_prior, mix_mass, IGNORE
    )
    _same_bytes(weights, np.array(expected))
    assert (ref_weights[0] < 0).any()
    _same_bytes(weights[1], ref_weights[1])


@pytest.mark.parametrize(
    "weights_prior, mix_mass, first_row",
    [
        # numerators [-0.375, -0.25] over -0.625
        (0.5, [[0.125, 0.25], [3.0, 5.0], [3.0, 5.0]], [0.6, 0.4]),
        # a state without mass: [-0.5, -0.5] over -1
        (0.5, [[0.0, 0.0], [3.0, 5.0], [3.0, 5.0]], [0.5, 0.5]),
        # numerators [-0.375, 0] over -0.375
        (0.5, [[0.125, 0.5], [3.0, 5.0], [3.0, 5.0]], [1.0, -0.0]),
        # 0 / 0 under the default prior and under a prior below 1
        (1.0, [[0.0, 0.0], [3.0, 5.0], [3.0, 5.0]], [np.nan, np.nan]),
        (0.5, [[0.5, 0.5], [3.0, 5.0], [3.0, 5.0]], [np.nan, np.nan]),
    ],
    ids=[
        "all-negative",
        "state-without-mass",
        "negative-and-zero",
        "zero-over-zero-default-prior",
        "zero-over-zero",
    ],
)
def test_weight_row_with_no_numerator_above_zero_is_the_division_as_written(
    weights_prior, mix_mass, first_row
):
    """
    A row of the weight update with no numerator above zero has nothing
    to be divided by once the negative ones are set to 0: it is the
    division as written, to the bit. Numerators that are all negative
    over their negative total give weights that sum to 1; numerators that
    are all zero give 0 / 0, NaN. The expected values are worked out by
    hand and compared as values, the sign of a zero or of a NaN through
    the reference's bytes; the M-steps run under
    ``np.errstate(all="ignore")``.
    """
    weights, ref_weights, _, _ = _weight_updates(
        weights_prior, mix_mass, IGNORE
    )
    _same_bytes(weights, ref_weights)
    np.testing.assert_array_equal(weights[0], np.array(first_row))


@pytest.mark.parametrize("state", ["warn", "raise", "ignore"])
@pytest.mark.parametrize(
    "weights_prior, mix_mass",
    [
        (1.0, [[3.0, 5.0], [0.0, 2.0], [1e-300, 4.0]]),
        (1.0, [[0.0, 0.0], [3.0, 5.0], [3.0, 5.0]]),
        (2.0, [[0.0, 0.0], [3.0, 5.0], [0.0, 1.0]]),
        (0.5, [[3.0, 5.0], [0.5, 2.0], [0.75, 4.0]]),
        (0.5, [[0.5, 0.5], [3.0, 5.0], [3.0, 5.0]]),
        (0.5, [[0.125, 0.25], [0.0, 0.0], [3.0, 5.0]]),
    ],
    ids=[
        "default-prior",
        "default-prior-state-without-mass",
        "prior-above-one",
        "prior-below-one",
        "prior-below-one-zero-over-zero",
        "prior-below-one-no-numerator-above-zero",
    ],
)
def test_weight_update_that_clips_nothing_reports_what_the_division_does(
    weights_prior, mix_mass, state
):
    """
    When no row has a numerator below zero and one above, the weight
    update gives the bytes of the M-step as written and reports what it
    reports: the same warnings under ``np.errstate(all="warn")``, the same
    ``FloatingPointError`` under ``all="raise"``, nothing under
    ``all="ignore"``.
    """
    weights, ref_weights, caught, ref_caught = _weight_updates(
        weights_prior, mix_mass, {"all": state}
    )
    assert caught == ref_caught
    if isinstance(ref_weights, FloatingPointError):
        assert isinstance(weights, FloatingPointError)
        assert str(weights) == str(ref_weights)
    else:
        _same_bytes(weights, ref_weights)


def test_clipped_weight_row_whose_total_was_zero_reports_nothing():
    """
    Masses of 0.25 and 0.75 under ``weights_prior=0.5`` give numerators
    of -0.25 and 0.25 over a total of exactly 0: the M-step as written
    divides by zero. The clipped row is ``[0, 1]`` and, under
    ``np.errstate(all="raise")``, the update reports nothing.
    """
    mix_mass = [[0.25, 0.75], [3.0, 5.0], [3.0, 5.0]]
    weights, ref_weights, caught, _ = _weight_updates(
        0.5, mix_mass, {"all": "raise"}
    )
    assert isinstance(ref_weights, FloatingPointError)
    assert caught == []
    row = [2.5 / 7.0, 4.5 / 7.0]
    _same_bytes(weights, np.array([[0.0, 1.0], row, row]))


@pytest.mark.parametrize("implementation", ["scaling", "log"])
@pytest.mark.parametrize("n_iter", [6, 7])
def test_fit_with_weights_prior_below_one_returns_a_valid_model(
    implementation, n_iter
):
    """
    Two states and two mixtures fitted with ``weights_prior=0.5`` to 100
    standard normal samples of two features: after 6 and after 7
    iterations no weight is negative, each row of weights sums to 1, no
    parameter is NaN or infinite, and the model scores. The fit runs under
    ``np.errstate(all="ignore")``: a weight of zero reports a division by
    zero at every later E-step.
    """
    X = np.random.RandomState(3).normal(size=(100, 2))
    model = GMMHMM(
        n_components=2,
        n_mix=2,
        covariance_type="diag",
        weights_prior=0.5,
        n_iter=n_iter,
        random_state=3,
        implementation=implementation,
    )
    with np.errstate(all="ignore"):
        model.fit(X)
        weights = np.asarray(model.weights_)
        assert (weights >= 0).all()
        assert_allclose(weights.sum(axis=1), 1)
        for name in FITTED:
            assert np.isfinite(getattr(model, name)).all()
        assert np.isfinite(model.score(X))
