import itertools
import math
import numbers
import re
import warnings
from typing import Any

import numpy as np
import pytest
from sklearn.utils import check_random_state

from hmmcraft import hmm, vhmm
from hmmcraft import stats as hmm_stats

from . import (
    assert_log_likelihood_increasing,
    compare_variational_and_em_models,
    make_covar_matrix,
    normalized,
    vi_uniform_startprob_and_transmat,
)


def get_mcgrory_titterington():
    m1 = hmm.GaussianHMM(4, init_params="")
    m1.n_features = 4
    m1.startprob_ = np.array([1 / 4.0, 1 / 4.0, 1 / 4.0, 1 / 4.0])
    m1.transmat_ = np.array(
        [
            [0.2, 0.2, 0.3, 0.3],
            [0.3, 0.2, 0.2, 0.3],
            [0.2, 0.3, 0.3, 0.2],
            [0.3, 0.3, 0.2, 0.2],
        ]
    )
    m1.means_ = np.array([[-1.5], [0], [1.5], [3.0]])
    m1.covars_ = np.sqrt([[0.25], [0.25], [0.25], [0.25]])
    return m1


def get_sequences(length, N, model, rs=None):
    sequences = []
    lengths = []
    rs = check_random_state(rs)
    for _i in range(N):
        sequences.append(model.sample(length, random_state=rs)[0])
        lengths.append(len(sequences[-1]))

    sequences = np.concatenate(sequences)
    return sequences, lengths


PREDICTIONS = {
    "score": lambda model, X: model.score(X),
    "score_samples": lambda model, X: model.score_samples(X),
    "decode-viterbi": lambda model, X: model.decode(X, algorithm="viterbi"),
    "decode-map": lambda model, X: model.decode(X, algorithm="map"),
    "predict": lambda model, X: model.predict(X),
    "predict_proba": lambda model, X: model.predict_proba(X),
    "sample": lambda model, X: model.sample(5, random_state=0),
}


class _TestGaussian:
    covariance_type: str
    test_fit_mcgrory_titterington1d_mean: float

    @pytest.mark.parametrize("implementation", ["scaling", "log"])
    def test_random_fit(
        self,
        implementation,
        params="stmc",
        n_features=3,
        n_components=3,
        **kwargs,
    ):
        h = hmm.GaussianHMM(
            n_components,
            self.covariance_type,
            implementation=implementation,
            init_params="",
        )
        rs = check_random_state(1)
        h.startprob_ = normalized(rs.rand(n_components))
        h.transmat_ = normalized(rs.rand(n_components, n_components), axis=1)
        h.means_ = rs.randint(-20, 20, (n_components, n_features))
        h.covars_ = make_covar_matrix(
            self.covariance_type, n_components, n_features, random_state=rs
        )
        lengths = [200] * 5
        X, _state_sequence = h.sample(sum(lengths), random_state=rs)
        # Now learn a model
        model = vhmm.VariationalGaussianHMM(
            n_components,
            n_iter=50,
            tol=1e-9,
            random_state=rs,
            covariance_type=self.covariance_type,
            implementation=implementation,
        )

        assert_log_likelihood_increasing(model, X, lengths, n_iter=10)

    @pytest.mark.parametrize("method", ["score", "predict"])
    @pytest.mark.parametrize("n_columns", [1, 3])
    def test_prediction_refuses_X_of_another_n_features(
        self, n_columns, method
    ):
        """
        A model fitted on two features refuses ``X`` with one column fewer
        or one more, naming ``X``.
        """
        rs = np.random.RandomState(10)
        X = rs.normal(size=(30, 2)) + 3 * rs.randint(0, 2, (30, 1))
        model = vhmm.VariationalGaussianHMM(
            2, self.covariance_type, n_iter=5, random_state=0
        ).fit(X)
        with (
            np.errstate(all="ignore"),
            pytest.raises(ValueError, match="X must have"),
        ):
            getattr(model, method)(rs.normal(size=(10, n_columns)))

    def _fitted(self):
        """A two-state model fitted on two features, and its ``X``."""
        rs = np.random.RandomState(10)
        X = rs.normal(size=(30, 2)) + 3 * rs.randint(0, 2, (30, 1))
        model = vhmm.VariationalGaussianHMM(
            2, self.covariance_type, n_iter=5, random_state=0
        ).fit(X)
        return model, X

    @pytest.mark.parametrize("method", list(PREDICTIONS))
    @pytest.mark.parametrize("attr", ["means_posterior_", "covars_"])
    def test_prediction_refuses_an_infinite_mean_or_covariance(
        self, attr, method
    ):
        """
        Every prediction refuses a fitted model with an infinite entry in
        ``means_posterior_`` or in the stored ``covars_``, naming it.
        """
        model, X = self._fitted()
        if attr == "means_posterior_":
            means = model.means_posterior_.copy()
            means[1, 0] = np.inf
            model.means_posterior_ = means
        else:
            # Stored as fit stores it: the full and tied setter refuses an
            # infinite matrix with SciPy's error before any prediction.
            covars = model._covars_.copy()
            covars.flat[0] = np.inf
            model._covars_ = covars
        with (
            np.errstate(all="ignore"),
            pytest.raises(
                ValueError, match=f"{attr} must contain only finite values"
            ),
        ):
            PREDICTIONS[method](model, X)

    def test_prediction_names_nan_covariances_before_an_infinite_mean(self):
        """
        A model with a NaN in the stored ``covars_`` and an infinite mean is
        refused for its covariances.
        """
        model, X = self._fitted()
        covars = model._covars_.copy()
        covars.flat[0] = np.nan
        model._covars_ = covars
        means = model.means_posterior_.copy()
        means[1, 0] = np.inf
        model.means_posterior_ = means
        with (
            np.errstate(all="ignore"),
            pytest.raises(ValueError, match="covars_ must not contain NaN"),
        ):
            model.score(X)

    @pytest.mark.parametrize("implementation", ["scaling", "log"])
    def test_fit_mcgrory_titterington1d(self, implementation):
        random_state = check_random_state(234234)
        # Setup to assure convergence

        sequences, lengths = get_sequences(
            500, 1, model=get_mcgrory_titterington(), rs=random_state
        )
        model = vhmm.VariationalGaussianHMM(
            5,
            n_iter=1000,
            tol=1e-9,
            random_state=random_state,
            init_params="mc",
            covariance_type=self.covariance_type,
            implementation=implementation,
        )
        vi_uniform_startprob_and_transmat(model, lengths)
        model.fit(sequences, lengths)
        # Perform one check that we are converging to the right answer
        assert sorted(model.means_posterior_.ravel())[3] == pytest.approx(
            self.test_fit_mcgrory_titterington1d_mean
        ), model.means_posterior_

        em_hmm = hmm.GaussianHMM(
            n_components=model.n_components,
            implementation=implementation,
            covariance_type=self.covariance_type,
        )
        em_hmm.startprob_ = model.startprob_
        em_hmm.transmat_ = model.transmat_
        em_hmm.means_ = model.means_posterior_
        em_hmm.covars_ = model._covars_

        compare_variational_and_em_models(model, em_hmm, sequences, lengths)

    @pytest.mark.parametrize("implementation", ["scaling", "log"])
    def test_common_initialization(self, implementation):
        random_state = check_random_state(234234)
        sequences, lengths = get_sequences(
            50, 10, model=get_mcgrory_titterington(), rs=random_state
        )

        model = vhmm.VariationalGaussianHMM(
            4,
            n_iter=500,
            tol=1e-9,
            random_state=random_state,
            covariance_type="incorrect",
            implementation=implementation,
        )
        with pytest.raises(ValueError, match="incorrect is invalid"):
            assert_log_likelihood_increasing(model, sequences, lengths, 10)

        model = vhmm.VariationalGaussianHMM(
            4,
            n_iter=500,
            tol=1e-9,
            random_state=random_state,
            covariance_type="incorrect",
            init_params="",
            implementation=implementation,
        )
        model.startprob_ = np.asarray([0.25, 0.25, 0.25, 0.25])
        with pytest.raises(ValueError, match="incorrect is invalid"):
            model.score(sequences, lengths)

        # Manually setup means - should converge
        model = vhmm.VariationalGaussianHMM(
            4,
            n_iter=500,
            tol=1e-9,
            random_state=random_state,
            init_params="stc",
            covariance_type=self.covariance_type,
            implementation=implementation,
        )
        model.means_prior_ = [[1], [1], [1], [1]]
        model.means_posterior_ = [[2], [1], [3], [4]]
        model.beta_prior_ = [1, 1, 1, 1]
        model.beta_posterior_ = [1, 1, 1, 1]
        assert_log_likelihood_increasing(model, sequences, lengths, 10)

        # Means have wrong shape
        model = vhmm.VariationalGaussianHMM(
            4,
            n_iter=500,
            tol=1e-9,
            random_state=random_state,
            init_params="stc",
            covariance_type=self.covariance_type,
            implementation=implementation,
        )
        model.means_prior_ = [[1], [1], [1]]
        model.means_posterior_ = [[1], [1], [1], [1]]
        model.beta_prior_ = [1, 1, 1, 1]
        model.beta_posterior_ = [1, 1, 1, 1]
        with pytest.raises(
            ValueError,
            match=re.escape(
                "means_prior_ have shape (n_components, n_features)"
            ),
        ):
            assert_log_likelihood_increasing(model, sequences, lengths, 10)

        model = vhmm.VariationalGaussianHMM(
            4,
            n_iter=500,
            tol=1e-9,
            random_state=random_state,
            init_params="stc",
            covariance_type=self.covariance_type,
            implementation=implementation,
        )
        model.means_prior_ = [[1], [1], [1], [1]]
        model.means_posterior_ = [[1], [1], [1]]
        model.beta_prior_ = [1, 1, 1, 1]
        model.beta_posterior_ = [1, 1, 1, 1]
        with pytest.raises(
            ValueError,
            match=re.escape(
                "means_posterior_ must have shape (n_components, n_features)"
            ),
        ):
            assert_log_likelihood_increasing(model, sequences, lengths, 10)

        # beta's have wrong shape
        model = vhmm.VariationalGaussianHMM(
            4,
            n_iter=500,
            tol=1e-9,
            random_state=random_state,
            init_params="stc",
            covariance_type=self.covariance_type,
            implementation=implementation,
        )
        model.means_prior_ = [[1], [1], [1], [1]]
        model.means_posterior_ = [[2], [1], [3], [4]]
        model.beta_prior_ = [1, 1, 1]
        model.beta_posterior_ = [1, 1, 1, 1]
        with pytest.raises(
            ValueError,
            match=re.escape("beta_prior_ have shape (n_components,)"),
        ):
            assert_log_likelihood_increasing(model, sequences, lengths, 10)

        model = vhmm.VariationalGaussianHMM(
            4,
            n_iter=500,
            tol=1e-9,
            random_state=random_state,
            init_params="stc",
            covariance_type=self.covariance_type,
            implementation=implementation,
        )
        model.means_prior_ = [[1], [1], [1], [1]]
        model.means_posterior_ = [[2], [1], [3], [4]]
        model.beta_prior_ = [1, 1, 1, 1]
        model.beta_posterior_ = [1, 1, 1]
        with pytest.raises(
            ValueError,
            match=re.escape("beta_posterior_ must have shape (n_components,)"),
        ):
            assert_log_likelihood_increasing(model, sequences, lengths, 10)


class TestFull(_TestGaussian):
    covariance_type = "full"
    test_fit_mcgrory_titterington1d_mean = 1.41058519

    def new_for_init(self, implementation):
        model = vhmm.VariationalGaussianHMM(
            4,
            n_iter=500,
            tol=1e-9,
            init_params="stm",
            covariance_type=self.covariance_type,
            implementation=implementation,
        )
        model.dof_prior_ = [1, 1, 1, 1]
        model.dof_posterior_ = [1, 1, 1, 1]
        model.scale_prior_ = [[[2.0]], [[2.0]], [[2.0]], [[2]]]
        model.scale_posterior_ = [[[2.0]], [[2.0]], [[2.0]], [[2.0]]]
        return model

    @pytest.mark.parametrize("implementation", ["scaling", "log"])
    def test_initialization(self, implementation):
        random_state = check_random_state(234234)
        sequences, lengths = get_sequences(
            50, 10, model=get_mcgrory_titterington()
        )

        # dof's have wrong shape
        model = self.new_for_init(implementation)
        model.dof_prior_ = [1, 1, 1]
        with pytest.raises(
            ValueError,
            match=re.escape("dof_prior_ have shape (n_components,)"),
        ):
            assert_log_likelihood_increasing(model, sequences, lengths, 10)

        model = self.new_for_init(implementation)
        model.dof_posterior_ = [1, 1, 1]
        with pytest.raises(
            ValueError,
            match=re.escape("dof_posterior_ must have shape (n_components,)"),
        ):
            assert_log_likelihood_increasing(model, sequences, lengths, 10)

        # scales's have wrong shape
        model = self.new_for_init(implementation)
        model.scale_prior_ = [[[2.0]], [[2.0]], [[2.0]]]
        with pytest.raises(ValueError, match="scale_prior_ must have shape"):
            assert_log_likelihood_increasing(model, sequences, lengths, 10)

        model = self.new_for_init(implementation)
        model.scale_posterior_ = [[2.0]], [[2.0]], [[2.0]]  # this is wrong
        with pytest.raises(
            ValueError, match="scale_posterior_ must have shape"
        ):
            assert_log_likelihood_increasing(model, sequences, lengths, 10)

        # Manually setup covariance
        model = vhmm.VariationalGaussianHMM(
            4,
            n_iter=500,
            tol=1e-9,
            init_params="stm",
            covariance_type="incorrect",
            implementation=implementation,
        )
        with pytest.raises(ValueError, match="incorrect is invalid"):
            assert_log_likelihood_increasing(model, sequences, lengths, 10)

        # Set priors correctly via params
        model = vhmm.VariationalGaussianHMM(
            4,
            n_iter=500,
            tol=1e-9,
            random_state=random_state,
            covariance_type=self.covariance_type,
            implementation=implementation,
            means_prior=[[0.0], [0.0], [0.0], [0.0]],
            beta_prior=[2.0, 2.0, 2.0, 2.0],
            dof_prior=[2.0, 2.0, 2.0, 2.0],
            scale_prior=[[[2.0]], [[2.0]], [[2.0]], [[2.0]]],
        )
        assert_log_likelihood_increasing(model, sequences, lengths, 10)
        assert np.all(model.means_prior_ == 0)
        assert np.all(model.beta_prior_ == 2.0)
        assert np.all(model.dof_prior_ == 2.0)
        assert np.all(model.scale_prior_ == 2.0)

        # Manually set everything
        model = vhmm.VariationalGaussianHMM(
            4,
            n_iter=500,
            tol=1e-9,
            random_state=random_state,
            covariance_type=self.covariance_type,
            implementation=implementation,
            init_params="",
        )
        model.means_prior_ = [[0.0], [0.0], [0.0], [0.0]]
        model.means_posterior_ = [[2], [1], [3], [4]]
        model.beta_prior_ = [2.0, 2.0, 2.0, 2.0]
        model.beta_posterior_ = [1, 1, 1, 1]
        model.dof_prior_ = [2.0, 2.0, 2.0, 2.0]
        model.dof_posterior_ = [1, 1, 1, 1]
        model.scale_prior_ = [[[2.0]], [[2.0]], [[2.0]], [[2.0]]]
        model.scale_posterior_ = [[[2.0]], [[2.0]], [[2.0]], [[2.0]]]
        assert_log_likelihood_increasing(model, sequences, lengths, 10)


class TestTied(_TestGaussian):
    test_fit_mcgrory_titterington1d_mean = 1.4774254
    covariance_type = "tied"

    def new_for_init(self, implementation):
        model = vhmm.VariationalGaussianHMM(
            4,
            n_iter=500,
            tol=1e-9,
            init_params="stm",
            covariance_type=self.covariance_type,
            implementation=implementation,
        )
        model.dof_prior_ = 1
        model.dof_posterior_ = 1
        model.scale_prior_ = [[2]]
        model.scale_posterior_ = [[2]]
        return model

    @pytest.mark.parametrize("implementation", ["scaling", "log"])
    def test_initialization(self, implementation):
        random_state = check_random_state(234234)
        sequences, lengths = get_sequences(
            50, 10, model=get_mcgrory_titterington()
        )

        # dof's have wrong shape
        model = self.new_for_init(implementation)
        model.dof_prior_ = [1]
        with pytest.raises(ValueError, match="dof_prior_ should be numeric"):
            assert_log_likelihood_increasing(model, sequences, lengths, 10)

        model = self.new_for_init(implementation)
        model.dof_posterior_ = [1]
        with pytest.raises(
            ValueError, match="dof_posterior_ should be numeric"
        ):
            assert_log_likelihood_increasing(model, sequences, lengths, 10)

        # scales's have wrong shape
        model = self.new_for_init(implementation)
        model.scale_prior_ = [[[2]]]
        with pytest.raises(ValueError, match="scale_prior_ must have shape"):
            assert_log_likelihood_increasing(model, sequences, lengths, 10)

        model = self.new_for_init(implementation)
        model.scale_posterior_ = [
            [[2.0]],
            [[2.0]],
            [[2.0]],
        ]  # this is wrong
        with pytest.raises(
            ValueError, match="scale_posterior_ must have shape"
        ):
            assert_log_likelihood_increasing(model, sequences, lengths, 10)

        # Manually setup covariance
        model = vhmm.VariationalGaussianHMM(
            4,
            n_iter=500,
            tol=1e-9,
            init_params="stm",
            covariance_type="incorrect",
            implementation=implementation,
        )
        with pytest.raises(ValueError, match="incorrect is invalid"):
            assert_log_likelihood_increasing(model, sequences, lengths, 10)

        # Set priors correctly via params
        model = vhmm.VariationalGaussianHMM(
            4,
            n_iter=500,
            tol=1e-9,
            random_state=random_state,
            covariance_type=self.covariance_type,
            implementation=implementation,
            means_prior=[[0.0], [0.0], [0.0], [0.0]],
            beta_prior=[2.0, 2.0, 2.0, 2.0],
            dof_prior=2,
            scale_prior=[[2]],
        )
        assert_log_likelihood_increasing(model, sequences, lengths, 10)
        assert np.all(model.means_prior_ == 0)
        assert np.all(model.beta_prior_ == 2.0)
        assert np.all(model.dof_prior_ == 2.0)
        assert np.all(model.scale_prior_ == 2.0)

        # Manually set everything
        model = vhmm.VariationalGaussianHMM(
            4,
            n_iter=500,
            tol=1e-9,
            random_state=random_state,
            covariance_type=self.covariance_type,
            implementation=implementation,
            init_params="",
        )
        model.means_prior_ = [[0.0], [0.0], [0.0], [0.0]]
        model.means_posterior_ = [[2], [1], [3], [4]]
        model.beta_prior_ = [2.0, 2.0, 2.0, 2.0]
        model.beta_posterior_ = [1, 1, 1, 1]
        model.dof_prior_ = 2
        model.dof_posterior_ = 1
        model.scale_prior_ = [[2]]
        model.scale_posterior_ = [[2]]
        assert_log_likelihood_increasing(model, sequences, lengths, 10)

    @pytest.mark.parametrize("attr", ["dof_prior_", "dof_posterior_"])
    def test_dof_stays_a_number(self, attr):
        """
        The degrees of freedom of a ``tied`` model are numbers: a number is
        kept as the object given, a fit leaves numbers, and a list is
        converted to an array, which ``fit`` refuses as not numeric.
        """
        sequences, lengths = get_sequences(
            20, 2, model=get_mcgrory_titterington(), rs=check_random_state(0)
        )
        model = self.new_for_init("log")
        number = np.int64(3)
        setattr(model, attr, number)
        assert getattr(model, attr) is number
        model.n_iter = 2
        model.fit(sequences, lengths)
        assert isinstance(model.dof_prior_, numbers.Number)
        assert isinstance(model.dof_posterior_, numbers.Number)
        model = self.new_for_init("log")
        setattr(model, attr, [1])
        assert type(getattr(model, attr)) is np.ndarray
        assert getattr(model, attr).dtype == float
        with pytest.raises(ValueError, match=f"{attr} should be numeric"):
            model.fit(sequences, lengths)


class TestSpherical(_TestGaussian):
    test_fit_mcgrory_titterington1d_mean = 1.4105851867634462
    covariance_type = "spherical"

    def new_for_init(self, implementation):
        model = vhmm.VariationalGaussianHMM(
            4,
            n_iter=500,
            tol=1e-9,
            init_params="stm",
            covariance_type=self.covariance_type,
            implementation=implementation,
        )
        model.dof_prior_ = [1, 1, 1, 1]
        model.dof_posterior_ = [1, 1, 1, 1]
        model.scale_prior_ = [2, 2, 2, 2]
        model.scale_posterior_ = [2, 2, 2, 2]
        return model

    @pytest.mark.parametrize("implementation", ["scaling", "log"])
    def test_initialization(self, implementation):
        random_state = check_random_state(234234)
        sequences, lengths = get_sequences(
            50, 10, model=get_mcgrory_titterington()
        )

        # dof's have wrong shape
        model = self.new_for_init(implementation)
        model.dof_prior_ = [1, 1, 1]
        with pytest.raises(
            ValueError,
            match=re.escape("dof_prior_ have shape (n_components,)"),
        ):
            assert_log_likelihood_increasing(model, sequences, lengths, 10)

        model = self.new_for_init(implementation)
        model.dof_posterior_ = [1, 1, 1]
        with pytest.raises(
            ValueError,
            match=re.escape("dof_posterior_ must have shape (n_components,)"),
        ):
            assert_log_likelihood_increasing(model, sequences, lengths, 10)

        # scales's have wrong shape
        model = self.new_for_init(implementation)
        model.scale_prior_ = [2, 2, 2]
        with pytest.raises(ValueError, match="scale_prior_ must have shape"):
            assert_log_likelihood_increasing(model, sequences, lengths, 10)

        model = self.new_for_init(implementation)
        model.scale_posterior_ = [2, 2, 2]  # this is wrong
        with pytest.raises(
            ValueError, match="scale_posterior_ must have shape"
        ):
            assert_log_likelihood_increasing(model, sequences, lengths, 10)

        # Manually setup covariance
        model = vhmm.VariationalGaussianHMM(
            4,
            n_iter=500,
            tol=1e-9,
            init_params="stm",
            covariance_type="incorrect",
            implementation=implementation,
        )
        with pytest.raises(ValueError, match="incorrect is invalid"):
            assert_log_likelihood_increasing(model, sequences, lengths, 10)

        # Set priors correctly via params
        model = vhmm.VariationalGaussianHMM(
            4,
            n_iter=500,
            tol=1e-9,
            random_state=random_state,
            covariance_type=self.covariance_type,
            implementation=implementation,
            means_prior=[[0.0], [0.0], [0.0], [0.0]],
            beta_prior=[2.0, 2.0, 2.0, 2.0],
            dof_prior=[2.0, 2.0, 2.0, 2.0],
            scale_prior=[2, 2, 2, 2],
        )
        assert_log_likelihood_increasing(model, sequences, lengths, 10)
        assert np.all(model.means_prior_ == 0)
        assert np.all(model.beta_prior_ == 2.0)
        assert np.all(model.dof_prior_ == 2.0)
        assert np.all(model.scale_prior_ == 2.0)

        # Manually set everything
        model = vhmm.VariationalGaussianHMM(
            4,
            n_iter=500,
            tol=1e-9,
            random_state=random_state,
            covariance_type=self.covariance_type,
            implementation=implementation,
            init_params="",
        )
        model.means_prior_ = [[0.0], [0.0], [0.0], [0.0]]
        model.means_posterior_ = [[2], [1], [3], [4]]
        model.beta_prior_ = [2.0, 2.0, 2.0, 2.0]
        model.beta_posterior_ = [1, 1, 1, 1]
        model.dof_prior_ = [2.0, 2.0, 2.0, 2.0]
        model.dof_posterior_ = [1, 1, 1, 1]
        model.scale_prior_ = [2, 2, 2, 2]
        model.scale_posterior_ = [2, 2, 2, 2]
        assert_log_likelihood_increasing(model, sequences, lengths, 10)


class TestDiagonal(_TestGaussian):
    test_fit_mcgrory_titterington1d_mean = 1.410585186763446
    covariance_type = "diag"

    def new_for_init(self, implementation):
        model = vhmm.VariationalGaussianHMM(
            4,
            n_iter=500,
            tol=1e-9,
            init_params="stm",
            covariance_type=self.covariance_type,
            implementation=implementation,
        )
        model.dof_prior_ = [1, 1, 1, 1]
        model.dof_posterior_ = [1, 1, 1, 1]
        model.scale_prior_ = [[2], [2], [2], [2]]
        model.scale_posterior_ = [[2], [2], [2], [2]]
        return model

    @pytest.mark.parametrize("implementation", ["scaling", "log"])
    def test_initialization(self, implementation):
        random_state = check_random_state(234234)
        sequences, lengths = get_sequences(
            50, 10, model=get_mcgrory_titterington()
        )

        # dof's have wrong shape
        model = self.new_for_init(implementation)
        model.dof_prior_ = [1, 1, 1]
        with pytest.raises(
            ValueError,
            match=re.escape("dof_prior_ have shape (n_components,)"),
        ):
            assert_log_likelihood_increasing(model, sequences, lengths, 10)

        model = self.new_for_init(implementation)
        model.dof_posterior_ = [1, 1, 1]
        with pytest.raises(
            ValueError,
            match=re.escape("dof_posterior_ must have shape (n_components,)"),
        ):
            assert_log_likelihood_increasing(model, sequences, lengths, 10)

        # scales's have wrong shape
        model = self.new_for_init(implementation)
        model.scale_prior_ = [[2], [2], [2]]
        with pytest.raises(ValueError, match="scale_prior_ must have shape"):
            assert_log_likelihood_increasing(model, sequences, lengths, 10)

        model = vhmm.VariationalGaussianHMM(
            4,
            n_iter=500,
            tol=1e-9,
            init_params="stm",
            covariance_type=self.covariance_type,
            implementation=implementation,
        )
        model.dof_prior_ = [1, 1, 1, 1]
        model.dof_posterior_ = [1, 1, 1, 1]
        model.scale_prior_ = [[2], [2], [2], [2]]
        model.scale_posterior_ = [[2, 2, 2]]  # this is wrong
        with pytest.raises(
            ValueError, match="scale_posterior_ must have shape"
        ):
            assert_log_likelihood_increasing(model, sequences, lengths, 10)

        # Set priors correctly via params
        model = vhmm.VariationalGaussianHMM(
            4,
            n_iter=500,
            tol=1e-9,
            random_state=random_state,
            covariance_type=self.covariance_type,
            implementation=implementation,
            means_prior=[[0.0], [0.0], [0.0], [0.0]],
            beta_prior=[2.0, 2.0, 2.0, 2.0],
            dof_prior=[2.0, 2.0, 2.0, 2.0],
            scale_prior=[[2], [2], [2], [2]],
        )
        assert_log_likelihood_increasing(model, sequences, lengths, 10)
        assert np.all(model.means_prior_ == 0)
        assert np.all(model.beta_prior_ == 2.0)
        assert np.all(model.dof_prior_ == 2.0)
        assert np.all(model.scale_prior_ == 2.0)

        # Manually set everything
        model = vhmm.VariationalGaussianHMM(
            4,
            n_iter=500,
            tol=1e-9,
            random_state=random_state,
            covariance_type=self.covariance_type,
            implementation=implementation,
            init_params="",
        )
        model.means_prior_ = [[0.0], [0.0], [0.0], [0.0]]
        model.means_posterior_ = [[2], [1], [3], [4]]
        model.beta_prior_ = [2.0, 2.0, 2.0, 2.0]
        model.beta_posterior_ = [1, 1, 1, 1]
        model.dof_prior_ = [2.0, 2.0, 2.0, 2.0]
        model.dof_posterior_ = [1, 1, 1, 1]
        model.scale_prior_ = [[2], [2], [2], [2]]
        model.scale_posterior_ = [[2], [2], [2], [2]]
        assert_log_likelihood_increasing(model, sequences, lengths, 10)


def test_covars_before_n_features():
    """
    ``covars_`` of a ``diag`` model is read before ``n_features`` is known:
    the full matrices need no feature count.
    """
    model = vhmm.VariationalGaussianHMM(2, "diag")
    model.covars_ = np.array([[1.0, 2.0], [3.0, 4.0]])
    assert not hasattr(model, "n_features")
    expected = np.array([np.diag([1.0, 2.0]), np.diag([3.0, 4.0])])
    assert model.covars_.tobytes() == expected.tobytes()


@pytest.mark.parametrize(
    "covariance_type", ["full", "diag", "spherical", "tied"]
)
def test_covars_returned_can_be_assigned_back(covariance_type):
    """
    The matrices ``covars_`` returns, assigned to a model of the same type,
    give the same ``covars_``, dtype and bytes; the model stores the
    source's layout and values, in the dtype ``covars_`` returns.
    """
    X = np.random.RandomState(10).normal(size=(100, 3))
    source = vhmm.VariationalGaussianHMM(
        2, covariance_type, random_state=0, n_iter=5
    ).fit(X)
    target = vhmm.VariationalGaussianHMM(2, covariance_type)
    target.means_posterior_ = source.means_posterior_
    covars = source.covars_
    assert covars is not None
    target.covars_ = covars
    for got, want in [
        (target.covars_, covars),
        (target._covars_, np.asarray(source._covars_, dtype=covars.dtype)),
    ]:
        assert (got.dtype, got.shape, got.tobytes()) == (
            want.dtype,
            want.shape,
            want.tobytes(),
        )


def _copy_fitted(source, model):
    """Give *model* every fitted attribute of *source* but the monitor."""
    for name, value in vars(source).items():
        if name.endswith("_") and name not in ("monitor_", "state_occupancy_"):
            setattr(model, name, value)


def _width_refusal(covariance_type="full"):
    """
    ``(model, wider, X4)``: *model* has the parameters of a fit on three
    features and no ``n_features``; *wider* is fitted on ``X4``, which has
    four.
    """
    rs = np.random.RandomState(0)
    X3 = rs.normal(size=(50, 3))
    X4 = rs.normal(size=(50, 4))
    narrow = vhmm.VariationalGaussianHMM(
        2, covariance_type, random_state=0, n_iter=1
    ).fit(X3)
    wider = vhmm.VariationalGaussianHMM(
        2, covariance_type, random_state=0, n_iter=1
    ).fit(X4)
    model = vhmm.VariationalGaussianHMM(
        2, covariance_type, init_params="", random_state=0
    )
    _copy_fitted(narrow, model)
    return model, wider, X4


def test_score_after_a_width_refusal_and_wider_posteriors():
    """
    After a ``fit`` refused on ``X`` of another width, the parameters of
    that width set by hand score ``X`` as the model they come from.
    """
    model, wider, X4 = _width_refusal()
    with pytest.raises(
        ValueError,
        match=re.escape("means_prior_ have shape (n_components, n_features)"),
    ):
        model.fit(X4)
    _copy_fitted(wider, model)
    assert model.score(X4) == wider.score(X4)


def test_spherical_covars_after_a_refused_fit_is_as_before():
    """
    A ``fit`` refused on ``X`` of another width leaves the number of
    features as it was: ``covars_`` of a ``spherical`` model keeps the
    shape and values it had before the call.
    """
    model, _, X4 = _width_refusal("spherical")
    before = model.covars_
    assert before.shape == (2, 3, 3)
    with pytest.raises(
        ValueError,
        match=re.escape("means_prior_ have shape (n_components, n_features)"),
    ):
        model.fit(X4)
    after = model.covars_
    assert after.shape == before.shape
    assert after.tobytes() == before.tobytes()


@pytest.mark.parametrize("means", [None, np.zeros(2)], ids=["unset", "1-D"])
def test_spherical_covars_name_means_posterior(means):
    """
    ``covars_`` of a ``spherical`` model with no feature count names
    ``means_posterior_``, the attribute to set, when that is unset or of
    the wrong shape.
    """
    model = vhmm.VariationalGaussianHMM(2, "spherical")
    model.covars_ = np.array([1.0, 2.0])
    if means is not None:
        model.means_posterior_ = means
    with pytest.raises(ValueError, match="means_posterior_"):
        _ = model.covars_


@pytest.mark.parametrize(
    "covariance_type", ["full", "diag", "spherical", "tied"]
)
def test_list_start_and_transition_posteriors_fit(covariance_type):
    """
    A ``startprob_posterior_`` and a ``transmat_posterior_`` given as lists
    are converted when assigned, so a refit from them equals the refit from
    the arrays.
    """
    X = np.random.RandomState(10).normal(size=(100, 2))
    fitted = vhmm.VariationalGaussianHMM(
        2, covariance_type, random_state=0, n_iter=5
    ).fit(X)
    from_arrays = vhmm.VariationalGaussianHMM(
        2, covariance_type, init_params="", random_state=0, n_iter=5
    )
    _copy_fitted(fitted, from_arrays)
    from_lists = vhmm.VariationalGaussianHMM(
        2, covariance_type, init_params="", random_state=0, n_iter=5
    )
    _copy_fitted(fitted, from_lists)
    from_lists.startprob_posterior_ = fitted.startprob_posterior_.tolist()
    from_lists.transmat_posterior_ = fitted.transmat_posterior_.tolist()
    from_arrays.fit(X)
    from_lists.fit(X)
    assert from_lists.monitor_.history == from_arrays.monitor_.history
    assert (
        from_lists.means_posterior_.tobytes()
        == from_arrays.means_posterior_.tobytes()
    )


def _copy_posteriors(source, model):
    """Give *model* the priors and posteriors of *source*, and nothing else."""
    for name, value in vars(source).items():
        if name.endswith(("_prior_", "_posterior_")):
            setattr(model, name, value)


@pytest.mark.parametrize("params, n_iter", [("stm", 5), ("stmc", 0)])
@pytest.mark.parametrize(
    "covariance_type", ["full", "diag", "spherical", "tied"]
)
def test_fit_sets_covars_from_assigned_posteriors(
    covariance_type, params, n_iter
):
    """
    A model given its priors and posteriors and no covariances, fitted with
    ``"c"`` left out of ``params`` or with no iteration, stores as its
    covariances ``scale_posterior_`` over ``dof_posterior_``, as the M-step
    computes them, and predicts.
    """
    X = np.random.RandomState(10).normal(size=(100, 2))
    fitted = vhmm.VariationalGaussianHMM(
        2, covariance_type, random_state=0, n_iter=5
    ).fit(X)
    model = vhmm.VariationalGaussianHMM(
        2,
        covariance_type,
        init_params="",
        params=params,
        random_state=0,
        n_iter=n_iter,
    )
    _copy_posteriors(fitted, model)
    assert not hasattr(model, "_covars_")
    assert model.fit(X) is model
    scale = np.asarray(model.scale_posterior_)
    dof = np.asarray(model.dof_posterior_)
    if covariance_type == "full":
        expected = scale / dof[:, None, None]
    elif covariance_type == "diag":
        expected = scale / dof[:, None]
    else:
        expected = scale / dof
    stored = model._covars_
    assert (stored.dtype, stored.shape, stored.tobytes()) == (
        expected.dtype,
        expected.shape,
        expected.tobytes(),
    )
    covars = model.covars_
    assert covars is not None
    assert covars.shape == (2, 2, 2)
    assert model.predict(X).shape == (100,)


def _seeded_normal(n_features):
    return np.random.RandomState(12).normal(size=(40, n_features))


class _FullMStepAsWritten(vhmm.VariationalGaussianHMM):
    """
    The ``full`` covariance update of hmmlearn 0.3.3 for a model that keeps
    its means, as written: the reference for the fits in which every scale
    matrix is usable, and for the matrix a state has before it is tested.
    """

    def _do_mstep(self, stats):
        super(vhmm.VariationalGaussianHMM, self)._do_mstep(stats)
        assert self.covariance_type == "full"
        assert "c" in self.params
        assert "m" not in self.params
        means_prior = np.asarray(self.means_prior_)
        means = np.asarray(self.means_posterior_)
        dof = np.asarray(self.dof_prior_) + stats["post"]
        scale = (
            np.asarray(self.scale_prior_)
            + stats["obs*obs.T"]
            + np.einsum(
                "c,ci,cj->cij",
                np.asarray(self.beta_prior_),
                means_prior,
                means_prior,
            )
            - np.einsum(
                "c,ci,cj->cij", np.asarray(self.beta_posterior_), means, means
            )
        )
        self.dof_posterior_ = dof
        self.scale_posterior_ = scale
        self._covars_ = (
            np.asarray(self.scale_posterior_)
            / np.asarray(self.dof_posterior_)[:, None, None]
        )


FITTED = (
    "startprob_posterior_",
    "transmat_posterior_",
    "means_posterior_",
    "beta_posterior_",
    "dof_posterior_",
    "scale_posterior_",
    "_covars_",
)


def _fitted_bytes(model):
    values = [np.asarray(getattr(model, name)) for name in FITTED]
    values.append(np.asarray(model.monitor_.history, dtype=float))
    return [(v.dtype, v.shape, v.tobytes()) for v in values]


@pytest.mark.parametrize("implementation", ["log", "scaling"])
@pytest.mark.parametrize("n_iter", [1, 5])
@pytest.mark.parametrize("params", ["stc", "c"])
@pytest.mark.parametrize("n_components", [2, 3])
def test_full_fit_that_keeps_its_means_has_positive_definite_covariances(
    n_components, params, n_iter, implementation
):
    """
    A ``full`` model fitted with ``"c"`` but not ``"m"`` in ``params``, on
    data for which the covariance update of hmmlearn 0.3.3 gives a state a
    matrix with a negative eigenvalue: ``fit`` returns, ``covars_`` is
    symmetric and positive-definite, and the model scores and predicts.
    """
    X = _seeded_normal(3)
    model = vhmm.VariationalGaussianHMM(
        n_components,
        "full",
        params=params,
        n_iter=n_iter,
        random_state=2,
        implementation=implementation,
    )
    assert model.fit(X) is model
    covars = model.covars_
    assert covars is not None
    assert covars.shape == (n_components, 3, 3)
    assert np.allclose(covars, covars.transpose(0, 2, 1), rtol=0, atol=1e-12)
    assert (np.linalg.eigvalsh(covars) > 0).all()
    assert np.isfinite(model.score(X))
    assert model.predict(X).shape == (40,)


def test_full_fit_that_keeps_its_means_on_two_sequences():
    """The same fit on the samples split into two sequences."""
    X = _seeded_normal(3)
    model = vhmm.VariationalGaussianHMM(
        2, "full", params="stc", n_iter=5, random_state=2
    )
    model.fit(X, [20, 20])
    assert (np.linalg.eigvalsh(np.asarray(model.covars_)) > 0).all()
    assert np.isfinite(model.score(X, [20, 20]))


def test_unusable_full_scale_gives_the_scatter_about_the_kept_means():
    """
    One iteration on the seeded samples, two states. The update of
    hmmlearn 0.3.3 gives state 1 a scale matrix with one negative
    eigenvalue (state 0's is positive-definite), so every state of that
    M-step gets ``scale_prior_`` plus the posterior-weighted scatter of the
    samples about its kept mean plus ``beta_prior_`` times the outer
    product of the kept mean minus ``means_prior_``. The scatter is
    computed here from the samples and the posteriors of the E-step, not
    from the statistics.
    """
    X = _seeded_normal(3)
    recorded = {}

    class Recorder(vhmm.VariationalGaussianHMM):
        def _accumulate_sufficient_statistics(
            self, stats, X, lattice, posteriors, fwdlattice, bwdlattice
        ):
            recorded["posteriors"] = posteriors.copy()
            super()._accumulate_sufficient_statistics(
                stats, X, lattice, posteriors, fwdlattice, bwdlattice
            )

        def _do_mstep(self, stats):
            recorded["stats"] = {k: np.copy(v) for k, v in stats.items()}
            super()._do_mstep(stats)

    model = Recorder(2, "full", params="stc", n_iter=1, random_state=2)
    model.fit(X)
    stats = recorded["stats"]
    gamma = recorded["posteriors"]
    means = np.asarray(model.means_posterior_)
    means_prior = np.asarray(model.means_prior_)
    beta_prior = np.asarray(model.beta_prior_)
    scale_prior = np.asarray(model.scale_prior_)
    beta = np.asarray(model.beta_posterior_)
    as_written = (
        scale_prior
        + stats["obs*obs.T"]
        + np.einsum("c,ci,cj->cij", beta_prior, means_prior, means_prior)
        - np.einsum("c,ci,cj->cij", beta, means, means)
    )
    eigenvalues = np.linalg.eigvalsh(as_written)
    assert (eigenvalues[0] > 0).all()
    assert (eigenvalues[1] < 0).sum() == 1

    centred = X[:, None, :] - means
    shift = means - means_prior
    expected = (
        scale_prior
        + np.einsum("tc,tci,tcj->cij", gamma, centred, centred)
        + np.einsum("c,ci,cj->cij", beta_prior, shift, shift)
    )
    scale = np.asarray(model.scale_posterior_)
    np.testing.assert_allclose(scale, expected, rtol=1e-10, atol=1e-12)
    dof = np.asarray(model.dof_posterior_)
    dof_prior = np.asarray(model.dof_prior_)
    np.testing.assert_allclose(dof, dof_prior + gamma.sum(axis=0))
    assert model._covars_.tobytes() == (scale / dof[:, None, None]).tobytes()


@pytest.mark.parametrize("n_iter", [1, 5])
@pytest.mark.parametrize("params", ["stc", "c"])
@pytest.mark.parametrize(
    "n_components, n_features",
    [(1, 3), (2, 2)],
    ids=["one-state", "two-states-two-features"],
)
def test_full_fit_whose_scale_matrices_are_usable_is_as_written(
    n_components, n_features, params, n_iter
):
    """
    Fits that keep their means in which the update of hmmlearn 0.3.3 gives
    every state a positive-definite scale matrix at every iteration: every
    fitted array and ``monitor_.history`` equal, byte for byte, those of
    the update as written.
    """
    X = _seeded_normal(n_features)
    keywords = {"params": params, "n_iter": n_iter, "random_state": 2}
    model = vhmm.VariationalGaussianHMM(n_components, "full", **keywords)
    reference = _FullMStepAsWritten(n_components, "full", **keywords)
    model.fit(X)
    reference.fit(X)
    assert np.isfinite(reference.score(X))
    assert _fitted_bytes(model) == _fitted_bytes(reference)


FULL_TESTS = ("_unusable_full_scales", "_determinant_sign")
DIAGONAL_TESTS = ("_unusable_diagonal_scales",)


@pytest.mark.parametrize(
    "covariance_type, params, never_called",
    [
        ("full", "stmc", FULL_TESTS + DIAGONAL_TESTS),
        ("full", "mc", FULL_TESTS + DIAGONAL_TESTS),
        ("full", "st", FULL_TESTS + DIAGONAL_TESTS),
        ("tied", "stc", FULL_TESTS + DIAGONAL_TESTS),
        ("diag", "stc", FULL_TESTS),
        ("spherical", "stc", FULL_TESTS),
        ("full", "stc", DIAGONAL_TESTS),
        ("diag", "stmc", FULL_TESTS + DIAGONAL_TESTS),
        ("diag", "mc", FULL_TESTS + DIAGONAL_TESTS),
        ("diag", "st", FULL_TESTS + DIAGONAL_TESTS),
        ("spherical", "stmc", FULL_TESTS + DIAGONAL_TESTS),
        ("spherical", "mc", FULL_TESTS + DIAGONAL_TESTS),
        ("spherical", "st", FULL_TESTS + DIAGONAL_TESTS),
    ],
    ids=[
        "full-stmc",
        "full-mc",
        "full-st",
        "tied-stc",
        "diag-stc-not-the-full-test",
        "spherical-stc-not-the-full-test",
        "full-stc-not-the-diagonal-test",
        "diag-stmc",
        "diag-mc",
        "diag-st",
        "spherical-stmc",
        "spherical-mc",
        "spherical-st",
    ],
)
def test_scale_tests_run_only_for_the_models_they_are_for(
    covariance_type, params, never_called, monkeypatch
):
    """
    A fit that updates its means, one that does not update its
    covariances and a ``tied`` fit test no scale: they run the lines they
    ran before. A ``diag`` or ``spherical`` fit that keeps its means
    compares the entries of its scales and never calls the test of the
    ``full`` matrices or its determinant sign; a ``full`` one never calls
    the test of the diagonal scales.
    """

    def refuse(*args):
        raise AssertionError("the scales were tested")

    for name in never_called:
        monkeypatch.setattr(vhmm, name, refuse)
    X = _seeded_normal(3)
    model = vhmm.VariationalGaussianHMM(
        2, covariance_type, params=params, n_iter=5, random_state=2
    )
    model.fit(X)
    assert np.isfinite(model.score(X))


def _hand_model(cls, params, means, beta):
    """
    Two features, identity scale prior, ``beta_prior_`` 1, ``means_prior_``
    at the origin, ``dof_prior_`` 2: one state per row of ``means``.
    """
    n = len(means)
    model = cls(n, "full", params=params, init_params="")
    model.n_features = 2
    model.means_prior_ = np.zeros((n, 2))
    model.beta_prior_ = np.ones(n)
    model.dof_prior_ = np.full(n, 2.0)
    model.scale_prior_ = np.broadcast_to(np.eye(2), (n, 2, 2)).copy()
    model.means_posterior_ = np.array(means, dtype=float)
    model.beta_posterior_ = np.array(beta, dtype=float)
    model.dof_posterior_ = np.full(n, 2.0)
    model.scale_posterior_ = np.broadcast_to(np.eye(2), (n, 2, 2)).copy()
    return model


def _hand_stats(mass):
    """
    Per state, the samples (1, 1) and (1, -1) with posterior ``mass / 2``
    each: their sum is ``mass * (1, 0)`` and the sum of their outer
    products ``mass`` times the identity.
    """
    mass = np.array(mass, dtype=float)
    return {
        "post": mass,
        "obs": mass[:, None] * np.array([1.0, 0.0]),
        "obs*obs.T": mass[:, None, None] * np.eye(2),
    }


def test_usable_full_mstep_with_a_kept_mean_by_hand():
    """
    One state, mass 1, kept mean (0.5, 0), kept beta 1. As written the
    scale is identity + mass * identity - beta * outer(mean, mean),
    [[1.75, 0], [0, 2]]: positive-definite, so it is the result. The
    degrees of freedom are 2 + 1 and the covariance the scale over them.
    """
    model = _hand_model(vhmm.VariationalGaussianHMM, "c", [[0.5, 0.0]], [1.0])
    model._do_mstep(_hand_stats([1.0]))
    expected = np.array([[[1.75, 0.0], [0.0, 2.0]]])
    assert np.asarray(model.scale_posterior_).tobytes() == expected.tobytes()
    assert np.asarray(model.dof_posterior_).tolist() == [3.0]
    assert model._covars_.tobytes() == (expected / 3.0).tobytes()


def test_unusable_full_mstep_with_kept_means_by_hand():
    """
    Three states with the same prior, by hand. As written the scale is
    identity + mass * identity - beta * outer(mean, mean); state 1's,
    [[-2, 0], [0, 2]], has a negative eigenvalue, so every state gets
    identity + the scatter about its mean + outer(mean, mean), the prior
    mean being the origin and ``beta_prior_`` 1.

    State 0, mass 1, mean (0.5, 0): the samples are at (0.5, 1) and
    (0.5, -1) from it, scatter [[0.25, 0], [0, 1]]; scale
    [[1.5, 0], [0, 2]], not the [[1.75, 0], [0, 2]] it has as written.
    State 1, mass 1, mean (2, 0): scatter the identity; scale
    [[6, 0], [0, 2]].
    State 2, no mass, mean (2, 0): [[-3, 0], [0, 1]] as written; no
    scatter; scale [[5, 0], [0, 1]].
    The degrees of freedom are 2 + mass, and the covariances the scale
    over them.
    """
    model = _hand_model(
        vhmm.VariationalGaussianHMM,
        "c",
        [[0.5, 0.0], [2.0, 0.0], [2.0, 0.0]],
        [1.0, 1.0, 1.0],
    )
    model._do_mstep(_hand_stats([1.0, 1.0, 0.0]))
    expected = np.array(
        [
            [[1.5, 0.0], [0.0, 2.0]],
            [[6.0, 0.0], [0.0, 2.0]],
            [[5.0, 0.0], [0.0, 1.0]],
        ]
    )
    dof = np.array([3.0, 3.0, 2.0])
    assert np.asarray(model.scale_posterior_).tobytes() == expected.tobytes()
    assert np.asarray(model.dof_posterior_).tobytes() == dof.tobytes()
    assert (
        model._covars_.tobytes() == (expected / dof[:, None, None]).tobytes()
    )


def test_full_mstep_that_updates_its_means_by_hand():
    """
    The same statistics with ``"m"`` in ``params``: beta is 2, the mean
    (0.5, 0), and the scale identity + identity - 2 * outer(mean, mean),
    [[1.5, 0], [0, 2]], the expression as written.
    """
    model = _hand_model(vhmm.VariationalGaussianHMM, "mc", [[2.0, 0.0]], [1.0])
    model._do_mstep(_hand_stats([1.0]))
    assert np.asarray(model.means_posterior_).tolist() == [[0.5, 0.0]]
    assert np.asarray(model.scale_posterior_).tolist() == [
        [[1.5, 0.0], [0.0, 2.0]]
    ]


SCALES = {
    "identity": (np.eye(3), False),
    "one-negative": (np.diag([1.0, 1.0, -1.0]), True),
    "two-negative": (np.diag([1.0, -1.0, -1.0]), False),
    "three-negative": (np.diag([-1.0, -1.0, -1.0]), True),
    "inside-the-density-retry": (np.diag([1.0, 1.0, -1e-9]), False),
    "zeros": (np.zeros((3, 3)), False),
    "nan": (np.array([[1.0, np.nan], [np.nan, 1.0]]), False),
    "inf": (np.array([[np.inf, 0.0], [0.0, 1.0]]), False),
    "large": (1e300 * np.diag([1.0, -1.0]), True),
    "subnormal": (5e-324 * np.diag([1.0, -1.0]), False),
    "negative-then-subnormal": (np.diag([-0.25, 2e-320]), True),
    "subnormal-then-negative": (np.diag([2e-320, -0.25]), True),
    "negative-and-zero": (np.diag([-1.0, 0.0]), True),
    "rank-one": (-np.ones((2, 2)), True),
    "row-exchange": (np.array([[0.0, 2.0], [2.0, 0.0]]), True),
    "row-exchange-and-negative": (
        np.array([[0.0, 2.0, 0.0], [2.0, 0.0, 0.0], [0.0, 0.0, -1.0]]),
        False,
    ),
    "overflowing": (1.7e308 * np.array([[1.0, 1.0], [1.0, -1.0]]), False),
}


@pytest.mark.parametrize("state", ["raise", "warn", "ignore"])
@pytest.mark.parametrize("name", list(SCALES))
def test_unusable_full_scales_reports_nothing(name, state):
    """
    A scale matrix is unusable when the density cannot factor it over the
    degrees of freedom and, as well, its determinant is zero or negative.
    Two negative eigenvalues keep the determinant positive, as [[0, 2],
    [2, 0]] beside a -1 does; -1e-9 over 5 is inside the density's second
    attempt, and so is 5e-324 over 5, which is zero; a matrix that is not
    finite is not tested. The sign is the matrix's own: 2e-320 beside
    -0.25, in either order, is unusable, though 1 / 2e-320 is not finite.
    The elimination of the 1.7e308 matrix overflows, and it is kept. No
    warning and no error in numpy's error states ``all="raise"``,
    ``"warn"`` and ``"ignore"``.
    """
    scale, expected = SCALES[name]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with np.errstate(all=state):
            unusable = vhmm._unusable_full_scales(scale[None], np.array([5.0]))
    assert unusable.tolist() == [expected]
    if expected:
        with (
            np.errstate(all="ignore"),
            pytest.raises(
                ValueError,
                match="'covars' must be symmetric, positive-definite",
            ),
        ):
            hmm_stats.log_multivariate_normal_density(
                np.zeros((1, len(scale))),
                np.zeros((1, len(scale))),
                (scale / 5.0)[None],
                "full",
            )


def test_unusable_full_scales_records_no_covariance():
    """
    The verdict factors with the density, whose retry factors a scale of
    zeros with ``1e-7`` added, and records nothing under an active
    collector: the verdict is not counted. The same call outside it
    records the matrix.
    """
    scale = np.zeros((1, 2, 2))
    with hmm_stats._counting() as collector:
        unusable = vhmm._unusable_full_scales(scale, np.array([5.0]))
    assert unusable.tolist() == [False]
    assert collector.seen == set()
    with hmm_stats._counting() as collector:
        hmm_stats._log_multivariate_normal_density_full(
            np.zeros((1, 2)), np.zeros((1, 2)), scale / 5.0
        )
    assert collector.seen == {(0,)}


def test_determinant_sign_of_every_matrix_of_minus_one_zero_and_one():
    """
    Every 3 x 3 matrix of -1, 0 and 1 has the sign of its determinant as
    the rule of Sarrus gives it in integers. The elimination is exact on
    them: its factors are 0, 1/2 or 1 in size.
    """
    for entries in itertools.product((-1.0, 0.0, 1.0), repeat=9):
        a, b, c, d, e, f, g, h, i = entries
        det = a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g)
        matrix = np.array(entries).reshape(3, 3)
        assert vhmm._determinant_sign(matrix) == (det > 0) - (det < 0)


@pytest.mark.parametrize("state", ["raise", "warn", "ignore"])
@pytest.mark.parametrize(
    "matrix, expected",
    [
        ([[5e-324, 0.0], [0.0, -5e-324]], -1.0),
        ([[2e-320, 1e-320], [1e-320, -0.25]], -1.0),
        ([[1e-320, 2e-320], [2e-320, 1e-320]], -1.0),
        ([[1e300, 0.0], [0.0, 1e300]], 1.0),
        ([[1.7e308, 1.7e308], [1.7e308, -1.7e308]], math.nan),
    ],
    ids=[
        "product-underflows",
        "subnormal-pivot",
        "subnormal-exchange",
        "product-overflows",
        "overflow",
    ],
)
def test_determinant_sign_at_the_ends_of_the_range(matrix, expected, state):
    """
    The sign is counted over the pivots, so it holds where their product
    underflows to zero (5e-324 times -5e-324) or overflows. A subnormal
    pivot divides: 1e-320 / 2e-320 is 0.5, where 1 / 2e-320 is infinite.
    -1.7e308 minus 1.7e308 overflows and the sign is NaN. No warning and
    no error in numpy's error states ``all="raise"``, ``"warn"`` and
    ``"ignore"``.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with np.errstate(all=state):
            sign = vhmm._determinant_sign(np.array(matrix))
    assert sign == expected or (math.isnan(sign) and math.isnan(expected))


def _integer_determinant(rows):
    """The determinant of a small matrix of integers, by Leibniz's formula."""
    n = len(rows)
    total = 0
    for permutation in itertools.permutations(range(n)):
        inversions = sum(
            permutation[i] > permutation[j]
            for i in range(n)
            for j in range(i + 1, n)
        )
        product = 1
        for i, j in enumerate(permutation):
            product *= rows[i][j]
        total += -product if inversions % 2 else product
    return total


def test_semidefinite_of_every_matrix_of_minus_one_zero_and_one():
    """
    Every symmetric matrix of -1, 0 and 1, from 1 x 1 to 3 x 3, is
    positive semi-definite exactly when each of its principal minors,
    computed in integers, is at least 0. The elimination is exact on them.
    """
    for n in (1, 2, 3):
        lower = [(i, j) for i in range(n) for j in range(i + 1)]
        for entries in itertools.product((-1, 0, 1), repeat=len(lower)):
            rows = [[0] * n for _ in range(n)]
            for (i, j), entry in zip(lower, entries, strict=True):
                rows[i][j] = rows[j][i] = entry
            expected = all(
                _integer_determinant([[rows[i][j] for j in sub] for i in sub])
                >= 0
                for size in range(1, n + 1)
                for sub in itertools.combinations(range(n), size)
            )
            matrix = np.array(rows, dtype=float)
            assert vhmm._semidefinite(matrix) is expected, rows


SEMIDEFINITE_EDGES = {
    "subnormal-negative-diagonal": ([[-0.25, 0.0], [0.0, 2e-320]], False),
    "subnormal-diagonal": ([[2e-320, 0.0], [0.0, 1.0]], True),
    "subnormal-off-diagonal": ([[1e-320, 5e-324], [5e-324, 1e-320]], True),
    "subnormal-column-above-pivot": (
        [[1e-320, 2e-320], [2e-320, 1e-320]],
        False,
    ),
    "subnormal-diagonal-of-an-indefinite": (
        [[5e-324, 1.0], [1.0, 1.0]],
        False,
    ),
    "overflowing-singular": ([[1.7e308, 1.7e308], [1.7e308, 1.7e308]], True),
    "overflowing-definite": ([[1.7e308, -1.6e308], [-1.6e308, 1.7e308]], True),
    "overflowing-negative-diagonal": (
        [[1.7e308, 1.7e308], [1.7e308, -1.7e308]],
        False,
    ),
    "overflowing-elimination": (
        [
            [1.7e308, 1.5e308, -1.5e308],
            [1.5e308, 1.7e308, 1.5e308],
            [-1.5e308, 1.5e308, 1.7e308],
        ],
        False,
    ),
    "indefinite-within-rounding": (
        [[3.53, 0.67, 4.23], [0.67, 0.13, 0.87], [4.23, 0.87, 6.66]],
        True,
    ),
    "definite-negative-computed-pivot": (
        [
            [0.6499999999999999, 0.8099999999999999, 0.48999999999999994],
            [0.8099999999999999, 1.1300000000000001, 0.48999999999999994],
            [0.48999999999999994, 0.48999999999999994, 0.48999999999999994],
        ],
        True,
    ),
    "computed-pivot-within-the-margin": ([[1.0, 1.0], [1.0, 1 - 1e-13]], True),
    "computed-pivot-beyond-the-margin": (
        [[1.0, 1.0], [1.0, 1 - 1e-12]],
        False,
    ),
    "stored-diagonal-just-below-zero": ([[1.0, 0.0], [0.0, -1e-13]], False),
    "stored-diagonal-below-zero-large": ([[1e20, 0.0], [0.0, -1e3]], False),
    "stored-diagonal-below-zero-small": ([[1e6, 0.0], [0.0, -1e-7]], False),
    "badly-scaled-within-the-margin": ([[1e20, 1e9], [1e9, 1e-3]], True),
    "stored-block-beside-a-large-entry": (
        [[1e20, 0.0, 0.0], [0.0, 1e-3, 1e3], [0.0, 1e3, 1e-3]],
        False,
    ),
    "stored-zero-pivot-beside-a-large-entry": (
        [[1e20, 0.0, 0.0], [0.0, 0.0, 1e3], [0.0, 1e3, 0.0]],
        False,
    ),
    "stored-diagonal-below-zero-then-computed": (
        [[1.0, 1e-20], [1e-20, -1e-13]],
        False,
    ),
    "small-stored-block-beside-a-large-entry": (
        [[1.0, 0.0, 0.0], [0.0, 1e-14, 1e-14], [0.0, 1e-14, 1e-14]],
        True,
    ),
    "stored-column-entry-one-ulp-above-its-pivot": (
        [[1.0, 1.0 + 2.0**-52], [1.0 + 2.0**-52, 1.0]],
        False,
    ),
    "stored-entry-between-a-computed-pivot-and-its-exact-value": (
        [
            [1.0, 0.6470814796065004, 0.0],
            [0.6470814796065004, 0.4187144412497379, 6.106226635438361e-17],
            [0.0, 6.106226635438361e-17, 5.551115123125783e-17],
        ],
        True,
    ),
    "negative-zero": ([[-0.0, 0.0], [0.0, -0.0]], True),
    "zero": ([[0.0, 0.0], [0.0, 0.0]], True),
    "ones": ([[1.0, 1.0], [1.0, 1.0]], True),
    "off-diagonal-only": ([[0.0, 1.0], [1.0, 0.0]], False),
    "lower-triangle-read": ([[1.0, 5.0], [0.0, 1.0]], True),
    "upper-triangle-not-read": ([[1.0, 0.0], [5.0, 1.0]], False),
}


@pytest.mark.parametrize("state", ["raise", "warn", "ignore"])
@pytest.mark.parametrize(
    "matrix, expected",
    list(SEMIDEFINITE_EDGES.values()),
    ids=list(SEMIDEFINITE_EDGES),
)
def test_semidefinite_at_the_ends_of_the_range(matrix, expected, state):
    """
    A diagonal entry below zero, as stored, is refused whatever its size.
    Comparisons of stored entries, which the elimination has not changed,
    are exact, however small the entries are beside the largest: a
    stored pivot at zero with a column entry that is not, or a stored
    column entry one ulp above its stored pivot, is refused. A
    comparison that reads an entry the elimination computes allows a
    margin of ``1024 * n_features`` machine epsilons times the largest
    entry in size: 1 - 1e-13 minus 1 is inside it, 1 - 1e-12 minus 1 is
    not. A matrix singular to within rounding is accepted, whether it is
    indefinite as stored (its determinant, in exact arithmetic, below 0)
    or definite with a last pivot computed below 0. The margin is
    relative: a badly scaled matrix that is not positive semi-definite,
    whose second pivot is computed, can pass. A column entry larger than
    its pivot is refused, so no factor exceeds about 1 in size and a
    subnormal pivot divides nothing into an overflow; an entry the
    elimination makes infinite is refused.
    Only the lower triangle is read. No warning and no error in numpy's
    error states ``all="raise"``, ``"warn"`` and ``"ignore"``.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with np.errstate(all=state):
            verdict = vhmm._semidefinite(np.array(matrix))
    assert verdict is expected


def test_semidefinite_of_a_read_only_view_writes_nothing():
    """
    The default ``full`` prior is a read-only broadcast view: each of its
    matrices is accepted and left as it was.
    """
    view = np.broadcast_to(np.identity(3) * 1e-3, (2, 3, 3))
    before = view.tobytes()
    assert [vhmm._semidefinite(matrix) for matrix in view] == [True, True]
    assert view.tobytes() == before


NOT_SEMIDEFINITE = {
    "minus-1000-identity": -1000.0 * np.identity(2),
    "negative-determinant": np.diag([1.0, -1.0]),
    "minus-identity": -np.identity(2),
    "off-diagonal-only": np.array([[0.0, 1.0], [1.0, 0.0]]),
}


def _refused_prior(covariance_type, matrix):
    """
    The ``scale_prior`` argument with ``matrix`` as state 1's for "full",
    after a default state 0, or as the one matrix for "tied".
    """
    if covariance_type == "tied":
        return matrix
    return np.stack([np.identity(len(matrix)) * 1e-3, matrix])


@pytest.mark.parametrize(
    "params, n_iter",
    [("stmc", 10), ("stm", 10), ("stmc", 0)],
    ids=["stmc", "stm", "no-iteration"],
)
@pytest.mark.parametrize(
    "matrix", list(NOT_SEMIDEFINITE.values()), ids=list(NOT_SEMIDEFINITE)
)
@pytest.mark.parametrize("covariance_type", ["full", "tied"])
def test_fit_refuses_a_scale_prior_not_positive_semi_definite(
    covariance_type, matrix, params, n_iter
):
    """
    ``fit`` raises ValueError naming ``scale_prior_``, and for "full" the
    state, when a "full" or "tied" scale prior is not positive
    semi-definite, before any iteration and whatever ``params`` and
    ``n_iter`` are: the lower bound reads the prior at every iteration.
    """
    model = vhmm.VariationalGaussianHMM(
        2,
        covariance_type,
        scale_prior=_refused_prior(covariance_type, matrix),
        params=params,
        n_iter=n_iter,
        random_state=1,
    )
    which = "of state 1 " if covariance_type == "full" else ""
    message = (
        f"scale_prior_ {which}must be positive semi-definite with "
        f'covariance_type="{covariance_type}"'
    )
    with pytest.raises(ValueError, match=re.escape(message)):
        model.fit(_seeded_normal(2))
    assert list(model.monitor_.history) == []
    assert not hasattr(model, "stop_reason_")


@pytest.mark.parametrize(
    "params, n_iter",
    [("stmc", 10), ("stm", 10), ("stmc", 0)],
    ids=["stmc", "stm", "no-iteration"],
)
@pytest.mark.parametrize(
    "matrix",
    [np.array([[1.0, 5.0], [0.0, 1.0]]), np.array([[1.0, 0.0], [5.0, 1.0]])],
    ids=["upper", "lower"],
)
@pytest.mark.parametrize("covariance_type", ["full", "tied"])
def test_fit_refuses_an_asymmetric_scale_prior(
    covariance_type, matrix, params, n_iter
):
    """
    ``fit`` raises ValueError naming ``scale_prior_`` when a "full" or
    "tied" scale prior is not symmetric, as ``np.allclose`` tests it,
    before any iteration and whatever ``params`` and ``n_iter`` are.
    """
    model = vhmm.VariationalGaussianHMM(
        2,
        covariance_type,
        scale_prior=_refused_prior(covariance_type, matrix),
        params=params,
        n_iter=n_iter,
        random_state=1,
    )
    message = (
        "scale_prior_ must be symmetric with "
        f'covariance_type="{covariance_type}"'
    )
    with pytest.raises(ValueError, match=re.escape(message)):
        model.fit(_seeded_normal(2))
    assert list(model.monitor_.history) == []


@pytest.mark.parametrize("covariance_type", ["full", "tied"])
def test_fit_refuses_a_negative_definite_block_of_a_scale_prior(
    covariance_type,
):
    """
    A scale prior whose determinant is positive but which has a negative
    definite block, ``diag(-200, -200, 1e-3)``, is refused by ``fit``
    naming ``scale_prior_``, and for "full" the first state. hmm-craft
    0.6.0 fitted it, and ``score`` then raised ValueError "'covars' must
    be symmetric, positive-definite".
    """
    indefinite = np.diag([-200.0, -200.0, 1e-3])
    if covariance_type == "full":
        scale_prior = np.stack([indefinite, indefinite])
    else:
        scale_prior = indefinite
    model = vhmm.VariationalGaussianHMM(
        n_components=2,
        covariance_type=covariance_type,
        n_iter=5,
        scale_prior=scale_prior,
        random_state=2,
    )
    message = (
        "scale_prior_ of state 0 must be positive semi-definite"
        if covariance_type == "full"
        else "scale_prior_ must be positive semi-definite"
    )
    with pytest.raises(ValueError, match="scale_prior_") as caught:
        model.fit(_seeded_normal(3))
    assert str(caught.value).startswith(message)


ACCEPTED_SCALE_PRIORS = {
    "default": None,
    "twice-identity": 2.0 * np.identity(2),
    "zero": np.zeros((2, 2)),
    "ones": np.ones((2, 2)),
    "singular-to-rounding": np.array(
        SEMIDEFINITE_EDGES["definite-negative-computed-pivot"][0]
    ),
    "asymmetric-to-rounding": np.array([[1.0, 0.5], [0.5 + 1e-12, 1.0]]),
}


def _fit_outcome(covariance_type, matrix):
    """The fitted bytes and the warnings of a seeded fit with the prior."""
    if matrix is not None and covariance_type == "full":
        matrix = np.stack([matrix, matrix])
    n_features = 2 if matrix is None else matrix.shape[-1]
    model = vhmm.VariationalGaussianHMM(
        2, covariance_type, scale_prior=matrix, n_iter=10, random_state=1
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model.fit(_seeded_normal(n_features))
    return _fitted_bytes(model), [(w.category, str(w.message)) for w in caught]


@pytest.mark.parametrize(
    "matrix",
    list(ACCEPTED_SCALE_PRIORS.values()),
    ids=list(ACCEPTED_SCALE_PRIORS),
)
@pytest.mark.parametrize("covariance_type", ["full", "tied"])
def test_fit_with_an_accepted_scale_prior_is_as_without_the_tests(
    covariance_type, matrix, monkeypatch
):
    """
    A "full" or "tied" scale prior that is positive semi-definite, singular
    ones and one singular to within rounding included, and symmetric to
    within ``np.allclose``'s tolerance fits as it does without the tests:
    every fitted array, ``monitor_.history`` and the warnings.
    """
    tested = _fit_outcome(covariance_type, matrix)
    monkeypatch.setattr(vhmm, "_semidefinite", lambda matrix: True)
    monkeypatch.setattr(vhmm, "_check_prior_symmetric", lambda *args: None)
    assert tested == _fit_outcome(covariance_type, matrix)


def _mstep_outcome(
    cls, mass, scale_prior, state, *, mean=(0.5, 0.0), values=None
):
    """
    The M-step of one state of ``_hand_model`` with kept mean ``mean``
    and kept beta 1, after ``values`` replace its attributes, in numpy's
    error state ``all=state``: the scale and the covariances as bytes, or
    the ``FloatingPointError``, and the warnings.
    """
    model = _hand_model(cls, "c", [list(mean)], [1.0])
    model.scale_prior_ = scale_prior
    for name, value in (values or {}).items():
        setattr(model, name, np.array(value, dtype=float))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with np.errstate(all=state):
            try:
                model._do_mstep(_hand_stats(mass))
            except FloatingPointError as exc:
                result = ("FloatingPointError", str(exc))
            else:
                result = (
                    model.scale_posterior_.tobytes(),
                    model._covars_.tobytes(),
                )
    return result, [(w.category, str(w.message)) for w in caught]


def _matrix(stored):
    """The 2 x 2 matrix ``_mstep_outcome`` returned as bytes."""
    assert isinstance(stored, bytes)
    return np.frombuffer(stored).reshape(2, 2)


@pytest.mark.parametrize("state", ["raise", "warn", "ignore"])
@pytest.mark.parametrize(
    "mass, diagonal, report",
    [
        (1.0, [1.0, 1.0], None),
        (1.0, [1e308, 1e308], None),
        (1e308, [1e308, 1e308], "overflow encountered in add"),
        (5e-324, [1.0, 1e-320], "underflow encountered in divide"),
    ],
    ids=["plain", "large", "overflow", "underflow"],
)
def test_usable_full_mstep_reports_as_written(mass, diagonal, report, state):
    """
    An M-step whose scale matrix is usable gives the values, the warnings
    and the ``FloatingPointError`` of the update as written, also where
    that update overflows or underflows, in numpy's error states
    ``all="raise"``, ``"warn"`` and ``"ignore"``. The matrices are
    diagonal and every entry they keep is positive. The underflow is the
    division of 1e-320 + 5e-324, an odd multiple of 5e-324, by the 2
    degrees of freedom; a case that names a report has it, but for
    ``"ignore"``.
    """
    prior = np.diag(diagonal)[None]
    written = _mstep_outcome(_FullMStepAsWritten, [mass], prior, state)
    assert (
        _mstep_outcome(vhmm.VariationalGaussianHMM, [mass], prior, state)
        == written
    )
    if written[0][0] != "FloatingPointError":
        for kept in written[0]:
            assert (_matrix(kept).diagonal() > 0).all()
    reported = report is not None and report in str(written)
    assert reported == (report is not None and state != "ignore")


@pytest.mark.parametrize("state", ["raise", "warn", "ignore"])
@pytest.mark.parametrize(
    "prior",
    [
        [[-2.0, 0.0], [0.0, -2.0]],
        [[1.7e308, 1.7e308], [1.7e308, -1.7e308]],
    ],
    ids=["two-negative", "elimination-overflows"],
)
def test_full_mstep_that_keeps_a_refused_matrix_reports_as_written(
    prior, state
):
    """
    A matrix the density refuses is kept when its determinant is positive
    ([[-1.25, 0], [0, -1]]) and when the elimination overflows (-1.7e308
    minus 1.7e308): the M-step gives the values, the warnings and the
    ``FloatingPointError`` of the update as written, none here, in
    numpy's error states ``all="raise"``, ``"warn"`` and ``"ignore"``.
    The overflow of the elimination is not reported by a later line.
    """
    prior = np.array([prior])
    written = _mstep_outcome(_FullMStepAsWritten, [1.0], prior, state)
    assert (
        _mstep_outcome(vhmm.VariationalGaussianHMM, [1.0], prior, state)
        == written
    )
    assert written[1] == []
    with (
        np.errstate(all="ignore"),
        pytest.raises(
            ValueError, match="'covars' must be symmetric, positive-definite"
        ),
    ):
        hmm_stats.log_multivariate_normal_density(
            np.zeros((1, 2)),
            np.zeros((1, 2)),
            _matrix(written[0][1])[None],
            "full",
        )


@pytest.mark.parametrize("state", ["raise", "warn", "ignore"])
def test_unusable_full_mstep_with_a_subnormal_entry_by_hand(state):
    """
    One state, mass 1e-320, scale prior 1e-320 times the identity, kept
    mean (0.5, 0), kept beta 1. As written the scale is
    [[2e-320 - 0.25, 0], [0, 2e-320]], which is [[-0.25, 0], [0, 2e-320]]:
    one negative eigenvalue, beside an entry whose reciprocal is not
    finite. The state gets the prior + the scatter about its mean +
    outer(mean, mean): 1e-320 + (1e-320 - 2 * 5e-321 + 2.5e-321) + 0.25,
    which is 0.25, and 1e-320 + 1e-320. The degrees of freedom are
    2 + 1e-320, which is 2, and the covariance the scale over them. No
    warning and no error in numpy's error states ``all="raise"``,
    ``"warn"`` and ``"ignore"``.
    """
    prior = 1e-320 * np.eye(2)[None]
    result, caught = _mstep_outcome(
        vhmm.VariationalGaussianHMM, [1e-320], prior, state
    )
    scale = np.array([[[0.25, 0.0], [0.0, 2e-320]]])
    covars = np.array([[[0.125, 0.0], [0.0, 1e-320]]])
    assert result == (scale.tobytes(), covars.tobytes())
    assert caught == []


REPLACED_FULL_MSTEPS = {
    "plain": (1.0, [2.0, 0.0], [1.0, 1.0], {}, None),
    "division-would-underflow": (
        30.0,
        [1.0, 0.0],
        [1e-320, 1.0],
        {
            "means_prior_": [[1.0, 0.0]],
            "beta_posterior_": [32.0],
            "dof_prior_": [3.0],
        },
        None,
    ),
    "product-would-underflow": (
        1e-320,
        [1.0 / 3.0, 0.0],
        [1e-320, 1.0],
        {},
        None,
    ),
    "square-would-overflow": (
        1.0,
        [1e154, 0.0],
        [1.0, 1.0],
        {"means_prior_": [[-1e154, 0.0]], "beta_posterior_": [1.5]},
        None,
    ),
    "sum-would-overflow": (
        1.0,
        [1e154, 0.0],
        [1.0, 1.0],
        {"means_prior_": [[-3e153, 0.0]], "beta_posterior_": [1.5]},
        None,
    ),
    "division-underflows-as-written": (
        5e-324,
        [2.0, 0.0],
        [1.0, 1e-320],
        {},
        "underflow encountered in divide",
    ),
}


@pytest.mark.parametrize("state", ["raise", "warn", "ignore"])
@pytest.mark.parametrize("name", list(REPLACED_FULL_MSTEPS))
def test_replaced_full_mstep_reports_as_written(name, state):
    """
    An M-step whose ``full`` scale matrix is replaced gives the warnings
    and the ``FloatingPointError`` of the update as written, no more and
    no fewer, in numpy's error states ``all="raise"``, ``"warn"`` and
    ``"ignore"``; where nothing is raised its values are the replaced
    ones, the same in the three states. The lines as written run to the
    end first, and the replacement reports nothing: not the division of
    the replaced 1e-320 by 33 degrees of freedom (the matrix as written
    has -1 there), not the products of a mass of 1e-320 and a mean of
    1/3, not the square of 2e154, which leaves an infinite scale, and
    not the sum of 1e308 and 1.3e154 squared. A case that names a report
    has it, but for ``"ignore"``.
    """
    mass, mean, diagonal, values, report = REPLACED_FULL_MSTEPS[name]
    package = vhmm.VariationalGaussianHMM
    prior = np.diag(diagonal)[None]
    rest = {"mean": mean, "values": values}
    written = _mstep_outcome(_FullMStepAsWritten, [mass], prior, state, **rest)
    outcome = _mstep_outcome(package, [mass], prior, state, **rest)
    assert outcome[1] == written[1]
    if written[0][0] == "FloatingPointError":
        assert outcome[0] == written[0]
    else:
        quiet = _mstep_outcome(package, [mass], prior, "ignore", **rest)
        assert outcome[0] == quiet[0] != written[0]
    reported = report is not None and report in str(written)
    assert reported == (report is not None and state != "ignore")


def _replaced_full_fit_model():
    """
    One ``full`` state whose parameters are set by hand: ``scale_prior_``
    holds the subnormal 1e-320 at feature 0, the kept mean equals
    ``means_prior_``, and ``beta_posterior_`` is 32.
    """
    model = vhmm.VariationalGaussianHMM(
        n_components=1,
        covariance_type="full",
        params="c",
        init_params="",
        n_iter=1,
    )
    model.n_features = 2
    model.startprob_prior_ = model.startprob_posterior_ = np.ones(1)
    model.transmat_prior_ = model.transmat_posterior_ = np.ones((1, 1))
    model.means_prior_ = model.means_posterior_ = np.array([[1.0, 0.0]])
    model.beta_prior_ = np.ones(1)
    model.beta_posterior_ = np.array([32.0])
    model.dof_prior_ = model.dof_posterior_ = np.array([3.0])
    model.scale_prior_ = np.array([[[1e-320, 0.0], [0.0, 1.0]]])
    model.scale_posterior_ = np.eye(2)[None].copy()
    return model


NUMPY_DEFAULT_STATE: dict[str, Any] = {
    "divide": "warn",
    "over": "warn",
    "under": "ignore",
    "invalid": "warn",
}


def test_replaced_full_fit_reports_as_written():
    """
    Thirty samples whose feature 0 equals the kept mean. The update as
    written gives -1 at ``[0, 0]`` (1e-320 + 30 + 1 - 32), a negative
    determinant, so the matrix is replaced; the update for kept means
    leaves ``scale_prior_``'s 1e-320 there, and 1e-320 over 33 degrees of
    freedom underflows. The update as written reports nothing, so the fit
    reports nothing in numpy's default error state, with
    ``under="warn"`` and with ``all="raise"``, and its fitted arrays are
    the same in the three.
    """
    X = np.random.RandomState(0).normal(size=(30, 2))
    X[:, 0] = 1.0
    states: list[dict[str, Any]] = [
        NUMPY_DEFAULT_STATE,
        {**NUMPY_DEFAULT_STATE, "under": "warn"},
        {"all": "raise"},
    ]
    fitted = []
    for state in states:
        model = _replaced_full_fit_model()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            with np.errstate(**state):
                model.fit(X)
        assert [(w.category, str(w.message)) for w in caught] == []
        assert np.asarray(model.scale_posterior_)[0, 0, 0] == 1e-320
        fitted.append(_fitted_bytes(model))
    assert fitted[1] == fitted[0]
    assert fitted[2] == fitted[0]


class _DiagonalMStepAsWritten(vhmm.VariationalGaussianHMM):
    """
    The ``diag`` and ``spherical`` covariance updates of hmmlearn 0.3.3
    for a model that keeps its means, as written: the reference for the
    fits in which no scale is replaced, and for the scales a state has
    before they are tested.
    """

    def _do_mstep(self, stats):
        super(vhmm.VariationalGaussianHMM, self)._do_mstep(stats)
        assert self.covariance_type in ("diag", "spherical")
        assert "c" in self.params
        assert "m" not in self.params
        means_prior = np.asarray(self.means_prior_)
        means = np.asarray(self.means_posterior_)
        dof = np.asarray(self.dof_prior_) + stats["post"]
        added = np.einsum(
            "c,ci,ci->ci",
            np.asarray(self.beta_prior_),
            means_prior,
            means_prior,
        )
        taken = np.einsum(
            "c,ci,ci->ci", np.asarray(self.beta_posterior_), means, means
        )
        if self.covariance_type == "diag":
            scale = (
                np.asarray(self.scale_prior_) + stats["obs**2"] + added - taken
            )
            covars = scale / dof[:, None]
        else:
            term2 = stats["obs**2"] + added - taken
            scale = np.asarray(self.scale_prior_) + term2.mean(axis=1)
            covars = scale / dof
        self.dof_posterior_ = dof
        self.scale_posterior_ = scale
        self._covars_ = covars


def _shifted_normal(seed, n_features=3):
    return np.random.RandomState(seed).normal(size=(40, n_features)) + 3.0


@pytest.mark.parametrize("implementation", ["log", "scaling"])
@pytest.mark.parametrize("params", ["stc", "c"])
@pytest.mark.parametrize(
    "covariance_type, seed, n_iter",
    [
        ("diag", 0, 5),
        ("diag", 23, 1),
        ("diag", 53, 1),
        ("spherical", 0, 5),
        ("spherical", 53, 1),
        ("spherical", 48, 2),
    ],
)
def test_diagonal_fit_that_keeps_its_means_has_positive_variances(
    covariance_type, seed, n_iter, params, implementation
):
    """
    A ``diag`` or ``spherical`` model fitted with ``"c"`` but not ``"m"``
    in ``params``, on three-feature data for which the covariance update
    of hmmlearn 0.3.3 gives a state a scale the next E-step cannot use (a
    ``diag`` state with one negative entry, a negative ``spherical``
    scale): ``fit`` returns, every scale and every variance is positive,
    and the model scores and predicts.
    """
    X = _shifted_normal(seed)
    model = vhmm.VariationalGaussianHMM(
        2,
        covariance_type,
        params=params,
        n_iter=n_iter,
        random_state=2,
        implementation=implementation,
    )
    assert model.fit(X) is model
    assert (np.asarray(model.scale_posterior_) > 0).all()
    assert (np.asarray(model._covars_) > 0).all()
    covars = model.covars_
    assert covars is not None
    assert covars.shape == (2, 3, 3)
    assert np.isfinite(model.score(X))
    assert model.predict(X).shape == (40,)


@pytest.mark.parametrize("covariance_type", ["diag", "spherical"])
def test_diagonal_fit_that_keeps_its_means_on_two_sequences(covariance_type):
    """The same fit on the samples split into two sequences."""
    X = _shifted_normal(0)
    model = vhmm.VariationalGaussianHMM(
        2, covariance_type, params="stc", n_iter=5, random_state=2
    )
    model.fit(X, [20, 20])
    assert (np.asarray(model.scale_posterior_) > 0).all()
    assert np.isfinite(model.score(X, [20, 20]))


@pytest.mark.parametrize(
    "covariance_type, seed", [("diag", 23), ("spherical", 53)]
)
def test_unusable_diagonal_scale_gives_the_squares_about_the_kept_means(
    covariance_type, seed
):
    """
    One iteration on three-feature samples, two states. The update of
    hmmlearn 0.3.3 gives a ``diag`` state one negative entry, and a
    ``spherical`` state a negative scale, so every state of that M-step
    gets ``scale_prior_`` plus, per feature, the posterior-weighted
    squared distances of the samples from its kept mean plus
    ``beta_prior_`` times the square of the kept mean minus
    ``means_prior_``; ``spherical`` adds their mean over the features.
    The squared distances are computed here from the samples and the
    posteriors of the E-step, not from the statistics.
    """
    X = _shifted_normal(seed)
    recorded = {}

    class Recorder(vhmm.VariationalGaussianHMM):
        def _accumulate_sufficient_statistics(
            self, stats, X, lattice, posteriors, fwdlattice, bwdlattice
        ):
            recorded["posteriors"] = posteriors.copy()
            super()._accumulate_sufficient_statistics(
                stats, X, lattice, posteriors, fwdlattice, bwdlattice
            )

        def _do_mstep(self, stats):
            recorded["stats"] = {k: np.copy(v) for k, v in stats.items()}
            super()._do_mstep(stats)

    model = Recorder(
        2, covariance_type, params="stc", n_iter=1, random_state=2
    )
    model.fit(X)
    stats = recorded["stats"]
    gamma = recorded["posteriors"]
    means = np.asarray(model.means_posterior_)
    means_prior = np.asarray(model.means_prior_)
    beta_prior = np.asarray(model.beta_prior_)
    scale_prior = np.asarray(model.scale_prior_)
    beta = np.asarray(model.beta_posterior_)
    terms = (
        stats["obs**2"]
        + beta_prior[:, None] * means_prior**2
        - beta[:, None] * means**2
    )
    about_means = (
        np.einsum("tc,tci->ci", gamma, (X[:, None, :] - means) ** 2)
        + beta_prior[:, None] * (means - means_prior) ** 2
    )
    dof = np.asarray(model.dof_posterior_)
    if covariance_type == "diag":
        as_written = scale_prior + terms
        assert ((as_written < 0).sum(axis=1) % 2 == 1).any()
        expected = scale_prior + about_means
        over = dof[:, None]
    else:
        as_written = scale_prior + terms.mean(axis=1)
        assert (as_written < 0).any()
        expected = scale_prior + about_means.mean(axis=1)
        over = dof
    scale = np.asarray(model.scale_posterior_)
    assert (scale > 0).all()
    np.testing.assert_allclose(scale, expected, rtol=1e-10, atol=1e-12)
    dof_prior = np.asarray(model.dof_prior_)
    np.testing.assert_allclose(dof, dof_prior + gamma.sum(axis=0))
    assert model._covars_.tobytes() == (scale / over).tobytes()


def _kept_fits(covariance_type, n_features, seed, params, n_iter):
    """A fit and its reference, the update as written, on the same data."""
    if seed is None:
        X = _seeded_normal(n_features)
    else:
        X = _shifted_normal(seed, n_features)
    keywords = {"params": params, "n_iter": n_iter, "random_state": 2}
    model = vhmm.VariationalGaussianHMM(2, covariance_type, **keywords)
    reference = _DiagonalMStepAsWritten(2, covariance_type, **keywords)
    with np.errstate(all="ignore"):
        model.fit(X)
        reference.fit(X)
    return X, model, reference


@pytest.mark.parametrize("n_iter", [1, 5])
@pytest.mark.parametrize("params", ["stc", "c"])
@pytest.mark.parametrize(
    "covariance_type, n_features",
    [("diag", 3), ("spherical", 3), ("spherical", 2)],
)
def test_diagonal_fit_whose_scales_are_positive_is_as_written(
    covariance_type, n_features, params, n_iter
):
    """
    Fits that keep their means in which the update of hmmlearn 0.3.3
    gives every state positive scales at every iteration: every fitted
    array and ``monitor_.history`` equal, byte for byte, those of the
    update as written.
    """
    X, model, reference = _kept_fits(
        covariance_type, n_features, None, params, n_iter
    )
    assert (np.asarray(reference.scale_posterior_) > 0).all()
    assert np.isfinite(reference.score(X))
    assert _fitted_bytes(model) == _fitted_bytes(reference)


@pytest.mark.parametrize(
    "covariance_type, n_features, seed, params, n_iter",
    [
        ("diag", 3, 48, "stc", 1),
        ("diag", 3, 48, "stc", 2),
        ("diag", 3, 48, "c", 1),
        ("spherical", 2, 23, "stc", 1),
        ("spherical", 2, 23, "stc", 5),
        ("spherical", 2, 23, "c", 1),
        ("spherical", 2, 23, "c", 5),
    ],
)
def test_diagonal_fit_that_keeps_scales_that_are_not_positive_is_as_written(
    covariance_type, n_features, seed, params, n_iter
):
    """
    Fits that keep their means in which a state gets a scale that is not
    positive and that is kept: a ``diag`` state with two negative
    entries, a negative ``spherical`` scale with two features, an even
    count in both. The first M-step, the one a fit of one iteration
    returns, already has them. Every fitted array and
    ``monitor_.history`` equal, byte for byte, those of the update of
    hmmlearn 0.3.3 as written.
    """
    _, model, reference = _kept_fits(
        covariance_type, n_features, seed, params, n_iter
    )
    assert _fitted_bytes(model) == _fitted_bytes(reference)
    _, _, first = _kept_fits(covariance_type, n_features, seed, params, 1)
    scale = np.asarray(first.scale_posterior_)
    if covariance_type == "diag":
        assert sorted((scale < 0).sum(axis=1).tolist()) == [0, 2]
    else:
        assert (scale < 0).any()


def _hand_diagonal_model(cls, covariance_type, means, beta):
    """
    One state per row of ``means``, one feature per column: every scale
    prior 1, ``beta_prior_`` 1, ``means_prior_`` at the origin,
    ``dof_prior_`` 2.
    """
    means = np.array(means, dtype=float)
    n, n_features = means.shape
    shape = (n, n_features) if covariance_type == "diag" else (n,)
    model = cls(n, covariance_type, params="c", init_params="")
    model.n_features = n_features
    model.means_prior_ = np.zeros((n, n_features))
    model.beta_prior_ = np.ones(n)
    model.dof_prior_ = np.full(n, 2.0)
    model.scale_prior_ = np.ones(shape)
    model.means_posterior_ = means
    model.beta_posterior_ = np.array(beta, dtype=float)
    model.dof_posterior_ = np.full(n, 2.0)
    model.scale_posterior_ = np.ones(shape)
    return model


def _hand_diagonal_stats(mass, n_features=2):
    """
    Per state, the samples (1, 1) and (1, -1) with posterior ``mass / 2``
    each, and 0 at every feature past the second: their sum is ``mass``
    at the first feature and the sum of their squares ``mass`` at the
    first two.
    """
    mass = np.array(mass, dtype=float)
    first = np.zeros(n_features)
    first[:1] = 1.0
    two = np.zeros(n_features)
    two[:2] = 1.0
    return {
        "post": mass,
        "obs": mass[:, None] * first,
        "obs**2": mass[:, None] * two,
    }


def test_unusable_diag_mstep_with_kept_means_by_hand():
    """
    Three states with the same prior, by hand. As written a scale entry
    is 1 + the sum of squares - beta * mean ** 2; state 1's, [-2, 2], has
    one negative entry, so every state gets 1 + the squared distances
    from its mean + mean ** 2, the prior mean being the origin and
    ``beta_prior_`` 1.

    State 0, mass 1, mean (0.5, 0): the samples are at (0.5, 1) and
    (0.5, -1) from it, squared distances [0.25, 1]; scale [1.5, 2], not
    the [1.75, 2] it has as written.
    State 1, mass 1, mean (2, 0): squared distances [1, 1]; scale [6, 2].
    State 2, no mass, mean (2, 0): [-3, 1] as written; scale [5, 1].
    The degrees of freedom are 2 + mass, and the variances the scale over
    them.
    """
    model = _hand_diagonal_model(
        vhmm.VariationalGaussianHMM,
        "diag",
        [[0.5, 0.0], [2.0, 0.0], [2.0, 0.0]],
        [1.0, 1.0, 1.0],
    )
    model._do_mstep(_hand_diagonal_stats([1.0, 1.0, 0.0]))
    expected = np.array([[1.5, 2.0], [6.0, 2.0], [5.0, 1.0]])
    dof = np.array([3.0, 3.0, 2.0])
    assert np.asarray(model.scale_posterior_).tobytes() == expected.tobytes()
    assert np.asarray(model.dof_posterior_).tobytes() == dof.tobytes()
    assert model._covars_.tobytes() == (expected / dof[:, None]).tobytes()


def test_unusable_spherical_mstep_with_kept_means_by_hand():
    """
    The same three states as ``spherical``, two features. As written a
    scale is 1 + the mean over the features of the sum of squares
    - beta * mean ** 2: 1.875 for state 0, 1 + ([-3, 1] averaged), which
    is 0, for state 1, and -1 for state 2. A zero scale has no inverse,
    so every state gets 1 + the mean over the features of the squared
    distances from its mean + mean ** 2: 1 + (0.5 + 1) / 2, 1 + (5 + 1) /
    2 and 1 + (4 + 0) / 2. State 2's negative scale alone would be kept:
    with two features the determinant is positive.
    """
    model = _hand_diagonal_model(
        vhmm.VariationalGaussianHMM,
        "spherical",
        [[0.5, 0.0], [2.0, 0.0], [2.0, 0.0]],
        [1.0, 1.0, 1.0],
    )
    model._do_mstep(_hand_diagonal_stats([1.0, 1.0, 0.0]))
    expected = np.array([1.75, 4.0, 3.0])
    dof = np.array([3.0, 3.0, 2.0])
    assert np.asarray(model.scale_posterior_).tobytes() == expected.tobytes()
    assert np.asarray(model.dof_posterior_).tobytes() == dof.tobytes()
    assert model._covars_.tobytes() == (expected / dof).tobytes()


@pytest.mark.parametrize(
    "covariance_type, mean, expected",
    [
        ("diag", [0.5, 0.0], [0.75, 1.0]),
        ("diag", [2.0, 0.0], [5.0, 1.0]),
        ("diag", [2.0, 2.0], [-3.0, -3.0]),
        ("diag", [1.0, 0.0], [2.0, 1.0]),
        ("diag", [1.0, 2.0], [2.0, 5.0]),
        ("diag", [2.0, 2.0, 2.0], [5.0, 5.0, 5.0]),
        ("diag", [2.0], [5.0]),
        ("spherical", [1.0, 0.0], [0.5]),
        ("spherical", [3.0, 0.0, 0.0], [4.0]),
        ("spherical", [2.0, 0.0], [-1.0]),
        ("spherical", [4.0, 0.0, 0.0, 0.0], [-3.0]),
        ("spherical", [2.0, 0.0, 0.0, 0.0], [2.0]),
        ("spherical", [2.0], [5.0]),
    ],
    ids=[
        "diag-positive",
        "diag-one-negative",
        "diag-two-negative-kept",
        "diag-zero",
        "diag-zero-and-negative",
        "diag-three-negative",
        "diag-one-feature-negative",
        "spherical-positive",
        "spherical-negative-three-features",
        "spherical-negative-two-features-kept",
        "spherical-negative-four-features-kept",
        "spherical-zero-four-features",
        "spherical-negative-one-feature",
    ],
)
def test_diagonal_mstep_of_a_state_without_mass_by_hand(
    covariance_type, mean, expected
):
    """
    One state with no posterior mass, kept beta 1: as written a ``diag``
    entry is 1 - mean ** 2 and a ``spherical`` scale 1 - the mean of
    mean ** 2 over the features; the update for kept means gives
    1 + mean ** 2 and 1 + that mean. A scale is replaced for a zero entry
    or an odd count of negative entries, and a ``spherical`` scale stands
    at every feature: -2 at three features is replaced, -1 at two and -3
    at four are kept, 0 at four is replaced.
    """
    model = _hand_diagonal_model(
        vhmm.VariationalGaussianHMM, covariance_type, [mean], [1.0]
    )
    model._do_mstep(_hand_diagonal_stats([0.0], len(mean)))
    expected = np.array([expected] if covariance_type == "diag" else expected)
    assert np.asarray(model.scale_posterior_).tobytes() == expected.tobytes()
    assert model._covars_.tobytes() == (expected / 2.0).tobytes()


DIAGONALS = {
    "positive": ([1.0, 1.0, 1.0], False),
    "one-negative": ([1.0, 1.0, -1.0], True),
    "two-negative": ([1.0, -1.0, -1.0], False),
    "three-negative": ([-1.0, -1.0, -1.0], True),
    "four-negative": ([-1.0, -1.0, -1.0, -1.0], False),
    "zero": ([1.0, 0.0, 1.0], True),
    "negative-zero": ([1.0, -0.0], True),
    "zero-and-two-negative": ([-1.0, 0.0, -1.0], True),
    "nan": ([1.0, np.nan, -1.0], False),
    "nan-and-zero": ([np.nan, 0.0], False),
    "inf": ([np.inf, -1.0], False),
    "minus-inf": ([-np.inf, 1.0], False),
    "subnormal": ([5e-324, 1.0], False),
    "negative-subnormal": ([-5e-324, 1.0], True),
    "large": ([1.7e308, -1.7e308], True),
    "one-feature-positive": ([1.0], False),
    "one-feature-negative": ([-1.0], True),
    "one-feature-zero": ([0.0], True),
}


@pytest.mark.parametrize("state", ["raise", "warn", "ignore"])
@pytest.mark.parametrize("name", list(DIAGONALS))
def test_unusable_diagonal_scales_reports_nothing(name, state):
    """
    A state's scale is unusable when its diagonal has a zero entry, of
    either sign, or an odd count of negative entries: the matrix then has
    no inverse, or one whose determinant is negative. An even count of
    negative entries keeps the determinant positive; a diagonal that is
    not finite is not tested; 5e-324 is positive and -5e-324 negative.
    Each state has its own verdict. No warning and no error in numpy's
    error states ``all="raise"``, ``"warn"`` and ``"ignore"``.
    """
    diagonal, expected = DIAGONALS[name]
    beside = np.ones(len(diagonal))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with np.errstate(all=state):
            unusable = vhmm._unusable_diagonal_scales(
                np.array([beside, diagonal, beside])
            )
    assert unusable.tolist() == [False, expected, False]
    if expected and 0.0 not in diagonal:
        assert math.prod(math.copysign(1.0, v) for v in diagonal) == -1.0


@pytest.mark.parametrize("state", ["raise", "warn", "ignore"])
@pytest.mark.parametrize(
    "scale, n_features, expected",
    [
        (1.0, 3, False),
        (-1.0, 1, True),
        (-1.0, 2, False),
        (-1.0, 3, True),
        (-1.0, 4, False),
        (0.0, 2, True),
        (0.0, 3, True),
        (np.nan, 3, False),
        (-np.inf, 3, False),
    ],
)
def test_unusable_diagonal_scales_of_a_scale_at_every_feature(
    scale, n_features, expected, state
):
    """
    A ``spherical`` scale is tested as the diagonal it stands for, the
    same value at every feature, here a view that repeats one number: a
    negative scale is unusable for an odd number of features only, a zero
    one for any, and one that is not finite is not tested. No warning and
    no error in numpy's error states ``all="raise"``, ``"warn"`` and
    ``"ignore"``.
    """
    scales = np.array([1.0, scale])
    diagonals = np.broadcast_to(scales[:, None], (2, n_features))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with np.errstate(all=state):
            unusable = vhmm._unusable_diagonal_scales(diagonals)
    assert unusable.tolist() == [False, expected]


def test_diagonal_scales_about_means_are_the_diagonal_of_the_full_ones():
    """
    On seeded statistics of three states and four features, the ``diag``
    scales for kept means are the diagonals of the ``full`` ones computed
    from matrices that have the same diagonals, and the ``spherical``
    scales are their prior plus the mean over the features of what
    ``diag`` adds to its own.
    """
    rng = np.random.RandomState(0)
    post = rng.uniform(1.0, 5.0, size=3)
    obs = rng.normal(size=(3, 4))
    squares = rng.uniform(1.0, 2.0, size=(3, 4))
    stats = {
        "post": post,
        "obs": obs,
        "obs**2": squares,
        "obs*obs.T": squares[:, :, None] * np.eye(4),
    }
    means = rng.normal(size=(3, 4))
    means_prior = rng.normal(size=(3, 4))
    beta_prior = rng.uniform(0.5, 2.0, size=3)
    prior = rng.uniform(0.5, 2.0, size=(3, 4))
    full = vhmm._full_scales_about_means(
        prior[:, :, None] * np.eye(4), beta_prior, means_prior, means, stats
    )
    diag = vhmm._diagonal_scales_about_means(
        prior, beta_prior, means_prior, means, stats, "diag"
    )
    assert diag.shape == (3, 4)
    np.testing.assert_allclose(
        diag, np.diagonal(full, axis1=1, axis2=2), rtol=1e-12, atol=1e-12
    )
    spherical = vhmm._diagonal_scales_about_means(
        prior[:, 0], beta_prior, means_prior, means, stats, "spherical"
    )
    assert spherical.shape == (3,)
    np.testing.assert_allclose(
        spherical, prior[:, 0] + (diag - prior).mean(axis=1), rtol=1e-12
    )


def _diagonal_mstep_outcome(cls, covariance_type, state, mass, mean, values):
    """
    The M-step of one state of ``_hand_diagonal_model`` with kept beta 1,
    after ``values`` replace its attributes, in numpy's error state
    ``all=state``: the scale and the variances as bytes, or the
    ``FloatingPointError``, and the warnings.
    """
    model = _hand_diagonal_model(cls, covariance_type, [mean], [1.0])
    for name, value in values.items():
        setattr(model, name, np.array(value, dtype=float))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with np.errstate(all=state):
            try:
                model._do_mstep(_hand_diagonal_stats([mass], len(mean)))
            except FloatingPointError as exc:
                result = ("FloatingPointError", str(exc))
            else:
                result = (
                    model.scale_posterior_.tobytes(),
                    model._covars_.tobytes(),
                )
    return result, [(w.category, str(w.message)) for w in caught]


KEPT_MSTEPS = {
    "plain": ("diag", 1.0, [0.5, 0.0], {}, None),
    "two-negative": ("diag", 0.0, [2.0, 2.0], {}, None),
    "spherical-plain": ("spherical", 1.0, [0.5, 0.0], {}, None),
    "spherical-negative-two-features": (
        "spherical",
        0.0,
        [2.0, 0.0],
        {},
        None,
    ),
    "overflow": (
        "diag",
        1e308,
        [0.5, 0.0],
        {"scale_prior_": [[1e308, 1e308]]},
        "overflow encountered in add",
    ),
    "underflow": (
        "diag",
        5e-324,
        [0.5, 0.0],
        {"scale_prior_": [[1.0, 1e-320]]},
        "underflow encountered in divide",
    ),
    "spherical-underflow": (
        "spherical",
        0.0,
        [0.0, 0.0],
        {"scale_prior_": [1e-320], "dof_prior_": [3.0]},
        "underflow encountered in divide",
    ),
    "nan": ("diag", 1.0, [2.0, 0.0], {"scale_prior_": [[1.0, np.nan]]}, None),
    "minus-inf": (
        "diag",
        1.0,
        [0.5, 0.0],
        {"scale_prior_": [[-np.inf, 1.0]]},
        None,
    ),
}


@pytest.mark.parametrize("state", ["raise", "warn", "ignore"])
@pytest.mark.parametrize("name", list(KEPT_MSTEPS))
def test_kept_diagonal_mstep_reports_as_written(name, state):
    """
    An M-step whose scales are kept gives the values, the warnings and
    the ``FloatingPointError`` of the update as written, in numpy's error
    states ``all="raise"``, ``"warn"`` and ``"ignore"``: positive scales,
    a ``diag`` state with two negative entries, a negative ``spherical``
    scale with two features, the scales of an update that overflows or
    whose division underflows, and those that are not finite (a NaN
    beside a negative entry, an infinite entry). A case that names a
    report has it, but for ``"ignore"``.
    """
    covariance_type, mass, mean, values, report = KEPT_MSTEPS[name]
    arguments = (covariance_type, state, mass, mean, values)
    written = _diagonal_mstep_outcome(_DiagonalMStepAsWritten, *arguments)
    assert (
        _diagonal_mstep_outcome(vhmm.VariationalGaussianHMM, *arguments)
        == written
    )
    reported = report is not None and report in str(written)
    assert reported == (report is not None and state != "ignore")


REPLACED_MSTEPS = {
    "plain": ("diag", 1.0, [2.0, 0.0], {}, None),
    "division-would-underflow": (
        "diag",
        0.0,
        [1.0, 0.0],
        {
            "means_prior_": [[1.0, 0.0]],
            "dof_prior_": [3.0],
            "scale_prior_": [[1e-320, 1.0]],
        },
        None,
    ),
    "product-would-underflow": (
        "diag",
        1e-320,
        [1.0 / 3.0, 0.0],
        {"scale_prior_": [[1e-320, 1.0]]},
        None,
    ),
    "square-would-overflow": (
        "diag",
        1.0,
        [1e154, 0.0],
        {"means_prior_": [[-1e154, 0.0]], "beta_prior_": [1e-10]},
        None,
    ),
    "division-underflows-as-written": (
        "diag",
        5e-324,
        [2.0, 0.0],
        {"scale_prior_": [[1.0, 1e-320]]},
        "underflow encountered in divide",
    ),
    "spherical-zero": ("spherical", 0.0, [1.0, 1.0], {}, None),
    "spherical-product-would-underflow": (
        "spherical",
        1e-320,
        [1.0, 1.0 / 3.0, 0.0],
        {"beta_posterior_": [4.0]},
        None,
    ),
}


@pytest.mark.parametrize("state", ["raise", "warn", "ignore"])
@pytest.mark.parametrize("name", list(REPLACED_MSTEPS))
def test_replaced_diagonal_mstep_reports_as_written(name, state):
    """
    An M-step whose scales are replaced gives the warnings and the
    ``FloatingPointError`` of the update as written, no more and no
    fewer, in numpy's error states ``all="raise"``, ``"warn"`` and
    ``"ignore"``; where nothing is raised its values are the replaced
    ones, the same in the three states. The lines as written run to the
    end first, and the replacement reports nothing: not the division of
    1e-320 by 3 degrees of freedom, not the product of a mass of 1e-320
    and a mean of 1/3 squared, not the square of 2e154, which leaves an
    infinite scale. A case that names a report has it, but for
    ``"ignore"``.
    """
    covariance_type, mass, mean, values, report = REPLACED_MSTEPS[name]
    package = vhmm.VariationalGaussianHMM
    rest = (mass, mean, values)
    written = _diagonal_mstep_outcome(
        _DiagonalMStepAsWritten, covariance_type, state, *rest
    )
    outcome = _diagonal_mstep_outcome(package, covariance_type, state, *rest)
    assert outcome[1] == written[1]
    if written[0][0] == "FloatingPointError":
        assert outcome[0] == written[0]
    else:
        quiet = _diagonal_mstep_outcome(
            package, covariance_type, "ignore", *rest
        )
        assert outcome[0] == quiet[0] != written[0]
    reported = report is not None and report in str(written)
    assert reported == (report is not None and state != "ignore")


@pytest.mark.parametrize(
    "covariance_type", ["spherical", "diag", "full", "tied"]
)
def test_covars_of_an_unknown_covariance_type_raise(covariance_type):
    """
    A fitted model whose ``covariance_type`` is then set to an unknown value
    raises ``ValueError`` naming the four types on reading ``covars_``,
    ``hasattr`` included; ``score`` and ``fit`` raise ``ValueError``
    ("bad is invalid").
    """
    X = np.random.RandomState(10).normal(size=(100, 2))
    model = vhmm.VariationalGaussianHMM(
        3, covariance_type, n_iter=5, random_state=0
    ).fit(X)
    model.covariance_type = "bad"
    message = "covariance_type must be one of 'spherical', 'tied', 'diag'"
    with pytest.raises(ValueError, match=message):
        _ = model.covars_
    with pytest.raises(ValueError, match=message):
        hasattr(model, "covars_")
    with pytest.raises(ValueError, match="bad is invalid"):
        model.score(X)
    with pytest.raises(ValueError, match="bad is invalid"):
        model.fit(X)


@pytest.mark.parametrize("covariance_type", ["full", "tied"])
def test_subnorm_log_likelihood_of_an_unknown_covariance_type_raises(
    covariance_type,
):
    """
    The emission density, called on a fitted model whose
    ``covariance_type`` is then set to an unknown value, raises
    ``ValueError`` naming the four types. (``score`` and ``fit`` refuse the
    type before they reach it.)
    """
    X = np.random.RandomState(10).normal(size=(100, 2))
    model = vhmm.VariationalGaussianHMM(
        3, covariance_type, n_iter=5, random_state=0
    ).fit(X)
    model.covariance_type = "bad"
    message = "covariance_type must be one of 'spherical', 'tied', 'diag'"
    with pytest.raises(ValueError, match=message):
        model._compute_subnorm_log_likelihood(X)
