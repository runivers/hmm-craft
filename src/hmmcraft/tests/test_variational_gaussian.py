import itertools
import math
import numbers
import warnings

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


class _TestGaussian:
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

        with pytest.raises(ValueError):
            model = vhmm.VariationalGaussianHMM(
                4,
                n_iter=500,
                tol=1e-9,
                random_state=random_state,
                covariance_type="incorrect",
                implementation=implementation,
            )
            assert_log_likelihood_increasing(model, sequences, lengths, 10)

        with pytest.raises(ValueError):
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
        with pytest.raises(ValueError):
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
            assert_log_likelihood_increasing(model, sequences, lengths, 10)

        with pytest.raises(ValueError):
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
            assert_log_likelihood_increasing(model, sequences, lengths, 10)

        # beta's have wrong shape
        with pytest.raises(ValueError):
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
            assert_log_likelihood_increasing(model, sequences, lengths, 10)

        with pytest.raises(ValueError):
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
        with pytest.raises(ValueError):
            model = self.new_for_init(implementation)
            model.dof_prior_ = [1, 1, 1]
            assert_log_likelihood_increasing(model, sequences, lengths, 10)

        with pytest.raises(ValueError):
            model = self.new_for_init(implementation)
            model.dof_posterior_ = [1, 1, 1]
            assert_log_likelihood_increasing(model, sequences, lengths, 10)

        # scales's have wrong shape
        with pytest.raises(ValueError):
            model = self.new_for_init(implementation)
            model.scale_prior_ = [[[2.0]], [[2.0]], [[2.0]]]
            assert_log_likelihood_increasing(model, sequences, lengths, 10)

        with pytest.raises(ValueError):
            model = self.new_for_init(implementation)
            model.scale_posterior_ = [[2.0]], [[2.0]], [[2.0]]  # this is wrong
            assert_log_likelihood_increasing(model, sequences, lengths, 10)

        # Manually setup covariance
        with pytest.raises(ValueError):
            model = vhmm.VariationalGaussianHMM(
                4,
                n_iter=500,
                tol=1e-9,
                init_params="stm",
                covariance_type="incorrect",
                implementation=implementation,
            )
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
        with pytest.raises(ValueError):
            model = self.new_for_init(implementation)
            model.dof_prior_ = [1]
            assert_log_likelihood_increasing(model, sequences, lengths, 10)

        with pytest.raises(ValueError):
            model = self.new_for_init(implementation)
            model.dof_posterior_ = [1]
            assert_log_likelihood_increasing(model, sequences, lengths, 10)

        # scales's have wrong shape
        with pytest.raises(ValueError):
            model = self.new_for_init(implementation)
            model.scale_prior_ = [[[2]]]
            assert_log_likelihood_increasing(model, sequences, lengths, 10)

        with pytest.raises(ValueError):
            model = self.new_for_init(implementation)
            model.scale_posterior_ = [
                [[2.0]],
                [[2.0]],
                [[2.0]],
            ]  # this is wrong
            assert_log_likelihood_increasing(model, sequences, lengths, 10)

        # Manually setup covariance
        with pytest.raises(ValueError):
            model = vhmm.VariationalGaussianHMM(
                4,
                n_iter=500,
                tol=1e-9,
                init_params="stm",
                covariance_type="incorrect",
                implementation=implementation,
            )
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
        with pytest.raises(ValueError):
            model = self.new_for_init(implementation)
            model.dof_prior_ = [1, 1, 1]
            assert_log_likelihood_increasing(model, sequences, lengths, 10)

        with pytest.raises(ValueError):
            model = self.new_for_init(implementation)
            model.dof_posterior_ = [1, 1, 1]
            assert_log_likelihood_increasing(model, sequences, lengths, 10)

        # scales's have wrong shape
        with pytest.raises(ValueError):
            model = self.new_for_init(implementation)
            model.scale_prior_ = [2, 2, 2]
            assert_log_likelihood_increasing(model, sequences, lengths, 10)

        with pytest.raises(ValueError):
            model = self.new_for_init(implementation)
            model.scale_posterior_ = [2, 2, 2]  # this is wrong
            assert_log_likelihood_increasing(model, sequences, lengths, 10)

        # Manually setup covariance
        with pytest.raises(ValueError):
            model = vhmm.VariationalGaussianHMM(
                4,
                n_iter=500,
                tol=1e-9,
                init_params="stm",
                covariance_type="incorrect",
                implementation=implementation,
            )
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
        with pytest.raises(ValueError):
            model = self.new_for_init(implementation)
            model.dof_prior_ = [1, 1, 1]
            assert_log_likelihood_increasing(model, sequences, lengths, 10)

        with pytest.raises(ValueError):
            model = self.new_for_init(implementation)
            model.dof_posterior_ = [1, 1, 1]
            assert_log_likelihood_increasing(model, sequences, lengths, 10)

        # scales's have wrong shape
        with pytest.raises(ValueError):
            model = self.new_for_init(implementation)
            model.scale_prior_ = [[2], [2], [2]]
            assert_log_likelihood_increasing(model, sequences, lengths, 10)

        with pytest.raises(ValueError):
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
    with pytest.raises(ValueError):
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
    with pytest.raises(ValueError):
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


@pytest.mark.parametrize(("params", "n_iter"), [("stm", 5), ("stmc", 0)])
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
        assert "c" in self.params and "m" not in self.params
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


@pytest.mark.parametrize(
    "covariance_type, params",
    [
        ("full", "stmc"),
        ("full", "mc"),
        ("full", "st"),
        ("tied", "stc"),
        ("diag", "stc"),
        ("spherical", "stc"),
    ],
)
def test_scale_test_runs_only_for_full_models_that_keep_their_means(
    covariance_type, params, monkeypatch
):
    """
    A fit that updates its means, one that does not update its covariances
    and a ``tied``, ``diag`` or ``spherical`` fit never test a scale
    matrix: they run the lines they ran before.
    """

    def refuse(*args):
        raise AssertionError("the scale matrices were tested")

    monkeypatch.setattr(vhmm, "_unusable_full_scales", refuse)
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
        with np.errstate(all="ignore"), pytest.raises(ValueError):
            hmm_stats.log_multivariate_normal_density(
                np.zeros((1, len(scale))),
                np.zeros((1, len(scale))),
                (scale / 5.0)[None],
                "full",
            )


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


def _mstep_outcome(cls, mass, scale_prior, state):
    model = _hand_model(cls, "c", [[0.5, 0.0]], [1.0])
    model.scale_prior_ = scale_prior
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
    with np.errstate(all="ignore"), pytest.raises(ValueError):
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
