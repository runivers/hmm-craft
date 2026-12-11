"""Hidden Markov Models trained with variational inference."""

import logging
import math
import numbers
from typing import Any, ClassVar

import numpy as np
from scipy import special
from sklearn import cluster
from sklearn.utils import check_random_state
from threadpoolctl import threadpool_limits

from . import _kl_divergence as _kl
from . import _utils
from ._emissions import BaseCategoricalHMM, BaseGaussianHMM
from .base import (
    VariationalBaseHMM,
    _block_estep,
    _ConvertedAttribute,
    _over_row_totals,
)
from .hmm import COVARIANCE_TYPES, _check_prior_symmetric
from .stats import _log_multivariate_normal_density_full, _uncounted
from .utils import fill_covars

_log = logging.getLogger(__name__)


def _as_float_array(value):
    """Convert a parameter to a float array, as fit has always read it."""
    return np.asarray(value, dtype=float)


def _as_dof(value):
    """
    Convert degrees of freedom.

    A number is kept as given, the single value of a ``tied`` model; anything
    else becomes a float array.
    """
    if isinstance(value, numbers.Number):
        return value
    return np.asarray(value, dtype=float)


def _scale_over_dof(scale_posterior, dof_posterior, covariance_type):
    """
    Return a Wishart scale over its degrees of freedom.

    The degrees of freedom are each state's own where the covariance type has
    them per state. These are the covariances a ``VariationalGaussianHMM``
    stores.
    """
    if covariance_type == "full":
        dof_posterior = dof_posterior[:, None, None]
    elif covariance_type == "diag":
        dof_posterior = dof_posterior[:, None]
    return scale_posterior / dof_posterior


def _determinant_sign(matrix):
    """
    Return the sign of the determinant of a square matrix of finite floats.

    The sign is 1.0 or -1.0, 0.0 when the elimination meets a column of zeros,
    NaN when it overflows.

    Gaussian elimination with row exchanges on Python floats. Each
    quotient, product and difference is one IEEE double operation and no
    library routine is called, so a matrix has one sign on every platform
    and nothing is reported in any numpy error state. An inverse computed
    by LAPACK need not be finite for a matrix with subnormal entries. The
    sign is counted over the pivots: their product can underflow to zero.
    """
    rows = matrix.tolist()
    n = len(rows)
    sign = 1.0
    for k in range(n):
        sizes = [abs(row[k]) for row in rows[k:]]
        # An earlier step overflowed in a row left: that row's entry in
        # this column is an infinity or a NaN, and the sign is not read.
        if not all(map(math.isfinite, sizes)):
            return math.nan
        largest = max(sizes)
        if largest == 0.0:
            return 0.0
        exchanged = k + sizes.index(largest)
        if exchanged != k:
            rows[k], rows[exchanged] = rows[exchanged], rows[k]
            sign = -sign
        pivot_row = rows[k]
        pivot = pivot_row[k]
        if pivot < 0.0:
            sign = -sign
        for row in rows[k + 1 :]:
            # At most 1 in size: the pivot is the largest of its column.
            factor = row[k] / pivot
            for j in range(k + 1, n):
                row[j] -= factor * pivot_row[j]
    return sign


def _semidefinite(matrix):
    """
    Return whether a float matrix is positive semi-definite within rounding.

    The entries are finite. The matrix is the symmetric one its lower
    triangle gives, as the density's factorization reads it. A diagonal
    entry below zero refuses it as stored. Then a symmetric elimination
    takes the largest remaining diagonal entry as its pivot. A pivot below
    zero refuses the matrix; one at zero refuses it unless every entry left
    in its column is zero, and is then dropped; above zero, a column entry
    larger than the pivot in size refuses it, and the column is eliminated.
    A comparison that reads only stored entries, which no step of the
    elimination has changed, is exact; one that reads an entry the
    elimination has computed allows a margin of ``1024 * n`` machine
    epsilons times the largest entry in size, so that a matrix singular to
    within rounding is accepted. A column entry no larger than its pivot
    keeps every factor at about 1 in size, so a subnormal pivot divides
    nothing into an overflow, and an entry the elimination makes infinite or
    NaN fails a comparison. On Python floats, one IEEE double operation each
    and no library routine, so a matrix has one verdict on every platform
    and nothing is reported in any numpy error state.
    """
    rows = matrix.tolist()
    n = len(rows)
    lower = [row[: i + 1] for i, row in enumerate(rows)]
    if any(lower[i][i] < 0.0 for i in range(n)):
        return False
    largest = max((abs(x) for row in lower for x in row), default=0.0)
    margin = 1024 * n * float(np.finfo(np.float64).eps) * largest
    # The (row, column) pairs, row >= column, of the entries the elimination
    # has changed: a comparison that reads one of them allows the margin.
    computed = set()
    remaining = list(range(n))
    while remaining:
        k = max(remaining, key=lambda i: lower[i][i])
        pivot = lower[k][k]
        remaining.remove(k)
        tolerance = margin if (k, k) in computed else 0.0
        # Each comparison is written so that NaN fails it.
        if not pivot >= -tolerance:
            return False
        column = {i: (max(i, k), min(i, k)) for i in remaining}
        bounds = {
            i: (margin if (k, k) in computed or at in computed else 0.0)
            for i, at in column.items()
        }
        if not pivot > tolerance:
            # Zero, to within rounding when computed: so is its column.
            if not all(
                abs(lower[r][c]) <= bounds[i] for i, (r, c) in column.items()
            ):
                return False
            continue
        values = {i: lower[r][c] for i, (r, c) in column.items()}
        if not all(abs(values[i]) <= pivot + bounds[i] for i in remaining):
            return False
        for i in remaining:
            if values[i] == 0.0:
                continue
            factor = values[i] / pivot
            row = lower[i]
            for j in remaining:
                if j <= i and values[j] != 0.0:
                    computed.add((i, j))
                    row[j] -= factor * values[j]
    return True


def _unusable_full_scales(scale_posterior, dof_posterior):
    """
    Return, for each state of a ``full`` model, whether its scale is unusable.

    That is, whether neither a prediction nor the next E-step can use its scale
    matrix.

    A prediction refuses a covariance that its density cannot factor. The
    E-step's likelihood takes the log-determinant of the inverse of the
    scale matrix: a singular matrix has no inverse, and the inverse of a
    matrix whose determinant is negative has a negative one. The sign is
    the scale matrix's own (``_determinant_sign``). A state is reported
    only when both hold; one whose matrices are not all finite is left to
    ``fit``'s own test, and one whose sign overflows is kept. Reports
    nothing, whatever numpy's error state.
    """
    # The M-step's own division has run and reported as it always did;
    # this one reports nothing.
    with np.errstate(all="ignore"):
        covars = _scale_over_dof(scale_posterior, dof_posterior, "full")
    nf = scale_posterior.shape[-1]
    origin = np.zeros((1, nf))
    unusable = np.zeros(len(scale_posterior), dtype=bool)
    for c, (scale, covar) in enumerate(
        zip(scale_posterior, covars, strict=True)
    ):
        if not (np.isfinite(scale).all() and np.isfinite(covar).all()):
            continue
        with np.errstate(all="ignore"):
            try:
                # The density's own factorization, retry included; a
                # verdict, not a covariance of the model's E-step, so not
                # counted in n_covars_regularized_.
                with _uncounted():
                    _log_multivariate_normal_density_full(
                        origin, origin, covar[None]
                    )
            except ValueError:
                pass
            else:
                continue
            # NaN, the sign of an elimination that overflows, compares
            # false: such a matrix is kept.
            unusable[c] = _determinant_sign(scale) <= 0.0
    return unusable


def _full_scales_about_means(
    scale_prior, beta_prior, means_prior, means, stats
):
    """
    Return the ``full`` scale matrices for means the M-step keeps.

    They are the prior scale, the scatter of the samples about each state's
    mean, weighted by the posteriors, and ``beta_prior`` times the outer
    product of the mean minus its prior. The last two are positive
    semi-definite.
    """
    cross = np.einsum("ci,cj->cij", stats["obs"], means)
    shift = means - means_prior
    return (
        scale_prior
        + (
            stats["obs*obs.T"]
            - (cross + cross.transpose(0, 2, 1))
            + np.einsum("c,ci,cj->cij", stats["post"], means, means)
        )
        + np.einsum("c,ci,cj->cij", beta_prior, shift, shift)
    )


def _unusable_diagonal_scales(diagonals):
    """
    Return whether the next E-step cannot use each state's scale.

    The result has one entry per state of a ``diag`` or ``spherical`` model.
    ``diagonals`` has one row per state: the diagonal of the matrix the scale
    stands for, which for ``spherical`` is the state's one scale at every
    feature.

    The E-step's likelihood takes the log-determinant of the inverse of
    that matrix. A zero entry leaves it without an inverse, and an odd
    count of negative entries gives the inverse a negative determinant:
    such a state is reported. One with an even count of negative entries
    and no zero is not (its determinant is positive), and one whose
    entries are not all finite is left to ``fit``'s own test.
    Comparisons only: reports nothing, whatever numpy's error state.
    """
    finite = np.isfinite(diagonals).all(axis=1)
    zero = (diagonals == 0.0).any(axis=1)
    negative = (diagonals < 0.0).sum(axis=1)
    return finite & (zero | (negative % 2 == 1))


def _diagonal_scales_about_means(
    scale_prior, beta_prior, means_prior, means, stats, covariance_type
):
    """
    Return the ``diag`` or ``spherical`` scales for means the M-step keeps.

    They are the diagonal of ``_full_scales_about_means``: the prior scale
    plus, for each feature, the squared distances of the samples from the
    state's mean, weighted by the posteriors, and ``beta_prior`` times the
    square of the mean minus its prior. ``spherical`` adds to its prior the
    mean of those over the features, as the M-step's own expression does.
    Neither added term is negative, but for the rounding of the first.
    """
    cross = stats["obs"] * means
    shift = means - means_prior
    about_means = (
        stats["obs**2"] - (cross + cross) + stats["post"][:, None] * means**2
    ) + beta_prior[:, None] * shift**2
    if covariance_type == "spherical":
        about_means = about_means.mean(axis=1)
    return scale_prior + about_means


@_block_estep
class VariationalCategoricalHMM(BaseCategoricalHMM, VariationalBaseHMM):
    """
    Hidden Markov Model with categorical (discrete) emissions.

    It is trained using Variational Inference.

    Attributes
    ----------
    n_features : int
        Number of possible symbols emitted by the model (in the samples).

    monitor_ : ConvergenceMonitor
        Monitor object used to check the convergence of EM.

    startprob_prior_ : array, shape (n_components, )
        Prior for the initial state occupation distribution.
        Its entries are not negative: :meth:`fit` raises ValueError otherwise.

    startprob_posterior_ : array, shape (n_components, )
        Posterior estimate of the state occupation distribution.
        Its entries are not negative: :meth:`fit` raises ValueError otherwise.

    transmat_prior_ : array, shape (n_components, n_components)
        Prior for the matrix of transition probabilities between states.
        Its entries are not negative: :meth:`fit` raises ValueError otherwise.

    transmat_posterior_ : array, shape (n_components, n_components)
        Posterior estimate of the transition probabilities between states.
        Its entries are not negative: :meth:`fit` raises ValueError otherwise.

    startprob_ : array, shape (n_components, )
        Initial state occupation distribution: ``startprob_posterior_`` over
        its total.
        :meth:`fit` sets it in every M-step when ``"s"`` is in ``params``,
        and otherwise, or when no iteration runs, once from the posterior it
        starts with, unless it is already set.
        A prediction raises ValueError unless its entries are finite, not
        negative and sum to 1.

    transmat_ : array, shape (n_components, n_components)
        Matrix of transition probabilities between states: each row of
        ``transmat_posterior_`` over its own total.
        :meth:`fit` sets it in every M-step when ``"t"`` is in ``params``,
        and otherwise, or when no iteration runs, once from the posterior it
        starts with, unless it is already set.
        A prediction raises ValueError unless each row has finite entries,
        not negative, that sum to 1.

    state_occupancy_ : array, shape (n_components, )
        Expected number of samples in each state: the posteriors of the last
        E-step of :meth:`fit`, summed over all samples.

    stop_reason_ : str
        Why the iterations of the last :meth:`fit` ended: ``"tol"``,
        ``"decrease"``, ``"n_iter"`` or ``"monitor"``, as :meth:`fit`
        describes; ``monitor_.iter`` is the number run.

    emissionprob_prior_ : array, shape (n_components, n_features)
        Prior estimatate of emitting a given symbol when in each state.
        Its entries are not negative: :meth:`fit` raises ValueError otherwise.

    emissionprob_posterior_ : array, shape (n_components, n_features)
        Posterior estimate of emitting a given symbol when in each state.
        Its entries are not negative: :meth:`fit` raises ValueError otherwise.

    emissionprob_ : array, shape (n_components, n_features)
        Probability of emitting a given symbol when in each state: each row
        of ``emissionprob_posterior_`` over its own total.
        :meth:`fit` sets it in every M-step when ``"e"`` is in ``params``,
        and otherwise, or when no iteration runs, once from the posterior it
        starts with, unless it is already set.
        A prediction raises ValueError unless each row has finite entries,
        not negative, that sum to 1.

    References
    ----------
    * https://cse.buffalo.edu/faculty/mbeal/thesis/

    Examples
    --------
    >>> from hmmcraft.vhmm import VariationalCategoricalHMM
    >>> VariationalCategoricalHMM(n_components=2)
    VariationalCategoricalHMM(n_components=2)
    """

    _emissionprob_name = "emissionprob_posterior_"

    def __init__(
        self,
        n_components=1,
        startprob_prior=None,
        transmat_prior=None,
        emissionprob_prior=None,
        n_features=None,
        algorithm="viterbi",
        random_state=None,
        n_iter=100,
        tol=1e-6,
        verbose=False,
        params="ste",
        init_params="ste",
        implementation="log",
        n_threads=1,
    ):
        """
        Initialize the model.

        Parameters
        ----------
        n_components : int
            Number of states.

        startprob_prior : array, shape (n_components, ), optional
            Parameters of the Dirichlet prior distribution for
            :attr:`startprob_`.
            Its entries are not negative: :meth:`fit` raises ValueError
            otherwise.

        transmat_prior : array, shape (n_components, n_components), optional
            Parameters of the Dirichlet prior distribution for each row
            of the transition probabilities :attr:`transmat_`.
            Its entries are not negative: :meth:`fit` raises ValueError
            otherwise.

        emissionprob_prior : array, shape (n_components, n_features), optional
            Parameters of the Dirichlet prior distribution for
            :attr:`emissionprob_`.
            Its entries are not negative: :meth:`fit` raises ValueError
            otherwise.

        n_features: int, optional
            The number of categorical symbols in the HMM. If not set, taken
            from ``emissionprob_posterior_`` when it is kept (``"e"`` not in
            ``init_params``), otherwise from the data. :meth:`fit` then
            sets it to the number of symbols it uses, the one constructor
            parameter it writes, so ``get_params()`` after :meth:`fit`, and
            a ``clone`` of the fitted model, carry that number.

        algorithm : {"viterbi", "map"}, optional
            Decoder algorithm.

            - "viterbi": finds the most likely sequence of states, given all
              emissions.
            - "map" (also known as smoothing or forward-backward): finds the
              sequence of the individual most-likely states, given all
              emissions.

        random_state: RandomState or an int seed, optional
            A random number generator instance.

        n_iter : int, optional
            Maximum number of iterations to perform.

        tol : float, optional
            Convergence threshold. EM will stop if the gain in log-likelihood
            is below this value.

        verbose : bool, optional
            Whether per-iteration convergence reports are printed to
            :data:`sys.stderr`.  Convergence can also be diagnosed using the
            :attr:`monitor_` attribute.

        params, init_params : string, optional
            The parameters that get updated during (``params``) or initialized
            before (``init_params``) the training.  Can contain any
            combination of 's' for startprob, 't' for transmat, and 'e' for
            emissionprob.  Defaults to all parameters.

        implementation : string, optional
            Determines if the forward-backward algorithm is implemented with
            logarithms ("log"), or using scaling ("scaling").  The default is
            to use logarithms for backwards compatability.

        n_threads : int, optional
            The most threads :meth:`fit` uses in each E-step for the
            forward and backward passes and the expected transition
            counts. It uses no more than the processors the process may
            run on, as Python reports them (``os.process_cpu_count()``,
            else the size of ``os.sched_getaffinity(0)``, else
            ``os.cpu_count()``), and the value as given when Python
            reports none. A limit on CPU time, such as a container's CPU
            quota, is not seen. On Python 3.13 and later, ``-X cpu_count``
            and ``PYTHON_CPU_COUNT`` set the count
            ``os.process_cpu_count()`` reports, which can be above or
            below those processors. The parameter keeps the value given.
            Each sequence is computed on one thread, as it is with one
            thread, and the results are added in the order of the
            sequences, so the fitted model is the same at any value. A
            sequence is never split: one sequence gains nothing. Sequences
            computed at the same time are held in memory together, so
            memory use grows with the threads used when the sequences are
            long. It has no effect on a model whose E-step runs one
            sequence at a time, such as a subclass that replaces an E-step
            method, and prediction uses one thread. The default, 1, starts
            no thread and reads no processor count. A value that is not an
            integer of at least 1 (a boolean is not one) raises ValueError
            in :meth:`fit`.
        """
        super().__init__(
            n_components=n_components,
            startprob_prior=startprob_prior,
            transmat_prior=transmat_prior,
            algorithm=algorithm,
            random_state=random_state,
            n_iter=n_iter,
            tol=tol,
            verbose=verbose,
            params=params,
            init_params=init_params,
            implementation=implementation,
            n_threads=n_threads,
        )
        self.emissionprob_prior = emissionprob_prior
        self.n_features = n_features

    emissionprob_prior_ = _ConvertedAttribute(np.atleast_2d)
    emissionprob_posterior_ = _ConvertedAttribute(np.atleast_2d)
    emissionprob_ = _ConvertedAttribute(np.atleast_2d)
    _mstep_values = (
        *VariationalBaseHMM._mstep_values,
        ("e", "emissionprob_posterior_"),
        ("e", "emissionprob_"),
    )

    # reportIncompatibleMethodOverride: lengths has no default, as in
    # hmmlearn 0.3.3; the hook keeps its signature.
    def _init(  # pyright: ignore[reportIncompatibleMethodOverride]
        self, X, lengths
    ):
        """
        Initialize model parameters prior to fitting.

        Parameters
        ----------
        X : array-like, shape (n_samples, n_features)
            Feature matrix of individual samples.
        lengths : array-like of integers, shape (n_sequences, )
            Lengths of the individual sequences in ``X``. The sum of
            these should be ``n_samples``.
        """
        super()._init(X, lengths)
        random_state = check_random_state(self.random_state)
        if self._needs_init("e", "emissionprob_posterior_"):
            n_features = self.n_features
            assert n_features is not None  # set by super()._init
            emissionprob_init = 1 / n_features
            if self.emissionprob_prior is not None:
                emissionprob_init = self.emissionprob_prior
            self.emissionprob_prior_ = np.full(
                (self.n_components, n_features), emissionprob_init
            )
            # Tested before NumPy's draw, which refuses a negative prior
            # with an error that does not name it.
            self._check_nonnegative(
                "emissionprob_prior_", self.emissionprob_prior_
            )
            self.emissionprob_posterior_ = (
                random_state.dirichlet(
                    alpha=[emissionprob_init] * n_features,
                    size=self.n_components,
                )
                * sum(lengths)
                / self.n_components
            )

    def _estep_begin(self):
        super()._estep_begin()
        # Stored / Computed for efficiency otherwise
        # it would be done in _compute_subnorm_log_likelihood
        self.emissionprob_log_subnorm_ = special.digamma(
            self.emissionprob_posterior_
        ) - special.digamma(self.emissionprob_posterior_.sum(axis=1)[:, None])

    def _check(self):
        """
        Validate the shapes of the parameters before fitting or predicting.

        It reads the model and writes nothing.

        Without ``n_features``, the number of symbols is the width of
        ``emissionprob_posterior_``.

        Raises
        ------
        ValueError
            If a prior or posterior has the wrong shape.
        """
        super()._check()

        if (
            self.emissionprob_prior_.shape
            != self.emissionprob_posterior_.shape
        ):
            raise ValueError(
                "emissionprob_prior_ and emissionprob_posterior_ must "
                "have shape (n_components, n_features)"
            )
        n_features = self._get_n_features()
        if self.emissionprob_posterior_.shape != (
            self.n_components,
            n_features,
        ):
            raise ValueError(
                f"emissionprob_posterior_ must have shape "
                f"({self.n_components}, {n_features})"
            )

    def _store_checked(self):
        super()._store_checked()
        for name in ("emissionprob_prior_", "emissionprob_posterior_"):
            self._check_finite(name, getattr(self, name))
        # After the finiteness tests, so that a value refused for both
        # keeps the message of the first.
        for name in ("emissionprob_prior_", "emissionprob_posterior_"):
            self._check_nonnegative(name, getattr(self, name))

    def _check_for_prediction(self):
        super()._check_for_prediction()
        # A model that was never fitted may have no emissionprob_; the
        # prediction then raises where it reads it.
        if hasattr(self, "emissionprob_"):
            self._check_finite("emissionprob_", self.emissionprob_)
            self._check_nonnegative("emissionprob_", self.emissionprob_)
            self._check_sum_1("emissionprob_")

    def _compute_subnorm_log_likelihood(self, X):
        return self.emissionprob_log_subnorm_[:, X.squeeze(1)].T

    def _do_mstep(self, stats):
        """
        Perform the M-step of the VB-EM algorithm.

        Parameters
        ----------
        stats : dict
            Sufficient statistics updated from all available samples.
        """
        super()._do_mstep(stats)
        # emissionprob
        if "e" in self.params:
            self.emissionprob_posterior_ = (
                self.emissionprob_prior_ + stats["obs"]
            )
            # Provide the normalized probabilities at the posterior median
            self.emissionprob_ = _over_row_totals(self.emissionprob_posterior_)

    def _set_missing_estimates(self, mstep_runs):
        super()._set_missing_estimates(mstep_runs)
        if self._is_missing("e", "emissionprob_", mstep_runs):
            self.emissionprob_ = _over_row_totals(self.emissionprob_posterior_)

    def _compute_lower_bound(self, curr_logprob):
        """Compute the lower bound of the model."""
        # First, get the contribution from the state transitions
        # and initial probabilities
        lower_bound = super()._compute_lower_bound(curr_logprob)

        # The compute the contributions of the emissionprob
        emissionprob_lower_bound = 0
        for i in range(self.n_components):
            emissionprob_lower_bound -= _kl.kl_dirichlet(
                self.emissionprob_posterior_[i], self.emissionprob_prior_[i]
            )
        return lower_bound + emissionprob_lower_bound


@_block_estep
class VariationalGaussianHMM(BaseGaussianHMM, VariationalBaseHMM):
    """
    Hidden Markov Model with Multivariate Gaussian Emissions.

    It is trained using Variational Inference.

    Attributes
    ----------
    n_features : int
        Dimensionality of the Gaussian emissions.

    monitor_ : ConvergenceMonitor
        Monitor object used to check the convergence of EM.

    startprob_prior_ : array, shape (n_components, )
        Prior for the initial state occupation distribution.
        Its entries are not negative: :meth:`fit` raises ValueError otherwise.

    startprob_posterior_ : array, shape (n_components, )
        Posterior estimate of the state occupation distribution.
        Its entries are not negative: :meth:`fit` raises ValueError otherwise.

    transmat_prior_ : array, shape (n_components, n_components)
        Prior for the matrix of transition probabilities between states.
        Its entries are not negative: :meth:`fit` raises ValueError otherwise.

    transmat_posterior_ : array, shape (n_components, n_components)
        Posterior estimate of the transition probabilities between states.
        Its entries are not negative: :meth:`fit` raises ValueError otherwise.

    startprob_ : array, shape (n_components, )
        Initial state occupation distribution: ``startprob_posterior_`` over
        its total.
        :meth:`fit` sets it in every M-step when ``"s"`` is in ``params``,
        and otherwise, or when no iteration runs, once from the posterior it
        starts with, unless it is already set.
        A prediction raises ValueError unless its entries are finite, not
        negative and sum to 1.

    transmat_ : array, shape (n_components, n_components)
        Matrix of transition probabilities between states: each row of
        ``transmat_posterior_`` over its own total.
        :meth:`fit` sets it in every M-step when ``"t"`` is in ``params``,
        and otherwise, or when no iteration runs, once from the posterior it
        starts with, unless it is already set.
        A prediction raises ValueError unless each row has finite entries,
        not negative, that sum to 1.

    state_occupancy_ : array, shape (n_components, )
        Expected number of samples in each state: the posteriors of the last
        E-step of :meth:`fit`, summed over all samples.

    stop_reason_ : str
        Why the iterations of the last :meth:`fit` ended: ``"tol"``,
        ``"decrease"``, ``"n_iter"`` or ``"monitor"``, as :meth:`fit`
        describes; ``monitor_.iter`` is the number run.

    means_prior_: array, shape (n_components, n_features)
        Prior estimates for the mean of each state.

    means_posterior_: array, shape (n_components, n_features)
        Posterior estimates for the mean of each state.
        Its entries are finite: :meth:`fit` and every prediction raise
        ValueError otherwise.

    beta_prior_: array, shape (n_components, )
        Prior estimate on the scale of the variance over the means.
        Its entries are not negative: :meth:`fit` raises ValueError otherwise.

    beta_posterior_: array, shape (n_components, )
        Posterior estimate of the scale of the variance over the means.
        Its entries are above 0 and, unless ``"m"`` is in ``params``,
        finite: :meth:`fit` raises ValueError otherwise.

    covars_ : array
        Covariance parameters for each state.

        The shape depends on :attr:`covariance_type`:

        * (n_components, )                        if "spherical",
        * (n_components, n_features)              if "diag",
        * (n_components, n_features, n_features)  if "full",
        * (n_features, n_features)                if "tied".

        Read, it gives one full matrix per state, shape (n_components,
        n_features, n_features), for every type, and that array can be
        assigned back: given to a "spherical", "diag" or "tied" model, such
        matrices are stored in the type's shape listed above when they are
        multiples of the identity, diagonal, or the same for every state,
        tested exactly. A "spherical" array of shape (n_components,
        n_features) must hold one value in each row.

        :meth:`fit` stores ``scale_posterior_`` over ``dof_posterior_`` in
        every M-step when ``"c"`` is in ``params``, and otherwise, or when no
        iteration runs, once from the posteriors it starts with, unless
        covariances are already stored.
        A prediction raises ValueError if a stored value is not finite.

    dof_prior_: int / array
        The Degrees Of Freedom prior for each state's Wishart distribution.
        The type depends on :attr:`covariance_type`:

        * array, shape (n_components, )  if "full",
        * int                            if "tied".

        Its entries are not negative: :meth:`fit` raises ValueError otherwise.

    dof_prior_: int / array
        The Prior on the Degrees Of Freedom
        for each state's Wishart distribution.
        The type depends on :attr:`covariance_type`:

        * array, shape (n_components, )  if "full",
        * int                            if "tied".

        Its entries are not negative: :meth:`fit` raises ValueError otherwise.

    dof_posterior_: int / array
        The Degrees Of Freedom for each state's Wishart distribution.
        The type depends on :attr:`covariance_type`:

        * array, shape (n_components, )  if "full",
        * int                            if "tied".

        Its entries are not negative: :meth:`fit` raises ValueError otherwise.

    scale_prior_ : array
        Prior for the Inverse scale parameter for each state's
        Wishart distribution. The wishart distribution is
        the conjugate prior for the covariance.

        The shape depends on :attr:`covariance_type`:

        * (n_components, )                        if "spherical",
        * (n_components, n_features)              if "diag",
        * (n_components, n_features, n_features)  if "full",
        * (n_features, n_features)                if "tied".

        With "full" or "tied", each matrix is symmetric, as ``np.allclose``
        tests it, and positive semi-definite to within rounding, read from
        its lower triangle; :meth:`fit` raises ValueError otherwise. With
        "spherical" or "diag", its entries are not negative, and
        :meth:`fit` raises ValueError otherwise.

    scale_posterior_ : array
        Inverse scale parameter for each state's wishart distribution.
        The wishart distribution is the conjugate prior for the covariance.

        The shape depends on :attr:`covariance_type`:

        * (n_components, )                        if "spherical",
        * (n_components, n_features)              if "diag",
        * (n_components, n_features, n_features)  if "full",
        * (n_features, n_features)                if "tied".

    References
    ----------
    * https://arxiv.org/abs/1605.08618
    * https://core.ac.uk/reader/10883750
    * https://theses.gla.ac.uk/6941/7/2005McGroryPhD.pdf

    Examples
    --------
    >>> from hmmcraft.vhmm import VariationalGaussianHMM
    >>> VariationalGaussianHMM(n_components=2)
    VariationalGaussianHMM(n_components=2)
    """

    _means_name = "means_posterior_"

    def __init__(
        self,
        n_components=1,
        covariance_type="full",
        startprob_prior=None,
        transmat_prior=None,
        means_prior=None,
        beta_prior=None,
        dof_prior=None,
        scale_prior=None,
        algorithm="viterbi",
        random_state=None,
        n_iter=100,
        tol=1e-6,
        verbose=False,
        params="stmc",
        init_params="stmc",
        implementation="log",
        n_threads=1,
        kmeans_params=None,
    ):
        """
        Initialize the model.

        Parameters
        ----------
        n_components : int
            Number of states.

        covariance_type : {"spherical", "diag", "full", "tied"}, optional
            The type of covariance parameters to use:

            * "spherical" --- each state uses a single variance value that
              applies to all features.
            * "diag" --- each state uses a diagonal covariance matrix.
            * "full" --- each state uses a full (i.e. unrestricted)
              covariance matrix (default).
            * "tied" --- all states use **the same** full covariance matrix.

        startprob_prior : array, shape (n_components, ), optional
            Parameters of the Dirichlet prior distribution for
            :attr:`startprob_`.
            Its entries are not negative: :meth:`fit` raises ValueError
            otherwise.

        transmat_prior : array, shape (n_components, n_components), optional
            Parameters of the Dirichlet prior distribution for each row
            of the transition probabilities :attr:`transmat_`.
            Its entries are not negative: :meth:`fit` raises ValueError
            otherwise.

        means_prior, beta_prior : array, shape (n_components, ), optional
            Mean and precision of the Normal prior distribtion for
            :attr:`means_`. The entries of ``beta_prior`` are not negative:
            :meth:`fit` raises ValueError otherwise.

        scale_prior, dof_prior : array, optional
            Parameters of the prior distribution for the covariance matrix
            :attr:`covars_`.

            If :attr:`covariance_type` is "spherical" or "diag" the prior is
            the inverse gamma distribution, otherwise --- the inverse Wishart
            distribution.

            The shape of the scale_prior array depends on
            :attr:`covariance_type`:

            * (n_components, )                        if "spherical",
            * (n_components, n_features)              if "diag",
            * (n_components, n_features, n_features)  if "full",
            * (n_features, n_features)                if "tied".

            With "full" or "tied", each scale_prior matrix is symmetric, as
            ``np.allclose`` tests it, and positive semi-definite to within
            rounding, read from its lower triangle: :meth:`fit` raises
            ValueError naming ``scale_prior_`` otherwise, whatever
            ``params`` and ``n_iter`` are. The entries of ``dof_prior`` are
            not negative, nor, with "spherical" or "diag", those of
            ``scale_prior``, and :meth:`fit` raises ValueError otherwise.

        algorithm : {"viterbi", "map"}, optional
            Decoder algorithm.

            - "viterbi": finds the most likely sequence of states, given all
              emissions.
            - "map" (also known as smoothing or forward-backward): finds the
              sequence of the individual most-likely states, given all
              emissions.

        random_state: RandomState or an int seed, optional
            A random number generator instance.

        n_iter : int, optional
            Maximum number of iterations to perform.

        tol : float, optional
            Convergence threshold. EM will stop if the gain in log-likelihood
            is below this value.

        verbose : bool, optional
            Whether per-iteration convergence reports are printed to
            :data:`sys.stderr`.  Convergence can also be diagnosed using the
            :attr:`monitor_` attribute.

        params, init_params : string, optional
            The parameters that get updated during (``params``) or initialized
            before (``init_params``) the training.  Can contain any combination
            of 's' for startprob, 't' for transmat, 'm' for means, and 'c' for
            covars.  Defaults to all parameters.

        implementation : string, optional
            Determines if the forward-backward algorithm is implemented with
            logarithms ("log"), or using scaling ("scaling").  The default is
            to use logarithms for backwards compatability.

        n_threads : int, optional
            The most threads :meth:`fit` uses in each E-step for the
            forward and backward passes and the expected transition
            counts. It uses no more than the processors the process may
            run on, as Python reports them (``os.process_cpu_count()``,
            else the size of ``os.sched_getaffinity(0)``, else
            ``os.cpu_count()``), and the value as given when Python
            reports none. A limit on CPU time, such as a container's CPU
            quota, is not seen. On Python 3.13 and later, ``-X cpu_count``
            and ``PYTHON_CPU_COUNT`` set the count
            ``os.process_cpu_count()`` reports, which can be above or
            below those processors. The parameter keeps the value given.
            Each sequence is computed on one thread, as it is with one
            thread, and the results are added in the order of the
            sequences, so the fitted model is the same at any value. A
            sequence is never split: one sequence gains nothing. Sequences
            computed at the same time are held in memory together, so
            memory use grows with the threads used when the sequences are
            long. It has no effect on a model whose E-step runs one
            sequence at a time, such as a subclass that replaces an E-step
            method, and prediction uses one thread. The default, 1, starts
            no thread and reads no processor count. A value that is not an
            integer of at least 1 (a boolean is not one) raises ValueError
            in :meth:`fit`.

        kmeans_params : dict, optional
            Keyword arguments for the :class:`sklearn.cluster.KMeans` that
            starts the fit, whatever ``init_params`` says (it gives
            :attr:`means_posterior_` and :attr:`beta_posterior_` under "m" and
            :attr:`dof_posterior_` and :attr:`scale_posterior_` under "c"),
            such as ``n_init``, ``max_iter`` or ``tol``. ``n_init`` is 10
            unless the dict gives it; ``n_clusters`` is ``n_components``, and
            ``random_state`` is the model's. The default, None, and an empty
            dict give ``n_init=10`` and scikit-learn's defaults for the rest.
            :meth:`fit` raises ValueError for a value that is neither None nor
            a dict and for a dict with ``n_clusters`` or ``random_state``;
            scikit-learn raises for a key or a value it does not accept. The
            dict is passed on as given and is not modified. With
            ``copy_x=False`` scikit-learn centres ``X`` in place and restores
            it, which can change the caller's array in the last bits; the fit
            then reads that array.
        """
        super().__init__(
            n_components=n_components,
            startprob_prior=startprob_prior,
            transmat_prior=transmat_prior,
            algorithm=algorithm,
            random_state=random_state,
            n_iter=n_iter,
            tol=tol,
            verbose=verbose,
            params=params,
            init_params=init_params,
            implementation=implementation,
            n_threads=n_threads,
        )
        self.covariance_type = covariance_type
        self.means_prior = means_prior
        self.beta_prior = beta_prior
        self.dof_prior = dof_prior
        self.scale_prior = scale_prior
        self.kmeans_params = kmeans_params

    def __setstate__(self, state):
        """Restore the model from a pickle, defaulting ``kmeans_params``."""
        # A model pickled before kmeans_params existed has no such entry.
        state.setdefault("kmeans_params", None)
        super().__setstate__(state)

    means_prior_ = _ConvertedAttribute(_as_float_array)
    means_posterior_ = _ConvertedAttribute(_as_float_array)
    beta_prior_ = _ConvertedAttribute(_as_float_array)
    beta_posterior_ = _ConvertedAttribute(_as_float_array)
    # A number or an array, by covariance_type: no type tells which.
    dof_prior_: ClassVar[_ConvertedAttribute[Any]] = _ConvertedAttribute(
        _as_dof
    )
    dof_posterior_: ClassVar[_ConvertedAttribute[Any]] = _ConvertedAttribute(
        _as_dof
    )
    scale_prior_ = _ConvertedAttribute(_as_float_array)
    scale_posterior_ = _ConvertedAttribute(_as_float_array)
    _mstep_values = (
        *VariationalBaseHMM._mstep_values,
        ("m", "beta_posterior_"),
        ("m", "means_posterior_"),
        ("c", "dof_posterior_"),
        ("c", "scale_posterior_"),
        ("c", "_covars_"),
    )

    @property
    def means_(self):
        """
        Compat for _BaseGaussianHMM.

        We return the mean of the approximating distribution, which for us is
        just `means_posterior_`.
        """
        return self.means_posterior_

    # reportIncompatibleMethodOverride: lengths has no default, as in
    # hmmlearn 0.3.3; the hook keeps its signature.
    def _init(  # pyright: ignore[reportIncompatibleMethodOverride]
        self, X, lengths
    ):
        """
        Initialize model parameters prior to fitting.

        Parameters
        ----------
        X : array-like, shape (n_samples, n_features)
            Feature matrix of individual samples.
        lengths : array-like of integers, shape (n_sequences, )
            Lengths of the individual sequences in ``X``. The sum of
            these should be ``n_samples``.
        """
        # Refused before the start draws anything. getattr: a subclass
        # whose constructor never calls this class's.
        kmeans_options = _utils.kmeans_options(
            getattr(self, "kmeans_params", None)
        )
        super()._init(X, lengths)

        X_mean = X.mean(axis=0)
        # Kmeans will be used for initializing both the means
        # and the covariances
        kmeans = cluster.KMeans(
            n_clusters=self.n_components,
            random_state=self.random_state,
            **kmeans_options,
        )
        # One thread: scikit-learn's k-means adds per-thread partial sums,
        # so a seeded start would depend on the thread count.
        with threadpool_limits(limits=1):
            kmeans.fit(X)
            cluster_counts = np.bincount(kmeans.predict(X))

        if (
            self._needs_init("m", "means_prior_")
            or self._needs_init("m", "means_posterior_")
            or self._needs_init("m", "beta_prior_")
            or self._needs_init("m", "beta_posterior_")
        ):
            if self.means_prior is None:
                self.means_prior_ = np.full(
                    (self.n_components, self.n_features), X_mean
                )
            else:
                self.means_prior_ = self.means_prior
            # Initialize to the data means
            self.means_posterior_ = np.copy(kmeans.cluster_centers_)

            if self.beta_prior is None:
                self.beta_prior_ = np.zeros(self.n_components) + 1
            else:
                self.beta_prior_ = self.beta_prior

            # Count of items in each cluster
            self.beta_posterior_ = np.copy(cluster_counts)

        if (
            self._needs_init("c", "dof_prior_")
            or self._needs_init("c", "dof_posterior_")
            or self._needs_init("c", "scale_prior_")
            or self._needs_init("c", "scale_posterior_")
        ):
            if self.covariance_type in ("full", "diag", "spherical"):
                if self.dof_prior is None:
                    self.dof_prior_ = np.full(
                        (self.n_components,), self.n_features
                    )
                else:
                    self.dof_prior_ = self.dof_prior
                self.dof_posterior_ = np.copy(cluster_counts)

            elif self.covariance_type == "tied":
                if self.dof_prior is None:
                    self.dof_prior_ = self.n_features
                else:
                    self.dof_prior_ = self.dof_prior
                self.dof_posterior_ = cluster_counts.sum()

            # Covariance posterior comes from the estimate of the data
            # We store and update both W_k and scale_posterior_,
            # as they each are used in the EM-like algorithm
            cv = np.cov(X.T) + 1e-3 * np.eye(X.shape[1])
            self.covars_ = (
                _utils.distribute_covar_matrix_to_match_covariance_type(
                    cv, self.covariance_type, self.n_components
                ).copy()
            )

            if self.covariance_type == "full":
                if self.scale_prior is None:
                    self.scale_prior_ = np.broadcast_to(
                        np.identity(self.n_features) * 1e-3,
                        (self.n_components, self.n_features, self.n_features),
                    )
                else:
                    self.scale_prior_ = self.scale_prior
                self.scale_posterior_ = (
                    self._covars_
                    * np.asarray(self.dof_posterior_)[:, None, None]
                )

            elif self.covariance_type == "tied":
                if self.scale_prior is None:
                    self.scale_prior_ = np.identity(self.n_features) * 1e-3
                else:
                    self.scale_prior_ = self.scale_prior
                self.scale_posterior_ = self._covars_ * self.dof_posterior_

            elif self.covariance_type == "diag":
                if self.scale_prior is None:
                    self.scale_prior_ = np.full(
                        (self.n_components, self.n_features), 1e-3
                    )
                else:
                    self.scale_prior_ = self.scale_prior
                self.scale_posterior_ = np.einsum(
                    "ij,i->ij", self._covars_, self.dof_posterior_
                )

            elif self.covariance_type == "spherical":
                if self.scale_prior is None:
                    self.scale_prior_ = np.full((self.n_components,), 1e-3)
                else:
                    self.scale_prior_ = self.scale_prior
                self.scale_posterior_ = (
                    self._covars_.mean(axis=1) * self.dof_posterior_
                )

    def _get_n_fit_scalars_per_param(self):
        if self.covariance_type not in COVARIANCE_TYPES:
            raise ValueError(f"{self.covariance_type} is invalid")
        nc = self.n_components
        nf = self._get_n_features()
        return {
            "s": nc - 1,
            "t": nc * (nc - 1),
            "m": nc * nf + nc,
            "c": {
                "full": nc + nc * nf * (nf + 1) // 2,
                "tied": 1 + nf * (nf + 1) // 2,
                "diag": nc + nc * nf,
                "spherical": nc + nc,
            }[self.covariance_type],
        }

    def _check(self):
        """
        Validate the shapes of the parameters before fitting or predicting.

        It also validates that ``means_posterior_`` holds no NaN; it reads the
        model and writes nothing.

        The other values are tested where they are read: those only
        :meth:`fit` reads by :meth:`_store_checked`, those only a
        prediction reads by :meth:`_check_for_prediction`.

        Raises
        ------
        ValueError
            If any of the parameters are invalid, e.g. if a prior or
            posterior has the wrong shape.
        """
        # The shapes of the start and transition priors and posteriors are
        # tested by fit alone (_store_checked): a prediction does not read
        # them.

        if self.covariance_type not in COVARIANCE_TYPES:
            raise ValueError(f"{self.covariance_type} is invalid")

        nf = self._get_n_features()
        means_shape = (self.n_components, nf)

        if self.means_prior_.shape != means_shape:
            raise ValueError(
                "means_prior_ have shape (n_components, n_features)"
            )
        if self.means_posterior_.shape != means_shape:
            raise ValueError(
                "means_posterior_ must have shape (n_components, n_features)"
            )

        if self.beta_prior_.shape != (self.n_components,):
            raise ValueError("beta_prior_ have shape (n_components,)")

        if self.beta_posterior_.shape != (self.n_components,):
            raise ValueError("beta_posterior_ must have shape (n_components,)")

        if self.covariance_type in ("full", "diag", "spherical"):
            if np.shape(self.dof_prior_) != (self.n_components,):
                raise ValueError("dof_prior_ have shape (n_components,)")

            if np.shape(self.dof_posterior_) != (self.n_components,):
                raise ValueError(
                    "dof_posterior_ must have shape (n_components,)"
                )

        elif self.covariance_type == "tied":
            if not isinstance(self.dof_prior_, numbers.Number):
                raise ValueError("dof_prior_ should be numeric")
            if not isinstance(self.dof_posterior_, numbers.Number):
                raise ValueError("dof_posterior_ should be numeric")

        expected = None
        if self.covariance_type == "full":
            expected = (self.n_components, nf, nf)
        elif self.covariance_type == "tied":
            expected = (nf, nf)
        elif self.covariance_type == "diag":
            expected = (self.n_components, nf)
        elif self.covariance_type == "spherical":
            expected = (self.n_components,)
        # Now check the W's
        if self.scale_prior_.shape != expected:
            raise ValueError(
                f"scale_prior_ must have shape {expected}, "
                f"found {self.scale_prior_.shape}"
            )

        if self.scale_posterior_.shape != expected:
            raise ValueError(
                f"scale_posterior_ must have shape {expected}, "
                f"found {self.scale_posterior_.shape}"
            )

        # Both fit and a prediction read the means; NaN is refused here. An
        # infinite mean is refused by each apart, fit after its priors
        # (_store_checked) and a prediction in _check_for_prediction.
        self._check_not_nan("means_posterior_", self.means_posterior_)

    def _store_checked(self):
        super()._store_checked()
        for name in (
            "means_prior_",
            "means_posterior_",
            "beta_prior_",
            "dof_prior_",
            "dof_posterior_",
            "scale_prior_",
            "scale_posterior_",
        ):
            self._check_finite(name, getattr(self, name))
        # A NaN beta_posterior_ is refused whatever params holds. With "m"
        # in params the first M-step replaces it, and +inf gives a finite
        # fit; without "m" the fit keeps it, and an infinite value makes
        # every lower bound NaN.
        self._check_not_nan("beta_posterior_", self.beta_posterior_)
        if "m" not in self.params:
            self._check_finite("beta_posterior_", self.beta_posterior_)
        # After the finiteness tests, so that a value refused for both
        # keeps the message of the first. A "full" or "tied" scale_prior_
        # is tested below as a matrix, the others by the sign of each
        # entry. A negative scale_posterior_ stays accepted: a fit that
        # keeps its means can reach one.
        for name in ("beta_prior_", "dof_prior_", "dof_posterior_"):
            self._check_nonnegative(name, getattr(self, name))
        if self.covariance_type in ("diag", "spherical"):
            self._check_nonnegative("scale_prior_", self.scale_prior_)
        # The first E-step factors a matrix scaled by 1 / beta_posterior_,
        # singular at zero; -inf is refused whatever params holds.
        if np.any(self.beta_posterior_ <= 0):
            raise ValueError(
                "beta_posterior_ must be above 0, got a minimum of "
                f"{np.min(self.beta_posterior_):.4g}"
            )
        # A "full" or "tied" scale_prior_ is a Wishart scale: symmetric and
        # positive semi-definite. The lower bound reads it at every
        # iteration, whatever params holds: one that is not gives NaN lower
        # bounds or covariances no prediction can factor. The verdict takes
        # no LAPACK result, which can differ between platforms at the edges.
        covariance_type = self.covariance_type
        if covariance_type in ("full", "tied"):
            scale_prior = np.asarray(self.scale_prior_)
            _check_prior_symmetric(
                "scale_prior_",
                scale_prior,
                scale_prior.shape,
                covariance_type,
            )
            if covariance_type == "tied":
                if not _semidefinite(scale_prior):
                    raise ValueError(
                        "scale_prior_ must be positive semi-definite with "
                        'covariance_type="tied"'
                    )
            else:
                for c, matrix in enumerate(scale_prior):
                    if not _semidefinite(matrix):
                        raise ValueError(
                            f"scale_prior_ of state {c} must be positive "
                            'semi-definite with covariance_type="full"'
                        )

    def _check_for_prediction(self):
        super()._check_for_prediction()
        # fit reads covars_ only after setting it. An infinite mean or
        # variance is refused, as GaussianHMM refuses them; after the NaN
        # test, so that a model refused for both keeps that message.
        covars = getattr(self, "_covars_", None)
        if covars is not None:
            self._check_not_nan("covars_", covars)
        self._check_finite("means_posterior_", self.means_posterior_)
        if covars is not None:
            self._check_finite("covars_", covars)

    def _takes_blocks(self, X):
        # A scale matrix whose inverse has a negative determinant warns at
        # every call of the likelihood (_utils.logdet), and a singular one
        # raises there: such a model is computed one sequence at a time.
        # W_k is the likelihood's; this test reports nothing.
        if not super()._takes_blocks(X):
            return False
        scale_posterior_ = self.scale_posterior_
        if self.covariance_type in ("diag", "spherical"):
            scale_posterior_ = fill_covars(
                self.scale_posterior_,
                self.covariance_type,
                self.n_components,
                self._get_n_features(),
            )
        try:
            with np.errstate(all="ignore"):
                W_k = np.linalg.inv(scale_posterior_)
                sign, _ = np.linalg.slogdet(W_k)
        except np.linalg.LinAlgError:
            return False
        return not (sign < 0).any()

    def _lattice_by_rows(self, X):
        # The likelihood's einsum runs over all the rows of a call.
        return False

    def _compute_subnorm_log_likelihood(self, X):
        # Refer to the Gruhl/Sick paper for the notation
        # In general, things are neater if we pretend the covariance is
        # full / tied.  Or, we could treat each case separately, and reduce
        # the number of operations. That's left for the future :-)
        nf = self._get_n_features()

        term1 = special.digamma(
            0.5 * (self.dof_posterior_ - np.arange(0, nf)[:, None])
        ).sum(axis=0)

        scale_posterior_ = self.scale_posterior_
        if self.covariance_type in ("diag", "spherical"):
            scale_posterior_ = fill_covars(
                self.scale_posterior_,
                self.covariance_type,
                self.n_components,
                nf,
            )
        W_k = np.linalg.inv(scale_posterior_)
        term1 += nf * np.log(2) + _utils.logdet(W_k)
        term1 /= 2.0

        # The constant n_features * log(2 * pi) / 2, which the literature
        # usually leaves out, is left out here: term2 is 0.
        term2 = 0
        term3 = nf / self.beta_posterior_

        # dof_posterior_ times the quadratic form of X - means with W_k.
        delta = X - self.means_posterior_[:, None]
        # c is the HMM Component
        # i is the length of the sequence X
        # j, k are the n_features
        # output shape is length * number of components
        if self.covariance_type in ("full", "diag", "spherical"):
            dots = np.einsum(
                "cij,cjk,cik,c->ic", delta, W_k, delta, self.dof_posterior_
            )
        elif self.covariance_type == "tied":
            dots = np.einsum(
                "cij,jk,cik,->ic", delta, W_k, delta, self.dof_posterior_
            )
        else:
            raise ValueError(
                "covariance_type must be one of "
                + "'spherical', 'tied', 'diag', 'full'"
            )
        last_term = 0.5 * (dots + term3)
        return term1 - term2 - last_term

    def _do_mstep(self, stats):
        """
        Perform the M-step of VB-EM algorithm.

        Parameters
        ----------
        stats : dict
            Sufficient statistics updated from all available samples.
        """
        super()._do_mstep(stats)

        if "m" in self.params:
            self.beta_posterior_ = self.beta_prior_ + stats["post"]
            self.means_posterior_ = np.einsum(
                "i,ij->ij", self.beta_prior_, self.means_prior_
            )
            self.means_posterior_ += stats["obs"]
            self.means_posterior_ /= self.beta_posterior_[:, None]

        if "c" in self.params:
            if self.covariance_type == "full":
                # Update DOF
                self.dof_posterior_ = self.dof_prior_ + stats["post"]
                # Update scale
                self.scale_posterior_ = (
                    self.scale_prior_
                    + stats["obs*obs.T"]
                    + np.einsum(
                        "c,ci,cj->cij",
                        self.beta_prior_,
                        self.means_prior_,
                        self.means_prior_,
                    )
                    - np.einsum(
                        "c,ci,cj->cij",
                        self.beta_posterior_,
                        self.means_posterior_,
                        self.means_posterior_,
                    )
                )
                self._covars_ = _scale_over_dof(
                    self.scale_posterior_,
                    self.dof_posterior_,
                    self.covariance_type,
                )
                if "m" not in self.params:
                    self._replace_unusable_scales(stats)
            elif self.covariance_type == "tied":
                # Update DOF
                self.dof_posterior_ = self.dof_prior_ + stats["post"].sum()
                # Update scale
                self.scale_posterior_ = (
                    self.scale_prior_
                    + stats["obs*obs.T"].sum(axis=0)
                    + np.einsum(
                        "c,ci,cj->ij",
                        self.beta_prior_,
                        self.means_prior_,
                        self.means_prior_,
                    )
                    - np.einsum(
                        "c,ci,cj->ij",
                        self.beta_posterior_,
                        self.means_posterior_,
                        self.means_posterior_,
                    )
                )
                self._covars_ = _scale_over_dof(
                    self.scale_posterior_,
                    self.dof_posterior_,
                    self.covariance_type,
                )
            elif self.covariance_type == "diag":
                # Update DOF
                self.dof_posterior_ = self.dof_prior_ + stats["post"]
                # Update scale
                self.scale_posterior_ = (
                    self.scale_prior_
                    + stats["obs**2"]
                    + np.einsum(
                        "c,ci,ci->ci",
                        self.beta_prior_,
                        self.means_prior_,
                        self.means_prior_,
                    )
                    - np.einsum(
                        "c,ci,ci->ci",
                        self.beta_posterior_,
                        self.means_posterior_,
                        self.means_posterior_,
                    )
                )
                self._covars_ = _scale_over_dof(
                    self.scale_posterior_,
                    self.dof_posterior_,
                    self.covariance_type,
                )
                if "m" not in self.params:
                    self._replace_unusable_scales(stats)
            elif self.covariance_type == "spherical":
                # Update DOF
                self.dof_posterior_ = self.dof_prior_ + stats["post"]
                # Update scale
                term2 = (
                    stats["obs**2"]
                    + np.einsum(
                        "c,ci,ci->ci",
                        self.beta_prior_,
                        self.means_prior_,
                        self.means_prior_,
                    )
                    - np.einsum(
                        "c,ci,ci->ci",
                        self.beta_posterior_,
                        self.means_posterior_,
                        self.means_posterior_,
                    )
                )
                self.scale_posterior_ = self.scale_prior_ + term2.mean(axis=1)
                self.scale_posterior_ = self.scale_posterior_
                self._covars_ = _scale_over_dof(
                    self.scale_posterior_,
                    self.dof_posterior_,
                    self.covariance_type,
                )
                if "m" not in self.params:
                    self._replace_unusable_scales(stats)

    def _replace_unusable_scales(self, stats):
        """
        Redo the scales of an M-step run with kept means if one is unusable.

        When a state has a scale that cannot be used, the scales and the
        covariances the M-step stored from them are replaced, for every
        state, by the update for kept means.

        ``full``: a scale matrix that neither a prediction nor the next
        E-step can use (``_unusable_full_scales``) is replaced by
        ``_full_scales_about_means``. ``diag`` and ``spherical``: a scale
        the next E-step cannot use (``_unusable_diagonal_scales``) is
        replaced by ``_diagonal_scales_about_means``.

        The M-step's expression subtracts ``beta_posterior_`` times each
        kept mean's outer product, or square, from terms it no longer
        matches, so a ``full`` matrix can have a negative eigenvalue and a
        ``diag`` or ``spherical`` entry can be zero or negative. The
        M-step's own lines, the division that stores the covariances
        included, have run to the end and reported what they always did;
        nothing here reports, whatever numpy's error state. An M-step with
        no such state keeps its scales and covariances, byte for byte.
        """
        with np.errstate(all="ignore"):
            if self.covariance_type == "full":
                unusable = _unusable_full_scales(
                    self.scale_posterior_, self.dof_posterior_
                )
            else:
                diagonals = np.asarray(self.scale_posterior_)
                if self.covariance_type == "spherical":
                    # One scale per state, at every feature.
                    diagonals = np.broadcast_to(
                        diagonals[:, None], stats["obs"].shape
                    )
                unusable = _unusable_diagonal_scales(diagonals)
            if not unusable.any():
                return
            if self.covariance_type == "full":
                self.scale_posterior_ = _full_scales_about_means(
                    self.scale_prior_,
                    self.beta_prior_,
                    self.means_prior_,
                    self.means_posterior_,
                    stats,
                )
            else:
                self.scale_posterior_ = _diagonal_scales_about_means(
                    self.scale_prior_,
                    self.beta_prior_,
                    self.means_prior_,
                    self.means_posterior_,
                    stats,
                    self.covariance_type,
                )
            self._covars_ = _scale_over_dof(
                self.scale_posterior_,
                self.dof_posterior_,
                self.covariance_type,
            )

    def _set_missing_estimates(self, mstep_runs):
        super()._set_missing_estimates(mstep_runs)
        # Tested on _covars_: reading covars_ can raise for spherical.
        if self._is_missing("c", "_covars_", mstep_runs):
            self._covars_ = _scale_over_dof(
                self.scale_posterior_,
                self.dof_posterior_,
                self.covariance_type,
            )

    def _compute_lower_bound(self, curr_logprob):

        # First, get the contribution from the state transitions
        # and initial probabilities
        lower_bound = super()._compute_lower_bound(curr_logprob)
        nf = self._get_n_features()

        # The compute the contributions of the emissions
        emissions_lower_bound = 0

        # For ease of implementation, pretend everything is shaped like
        # full covariance.
        scale_posterior_ = self.scale_posterior_
        scale_prior_ = self.scale_prior_
        if self.covariance_type != "full":
            scale_posterior_ = fill_covars(
                self.scale_posterior_,
                self.covariance_type,
                self.n_components,
                nf,
            )
            scale_prior_ = fill_covars(
                self.scale_prior_, self.covariance_type, self.n_components, nf
            )

        W_k = np.linalg.inv(scale_posterior_)

        if self.covariance_type != "tied":
            dof = self.dof_posterior_
        else:
            dof = np.repeat(self.dof_posterior_, self.n_components)

        for i in range(self.n_components):
            precision = W_k[i] * dof[i]
            # KL for the normal distributions
            term1 = np.linalg.inv(self.beta_posterior_[i] * precision)
            term2 = np.linalg.inv(self.beta_prior_[i] * precision)
            kln = _kl.kl_multivariate_normal_distribution(
                self.means_posterior_[i],
                term1,
                self.means_prior_[i],
                term2,
            )
            emissions_lower_bound -= kln
            # KL for the wishart distributions
            klw = 0.0
            if self.covariance_type in ("full", "diag", "spherical"):
                klw = _kl.kl_wishart_distribution(
                    self.dof_posterior_[i],
                    scale_posterior_[i],
                    self.dof_prior_[i],
                    scale_prior_[i],
                )
            elif self.covariance_type == "tied":
                # Just compute it for the first component
                if i == 0:
                    klw = _kl.kl_wishart_distribution(
                        self.dof_posterior_,
                        self.scale_posterior_,
                        self.dof_prior_,
                        self.scale_prior_,
                    )
                else:
                    klw = 0

            emissions_lower_bound -= klw
        return lower_bound + emissions_lower_bound

    def _needs_sufficient_statistics_for_mean(self):
        return "m" in self.params or "c" in self.params

    def _needs_sufficient_statistics_for_covars(self):
        return "c" in self.params
