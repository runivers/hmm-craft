"""The :mod:`hmmcraft.hmm` module implements hidden Markov models."""

import logging
import numbers

import numpy as np
from scipy import linalg
from sklearn import cluster
from sklearn.utils import check_random_state
from threadpoolctl import threadpool_limits

from . import _emissions, _utils
from .base import BaseHMM, _block_estep, _ConvertedAttribute
from .stats import _covar_factors, _matrices_of
from .utils import normalize

__all__ = [
    "GMMHMM",
    "CategoricalHMM",
    "GaussianHMM",
    "MultinomialHMM",
    "PoissonHMM",
]


_log = logging.getLogger(__name__)
COVARIANCE_TYPES = frozenset(("spherical", "diag", "full", "tied"))


def _covars_floor_value(covars_floor):
    """
    Return ``covars_floor`` as a float, or None; raise ValueError if invalid.

    It is invalid when it is neither None nor a finite real number above 0 (a
    boolean is not one).
    """
    if covars_floor is None:
        return None
    message = (
        "covars_floor must be None or a finite number above 0, "
        f"got {covars_floor!r}"
    )
    if not isinstance(covars_floor, numbers.Real) or isinstance(
        covars_floor, (bool, np.bool_)
    ):
        # ValueError for every invalid value, as the parameter documents.
        raise ValueError(message)  # noqa: TRY004
    try:
        value = float(covars_floor)
    except (TypeError, OverflowError) as exc:
        raise ValueError(message) from exc
    if not (np.isfinite(value) and value > 0):
        raise ValueError(message)
    return value


def _check_prior_number(name, value, max_ndim, covariance_type=None):
    """
    Raise ValueError unless the prior *value* is a number.

    A number is one element, in at most *max_ndim* dimensions, the most the
    M-step line it enters keeps valid.
    """
    if np.size(value) == 1 and np.ndim(value) <= max_ndim:
        return
    where = (
        f' with covariance_type="{covariance_type}"' if covariance_type else ""
    )
    raise ValueError(
        f"{name} must be a number{where}, actual shape: {np.shape(value)}"
    )


def _prior_numbers(name, value):
    """
    Return the prior *value* as an array of numbers; raise ValueError if not.

    A boolean, integer or float array is returned as given, uncast; an object
    array of numbers as floats. ``None``, a string, bytes, a complex number,
    a ragged sequence, or any element float conversion refuses, is not a
    number. The array is for the checks: the caller keeps *value*.
    """
    message = f"{name} must be a number or an array of numbers, got {value!r}"
    if value is None:
        raise ValueError(message)
    try:
        array = np.asarray(value)
    except (TypeError, ValueError, OverflowError) as exc:
        # A ragged sequence, or an element NumPy cannot take.
        raise ValueError(message) from exc
    if array.dtype.kind in "biuf":
        # Uncast: a longdouble taken to float64 could overflow.
        return array
    if array.dtype.kind != "O":
        raise ValueError(message)
    # Float conversion reads None as NaN, "2" or b"2" as 2.0 and a date as
    # a count, and drops the imaginary part of a complex number with only a
    # warning: each element, scalar or array, must itself be a number.
    for element in array.flat:
        if element is None or np.asarray(element).dtype.kind not in "biufO":
            raise ValueError(message)
    try:
        return array.astype(float)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(message) from exc


def _per_state_column(value, n_components):
    """
    Return the prior *value* as a column when it has one entry per state.

    That is when it is one-dimensional with *n_components* entries; any other
    value is returned as given.
    """
    if np.shape(value) == (n_components,):
        return np.asarray(value)[:, None]
    return value


def _check_prior_symmetric(name, value, shape, covariance_type):
    """
    Raise ValueError unless *value* is symmetric in its last two axes.

    *value* is broadcast to *shape*, and symmetry is tested as np.allclose
    tests it, the test the ``covars_`` setter applies.
    """
    b = np.broadcast_to(value, shape)
    # np.allclose's subtraction can overflow: the test adds no
    # floating-point report, and a NaN is left to the fit.
    with np.errstate(all="ignore"):
        if np.allclose(b, b.swapaxes(-1, -2), equal_nan=True):
            return
    raise ValueError(
        f'{name} must be symmetric with covariance_type="{covariance_type}"'
    )


def _covars_pass_on_stack(covars):  # shape and finiteness already tested
    """
    Return True when every matrix of *covars* is clearly positive definite.

    True when every covariance matrix in the native float64 stack *covars* is
    symmetric and clearly positive definite; False leaves the decision to the
    tests made one matrix at a time.
    """
    if (
        type(covars) is not np.ndarray
        or covars.dtype != np.float64
        # numpy's linalg reads the scalar type: where long double is
        # double (Windows, macOS arm64) np.longdouble equals float64 and
        # linalg refuses it, so the matrix-by-matrix tests decide it.
        or covars.dtype.char != "d"
        or covars.size == 0
    ):
        return False
    try:
        a = np.abs(covars)
        # Comparisons set no floating-point flag; inside these bounds
        # neither does the arithmetic below.
        if not ((a == 0) | ((a >= 2.0**-1000) & (a <= 2.0**1022))).all():
            return False
        ct = covars.swapaxes(-1, -2)
        # np.allclose(covar, covar.T)'s comparison, with its defaults.
        if not (
            np.abs(covars - ct) <= 1e-08 + 1e-05 * a.swapaxes(-1, -2)
        ).all():
            return False
        w = np.linalg.eigvalsh(covars)  # ascending
    except (np.linalg.LinAlgError, MemoryError):
        return False
    # numpy's and scipy's eigvalsh can disagree on the sign of an eigenvalue
    # near zero, so the stack decides only matrices well clear of it.
    c = 1024 * covars.shape[-1] * np.finfo(np.float64).eps
    lo = w[..., 0]
    return bool(
        (lo > np.finfo(np.float64).tiny / c).all()
        and (lo > c * w[..., -1]).all()
    )


def _floor_covars(covars, covariance_type, min_covar):
    """
    Apply the ``min_covar`` floor to covariances in their compact layout.

    For "spherical" and "diag" every variance is clipped at ``min_covar``.
    For "full" and "tied" every eigenvalue below ``min_covar`` is raised to
    it; a matrix whose eigenvalues are all above the floor is returned
    unchanged.  In both cases the result is the maximiser of the M-step
    objective over covariances whose eigenvalues are at least ``min_covar``.
    """
    if min_covar <= 0:
        return covars
    if covariance_type in ("spherical", "diag"):
        return np.maximum(covars, min_covar)

    def floor_matrix(cv):
        eigvals, eigvecs = linalg.eigh(_utils.as_lapack_dtype(cv))
        if eigvals.min() >= min_covar:
            return cv
        return (eigvecs * np.maximum(eigvals, min_covar)) @ eigvecs.T

    if covariance_type == "tied":
        return floor_matrix(covars)
    return np.array([floor_matrix(cv) for cv in covars])


@_block_estep
class CategoricalHMM(_emissions.BaseCategoricalHMM, BaseHMM):
    """
    Hidden Markov Model with categorical (discrete) emissions.

    Attributes
    ----------
    n_features : int
        Number of possible symbols emitted by the model (in the samples).

    monitor_ : ConvergenceMonitor
        Monitor object used to check the convergence of EM.

    startprob_ : array, shape (n_components, )
        Initial state occupation distribution.

    transmat_ : array, shape (n_components, n_components)
        Matrix of transition probabilities between states.

    state_occupancy_ : array, shape (n_components, )
        Expected number of samples in each state: the posteriors of the last
        E-step of :meth:`fit`, summed over all samples.

    stop_reason_ : str
        Why the iterations of the last :meth:`fit` ended: ``"tol"``,
        ``"decrease"``, ``"n_iter"`` or ``"monitor"``, as :meth:`fit`
        describes; ``monitor_.iter`` is the number run.

    emissionprob_ : array, shape (n_components, n_features)
        Probability of emitting a given symbol when in each state.

    Examples
    --------
    >>> from hmmcraft.hmm import CategoricalHMM
    >>> CategoricalHMM(n_components=2)
    CategoricalHMM(n_components=2)
    """

    def __init__(
        self,
        n_components=1,
        startprob_prior=1.0,
        transmat_prior=1.0,
        *,
        emissionprob_prior=1.0,
        n_features=None,
        algorithm="viterbi",
        random_state=None,
        n_iter=10,
        tol=1e-2,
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

        transmat_prior : array, shape (n_components, n_components), optional
            Parameters of the Dirichlet prior distribution for each row
            of the transition probabilities :attr:`transmat_`.

        emissionprob_prior : array, shape (n_components, n_features), optional
            Parameters of the Dirichlet prior distribution for
            :attr:`emissionprob_`.

        n_features: int, optional
            The number of categorical symbols in the HMM. If not set, taken
            from ``emissionprob_`` when it is kept (``"e"`` not in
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
        BaseHMM.__init__(
            self,
            n_components,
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

    emissionprob_ = _ConvertedAttribute(np.atleast_2d)
    _mstep_values = (*BaseHMM._mstep_values, ("e", "emissionprob_"))

    def _init(self, X, lengths=None):
        super()._init(X, lengths)

        # The emission draw takes a generator of its own, as the start and
        # transition draw does: with an int seed each starts from the seed,
        # None and a RandomState instance give the same generator to both.
        # random_state itself stays as passed.
        random_state = check_random_state(self.random_state)

        if self._needs_init("e", "emissionprob_"):
            n_features = self.n_features
            assert n_features is not None  # set by super()._init
            self.emissionprob_ = random_state.rand(
                self.n_components, n_features
            )
            normalize(self.emissionprob_, axis=1)

    def _check(self):
        super()._check()

        n_features = self._get_n_features()
        if self.emissionprob_.shape != (self.n_components, n_features):
            raise ValueError(
                f"emissionprob_ must have shape"
                f"({self.n_components}, {n_features})"
            )
        self._check_sum_1("emissionprob_")

    def _do_mstep(self, stats):
        super()._do_mstep(stats)
        if "e" in self.params:
            before = self.emissionprob_
            self.emissionprob_ = np.maximum(
                self.emissionprob_prior - 1 + stats["obs"], 0
            )
            self._normalize_rows(
                "emissionprob_", self.emissionprob_, before, stats["obs"]
            )


@_block_estep
class GaussianHMM(_emissions.BaseGaussianHMM, BaseHMM):
    """
    Hidden Markov Model with Gaussian emissions.

    Attributes
    ----------
    n_features : int
        Dimensionality of the Gaussian emissions.

    monitor_ : ConvergenceMonitor
        Monitor object used to check the convergence of EM.

    startprob_ : array, shape (n_components, )
        Initial state occupation distribution.

    transmat_ : array, shape (n_components, n_components)
        Matrix of transition probabilities between states.

    state_occupancy_ : array, shape (n_components, )
        Expected number of samples in each state: the posteriors of the last
        E-step of :meth:`fit`, summed over all samples.

    stop_reason_ : str
        Why the iterations of the last :meth:`fit` ended: ``"tol"``,
        ``"decrease"``, ``"n_iter"`` or ``"monitor"``, as :meth:`fit`
        describes; ``monitor_.iter`` is the number run.

    n_covars_regularized_ : int
        How many times the last :meth:`fit` could factor (Cholesky) a
        covariance matrix only with ``1e-7`` added to its diagonal, each
        matrix counted once per E-step; 0 for ``"spherical"`` and
        ``"diag"``. See :meth:`fit`.

    means_ : array, shape (n_components, n_features)
        Mean parameters for each state.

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

    Examples
    --------
    >>> from hmmcraft.hmm import GaussianHMM
    >>> GaussianHMM(n_components=2)
    GaussianHMM(n_components=2)
    """

    def __init__(
        self,
        n_components=1,
        covariance_type="diag",
        min_covar=1e-3,
        startprob_prior=1.0,
        transmat_prior=1.0,
        means_prior=0,
        means_weight=0,
        covars_prior=1e-2,
        covars_weight=1,
        algorithm="viterbi",
        random_state=None,
        n_iter=10,
        tol=1e-2,
        verbose=False,
        params="stmc",
        init_params="stmc",
        implementation="log",
        covars_floor=None,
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
            * "diag" --- each state uses a diagonal covariance matrix
              (default).
            * "full" --- each state uses a full (i.e. unrestricted)
              covariance matrix.
            * "tied" --- all states use **the same** full covariance matrix.

        min_covar : float, optional
            Added to the diagonal of the covariance of the data that starts
            the fit. It is not a floor during the fit: see ``covars_floor``.
            Defaults to 1e-3.

        startprob_prior : array, shape (n_components, ), optional
            Parameters of the Dirichlet prior distribution for
            :attr:`startprob_`.

        transmat_prior : array, shape (n_components, n_components), optional
            Parameters of the Dirichlet prior distribution for each row
            of the transition probabilities :attr:`transmat_`.

        means_prior : float or array, optional
            Mean of the Normal prior distribution for :attr:`means_`.  A
            number, or an array that broadcasts to
            ``(n_components, n_features)``: shape ``(n_features, )`` gives
            one value per feature for all states, a column of shape
            ``(n_components, 1)`` one value per state.  An array of shape
            ``(n_components, )`` is matched to the features, not to the
            states: it is accepted only when ``n_components`` is 1 or
            equals ``n_features`` (the test :meth:`fit` makes is described
            below).  Defaults to 0.

        means_weight : float or array, optional
            Weight of ``means_prior``: the prior mean counts as this many
            observations of each state.  With "spherical" or "diag", a number
            or an array of a shape ``means_prior`` accepts; with "full" or
            "tied", a number only.  The default, 0, puts no prior on the
            means: a state that gets no posterior mass in an iteration of
            :meth:`fit` that updates the means then keeps its mean and, when
            the covariances are updated too, its own covariance.

        covars_prior : float or array, optional
            Parameters of the prior distribution for the covariance matrix
            :attr:`covars_`, with ``covars_weight``.  It is added to the
            posterior-weighted scatter of the observations around each
            state's mean (for "tied", summed over the states) before the
            division by the posterior mass.

            * "spherical", "diag": a number, or an array of a shape
              ``means_prior`` accepts.  For "spherical" the variances this
              gives per feature are averaged.
            * "full": a number, or a symmetric array of shape
              ``(n_features, n_features)`` or
              ``(n_components, n_features, n_features)``.
            * "tied": a number, or a symmetric array of shape
              ``(n_features, n_features)``.

            With "full" or "tied", a number is added to every entry of the
            matrix, not only to its diagonal.  Defaults to 1e-2.

            If :attr:`covariance_type` is "spherical" or "diag" the prior is
            the inverse gamma distribution, otherwise --- the inverse Wishart
            distribution.

        covars_weight : float, optional
            A number, or an array of one element, in at most two dimensions
            (three with "full" or "tied"), which fits as its number.
            ``covars_weight - 1`` ("spherical", "diag") or
            ``covars_weight - n_features`` ("full", "tied") is added to the
            posterior mass the covariance update divides by, when it is
            positive, so the default, 1, has no effect.

            :meth:`fit` tests the priors ``params`` lets the M-step read
            (``means_prior`` and ``means_weight`` with "m" or "c", the
            others with "c") and raises ValueError for one that is not a
            number or an array of numbers, such as ``None``, a string or a
            complex number, for one that does not broadcast, as
            ``np.broadcast_to`` does and without an added axis, to
            ``(n_components, n_features)``, or for a "full"
            ``covars_prior`` to ``(n_components, n_features, n_features)``
            and a "tied" one to ``(n_features, n_features)`` or
            ``(1, n_features, n_features)``; a "full" or "tied"
            ``covars_prior`` must also be symmetric as ``np.allclose``
            tests it.  ``covars_weight``, and ``means_weight`` with "full"
            or "tied" and "c" in ``params``, must have one element, in at
            most two dimensions (three for a "full" or "tied"
            ``covars_weight``).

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

        covars_floor : float or None, optional
            If a positive number, the covariances are floored after every
            M-step that updates them: variances ("spherical", "diag") and
            eigenvalues ("full", "tied") below it are raised to it. A state
            that explains a few repeated values would otherwise shrink its
            variance towards zero. The default, None, applies no floor,
            and this changes a fit only if a floor binds. It is independent
            of ``min_covar``. Any other value (not a finite number above 0,
            or a boolean) raises ValueError when the model is checked.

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
            starts :attr:`means_` (with "m" in ``init_params``, or when
            :attr:`means_` is not set), such as ``n_init``, ``max_iter`` or
            ``tol``. ``n_init`` is 10 unless the dict gives it; ``n_clusters``
            is ``n_components``, and ``random_state`` is the model's. The
            default, None, and an empty dict give ``n_init=10`` and
            scikit-learn's defaults for the rest. :meth:`fit` raises ValueError
            for a value that is neither None nor a dict and for a dict with
            ``n_clusters`` or ``random_state``; scikit-learn raises for a key
            or a value it does not accept. The dict is passed on as given and
            is not modified. With ``copy_x=False`` scikit-learn centres ``X``
            in place and restores it, which can change the caller's array in
            the last bits; the fit then reads that array.
        """
        super().__init__(
            n_components,
            startprob_prior=startprob_prior,
            transmat_prior=transmat_prior,
            algorithm=algorithm,
            random_state=random_state,
            n_iter=n_iter,
            tol=tol,
            params=params,
            verbose=verbose,
            init_params=init_params,
            implementation=implementation,
            n_threads=n_threads,
        )
        self.covariance_type = covariance_type
        self.min_covar = min_covar
        self.means_prior = means_prior
        self.means_weight = means_weight
        self.covars_prior = covars_prior
        self.covars_weight = covars_weight
        self.covars_floor = covars_floor
        self.kmeans_params = kmeans_params

    means_ = _ConvertedAttribute(np.asarray)
    _counts_regularized = True
    _mstep_values = (
        *BaseHMM._mstep_values,
        ("m", "means_"),
        ("c", "_covars_"),
    )

    def __setstate__(self, state):
        """
        Restore the model from a pickle.

        It defaults ``covars_floor`` and ``kmeans_params``.
        """
        # A model pickled before either existed has no such entry.
        state.setdefault("covars_floor", None)
        state.setdefault("kmeans_params", None)
        super().__setstate__(state)

    def _compute_estep_factors(self):
        # The covariance array and, per state, the factor and
        # log-determinant the full and tied densities compute from it
        # alone; None for the other types and the inputs it is not proven
        # for (stats._covar_factors).
        covars = getattr(self, "_covars_", None)
        factors = _covar_factors(
            getattr(self, "means_", None), covars, self.covariance_type
        )
        return None if factors is None else (covars, factors)

    def _init(self, X, lengths=None):
        # Refused before the start draws anything. getattr: a subclass
        # whose constructor never calls this class's.
        kmeans_options = _utils.kmeans_options(
            getattr(self, "kmeans_params", None)
        )
        super()._init(X, lengths)

        if self._needs_init("m", "means_"):
            kmeans = cluster.KMeans(
                n_clusters=self.n_components,
                random_state=self.random_state,
                **kmeans_options,
            )
            # One thread: scikit-learn's k-means adds per-thread partial
            # sums, so a seeded start would depend on the thread count.
            with threadpool_limits(limits=1):
                kmeans.fit(X)
            self.means_ = kmeans.cluster_centers_
        if self._needs_init("c", "covars_"):
            cv = np.cov(X.T) + self.min_covar * np.eye(X.shape[1])
            if not cv.shape:
                cv = cv.reshape(1, 1)
            self.covars_ = (
                _utils.distribute_covar_matrix_to_match_covariance_type(
                    cv, self.covariance_type, self.n_components
                ).copy()
            )

    def _check(self):
        super()._check()

        # means_ gives the number of features, not a stale n_features, so
        # a model whose means_ and covars_ were both replaced for another
        # number of features keeps working. The hook refuses a means_ of
        # the wrong shape.
        self._n_features_from_emissions()
        self._check_finite("means_", self.means_)

        if self.covariance_type not in COVARIANCE_TYPES:
            raise ValueError(
                f"covariance_type must be one of {COVARIANCE_TYPES}"
            )
        _covars_floor_value(self.covars_floor)
        # Finiteness only, read where the M-step stores it: the setter's
        # positive-definiteness tests are not applied to a fitted value.
        covars = getattr(self, "_covars_", None)
        if covars is not None:
            self._check_finite("covars_", covars)

    def _store_checked(self):
        super()._store_checked()
        # fit leaves the number of features means_ gives.
        self.n_features = self._n_features_from_emissions()
        self._check_priors()

    def _check_priors(self):
        """
        Raise ValueError for a prior not of a form the constructor documents.

        The priors are those the M-step reads under ``params``.
        """
        # The M-step reads the priors at these shapes; numpy broadcasts
        # others to a wrong model or to an error that names nothing. A
        # prior the M-step does not read is not tested; one it reads is
        # tested whatever n_iter is.
        reads_means = "m" in self.params or "c" in self.params
        reads_covars = "c" in self.params
        if not reads_means:
            return
        names = ["means_prior", "means_weight"]
        if reads_covars:
            names += ["covars_prior", "covars_weight"]
        # Numbers first: None, a string or a complex number would otherwise
        # meet the shape and symmetry tests or the M-step and fail naming
        # nothing. The tests below read the value passed, as the M-step does.
        for name in names:
            _prior_numbers(name, getattr(self, name))
        nc, nf = self.n_components, self.n_features
        covariance_type = self.covariance_type
        full_or_tied = covariance_type in ("full", "tied")
        self._check_shape(
            "means_prior", self.means_prior, (nc, nf), broadcast=True
        )
        if full_or_tied and reads_covars:
            # A count multiplying each state's outer product: one element
            # (an array of equal entries is refused as any other), in at
            # most two dimensions, with "m" in params or not.
            _check_prior_number(
                "means_weight", self.means_weight, 2, covariance_type
            )
        else:
            self._check_shape(
                "means_weight", self.means_weight, (nc, nf), broadcast=True
            )
        if not reads_covars:
            return
        if covariance_type == "full":
            shape = (nc, nf, nf)
            self._check_shape(
                "covars_prior", self.covars_prior, shape, broadcast=True
            )
            _check_prior_symmetric(
                "covars_prior", self.covars_prior, shape, covariance_type
            )
        elif covariance_type == "tied":
            # (1, nf, nf) gives the covariance of (nf, nf) with a leading
            # axis that every reader of the model accepts.
            self._check_shape(
                "covars_prior",
                self.covars_prior,
                (nf, nf),
                also=[(1, nf, nf)],
                broadcast=True,
            )
            _check_prior_symmetric(
                "covars_prior", self.covars_prior, (1, nf, nf), covariance_type
            )
        else:
            self._check_shape(
                "covars_prior", self.covars_prior, (nc, nf), broadcast=True
            )
        # The limit on dimensions depends on the covariance type, which the
        # message names.
        _check_prior_number(
            "covars_weight",
            self.covars_weight,
            3 if full_or_tied else 2,
            covariance_type,
        )

    def _get_n_features(self):
        # A means_ of a valid shape gives the number of features: n_features
        # can be left from an earlier fit. Otherwise n_features, so that fit
        # can still replace a means_ of another shape (n_components changed,
        # "m" in init_params); without either, the means_ error stands.
        try:
            return self._n_features_from_emissions()
        except ValueError:
            return super()._get_n_features()

    def _needs_sufficient_statistics_for_mean(self):
        return "m" in self.params

    def _needs_sufficient_statistics_for_covars(self):
        return "c" in self.params

    def _do_mstep(self, stats):
        super()._do_mstep(stats)

        means_prior = self.means_prior
        means_weight = self.means_weight

        # TODO: find a proper reference for estimates for different
        #       covariance models.
        # Based on Huang, Acero, Hon, "Spoken Language Processing",
        # p. 443 - 445
        denom = stats["post"][:, None]
        kept = None
        if "m" in self.params:
            m_n = means_weight * means_prior + stats["obs"]
            m_d = means_weight + denom
            # 0 / 0: no prior weight and no posterior mass. Comparisons set no
            # floating-point flag.
            zero_by_zero = (m_n == 0) & (m_d == 0)
            if zero_by_zero.any():
                # hmmlearn 0.3.3 divided here and the state's mean became
                # NaN. The state keeps its mean; the other entries are the
                # same division.
                kept = zero_by_zero
                means = m_n.copy()
                means[kept] = np.asarray(self.means_)[kept]
                np.divide(m_n, m_d, out=means, where=~kept)
                self.means_ = means
            else:
                self.means_ = m_n / m_d

        if "c" in self.params:
            covars_prior = self.covars_prior
            covars_weight = self.covars_weight
            meandiff = self.means_ - means_prior
            # A state whose mean was kept keeps its covariance: the update
            # would read a mean no sample supports. Read before the lines
            # below replace it; for "spherical", the one variance per state
            # that covars_ reports.
            previous = self._covars_
            if kept is not None and self.covariance_type == "spherical":
                previous = np.asarray(self.covars_)[:, 0, 0]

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
                    # One variance per state, shape (n_components,), as
                    # documented for ``covars_``.
                    self._covars_ = self._covars_.mean(1)
                    if kept is not None:
                        np.copyto(
                            self._covars_, previous, where=kept.any(axis=1)
                        )
                elif kept is not None:
                    np.copyto(self._covars_, previous, where=kept)
            elif self.covariance_type in ("tied", "full"):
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
                elif kept is None:
                    self._covars_ = (covars_prior + c_n) / (
                        cvweight + stats["post"][:, None, None]
                    )
                else:
                    # The kept states' division is not performed: with the
                    # kept mean it would divide covars_prior by zero.
                    c_n = covars_prior + c_n
                    c_d = cvweight + stats["post"][:, None, None]
                    covars = np.array(previous, dtype=np.result_type(c_n, c_d))
                    np.divide(
                        c_n,
                        c_d,
                        out=covars,
                        where=~kept.any(axis=1)[:, None, None],
                    )
                    self._covars_ = covars

            # A state that captures exactly repeated values would otherwise
            # shrink its variance towards zero.
            floor = _covars_floor_value(self.covars_floor)
            if floor is not None:
                self._covars_ = _floor_covars(
                    self._covars_, self.covariance_type, floor
                )


@_block_estep
class GMMHMM(_emissions.BaseGMMHMM):
    """
    Hidden Markov Model with Gaussian mixture emissions.

    Attributes
    ----------
    monitor_ : ConvergenceMonitor
        Monitor object used to check the convergence of EM.

    startprob_ : array, shape (n_components, )
        Initial state occupation distribution.

    transmat_ : array, shape (n_components, n_components)
        Matrix of transition probabilities between states.

    state_occupancy_ : array, shape (n_components, )
        Expected number of samples in each state: the posteriors of the last
        E-step of :meth:`fit`, summed over all samples.

    stop_reason_ : str
        Why the iterations of the last :meth:`fit` ended: ``"tol"``,
        ``"decrease"``, ``"n_iter"`` or ``"monitor"``, as :meth:`fit`
        describes; ``monitor_.iter`` is the number run.

    n_covars_regularized_ : int
        How many times the last :meth:`fit` could factor (Cholesky) a
        covariance matrix only with ``1e-7`` added to its diagonal, each
        matrix (one per state and component for ``"full"``, one per state
        for ``"tied"``) counted once per E-step; 0 for ``"spherical"`` and
        ``"diag"``. See :meth:`fit`.

    weights_ : array, shape (n_components, n_mix)
        Mixture weights for each state.

    means_ : array, shape (n_components, n_mix, n_features)
        Mean parameters for each mixture component in each state.

    covars_ : array
        Covariance parameters for each mixture components in each state.

        The shape depends on :attr:`covariance_type`:

        * (n_components, n_mix)                          if "spherical",
        * (n_components, n_mix, n_features)              if "diag",
        * (n_components, n_mix, n_features, n_features)  if "full"
        * (n_components, n_features, n_features)         if "tied".
    """

    def __init__(
        self,
        n_components=1,
        n_mix=1,
        min_covar=1e-3,
        startprob_prior=1.0,
        transmat_prior=1.0,
        weights_prior=1.0,
        means_prior=0.0,
        means_weight=0.0,
        covars_prior=None,
        covars_weight=None,
        algorithm="viterbi",
        covariance_type="diag",
        random_state=None,
        n_iter=10,
        tol=1e-2,
        verbose=False,
        params="stmcw",
        init_params="stmcw",
        implementation="log",
        n_threads=1,
        kmeans_params=None,
    ):
        """
        Initialize the model.

        Parameters
        ----------
        n_components : int
            Number of states in the model.

        n_mix : int
            Number of states in the GMM.

        covariance_type : {"spherical", "diag", "full", "tied"}, optional
            The type of covariance parameters to use:

            * "spherical" --- each state uses a single variance value that
              applies to all features.
            * "diag" --- each state uses a diagonal covariance matrix
              (default).
            * "full" --- each state uses a full (i.e. unrestricted)
              covariance matrix.
            * "tied" --- all mixture components of each state use **the same**
              full covariance matrix (note that this is not the same as for
              `GaussianHMM`).

        min_covar : float, optional
            Floor on the diagonal of the covariance matrix to prevent
            overfitting. Defaults to 1e-3.

        startprob_prior : array, shape (n_components, ), optional
            Parameters of the Dirichlet prior distribution for
            :attr:`startprob_`.

        transmat_prior : array, shape (n_components, n_components), optional
            Parameters of the Dirichlet prior distribution for each row
            of the transition probabilities :attr:`transmat_`.

        weights_prior : float or array, optional
            Parameters of the Dirichlet prior distribution for
            :attr:`weights_`.  A number, or an array that broadcasts to
            ``(n_components, n_mix)``: shape ``(n_mix, )`` gives one value
            per mixture component for all states, a column of shape
            ``(n_components, 1)`` one value per state.  An array of shape
            ``(n_components, )`` is matched to the mixture components, not
            to the states: it is accepted only when ``n_components`` is 1
            or equals ``n_mix``, and :meth:`fit` raises ValueError
            otherwise.  Its entries are finite and above 0, values below 1
            included: with "w" in ``params``, :meth:`fit` raises ValueError
            naming it for any other value, ``None`` included, whatever
            ``n_iter`` is.  The default, 1, puts no prior on the weights.

        means_prior : float or array, optional
            Mean of the Normal prior distribution for :attr:`means_`.  A
            number, or an array that broadcasts to
            ``(n_components, n_mix, n_features)``: shape ``(n_features, )``
            gives one value per feature, a column of shape ``(n_mix, 1)``
            one value per mixture component, and one of shape
            ``(n_components, 1, 1)`` one value per state.  An array of shape
            ``(n_mix, )`` is matched to the features, not to the mixture
            components: it is accepted only when ``n_mix`` is 1 or equals
            ``n_features``, and :meth:`fit` raises ValueError otherwise.
            Defaults to 0.

        means_weight : float or array, optional
            Weight of ``means_prior``: the prior mean counts as this many
            observations of each mixture component.  A number, or an array
            of a shape ``weights_prior`` accepts.  The default, 0, puts no
            prior on the means.

        covars_prior : float or array, optional
            Parameters of the prior distribution for the covariance matrix
            :attr:`covars_`, with ``covars_weight``.

            If :attr:`covariance_type` is "spherical" or "diag" the prior is
            the inverse gamma distribution, otherwise --- the inverse Wishart
            distribution.  ``covars_prior`` is the shape parameter of the
            inverse gamma distribution and the scale matrix of the inverse
            Wishart distribution.

            * "spherical": a number, or an array of a shape
              ``weights_prior`` accepts.
            * "diag": a number, or an array of a shape ``means_prior``
              accepts.
            * "full": a number, or a symmetric array that broadcasts, as
              ``np.broadcast_to`` does, to
              ``(n_components, n_mix, n_features, n_features)``, such as
              ``(n_features, n_features)``,
              ``(n_mix, n_features, n_features)`` or
              ``(n_components, n_mix, n_features, n_features)``.  The axes
              are matched from the right: an array of three axes is matched
              to the mixture components, not to the states, and one matrix
              per state is ``(n_components, 1, n_features, n_features)``.
            * "tied": a number, or a symmetric array that broadcasts in the
              same way to ``(n_components, n_features, n_features)``, such
              as ``(n_features, n_features)`` or
              ``(n_components, n_features, n_features)``.

            With "full" or "tied", a number is added to every entry of the
            matrix, not only to its diagonal.
            With "full" or "tied" and "c" in ``params``, :meth:`fit`
            raises ValueError for a ``covars_prior`` that, broadcast to
            the shape of :attr:`covars_`, is not symmetric as
            ``np.allclose`` tests it.

            The default, None, gives 0 for "full" and "tied", -1.5 for
            "diag" and ``-(n_mix + 2) / 2`` for "spherical": each
            :meth:`fit` takes the number for the model as it is then, and
            the parameter stays None.

        covars_weight : float or array, optional
            Parameters of the prior distribution for :attr:`covars_`, with
            ``covars_prior``: the scale parameter of the inverse gamma
            distribution, or the degrees of freedom of the inverse Wishart
            distribution.

            * "spherical", "full": a number, or an array of a shape
              ``weights_prior`` accepts.
            * "diag": a number, or an array of a shape ``means_prior``
              accepts.
            * "tied": a number, or an array of shape ``(n_components, )``,
              one value per state.

            The default, None, gives ``-(n_features + 2)`` for "full",
            ``-(n_mix + n_features + 1)`` for "tied" and 0 for "diag" and
            "spherical": each :meth:`fit` takes the number for the model
            as it is then, with the number of features of ``X``, and the
            parameter stays None.

            :meth:`fit` leaves the five priors as passed. At each call it
            broadcasts a copy of each to the shape its M-step reads:
            ``(n_components, n_mix)`` for ``weights_prior`` and
            ``means_weight``, ``(n_components, n_mix, n_features)`` for
            ``means_prior``; for ``covars_prior``,
            ``(n_components, n_mix, n_features, n_features)`` with "full",
            ``(n_components, n_features, n_features)`` with "tied",
            ``(n_components, n_mix, n_features)`` with "diag" and
            ``(n_components, n_mix)`` with "spherical"; for ``covars_weight``,
            ``(n_components, )`` with "tied",
            ``(n_components, n_mix, n_features)`` with "diag" and
            ``(n_components, n_mix)`` otherwise.

            A prior that does not broadcast to its shape, as
            ``np.broadcast_to`` does, makes :meth:`fit` and every prediction
            raise ValueError naming it.  :meth:`fit` also raises ValueError
            naming a prior the M-step reads under ``params`` ("w" for
            ``weights_prior``, "m" or "c" for ``means_prior`` and
            ``means_weight``, "c" for the covariance priors) that is not a
            number or an array of numbers, whatever ``n_iter`` is; ``None``
            is the default of a covariance prior.  A ragged sequence is
            refused as not numbers, whatever ``params`` is.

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
            of 's' for startprob, 't' for transmat, 'm' for means, 'c'
            for covars, and 'w' for GMM mixing weights.  Defaults to all
            parameters.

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
            Keyword arguments for each :class:`sklearn.cluster.KMeans` that
            starts :attr:`means_`, the one over all samples that assigns them
            to the states and the one over each state's samples, such as
            ``n_init``, ``max_iter`` or ``tol``. ``n_init`` is 10 unless the
            dict gives it; ``n_clusters`` is ``n_components`` for the first and
            ``n_mix`` for the others, and ``random_state`` is the model's. The
            default, None, and an empty dict give ``n_init=10`` and
            scikit-learn's defaults for the rest. :meth:`fit` raises ValueError
            for a value that is neither None nor a dict and for a dict with
            ``n_clusters`` or ``random_state``; scikit-learn raises for a key
            or a value it does not accept. The dict is passed on as given and
            is not modified. With ``copy_x=False`` scikit-learn centres ``X``
            in place and restores it, which can change the caller's array in
            the last bits; the fit then reads that array.
        """
        BaseHMM.__init__(
            self,
            n_components,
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
        self.min_covar = min_covar
        self.n_mix = n_mix
        self.weights_prior = weights_prior
        self.means_prior = means_prior
        self.means_weight = means_weight
        self.covars_prior = covars_prior
        self.covars_weight = covars_weight
        self.kmeans_params = kmeans_params

    def __setstate__(self, state):
        """Restore the model from a pickle, defaulting ``kmeans_params``."""
        # A model pickled before kmeans_params existed has no such entry.
        state.setdefault("kmeans_params", None)
        super().__setstate__(state)

    weights_ = _ConvertedAttribute(np.array)
    means_ = _ConvertedAttribute(np.array)
    covars_ = _ConvertedAttribute(np.array)
    _counts_regularized = True
    _mstep_values = (
        *BaseHMM._mstep_values,
        ("w", "weights_"),
        ("m", "means_"),
        ("c", "covars_"),
    )

    def _compute_estep_factors(self):
        # The covariance array and, per state, the factors of its mixture
        # covariances as the full and tied densities compute them (tied:
        # the state's one covariance, factored once); None for the other
        # types, and when any state's are not held (stats._covar_factors):
        # every density call then factors as without them.
        means = getattr(self, "means_", None)
        covars = getattr(self, "covars_", None)
        if not (
            type(means) is np.ndarray
            and type(covars) is np.ndarray
            and means.ndim == 3
            and covars.shape[:1] == means.shape[:1]
        ):
            return None
        covariance_type = self.covariance_type
        held = []
        for state, (state_means, state_covars) in enumerate(
            zip(means, covars, strict=True)
        ):
            with _matrices_of(state):
                factors = _covar_factors(
                    state_means, state_covars, covariance_type
                )
            if factors is None:
                return None
            held.append(factors)
        return covars, held

    def _init(self, X, lengths=None):
        # Refused before the start draws anything. getattr: a subclass
        # whose constructor never calls this class's.
        kmeans_options = _utils.kmeans_options(
            getattr(self, "kmeans_params", None)
        )
        super()._init(X, lengths=None)
        nc = self.n_components
        nf = self.n_features
        nm = self.n_mix

        def compute_cv():
            return np.cov(X.T) + self.min_covar * np.eye(nf)

        # The priors as the M-step reads them, a None covariance prior
        # replaced by its default; the parameters stay as passed.
        self._broadcast_priors = self._priors_for(nf)

        main_kmeans = cluster.KMeans(
            n_clusters=nc, random_state=self.random_state, **kmeans_options
        )
        cv = None  # covariance matrix
        # The means of a state whose cluster has fewer samples than n_mix are
        # drawn from random_state. One generator for the start, so that with
        # an int seed two such states get different means.
        random_state = check_random_state(self.random_state)
        # One thread, as in GaussianHMM._init. One block for all the k-means
        # calls of the start, since each entry into the limit has a cost.
        with threadpool_limits(limits=1):
            labels = main_kmeans.fit_predict(X)
            main_centroid = np.mean(main_kmeans.cluster_centers_, axis=0)
            means = []
            for label in range(nc):
                kmeans = cluster.KMeans(
                    n_clusters=nm,
                    random_state=self.random_state,
                    **kmeans_options,
                )
                X_cluster = X[np.where(labels == label)]
                if X_cluster.shape[0] >= nm:
                    kmeans.fit(X_cluster)
                    means.append(kmeans.cluster_centers_)
                else:
                    if cv is None:
                        cv = compute_cv()
                    m_cluster = random_state.multivariate_normal(
                        main_centroid, cov=cv, size=nm
                    )
                    means.append(m_cluster)

        if self._needs_init("w", "weights_"):
            self.weights_ = np.full((nc, nm), 1 / nm)

        if self._needs_init("m", "means_"):
            self.means_ = np.stack(means)

        if self._needs_init("c", "covars_"):
            if cv is None:
                cv = compute_cv()
            if not cv.shape:
                cv = cv.reshape(1, 1)
            if self.covariance_type == "tied":
                self.covars_ = np.zeros((nc, nf, nf))
                self.covars_[:] = cv
            elif self.covariance_type == "full":
                self.covars_ = np.zeros((nc, nm, nf, nf))
                self.covars_[:] = cv
            elif self.covariance_type == "diag":
                self.covars_ = np.zeros((nc, nm, nf))
                self.covars_[:] = np.diag(cv)
            elif self.covariance_type == "spherical":
                self.covars_ = np.zeros((nc, nm))
                self.covars_[:] = cv.mean()

    def _covar_prior_defaults(self, nf):
        """
        Return ``{name: number}``, the default covariance prior and weight.

        These are the ``covars_prior`` and ``covars_weight`` a model of this
        covariance type takes for *nf* features when they are None; empty for
        an unknown type.
        """
        if self.covariance_type == "full":
            return {"covars_prior": 0.0, "covars_weight": -(1.0 + nf + 1.0)}
        if self.covariance_type == "tied":
            return {
                "covars_prior": 0.0,
                "covars_weight": -(self.n_mix + nf + 1.0),
            }
        if self.covariance_type == "diag":
            return {"covars_prior": -1.5, "covars_weight": 0.0}
        if self.covariance_type == "spherical":
            return {
                "covars_prior": -(self.n_mix + 2.0) / 2.0,
                "covars_weight": 0.0,
            }
        return {}

    # What the start derives from the width of X: the priors broadcast to it
    # (_priors_for). A refused fit puts back those of the last fit, or none.
    _derived_from_X = ("n_features", "_broadcast_priors")

    def _prior_shapes(self, nf):
        """
        Return ``(name, shape)`` for each prior.

        The priors are in the order they are broadcast; the shape is the one
        :meth:`fit` stores it with.
        """
        nc = self.n_components
        nm = self.n_mix
        shapes = [
            ("weights_prior", (nc, nm)),
            ("means_prior", (nc, nm, nf)),
            ("means_weight", (nc, nm)),
        ]
        covars = {
            "full": ((nc, nm, nf, nf), (nc, nm)),
            "tied": ((nc, nf, nf), (nc,)),
            "diag": ((nc, nm, nf), (nc, nm, nf)),
            "spherical": ((nc, nm), (nc, nm)),
        }.get(self.covariance_type)
        if covars is not None:
            shapes += [
                ("covars_prior", covars[0]),
                ("covars_weight", covars[1]),
            ]
        return shapes

    def _priors_for(self, nf):
        """
        Return ``{name: array}``: each prior broadcast, as a copy.

        Each is broadcast to the shape the M-step reads it with for *nf*
        features, a covariance prior that is None replaced by the default of
        the covariance type for the model as it is now. The parameters are
        read, never written.
        """
        self._check_prior_shapes(nf)
        shapes = self._prior_shapes(nf)
        values = {name: getattr(self, name) for name, _ in shapes}
        for name, default in self._covar_prior_defaults(nf).items():
            if values[name] is None:
                values[name] = default
        return {
            name: np.broadcast_to(values[name], shape).copy()
            for name, shape in shapes
        }

    def _check_prior_shapes(self, nf):
        """
        Raise ValueError naming a prior that does not broadcast to its shape.

        The priors and shapes are those of :meth:`_prior_shapes`, in its
        order, for *nf* features; the test is ``np.broadcast_to``'s, which
        :meth:`_priors_for` applies. The parameters are read, never written.
        """
        for name, shape in self._prior_shapes(nf):
            value = getattr(self, name)
            try:
                np.shape(value)
            except ValueError:
                # A ragged sequence has no shape: refused as not numbers,
                # whether the M-step reads it or not, as the broadcast
                # would refuse it.
                _prior_numbers(name, value)
                raise
            self._check_shape(name, value, shape, broadcast=True)

    def _store_checked(self):
        super()._store_checked()
        # The priors the M-step reads under params, tested whatever n_iter
        # is: weights_prior with "w", means_prior and means_weight with "m"
        # or "c", the covariance priors with "c". None is the default of a
        # covariance prior.
        names = []
        if "w" in self.params:
            names.append("weights_prior")
        if "m" in self.params or "c" in self.params:
            names += ["means_prior", "means_weight"]
        if "c" in self.params:
            names += ["covars_prior", "covars_weight"]
        for name in names:
            value = getattr(self, name)
            if value is None and name in ("covars_prior", "covars_weight"):
                continue
            values = _prior_numbers(name, value)
            if name == "weights_prior":
                # A Dirichlet parameter: finite and above 0. Finiteness
                # first, so that NaN never reaches the comparison.
                self._check_finite(name, values)
                if np.any(values <= 0):
                    raise ValueError(
                        f"{name} must be above 0, got a minimum of "
                        f"{np.min(values):.4g}"
                    )
        # The M-step adds covars_prior, transposed, to every covariance
        # matrix: a scale matrix that is not symmetric gives covariances
        # that are not. Tested whatever n_iter is, and only with "c", as
        # the M-step reads it only then.
        if "c" in self.params and self.covariance_type in ("full", "tied"):
            shape = dict(self._prior_shapes(self._get_n_features()))[
                "covars_prior"
            ]
            _check_prior_symmetric(
                "covars_prior",
                self._broadcast_priors["covars_prior"],
                shape,
                self.covariance_type,
            )

    def _check(self):
        super()._check()
        nc = self.n_components
        nf = self._get_n_features()
        nm = self.n_mix

        # A prior must broadcast to the shape fit stores it with; nothing
        # is stored here.
        self._check_prior_shapes(nf)

        # Checking covariance type
        if self.covariance_type not in COVARIANCE_TYPES:
            raise ValueError(
                f"covariance_type must be one of {COVARIANCE_TYPES}"
            )

        # Checking mixture weights' shape
        if self.weights_.shape != (nc, nm):
            raise ValueError(
                f"weights_ must have shape (n_components, n_mix), "
                f"actual shape: {self.weights_.shape}"
            )

        # Checking mixture weights' mathematical correctness
        self._check_sum_1("weights_")

        # Checking means' shape
        if self.means_.shape != (nc, nm, nf):
            raise ValueError(
                f"means_ must have shape (n_components, n_mix, n_features), "
                f"actual shape: {self.means_.shape}"
            )
        self._check_finite("means_", self.means_)

        # Checking covariances' shape
        covars_shape = self.covars_.shape
        needed_shapes = {
            "spherical": (nc, nm),
            "tied": (nc, nf, nf),
            "diag": (nc, nm, nf),
            "full": (nc, nm, nf, nf),
        }
        needed_shape = needed_shapes[self.covariance_type]
        if covars_shape != needed_shape:
            raise ValueError(
                f"{self.covariance_type!r} mixture covars must have shape "
                f"{needed_shape}, actual shape: {covars_shape}"
            )
        self._check_finite("covars_", self.covars_)

        # Checking covariances' mathematical correctness
        if self.covariance_type in ("spherical", "diag"):
            if np.any(self.covars_ < 0):
                raise ValueError(
                    f"{self.covariance_type!r} mixture covars "
                    f"must be non-negative"
                )
            if np.any(self.covars_ == 0):
                _log.warning("Degenerate mixture covariance")
        elif _covars_pass_on_stack(self.covars_):
            pass  # every matrix symmetric and clearly positive definite
        elif self.covariance_type == "tied":
            for i, covar in enumerate(self.covars_):
                if not np.allclose(covar, covar.T):
                    raise ValueError(
                        f"Covariance of state #{i} is not symmetric"
                    )
                min_eigvalsh = linalg.eigvalsh(
                    _utils.as_lapack_dtype(covar)
                ).min()
                if min_eigvalsh < 0:
                    raise ValueError(
                        f"Covariance of state #{i} is not positive definite"
                    )
                if min_eigvalsh == 0:
                    _log.warning(
                        "Covariance of state #%d has a null eigenvalue.", i
                    )
        elif self.covariance_type == "full":
            for i, mix_covars in enumerate(self.covars_):
                for j, covar in enumerate(mix_covars):
                    if not np.allclose(covar, covar.T):
                        raise ValueError(
                            f"Covariance of state #{i}, mixture #{j} is not "
                            f"symmetric"
                        )
                    min_eigvalsh = linalg.eigvalsh(
                        _utils.as_lapack_dtype(covar)
                    ).min()
                    if min_eigvalsh < 0:
                        raise ValueError(
                            f"Covariance of state #{i}, mixture #{j} is not "
                            f"positive definite"
                        )
                    if min_eigvalsh == 0:
                        _log.warning(
                            "Covariance of state #%d, mixture #%d "
                            "has a null eigenvalue.",
                            i,
                            j,
                        )

    def _do_mstep(self, stats):
        super()._do_mstep(stats)
        nf = self.n_features
        nm = self.n_mix
        priors = self._broadcast_priors

        # Maximizing weights
        if "w" in self.params:
            alphas_minus_one = priors["weights_prior"] - 1
            w_n = stats["post_mix_sum"] + alphas_minus_one
            w_d = (stats["post_sum"] + alphas_minus_one.sum(axis=1))[:, None]
            # A weights_prior below 1 gives a negative numerator to a
            # component whose mass is less than 1 minus its prior.
            # Comparisons set no floating-point flag.
            negative = np.less(w_n, 0)
            if negative.any():
                # hmmlearn 0.3.3 divided such a row as it is, which gives a
                # negative weight. As in the start and transition updates,
                # the negative numerators become 0 and the row is divided
                # by the sum of the others. A row with no numerator above
                # zero has no such sum and is divided as before, like the
                # rows with no negative numerator.
                clipped = np.maximum(w_n, 0)
                total = clipped.sum(axis=1, keepdims=True)
                moved = np.logical_and(
                    negative.any(axis=1, keepdims=True), np.greater(total, 0)
                )
                weights = np.empty_like(w_n)
                np.divide(w_n, w_d, out=weights, where=np.logical_not(moved))
                np.divide(clipped, total, out=weights, where=moved)
                self.weights_ = weights
            else:
                self.weights_ = w_n / w_d

        # Maximizing means
        if "m" in self.params:
            m_n = stats["m_n"]
            m_d = stats["post_mix_sum"] + priors["means_weight"]
            # If a componenent has zero weight, then replace nan (0/0?) means
            # by 0 (0/1).  The actual value is irrelevant as the component will
            # be unused.  This needs to be done before maximizing covariances
            # as nans would otherwise propagate to other components if
            # covariances are tied.
            m_d[(self.weights_ == 0) & (m_n == 0).all(axis=-1)] = 1
            self.means_ = m_n / m_d[:, :, None]

        # Maximizing covariances
        if "c" in self.params:
            lambdas, mus = priors["means_weight"], priors["means_prior"]
            centered_means = self.means_ - mus

            def outer_f(x):  # Outer product over features.
                return x[..., :, None] * x[..., None, :]

            if self.covariance_type == "full":
                centered_means_dots = outer_f(centered_means)

                psis_t = np.transpose(
                    priors["covars_prior"], axes=(0, 1, 3, 2)
                )
                nus = priors["covars_weight"]

                c_n = psis_t + lambdas[:, :, None, None] * centered_means_dots
                c_n += stats["c_n"]
                c_d = (stats["post_mix_sum"] + 1 + nus + nf + 1)[
                    :, :, None, None
                ]

            elif self.covariance_type == "diag":
                alphas = priors["covars_prior"]
                betas = priors["covars_weight"]
                centered_means2 = centered_means**2

                c_n = lambdas[:, :, None] * centered_means2 + 2 * betas
                c_n += stats["c_n"]
                c_d = stats["post_mix_sum"][:, :, None] + 1 + 2 * (alphas + 1)

            elif self.covariance_type == "spherical":
                centered_means_norm2 = np.einsum(  # Faster than (x**2).sum(-1)
                    "...i,...i", centered_means, centered_means
                )

                alphas = priors["covars_prior"]
                betas = priors["covars_weight"]

                c_n = lambdas * centered_means_norm2 + 2 * betas
                c_n += stats["c_n"]
                c_d = nf * (stats["post_mix_sum"] + 1) + 2 * (alphas + 1)

            elif self.covariance_type == "tied":
                centered_means_dots = outer_f(centered_means)

                psis_t = np.transpose(priors["covars_prior"], axes=(0, 2, 1))
                nus = priors["covars_weight"]

                c_n = (
                    np.einsum("ij,ijkl->ikl", lambdas, centered_means_dots)
                    + psis_t
                )
                c_n += stats["c_n"]
                c_d = (stats["post_sum"] + nm + nus + nf + 1)[:, None, None]

            else:
                raise ValueError(
                    f"covariance_type must be one of {COVARIANCE_TYPES}"
                )

            # 0 / 0: a denominator that is exactly zero under a numerator
            # that is. Comparisons set no floating-point flag.
            kept = np.equal(c_d, 0)
            if kept.any():
                zero_n = np.equal(c_n, 0)
                if self.covariance_type in ("full", "tied"):
                    # One denominator per matrix: all of it, or nothing.
                    zero_n = zero_n.all(axis=(-2, -1), keepdims=True)
                kept = np.logical_and(kept, zero_n)
            if kept.any():
                # hmmlearn 0.3.3 divided here and the covariance became
                # NaN. It keeps its value; the other entries are the same
                # division.
                covars = np.array(self.covars_, dtype=np.result_type(c_n, c_d))
                np.divide(c_n, c_d, out=covars, where=np.logical_not(kept))
                self.covars_ = covars
            else:
                self.covars_ = c_n / c_d


@_block_estep
class MultinomialHMM(_emissions.BaseMultinomialHMM):
    """
    Hidden Markov Model with multinomial emissions.

    Each row of ``X`` holds the counts of the ``n_features`` symbols in
    ``n_trials`` draws; for one symbol per sample, use `CategoricalHMM`.

    Attributes
    ----------
    n_features : int
        Number of possible symbols emitted by the model (in the samples).

    monitor_ : ConvergenceMonitor
        Monitor object used to check the convergence of EM.

    startprob_ : array, shape (n_components, )
        Initial state occupation distribution.

    transmat_ : array, shape (n_components, n_components)
        Matrix of transition probabilities between states.

    state_occupancy_ : array, shape (n_components, )
        Expected number of samples in each state: the posteriors of the last
        E-step of :meth:`fit`, summed over all samples.

    stop_reason_ : str
        Why the iterations of the last :meth:`fit` ended: ``"tol"``,
        ``"decrease"``, ``"n_iter"`` or ``"monitor"``, as :meth:`fit`
        describes; ``monitor_.iter`` is the number run.

    emissionprob_ : array, shape (n_components, n_features)
        Probability of emitting a given symbol when in each state.

    Examples
    --------
    >>> from hmmcraft.hmm import MultinomialHMM
    """

    def __init__(
        self,
        n_components=1,
        n_trials=None,
        startprob_prior=1.0,
        transmat_prior=1.0,
        algorithm="viterbi",
        random_state=None,
        n_iter=10,
        tol=1e-2,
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

        n_trials : int or array of int, optional
            Number of trials (when sampling, all samples must have the same
            :attr:`n_trials`). With ``None``, each :meth:`fit` takes the
            total of each row of its ``X``, which :meth:`sample` then reads,
            and ``n_trials`` stays ``None``; a :meth:`fit` refused before its
            first M-step leaves the totals the model held, or none.

        startprob_prior : array, shape (n_components, ), optional
            Parameters of the Dirichlet prior distribution for
            :attr:`startprob_`.

        transmat_prior : array, shape (n_components, n_components), optional
            Parameters of the Dirichlet prior distribution for each row
            of the transition probabilities :attr:`transmat_`.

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
        BaseHMM.__init__(
            self,
            n_components,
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
        self.n_trials = n_trials

    emissionprob_ = _ConvertedAttribute(np.atleast_2d)
    _mstep_values = (*BaseHMM._mstep_values, ("e", "emissionprob_"))

    def _init(self, X, lengths=None):
        super()._init(X, lengths=None)
        # As in CategoricalHMM._init: random_state stays as passed.
        random_state = check_random_state(self.random_state)
        if self._needs_init("e", "emissionprob_"):
            self.emissionprob_ = random_state.rand(
                self.n_components, self.n_features
            )
            normalize(self.emissionprob_, axis=1)

    def _check(self):
        super()._check()
        n_features = self._get_n_features()
        if self.emissionprob_.shape != (self.n_components, n_features):
            raise ValueError(
                "emissionprob_ must have shape (n_components, n_features)"
            )
        # A float copy, not stored: an object array of numbers is tested by
        # its values, as the emission density reads it.
        self._check_sum_1(
            "emissionprob_", np.asarray(self.emissionprob_, dtype=float)
        )
        # Raises when neither n_trials nor the totals of a fit are set.
        self._get_n_trials()

    def _do_mstep(self, stats):
        super()._do_mstep(stats)
        if "e" in self.params:
            self.emissionprob_ = stats["obs"] / stats["obs"].sum(
                axis=1, keepdims=True
            )


@_block_estep
class PoissonHMM(_emissions.BasePoissonHMM):
    """
    Hidden Markov Model with Poisson emissions.

    ``X`` holds counts, non-negative whole numbers (whole numbers stored as
    floats included), one column per feature.

    Attributes
    ----------
    monitor_ : ConvergenceMonitor
        Monitor object used to check the convergence of EM.

    startprob_ : array, shape (n_components, )
        Initial state occupation distribution.

    transmat_ : array, shape (n_components, n_components)
        Matrix of transition probabilities between states.

    state_occupancy_ : array, shape (n_components, )
        Expected number of samples in each state: the posteriors of the last
        E-step of :meth:`fit`, summed over all samples.

    stop_reason_ : str
        Why the iterations of the last :meth:`fit` ended: ``"tol"``,
        ``"decrease"``, ``"n_iter"`` or ``"monitor"``, as :meth:`fit`
        describes; ``monitor_.iter`` is the number run.

    lambdas_ : array, shape (n_components, n_features)
        The expectation value of the waiting time parameters for each
        feature in a given state.
    """

    def __init__(
        self,
        n_components=1,
        startprob_prior=1.0,
        transmat_prior=1.0,
        lambdas_prior=0.0,
        lambdas_weight=0.0,
        algorithm="viterbi",
        random_state=None,
        n_iter=10,
        tol=1e-2,
        verbose=False,
        params="stl",
        init_params="stl",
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

        transmat_prior : array, shape (n_components, n_components), optional
            Parameters of the Dirichlet prior distribution for each row
            of the transition probabilities :attr:`transmat_`.

        lambdas_prior, lambdas_weight : float or array, optional
            The gamma prior on the rates: its shape ``alpha``
            (``lambdas_prior``) and its rate ``beta`` (``lambdas_weight``).
            Each is a number for every state, an array of shape
            ``(n_components,)`` read per state, or an array that broadcasts
            to ``(n_components, n_features)`` without an added axis, read
            as numpy broadcasts it: ``(n_components, 1)`` per state,
            ``(1, n_features)`` per feature. An array of ``n_features``
            entries is read per feature, except when ``n_features`` equals
            ``n_components``, where it is per state; write a per-feature
            prior as ``(1, n_features)``. Entries are finite and at least
            0. When either is non-zero, each M-step sets the rates of a
            state to ``(alpha + s) / (beta + n)``, the mean of the gamma
            posterior, where ``n`` is the expected number of samples in
            that state and ``s`` the sum of the counts weighted by the
            state's posterior probabilities. The default, 0 for both, sets
            no prior. With ``"l"`` in ``params``, :meth:`fit` raises
            ValueError naming the prior for any other value, ``None``
            included, whatever ``n_iter`` is.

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
            combination of 's' for startprob, 't' for transmat, and 'l' for
            lambdas.  Defaults to all parameters.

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
        BaseHMM.__init__(
            self,
            n_components,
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
        self.lambdas_prior = lambdas_prior
        self.lambdas_weight = lambdas_weight

    lambdas_ = _ConvertedAttribute(np.atleast_2d)
    _mstep_values = (*BaseHMM._mstep_values, ("l", "lambdas_"))

    def _init(self, X, lengths=None):
        super()._init(X, lengths)
        # As in CategoricalHMM._init: random_state stays as passed.
        random_state = check_random_state(self.random_state)

        mean_X = X.mean()
        var_X = X.var()

        if self._needs_init("l", "lambdas_"):
            # initialize with method of moments based on X
            self.lambdas_ = random_state.gamma(
                shape=mean_X**2 / var_X,
                scale=var_X / mean_X,  # numpy uses theta = 1 / beta
                size=(self.n_components, self.n_features),
            )

    def _check(self):
        super()._check()

        n_features = self._get_n_features()
        if self.lambdas_.shape != (self.n_components, n_features):
            raise ValueError(
                "lambdas_ must have shape (n_components, n_features)"
            )
        self._check_finite("lambdas_", self.lambdas_)
        self._check_nonnegative("lambdas_", self.lambdas_)

    def _store_checked(self):
        super()._store_checked()
        # The M-step reads the priors only with "l" in params. They are
        # tested before any iteration, so whatever n_iter is.
        if "l" in self.params:
            self._check_priors()

    def _check_priors(self):
        """
        Raise ValueError for a prior not of a form the constructor documents.

        Each is tested for numbers, then shape, finiteness and sign; the
        model keeps the value passed, which the M-step reads.
        """
        nc, nf = self.n_components, self._get_n_features()
        for name in ("lambdas_prior", "lambdas_weight"):
            values = _prior_numbers(name, getattr(self, name))
            # (n_components,) is read per state; another shape enters the
            # update as numpy broadcasts it against (nc, nf). An added axis
            # would widen lambdas_.
            self._check_shape(
                name, values, (nc, nf), also=[(nc,)], broadcast=True
            )
            # Finiteness first: NaN never reaches the sign comparison.
            self._check_finite(name, values)
            self._check_nonnegative(name, values)

    def _do_mstep(self, stats):
        super()._do_mstep(stats)

        if "l" in self.params:
            # Based on: Hyvönen & Tolonen, "Bayesian Inference 2019"
            # section 3.2
            # https://vioshyvo.github.io/Bayesian_inference
            # A one-dimensional prior holds one entry per state, as
            # documented: as a column it applies to every feature of its
            # state, where numpy alone would read it along the features.
            alphas = _per_state_column(self.lambdas_prior, self.n_components)
            betas = _per_state_column(self.lambdas_weight, self.n_components)
            if np.any(np.asarray(alphas) != 0) or np.any(
                np.asarray(betas) != 0
            ):
                # The mean of each state's gamma posterior: the prior is
                # weighed against that state's own mass.
                self.lambdas_ = (alphas + stats["obs"]) / (
                    betas + stats["post"][:, None]
                )
            else:
                # No prior: hmmlearn 0.3.3's expression, kept as written. It
                # equals y_bar in exact arithmetic but not always in the last
                # bit, so rewriting it would move fits that set no prior.
                n = stats["post"].sum()
                y_bar = stats["obs"] / stats["post"][:, None]
                # In kappa notation, with kappa equal to betas / (betas + n),
                # this is kappa times alphas / betas plus 1 - kappa times
                # y_bar; the form below does not divide by betas, which are
                # 0 here.
                self.lambdas_ = (alphas + n * y_bar) / (betas + n)
