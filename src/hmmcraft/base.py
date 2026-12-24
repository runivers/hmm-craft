"""Base classes of the hidden Markov models and the convergence monitor."""

import functools
import itertools
import logging
import numbers
import os
import string
import sys
from collections import deque
from collections.abc import Callable
from typing import (
    TYPE_CHECKING,
    Any,
    ClassVar,
    Concatenate,
    Generic,
    ParamSpec,
    Self,
    TypeVar,
    cast,
    overload,
)

import numpy as np
from scipy import linalg, special
from sklearn.base import BaseEstimator
from sklearn.utils.validation import (
    check_array,
    check_is_fitted,
    check_random_state,
)

from . import (
    _hmmc,  # pyright: ignore[reportAttributeAccessIssue] C++
    _utils,
)
from . import _kl_divergence as _kl
from .exceptions import NumericalError
from .stats import _REGULARIZED, _RETRY_MIN_COVAR, _counting, _Regularized
from .utils import log_normalize, normalize

_log = logging.getLogger(__name__)
# An attribute the instance does not have, as opposed to one set to None.
_ABSENT = object()
#: Supported decoder algorithms.
DECODER_ALGORITHMS = frozenset(("viterbi", "map"))

# The start of the message of the error the kernel's forward_scaling raises
# when the probabilities of a sample sum to less than 1e-300 over the states
# (ext/_hmmc.cpp). pybind11 raises it as ValueError, as it does the kernel's
# shape and empty-input errors, so the message tells them apart.
_SCALING_UNDERFLOW = "forward pass failed with underflow"


def _is_scaling_underflow(exc):
    """Return whether *exc* is the scaled forward pass's underflow error."""
    return str(exc).startswith(_SCALING_UNDERFLOW)


# The error raised in place of that one when the log functions it falls back
# to give a sequence a log-probability of -inf. It starts with the kernel's
# words, so _is_scaling_underflow, and code that matches them, still knows it.
# The hooks see one sequence, so the caller that knows its index in lengths
# raises it again naming that index (_raise_naming_the_sequence).
_ZERO_PROBABILITY = (
    f"{_SCALING_UNDERFLOW}; a sequence has probability zero under the "
    "model (its log-probability is -inf)"
)


def _raise_unless_finite(log_prob, underflow):
    """
    Raise when *log_prob* is not finite after an underflow.

    *log_prob* is the log-probability the log functions give a sequence whose
    scaled forward pass raised *underflow*. For -inf, raise a NumericalError
    saying the sequence has probability zero, caused by *underflow*;
    otherwise raise *underflow* again. Do nothing when *underflow* is None.
    """
    if underflow is None or np.isfinite(log_prob):
        return
    if log_prob == -np.inf:
        raise NumericalError(_ZERO_PROBABILITY) from underflow
    raise underflow


def _zero_probability_message(index):
    """Return the message naming *index*, the first sequence of zero."""
    return (
        f"{_SCALING_UNDERFLOW}; a sequence has probability zero under the "
        f"model (the first at index {index}; its log-probability is -inf)"
    )


def _raise_naming_the_sequence(error, underflow, index):
    """
    Raise the error naming the sequence *index* in place of *error*.

    That is when *error* is the one :func:`_raise_unless_finite` raised for
    *underflow*; otherwise return.
    """
    if (
        type(error) is NumericalError
        and error.__cause__ is underflow
        and str(error) == _ZERO_PROBABILITY
    ):
        raise NumericalError(_zero_probability_message(index)) from underflow


def _sums_to_1(s):
    """Return whether every sum in *s* is 1, as ``np.allclose(s, 1)`` does."""
    if type(s) is np.float64 or (
        type(s) is np.ndarray and s.dtype == np.float64
    ):
        # np.allclose's comparison with its default rtol and atol, on a
        # float64 sum, without its calls; any other type keeps its answer.
        return bool((np.abs(s - 1) <= 1e-08 + 1e-05).all())
    return np.allclose(s, 1)


def _warn_fallback(fallen, n_sequences):
    """Log that the sequences at indices *fallen* used the log functions."""
    _log.warning(
        "implementation='scaling' underflowed on %d of %d sequences (the "
        "first at index %d); they were computed with the log functions.",
        len(fallen),
        n_sequences,
        fallen[0],
    )


def _warn_zero_probability(zero, n_sequences):
    """Log that the sequences at indices *zero* have probability zero."""
    _log.warning(
        "%d of %d sequences have probability zero under the model (the "
        "first at index %d); their log-probability is -inf, their decoded "
        "states are undefined, and so are their posteriors (with "
        "filtered=True, from the first sample at which the samples so far "
        "have probability zero).",
        len(zero),
        n_sequences,
        zero[0],
    )


def _warn_kept_rows(name, states, iteration):
    """Log that the M-step of *iteration* kept the rows *states* of *name*."""
    _log.warning(
        "In the M-step of iteration %d, the update of %s gave a row of "
        "zeros to the states %s, whose expected counts were all zero; each "
        "keeps the row it had before that M-step.",
        iteration,
        name,
        states,
    )


def _warn_regularized_fit(n):
    """Log that a fit factored *n* covariances with a retry's ``min_covar``."""
    _log.warning(
        "fit: %d times a covariance matrix could not be factored and was "
        "used with %g added to its diagonal (once per matrix and E-step); "
        "see n_covars_regularized_.",
        n,
        _RETRY_MIN_COVAR,
    )


_S = TypeVar("_S")
_P = ParamSpec("_P")
_R = TypeVar("_R")


def _logs_regularized(
    method: Callable[Concatenate[_S, _P], _R],
) -> Callable[Concatenate[_S, _P], _R]:
    """
    Make a prediction log the covariances it factored with ``min_covar``.

    The density's retry adds ``min_covar``; each matrix counts once. One
    record when the outermost prediction returns, none when it raises; a
    prediction it calls joins its count. Nothing is written on the model.
    """

    @functools.wraps(method)
    def logged(self: _S, /, *args: _P.args, **kwargs: _P.kwargs) -> _R:
        active = _REGULARIZED.get()
        if active is not None and active.prediction:
            return method(self, *args, **kwargs)
        with _counting(prediction=True) as collector:
            result = method(self, *args, **kwargs)
        if collector.seen:
            _log.warning(
                "%d of the model's covariance matrices could not be factored "
                "and were used with %g added to their diagonal.",
                len(collector.seen),
                _RETRY_MIN_COVAR,
            )
        return result

    return logged


def _filtered_log(fwdlattice):
    """
    Return the filtered posteriors of a forward lattice in log space.

    Each row is normalised on its own, so row ``t`` depends on the samples up
    to ``t`` only. Modifies *fwdlattice* in place.
    """
    log_normalize(fwdlattice, axis=1)
    with np.errstate(under="ignore"):
        return np.exp(fwdlattice)


def _filtered_scaling(fwdlattice):
    """
    Return the filtered posteriors of a scaled forward lattice.

    The kernel already divided the rows by their sums; each row is normalised
    again, as the smoothed posteriors are. Modifies *fwdlattice* in place.
    """
    normalize(fwdlattice, axis=1)
    return fwdlattice


def _reports_as_errors() -> dict[str, Any]:
    """Return numpy's error state with every report made an error."""
    # The Poisson and multinomial hooks run their shorter lines in this
    # state. numpy has something to report for those lines when it has for
    # scipy.stats: the same operations on the same values. Each report the
    # caller's error state asks for is an error there; scipy.stats then
    # computes every state and reports in the caller's way. A state whose
    # values hold NaN is computed again by scipy.stats too.
    # GMMHMM's likelihood computes the densities it keeps for the
    # statistics in this state, and keeps none when one is raised.
    # _do_estep computes a block of sequences in this state, and computes
    # them one at a time when one is raised.
    return {
        kind: "ignore" if action == "ignore" else "raise"
        for kind, action in np.geterr().items()
    }


def _n_threads_value(n_threads):
    """
    Return ``n_threads`` as an int; raise ValueError if it is not valid.

    It is valid when it is an integer of at least 1 (a boolean is not one).
    """
    if (
        isinstance(n_threads, (bool, np.bool_))
        or not isinstance(n_threads, numbers.Integral)
        or n_threads < 1
    ):
        # ValueError for every invalid value, as the parameter documents.
        raise ValueError(
            f"n_threads must be an integer of at least 1, got {n_threads!r}"
        )
    return int(n_threads)


def _usable_processors():
    """
    Return the number of processors this process may run on, or None.

    Python's report is used: ``os.process_cpu_count()`` where it exists, else
    the size of the scheduling affinity mask (``os.sched_getaffinity(0)``),
    else ``os.cpu_count()``; None when it reports none.
    """
    # Looked up by name, not by version: process_cpu_count is new in
    # Python 3.13, and sched_getaffinity is missing on some platforms.
    process_cpu_count = getattr(os, "process_cpu_count", None)
    if process_cpu_count is not None:
        return process_cpu_count()
    sched_getaffinity = getattr(os, "sched_getaffinity", None)
    if sched_getaffinity is not None:
        return len(sched_getaffinity(0))
    return os.cpu_count()


# The most rows of the stacked emission matrix of one block of sequences in
# an E-step; read at each call.
_ESTEP_BLOCK_ROWS = 4096

# Every method the E-step calls on the model when it computes one sequence
# at a time, hmmlearn 0.3.3's included, and the one it calls before the
# first block, _compute_estep_factors. A block calls them in another order,
# so a model that replaces any of them is computed one sequence at a time.
_ESTEP_HOOKS = (
    "_do_estep",
    "_compute_estep_factors",
    "_by_implementation",
    "_initialize_sufficient_statistics",
    "_estep_begin",
    "_fit_log",
    "_fit_scaling",
    "_compute_likelihood",
    "_compute_log_likelihood",
    "_compute_subnorm_likelihood",
    "_compute_subnorm_log_likelihood",
    "_compute_log_weighted_gaussian_densities",
    "_mixture_log_likelihoods",
    "_hooks_are_own",
    "_compute_posteriors_log",
    "_compute_posteriors_scaling",
    "_accumulate_sufficient_statistics",
    "_accumulate_sufficient_statistics_log",
    "_accumulate_sufficient_statistics_scaling",
    "_needs_sufficient_statistics_for_mean",
    "_needs_sufficient_statistics_for_covars",
)

# The attributes the E-step sets on the instance while it runs (the
# class-level defaults of _AbstractHMM say when). They are no part of the
# model, so neither a pickle nor a copy holds them.
_ESTEP_ATTRIBUTES = (
    "_estep_values",
    "_estep_factors",
    "_accumulate_as_log",
    "_estep_xi_sum",
    "_estep_zero",
)


def _estep_blocks(n_rows, n_components, n_threads=1):
    """
    Cut sequences of *n_rows* rows each into blocks of consecutive ones.

    Return ``(first, stop)`` pairs of sequence indices. A block takes the
    next sequence while its rows stay at most ``_ESTEP_BLOCK_ROWS`` and it
    holds fewer than ``max(1, _ESTEP_BLOCK_ROWS // n_components)``
    sequences; it takes at least *n_threads* of them (one by default)
    while any are left, so at one thread a longer sequence is a block
    alone.
    """
    block_rows = _ESTEP_BLOCK_ROWS
    max_sequences = max(1, block_rows // max(1, n_components))
    blocks = []
    first = rows = 0
    for index, n in enumerate(n_rows):
        if index - first >= n_threads and (
            rows + n > block_rows or index - first >= max_sequences
        ):
            blocks.append((first, index))
            first = index
            rows = 0
        rows += n
    if len(n_rows):
        blocks.append((first, len(n_rows)))
    return blocks


def _all_finite(value):
    """Whether *value* holds no NaN and no infinity."""
    # A comparison, not np.isfinite: it judges an array of any numeric or
    # object dtype by its values, where np.isfinite raises TypeError on an
    # object array. It sets no floating-point flag.
    return bool(np.all(np.abs(value) < np.inf))


def _non_finite_fit_message(first, last, hint, estep=None, zero=None):
    """
    Return the message of the error :meth:`_AbstractHMM.fit` raises.

    It raises it when it ends with a value of its M-step that is not finite:
    *first* and *last* are (name, iteration) of the first such value of the
    streak and of the last M-step, *hint* a sentence or an empty string,
    *estep* the iteration whose E-step raised, or None when the loop ended.
    *zero* is the index of the first sequence the E-step of iteration
    ``first[1]`` gave a log-probability of -inf, or None; a sentence naming
    it goes before *hint*.
    """
    streak = last[1] > first[1]
    since = (
        ", and every M-step since left a value that is not finite"
        if streak
        else ""
    )
    if estep is not None:
        end = f"fit ended in the E-step of iteration {estep}"
    elif streak:
        end = f"fit ended at iteration {last[1]}"
    else:
        end = "fit ended after that M-step"
    if streak:
        end += f" with {last[0]} not finite"
    if zero is not None:
        hint = (
            f" In the E-step of iteration {first[1]}, a sequence had "
            "probability zero under the model (the first at index "
            f"{zero}; its log-probability was -inf).{hint}"
        )
    return (
        f"{first[0]} was not finite (NaN or infinite) after the M-step of "
        f"iteration {first[1]}{since}; {end}.{hint}"
    )


def _over_total(posterior):
    """
    Return Dirichlet concentrations over their total.

    That is the mean of the distribution: the ``startprob_`` of a variational
    model.
    """
    return posterior / posterior.sum()


def _over_row_totals(posterior):
    """
    Return each row of Dirichlet concentrations over its total.

    That is the ``transmat_`` and ``emissionprob_`` of a variational model.
    """
    return posterior / posterior.sum(axis=1)[:, None]


def _block_estep(cls):
    """Mark *cls* as the owner of its E-step: it may compute it by blocks."""
    cls._estep_owner = cls
    return cls


class ConvergenceMonitor:
    """
    Monitor and report convergence to :data:`sys.stderr`.

    Attributes
    ----------
    history : deque
        The log probability of the data at each iteration of the last
        fit, oldest first (for a variational model, the lower bound).
        :attr:`converged` is true when ``n_iter`` iterations have run or
        when the last value minus the one before it is less than
        ``tol``, a decrease included when ``tol`` is not negative; it
        does not check that the values increase. ``history`` shows
        whether they decreased.
    iter : int
        Number of iterations performed while training the model.

    Examples
    --------
    Use custom convergence criteria by subclassing ``ConvergenceMonitor``
    and redefining the ``converged`` method. The resulting subclass can
    be used by creating an instance and pointing a model's ``monitor_``
    attribute to it prior to fitting. ``fit`` gives the monitor built by
    the model's constructor the model's ``n_iter``, ``tol`` and
    ``verbose``, so values set with ``set_params`` are used; a monitor
    assigned to ``monitor_`` is used as it is. A value set directly on the
    monitor the constructor built is replaced by the model's at the next
    fit; to keep values of its own, assign a new monitor. When a monitor
    whose class redefines ``converged`` stops the loop, the model's
    ``stop_reason_`` is ``"monitor"``.

    >>> from hmmcraft.base import ConvergenceMonitor
    >>> from hmmcraft import hmm
    >>>
    >>> class ThresholdMonitor(ConvergenceMonitor):
    ...     @property
    ...     def converged(self):
    ...         return (self.iter == self.n_iter or
    ...                 self.history[-1] >= self.tol)
    >>>
    >>> model = hmm.GaussianHMM(n_components=2, tol=5, verbose=True)
    >>> model.monitor_ = ThresholdMonitor(model.monitor_.tol,
    ...                                   model.monitor_.n_iter,
    ...                                   model.monitor_.verbose)
    """

    _template = "{iter:>10d} {log_prob:>16.8f} {delta:>+16.8f}"

    def __init__(self, tol, n_iter, verbose):
        """
        Initialize the monitor.

        Parameters
        ----------
        tol : double
            Convergence threshold.  EM has converged either if the maximum
            number of iterations is reached or the log probability improvement
            between the two consecutive iterations is less than threshold.
        n_iter : int
            Maximum number of iterations to perform.
        verbose : bool
            Whether per-iteration convergence reports are printed.
        """
        self.tol = tol
        self.n_iter = n_iter
        self.verbose = verbose
        self.history = deque()
        self.iter = 0

    def __repr__(self):
        """Return the monitor's attributes, one per line, sorted by name."""
        class_name = self.__class__.__name__
        params = sorted(dict(vars(self), history=list(self.history)).items())
        return (
            f"{class_name}(\n"
            + "".join(map("    {}={},\n".format, *zip(*params, strict=False)))
            + ")"
        )

    def _reset(self):
        """Reset the monitor's state."""
        self.iter = 0
        self.history.clear()

    def report(self, log_prob):
        """
        Report convergence to :data:`sys.stderr`.

        The output consists of three columns: iteration number, log
        probability of the data at the current iteration and convergence
        rate.  At the first iteration convergence rate is unknown and
        is thus denoted by NaN.

        Parameters
        ----------
        log_prob : float
            The log probability of the data as computed by EM algorithm
            in the current iteration.
        """
        if self.verbose:
            delta = log_prob - self.history[-1] if self.history else np.nan
            message = self._template.format(
                iter=self.iter + 1, log_prob=log_prob, delta=delta
            )
            print(message, file=sys.stderr)

        # Allow for some wiggleroom based on precision.
        if self.history and (log_prob - self.history[-1]) < -_DECREASE_MARGIN:
            delta = log_prob - self.history[-1]
            _log.warning(
                f"Model is not converging.  Current: {log_prob}"
                f" is not greater than {self.history[-1]}."
                f" Delta is {delta}"
            )
        self.history.append(log_prob)
        self.iter += 1

    @property
    def converged(self):
        """
        Whether ``fit`` stops after the current iteration.

        True when ``n_iter`` iterations have run, or when the last value
        of :attr:`history` minus the one before it is less than ``tol``,
        a decrease included when ``tol`` is not negative. It does not
        check that the values increase.
        """
        # XXX we might want to check that ``log_prob`` is non-decreasing.
        return self.iter == self.n_iter or (
            len(self.history) >= 2
            and self.history[-1] - self.history[-2] < self.tol
        )


# A fall larger than this is a decrease: ConvergenceMonitor.report warns of
# it, and fit's stop_reason_ names it.
_DECREASE_MARGIN = np.finfo(float).eps ** (1 / 2)


def _stop_reason(monitor, converged):
    """
    Why fit's iterations ended: the value of ``stop_reason_``.

    ``converged`` is whether the loop broke on ``monitor.converged``.
    Without a break the iterations ran out: ``"n_iter"``. A monitor whose
    class redefines ``converged``, or has none, gives ``"monitor"``. With
    the package's rule, a last gain under ``tol`` gives ``"decrease"`` for
    a fall of more than ``_DECREASE_MARGIN``, else ``"tol"``; otherwise the
    loop stopped at ``n_iter``.
    """
    if not converged:
        return "n_iter"
    if getattr(type(monitor), "converged", None) is not (
        ConvergenceMonitor.converged
    ):
        return "monitor"
    history = monitor.history
    if len(history) >= 2:
        # converged stops at the iteration count before it subtracts, so
        # this difference can raise a flag the loop never raised (-inf
        # minus -inf): computed and compared quietly.
        with np.errstate(all="ignore"):
            delta = history[-1] - history[-2]
            if delta < monitor.tol:
                return "decrease" if delta < -_DECREASE_MARGIN else "tol"
    return "n_iter"


_T = TypeVar("_T")


class _ConvertedAttribute(Generic[_T]):
    """
    A model parameter converted to an array when it is assigned.

    The value is kept in the instance's ``__dict__`` under the attribute's
    own name, as a plain attribute would be, so ``vars(model)`` and a
    pickle hold what they held before. Reading it returns the stored
    object; an attribute that was never assigned is missing, for
    ``hasattr`` too.
    """

    def __init__(self, convert: Callable[[Any], _T]):
        self._convert = convert

    def __set_name__(self, owner, name):
        self._name = name

    @overload
    def __get__(self, instance: None, owner: Any = None) -> Self: ...

    @overload
    def __get__(self, instance: object, owner: Any = None) -> _T: ...

    def __get__(self, instance, owner=None):
        if instance is None:
            return self
        try:
            return instance.__dict__[self._name]
        except KeyError:
            raise AttributeError(
                f"{type(instance).__name__!r} object has no attribute "
                f"{self._name!r}"
            ) from None

    def __set__(self, instance, value: Any):
        instance.__dict__[self._name] = self._convert(value)

    def __delete__(self, instance):
        try:
            del instance.__dict__[self._name]
        except KeyError:
            raise AttributeError(self._name) from None


class _AbstractHMM(BaseEstimator):
    """
    Base class for Hidden Markov Models.

    They are learned via Expectation-Maximization and Variational Bayes.
    """

    # What the start of fit derives from X; a fit refused before its first
    # M-step puts it back (_restore_derived_from_X).
    _derived_from_X = ("n_features",)
    # What the M-step writes, in the order it computes it: the letter of
    # ``params`` that selects the update, and the attribute it assigns
    # (reported without a leading underscore). fit reads them after each
    # M-step (_non_finite_mstep_value) and raises when it ends with one
    # that is not finite.
    _mstep_values: tuple[tuple[str, str], ...] = ()
    # Set by the subclasses and by fit, read here. An annotation without a
    # value makes no attribute: a model has each only once it is set.
    startprob_: ClassVar[_ConvertedAttribute[np.ndarray]]
    transmat_: ClassVar[_ConvertedAttribute[np.ndarray]]
    monitor_: ConvergenceMonitor
    stop_reason_: str
    n_covars_regularized_: int
    # Whether fit sets n_covars_regularized_: the classes whose E-step reads
    # full and tied covariances through the density (stats._counting).
    _counts_regularized: ClassVar[bool] = False

    if TYPE_CHECKING:
        # Defined by the subclasses (BaseHMM, VariationalBaseHMM).
        def _init(self, X, lengths) -> None: ...

        def _estep_inputs(self) -> tuple[Any, Any, Any, Any]: ...

    def __init__(
        self,
        n_components,
        algorithm,
        random_state,
        n_iter,
        tol,
        verbose,
        params,
        init_params,
        implementation,
        n_threads=1,
    ):
        """
        Initialize the model.

        Parameters
        ----------
        n_components : int
            Number of states in the model.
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
            of 's' for startprob, 't' for transmat, and other characters for
            subclass-specific emission parameters.  Defaults to all parameters.
        implementation: string, optional
            Determines if the forward-backward algorithm is implemented with
            logarithms ("log"), or using scaling ("scaling").  The default is
            to use logarithms for backwards compatability.  However, the
            scaling implementation is generally faster.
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
        self.n_components = n_components
        self.params = params
        self.init_params = init_params
        self.algorithm = algorithm
        self.n_iter = n_iter
        self.tol = tol
        self.verbose = verbose
        self.implementation = implementation
        self.random_state = random_state
        self.n_threads = n_threads

    def __getstate__(self):
        # scikit-learn's state is the instance's own __dict__ (the class is
        # not in sklearn), which a running E-step still reads: copied, not
        # popped.
        state = dict(cast(dict[str, Any], super().__getstate__()))
        for name in _ESTEP_ATTRIBUTES:
            state.pop(name, None)
        return state

    def __setstate__(self, state):
        # A state written while fit ran holds them, as 0.5.0 could write one.
        state = {
            name: value
            for name, value in state.items()
            if name not in _ESTEP_ATTRIBUTES
        }
        # A model pickled before n_threads existed has no such entry.
        state.setdefault("n_threads", 1)
        super().__setstate__(state)
        # A pickle holds each parameter as it was stored; one written
        # before parameters were converted on assignment can hold a list.
        # Assign it again, so that it is converted as when it is set.
        for name, value in list(vars(self).items()):
            if isinstance(
                getattr(type(self), name, None), _ConvertedAttribute
            ):
                setattr(self, name, value)

    @_logs_regularized
    def score_samples(self, X, lengths=None):
        """
        Compute the log probability under the model and compute posteriors.

        The posteriors are those of :meth:`predict_proba` at its default,
        ``filtered=False``: the posterior at each sample depends on every
        sample of its sequence, the samples after it included. A sequence
        the model gives probability zero (log-probability ``-inf``) logs one
        warning per call on the ``hmmcraft.base`` logger, and its posteriors
        are NaN; with ``implementation="scaling"`` it raises
        :class:`~hmmcraft.exceptions.NumericalError` instead, naming the
        first such sequence by its index.

        Parameters
        ----------
        X : array-like, shape (n_samples, n_features)
            Feature matrix of individual samples.
        lengths : array-like of integers, shape (n_sequences, ), optional
            Positive integer lengths of the sequences in ``X``. The sum of
            these should be ``n_samples``.

        Returns
        -------
        log_prob : float
            Log likelihood of ``X``.
        posteriors : array, shape (n_samples, n_components)
            State-membership probabilities for each sample in ``X``.

        Raises
        ------
        ValueError
            If ``X`` does not fit the model: for the categorical models, a
            boolean ``X`` or a symbol that is not a whole number from 0 to
            ``n_features - 1``; for the others, a number of columns other
            than the model's number of features, and for the multinomial
            and Poisson models a count that is not a non-negative whole
            number.

        See Also
        --------
        score : Compute the log probability under the model.
        decode : Find the state of each sample in ``X`` with the chosen
            decoder.
        """
        return self._score(X, lengths, compute_posteriors=True)

    @_logs_regularized
    def score(self, X, lengths=None):
        """
        Compute the log probability under the model.

        Parameters
        ----------
        X : array-like, shape (n_samples, n_features)
            Feature matrix of individual samples.
        lengths : array-like of integers, shape (n_sequences, ), optional
            Positive integer lengths of the sequences in ``X``. The sum of
            these should be ``n_samples``.

        Returns
        -------
        log_prob : float
            Log likelihood of ``X``.

        Raises
        ------
        ValueError
            If ``X`` does not fit the model: for the categorical models, a
            boolean ``X`` or a symbol that is not a whole number from 0 to
            ``n_features - 1``; for the others, a number of columns other
            than the model's number of features, and for the multinomial
            and Poisson models a count that is not a non-negative whole
            number.

        See Also
        --------
        score_samples : Compute the log probability under the model and
            posteriors.
        decode : Find the state of each sample in ``X`` with the chosen
            decoder.
        """
        return self._score(X, lengths, compute_posteriors=False)[0]

    def _score(self, X, lengths=None, *, compute_posteriors, filtered=False):
        """
        Score *X* for `score`, `score_samples` and `predict_proba`.

        Compute the log probability under the model, as well as posteriors if
        *compute_posteriors* is True (otherwise, an empty array is returned
        for the latter): the filtered ones if *filtered* is True, from the
        forward pass alone, otherwise the smoothed ones.
        """
        check_is_fitted(self, "startprob_")
        self._check()
        self._check_for_prediction()

        X = check_array(X)
        self._check_X(X)
        impl = self._by_implementation(
            log=self._score_log, scaling=self._score_scaling
        )
        # filtered is passed only when set, so the default calls the
        # hooks as before and a subclass hook without it still serves it.
        extra = {"filtered": True} if filtered else {}
        return impl(
            X=X,
            lengths=lengths,
            compute_posteriors=compute_posteriors,
            **extra,
        )

    def _score_log(
        self,
        X,
        lengths=None,
        *,
        compute_posteriors,
        filtered=False,
        underflow=None,
    ):
        """
        Compute the log probability and, if asked, the posteriors.

        The posteriors are computed if *compute_posteriors* is True (otherwise,
        an empty array is returned for them): filtered if *filtered* is True,
        else smoothed.

        *underflow* is the error the scaled forward pass raised for *X*;
        when the log-likelihood of a sequence is not finite, the error that
        says it has probability zero is raised for -inf, and *underflow*
        again otherwise.
        """
        log_prob = 0
        sub_posteriors = [np.empty((0, self.n_components))]
        sub_Xs = _utils.split_X_lengths(X, lengths)
        zero = []
        for i, sub_X in enumerate(sub_Xs):
            log_frameprob = self._compute_log_likelihood(sub_X)
            log_probij, fwdlattice = _hmmc.forward_log(
                self.startprob_, self.transmat_, log_frameprob
            )
            _raise_unless_finite(log_probij, underflow)
            if log_probij == -np.inf:
                zero.append(i)
            log_prob += log_probij
            if compute_posteriors and filtered:
                sub_posteriors.append(_filtered_log(fwdlattice))
            elif compute_posteriors:
                bwdlattice = _hmmc.backward_log(
                    self.startprob_, self.transmat_, log_frameprob
                )
                sub_posteriors.append(
                    self._compute_posteriors_log(fwdlattice, bwdlattice)
                )
        if zero and compute_posteriors:
            # score_samples reports the NaN posteriors it returns; the -inf
            # of score, which aic and bic call, speaks for itself.
            _warn_zero_probability(zero, len(sub_Xs))
        return log_prob, np.concatenate(sub_posteriors)

    def _score_scaling(
        self, X, lengths=None, *, compute_posteriors, filtered=False
    ):
        log_prob = 0
        sub_posteriors = [np.empty((0, self.n_components))]
        sub_Xs = _utils.split_X_lengths(X, lengths)
        fallen = []
        extra = {"filtered": True} if filtered else {}
        for i, sub_X in enumerate(sub_Xs):
            frameprob = self._compute_likelihood(sub_X)
            try:
                log_probij, fwdlattice, scaling_factors = (
                    _hmmc.forward_scaling(
                        self.startprob_, self.transmat_, frameprob
                    )
                )
            except ValueError as exc:
                if not _is_scaling_underflow(exc):
                    raise
                # Computed with the log functions; they raise when they give
                # no finite log-likelihood either.
                try:
                    log_probij, posteriors = self._score_log(
                        sub_X,
                        compute_posteriors=compute_posteriors,
                        underflow=exc,
                        **extra,
                    )
                except ValueError as error:
                    # The hook sees one sequence; the index is known here.
                    _raise_naming_the_sequence(error, exc, i)
                    raise
                fallen.append(i)
                log_prob += log_probij
                sub_posteriors.append(posteriors)
                continue
            log_prob += log_probij
            if compute_posteriors and filtered:
                sub_posteriors.append(_filtered_scaling(fwdlattice))
            elif compute_posteriors:
                bwdlattice = _hmmc.backward_scaling(
                    self.startprob_, self.transmat_, frameprob, scaling_factors
                )
                sub_posteriors.append(
                    self._compute_posteriors_scaling(fwdlattice, bwdlattice)
                )
        if fallen:
            _warn_fallback(fallen, len(sub_Xs))

        return log_prob, np.concatenate(sub_posteriors)

    def _decode_viterbi(self, X):
        log_frameprob = self._compute_log_likelihood(X)
        return _hmmc.viterbi(self.startprob_, self.transmat_, log_frameprob)

    def _decode_map(self, X, lengths):
        # One score_samples call for every sequence: it logs a sequence of
        # probability zero once per call, naming its index in X. Each
        # sequence's log and sum run on an array of its own length, as when
        # it was scored alone.
        _, posteriors = self.score_samples(X, lengths)
        log_prob = 0
        sub_state_sequences = []
        for sub_posteriors in _utils.split_X_lengths(posteriors, lengths):
            log_prob += np.log(np.max(sub_posteriors, axis=1)).sum()
            sub_state_sequences.append(np.argmax(sub_posteriors, axis=1))
        return log_prob, np.concatenate(sub_state_sequences)

    @_logs_regularized
    def decode(self, X, lengths=None, algorithm=None):
        """
        Find the state of each sample in ``X`` with the chosen decoder.

        The state given to each sample depends on every sample of its
        sequence, the samples after it included: "viterbi" traces the path
        back from the last sample, and "map" takes the posteriors of
        :meth:`predict_proba` at its default, which combine a forward and a
        backward pass.
        Decoding a sequence again after samples are added to it can change
        the states of its earlier samples. With ``lengths``, each sequence
        is decoded on its own. A sequence the model gives probability zero
        (log-probability ``-inf``) logs one warning per call on the
        ``hmmcraft.base`` logger, and its states are undefined; with "map"
        and ``implementation="scaling"`` it raises
        :class:`~hmmcraft.exceptions.NumericalError` instead.

        Parameters
        ----------
        X : array-like, shape (n_samples, n_features)
            Feature matrix of individual samples.
        lengths : array-like of integers, shape (n_sequences, ), optional
            Positive integer lengths of the sequences in ``X``. The sum of
            these should be ``n_samples``.
        algorithm : {"viterbi", "map"}, optional
            Decoder algorithm.

            - "viterbi": finds the most likely sequence of states, given all
              emissions.
            - "map" (also known as smoothing or forward-backward): finds the
              sequence of the individual most-likely states, given all
              emissions.

            If not given, the model's ``algorithm`` is used.

        Returns
        -------
        log_prob : float
            Log probability of the produced state sequence. For "map", the
            sum of the log of the posterior probability of each chosen state.
        state_sequence : array, shape (n_samples, )
            Labels for each sample from ``X`` obtained via a given
            decoder ``algorithm``.

        Raises
        ------
        ValueError
            If ``X`` does not fit the model: for the categorical models, a
            boolean ``X`` or a symbol that is not a whole number from 0 to
            ``n_features - 1``; for the others, a number of columns other
            than the model's number of features, and for the multinomial
            and Poisson models a count that is not a non-negative whole
            number.

        See Also
        --------
        score_samples : Compute the log probability under the model and
            posteriors.
        score : Compute the log probability under the model.
        """
        check_is_fitted(self, "startprob_")
        self._check()
        self._check_for_prediction()

        algorithm = algorithm or self.algorithm
        if algorithm not in DECODER_ALGORITHMS:
            raise ValueError(f"Unknown decoder {algorithm!r}")

        X = check_array(X)
        self._check_X(X)
        sub_Xs = _utils.split_X_lengths(X, lengths)
        if algorithm == "map":
            return self._decode_map(X, lengths)
        log_prob = 0
        sub_state_sequences = []
        zero = []
        for i, sub_X in enumerate(sub_Xs):
            sub_log_prob, sub_state_sequence = self._decode_viterbi(sub_X)
            if sub_log_prob == -np.inf:
                zero.append(i)
            log_prob += sub_log_prob
            sub_state_sequences.append(sub_state_sequence)
        if zero:
            _warn_zero_probability(zero, len(sub_Xs))
        return log_prob, np.concatenate(sub_state_sequences)

    @_logs_regularized
    def predict(self, X, lengths=None):
        """
        Find the state of each sample in ``X`` with the model's decoder.

        The decoder is the model's ``algorithm`` (see :meth:`decode`):
        "viterbi" gives the most likely state sequence, "map" the most
        likely state of each sample on its own. Either way the state of a
        sample depends on the samples after it in the same sequence. The
        most likely state of each sample given the samples up to it only is
        ``predict_proba(X, lengths, filtered=True).argmax(axis=1)``. With
        "map", the last element of ``predict(X[:t + 1])`` is that state at
        ``t``; with "viterbi", it ends the most likely path and can differ
        from it. A sequence of probability zero is logged as by
        :meth:`decode`.

        Parameters
        ----------
        X : array-like, shape (n_samples, n_features)
            Feature matrix of individual samples.
        lengths : array-like of integers, shape (n_sequences, ), optional
            Positive integer lengths of the sequences in ``X``. The sum of
            these should be ``n_samples``.

        Returns
        -------
        state_sequence : array, shape (n_samples, )
            Labels for each sample from ``X``.
        """
        _, state_sequence = self.decode(X, lengths)
        return state_sequence

    @_logs_regularized
    def predict_proba(self, X, lengths=None, *, filtered=False):
        """
        Compute the posterior probability for each state in the model.

        The posterior at sample ``t`` is by default conditioned on every
        sample of its sequence, the samples after ``t`` included: it
        combines a forward and a backward pass over the sequence
        (smoothing). With ``filtered=True`` it is conditioned on the samples
        up to ``t`` only (filtering), from the forward pass alone: row ``t``
        is then, up to rounding, the last row of
        ``predict_proba(X[:t + 1])``. With ``lengths``, each sequence is
        treated on its own, from its first sample. A sequence of probability
        zero is logged as by :meth:`score_samples`; with ``filtered=True``
        its rows are NaN from the first sample at which the samples so far
        have probability zero.

        Parameters
        ----------
        X : array-like, shape (n_samples, n_features)
            Feature matrix of individual samples.
        lengths : array-like of integers, shape (n_sequences, ), optional
            Positive integer lengths of the sequences in ``X``. The sum of
            these should be ``n_samples``.
        filtered : bool, default=False
            If True, the probability of each state at each sample given the
            samples of its sequence up to that sample; if False, given every
            sample of its sequence.

        Returns
        -------
        posteriors : array, shape (n_samples, n_components)
            State-membership probabilities for each sample from ``X``.
        """
        if filtered:
            _, posteriors = self._score(
                X, lengths, compute_posteriors=True, filtered=True
            )
            return posteriors
        _, posteriors = self.score_samples(X, lengths)
        return posteriors

    def sample(self, n_samples=1, random_state=None, currstate=None):
        """
        Generate random samples from the model.

        Parameters
        ----------
        n_samples : int
            Number of samples to generate, at least 1.
        random_state : RandomState or an int seed
            A random number generator instance. If ``None``, the object's
            ``random_state`` is used.
        currstate : int
            Current state, as the initial state of the samples.

        Returns
        -------
        X : array, shape (n_samples, n_features)
            Feature matrix.
        state_sequence : array, shape (n_samples, )
            State sequence produced by the model.

        Examples
        --------
        ::

            # generate samples continuously
            _, Z = model.sample(n_samples=10)
            X, Z = model.sample(n_samples=10, currstate=Z[-1])
        """
        check_is_fitted(self, "startprob_")
        if n_samples < 1:
            raise ValueError(
                f"n_samples must be at least 1, got {n_samples!r}"
            )
        self._check()
        self._check_for_prediction()

        if random_state is None:
            random_state = self.random_state
        random_state = check_random_state(random_state)

        transmat_cdf = np.cumsum(self.transmat_, axis=1)

        if currstate is None:
            startprob_cdf = np.cumsum(self.startprob_)
            currstate = (startprob_cdf > random_state.rand()).argmax()

        state_sequence = [currstate]
        X = [
            self._generate_sample_from_state(
                currstate, random_state=random_state
            )
        ]

        for _t in range(n_samples - 1):
            currstate = (
                transmat_cdf[currstate] > random_state.rand()
            ).argmax()
            state_sequence.append(currstate)
            X.append(
                self._generate_sample_from_state(
                    currstate, random_state=random_state
                )
            )

        return np.atleast_2d(X), np.array(state_sequence, dtype=int)

    def fit(self, X, lengths=None) -> Self:
        """
        Estimate model parameters.

        An initialization step is performed before entering the
        EM algorithm. If you want to avoid this step for a subset of
        the parameters, pass proper ``init_params`` keyword argument
        to estimator's constructor.

        If ``fit`` raises before its first M-step, ``n_features`` is put
        back as it was before the call, unless the emission parameter gives
        the number the call set. The parameters its start drew stay. A
        ``MultinomialHMM`` built with ``n_trials=None`` gets back the row
        totals it held before the call, or holds none, as a new model does:
        its predictions (``score``, ``score_samples``, ``decode``,
        ``predict``, ``predict_proba``, ``aic``, ``bic``) and ``sample``
        then raise until a ``fit`` returns or ``n_trials`` is set.

        ``fit`` writes no constructor parameter but ``n_features``. The
        start builds its generators from ``random_state`` at each ``fit``,
        so with an int seed no ``fit`` continues the stream of another; the
        row totals a ``MultinomialHMM`` built with ``n_trials=None``
        samples with, and the priors of a ``GMMHMM`` broadcast to its
        shapes, a ``None`` covariance prior replaced by the default of the
        model as it is at that ``fit``, are kept apart from the
        parameters.

        When ``fit`` returns, ``stop_reason_`` says why its iterations
        ended, read from ``monitor_``: ``"tol"`` when the last value of
        ``monitor_.history`` minus the one before it is less than the
        monitor's own ``tol``, ``"decrease"`` when that difference is also
        a fall of more than the square root of float64's machine epsilon
        (2**-26, the margin below which
        :meth:`ConvergenceMonitor.report` logs no warning), ``"n_iter"``
        when the iterations ran out without either, and ``"monitor"`` when
        a monitor whose class redefines ``converged`` stopped the loop. At
        the last iteration the tolerance wins: a gain under ``tol`` there
        gives ``"tol"`` or ``"decrease"``. For a variational model the
        values are the lower bound. ``monitor_.iter`` holds the number of
        iterations run. ``fit`` removes ``stop_reason_`` once it has
        accepted ``n_components``, ``X`` and ``lengths``, and sets it only
        when it returns.

        A ``"full"`` or ``"tied"`` covariance that cannot be factored
        (Cholesky) is used with ``1e-7`` added to its diagonal. When ``fit``
        returns, a :class:`~hmmcraft.hmm.GaussianHMM` or
        :class:`~hmmcraft.hmm.GMMHMM` holds in ``n_covars_regularized_``
        how many times that happened, each covariance matrix counted once
        per E-step however many sequences read it (0 for ``"spherical"``
        and ``"diag"``), and ``fit`` logs one warning on the
        ``hmmcraft.base`` logger when it is not 0. ``fit`` removes and sets
        it as it does ``stop_reason_``. Whether a matrix singular up to
        rounding can be factored depends on the LAPACK library, so the
        count can differ between platforms for such a matrix. The
        predictions (:meth:`score`, :meth:`score_samples`, :meth:`decode`,
        :meth:`predict`, :meth:`predict_proba` and the information criteria)
        set no attribute: each call that used such a covariance logs one
        warning naming how many of the model's matrices it was.

        Parameters
        ----------
        X : array-like, shape (n_samples, n_features)
            Feature matrix of individual samples.
        lengths : array-like of integers, shape (n_sequences, )
            Positive integer lengths of the sequences in ``X``. The sum of
            these should be ``n_samples``.

        Returns
        -------
        self : object
            Returns self.

        Raises
        ------
        ValueError
            If ``X`` does not fit the model: for the categorical models, a
            boolean ``X`` or a symbol that is not a whole number from 0 to
            ``n_features - 1``; for the others, a number of columns other
            than the model's number of features, and for the multinomial
            and Poisson models a count that is not a non-negative whole
            number.
        hmmcraft.exceptions.NumericalError
            If a parameter that the last M-step updated holds NaN or an
            infinity. The message names the parameter that was first not
            finite since the M-steps last left every one finite, and the
            iteration; the model holds the parameters and ``monitor_`` as
            the loop left them. When the E-step that ran before the M-step
            it names, in the same iteration, gave a sequence probability
            zero (log-probability ``-inf``), the message names that
            iteration and the first such sequence by its index. A fit whose
            parameters are finite after its last M-step returns, whatever
            its earlier iterations. When an E-step raises ``ValueError``
            after the M-step before it left such a value, ``fit`` raises
            this error from it, naming the iteration of that E-step; any
            other error raised before the loop ends, such as the
            ``FloatingPointError`` of ``np.errstate(all="raise")``, is
            raised there.

            Also if a covariance cannot be factored and, with
            ``implementation="scaling"``, if a sequence has probability zero
            under the model, as :class:`~hmmcraft.exceptions.NumericalError`
            lists.
        """
        # Refuse an invalid number of states before anything is computed
        # or written.
        if self.n_components < 1:
            raise ValueError(
                f"n_components must be at least 1, got {self.n_components!r}"
            )
        # Refuse an invalid number of iterations before anything is
        # computed or written.
        if (
            isinstance(self.n_iter, bool)
            or not isinstance(self.n_iter, numbers.Integral)
            or self.n_iter < 0
        ):
            raise ValueError(
                f"n_iter must be a non-negative integer, got {self.n_iter!r}"
            )
        X = check_array(X)
        # Refuse invalid lengths before the start uses them, whatever
        # n_iter is; the split itself happens in each E-step.
        _utils.split_X_lengths(X, lengths)

        if lengths is None:
            lengths = np.asarray([X.shape[0]])

        # No value of an earlier fit is kept: a fit that runs no EM iteration
        # sets no state_occupancy_, and a fit that raises no stop_reason_ and
        # no n_covars_regularized_.
        vars(self).pop("state_occupancy_", None)
        vars(self).pop("stop_reason_", None)
        vars(self).pop("n_covars_regularized_", None)
        saved = {
            name: vars(self).get(name, _ABSENT)
            for name in self._derived_from_X
        }
        # Since the values the M-step writes were last all finite: the
        # first that was not, with its iteration. A value can be infinite
        # after one M-step and finite after the next, and such a fit
        # returns, so nothing is raised before the last M-step.
        first = None
        last = None
        # The first sequence of probability zero in the E-step before the
        # M-step that began the streak, or None.
        zero = None
        # Until the first M-step a raise is a refused fit: what the start
        # derived from X is put back.
        mstep_ran = False
        # Whether the loop broke on the monitor's converged.
        converged = False
        # The covariances each E-step factored with a retry's min_covar,
        # each matrix once per E-step, summed.
        regularized = 0
        try:
            self._init(X, lengths)
            self._check()
            self._store_checked()
            # X against the parameters _check has validated, before the
            # first E-step reads it.
            self._check_X(X)
            monitor = self.monitor_
            # The monitor the constructor built takes the values the model
            # holds now; one assigned to monitor_ is used as it is.
            if monitor is vars(self).get("_own_monitor", _ABSENT):
                monitor.tol = self.tol
                monitor.n_iter = self.n_iter
                monitor.verbose = self.verbose
            monitor._reset()

            iterations = range(1, self.n_iter + 1)
            # The estimates a prediction reads that no M-step below will set.
            # Nothing is reported: a posterior whose total is zero gives NaN,
            # which a prediction refuses by name.
            with np.errstate(all="ignore"):
                self._set_missing_estimates(mstep_runs=bool(iterations))
            for iteration in iterations:
                # Written through vars, as _estep_values: the E-step appends
                # the index of each sequence it gives a log-probability of
                # -inf.
                vars(self)["_estep_zero"] = zeros = []
                # A collector of this E-step alone: every block, sequence and
                # recomputation records into one set.
                counted = _Regularized()
                token = _REGULARIZED.set(counted)
                try:
                    stats, curr_logprob = self._do_estep(X, lengths)
                except ValueError as exc:
                    # An E-step that cannot use a value the last M-step left
                    # not finite raises; name that value, from the E-step's
                    # error. Any other error, and any error after finite
                    # values, is raised as it is.
                    if first is None or last is None:
                        raise
                    raise NumericalError(
                        _non_finite_fit_message(
                            first,
                            last,
                            self._non_finite_hint(first[0]),
                            estep=iteration,
                            zero=zero,
                        )
                    ) from exc
                finally:
                    _REGULARIZED.reset(token)
                    vars(self).pop("_estep_zero", None)
                regularized += len(counted.seen)

                # Compute lower bound before updating model parameters
                lower_bound = self._compute_lower_bound(curr_logprob)
                mstep_ran = True

                # XXX must be before convergence check, because otherwise
                #     there won't be any updates for the case ``n_iter=1``.
                # Written through vars, as _estep_zero: the M-step records the
                # rows it kept (_normalize_rows), for the warning below.
                vars(self)["_mstep_kept"] = kept = {}
                try:
                    self._do_mstep(stats)
                finally:
                    vars(self).pop("_mstep_kept", None)
                for parameter, states in kept.items():
                    _warn_kept_rows(parameter, states, iteration)
                name = self._non_finite_mstep_value()
                if name is None:
                    first = last = None
                else:
                    last = (name, iteration)
                    if first is None:
                        first = last
                        zero = zeros[0] if zeros else None
                self.monitor_.report(lower_bound)
                if self.monitor_.converged:
                    converged = True
                    break
        except BaseException:
            if not mstep_ran:
                self._restore_derived_from_X(saved)
            raise
        if first is not None and last is not None:
            raise NumericalError(
                _non_finite_fit_message(
                    first, last, self._non_finite_hint(first[0]), zero=zero
                )
            )
        self.stop_reason_ = _stop_reason(self.monitor_, converged)
        if self._counts_regularized:
            self.n_covars_regularized_ = regularized
            if regularized:
                _warn_regularized_fit(regularized)
        return self

    def _fit_scaling(self, X):
        raise NotImplementedError("Must be overridden in subclass")

    def _fit_log(self, X, *, underflow=None):
        raise NotImplementedError("Must be overridden in subclass")

    def _compute_posteriors_scaling(self, fwdlattice, bwdlattice):
        posteriors = fwdlattice * bwdlattice
        normalize(posteriors, axis=1)
        return posteriors

    def _compute_posteriors_log(self, fwdlattice, bwdlattice):
        # gamma is guaranteed to be correctly normalized by log_prob at
        # all frames, unless we do approximate inference using pruning.
        # So, we will normalize each frame explicitly in case we
        # pruned too aggressively.
        log_gamma = fwdlattice + bwdlattice
        log_normalize(log_gamma, axis=1)
        with np.errstate(under="ignore"):
            return np.exp(log_gamma)

    def _needs_init(self, code, name):
        if code in self.init_params:
            if hasattr(self, name):
                _log.warning(
                    "Even though the %r attribute is set, it will be "
                    "overwritten during initialization because 'init_params' "
                    "contains %r",
                    name,
                    code,
                )
            return True
        return not hasattr(self, name)

    def _by_implementation(self, *, log, scaling):
        """
        Return *log* or *scaling*, the one :attr:`implementation` names.

        Raises
        ------
        ValueError
            If :attr:`implementation` is neither "log" nor "scaling".
        """
        implementation = self.implementation
        if isinstance(implementation, str):
            if implementation == "log":
                return log
            if implementation == "scaling":
                return scaling
        raise ValueError(
            f"implementation must be 'log' or 'scaling', "
            f"got {implementation!r}"
        )

    def _get_n_features(self):
        """
        Return the number of features.

        That is :attr:`n_features` when it is set, else the number the emission
        parameters imply.

        Raises
        ------
        ValueError
            If neither gives it.
        """
        n_features = getattr(self, "n_features", None)
        if n_features is None:
            n_features = self._n_features_from_emissions()
        return n_features

    def _n_features_from_emissions(self):
        """
        Return the number of features the emission parameters imply.

        A model class reads it from its emission parameter; this default
        knows none.

        Raises
        ------
        ValueError
            If the emission parameter is not set, or its shape does not
            give the number of features.
        """
        raise ValueError("the number of features is unknown: set n_features")

    def _restore_derived_from_X(self, saved):
        """
        Put back what the start of a refused :meth:`fit` derived from ``X``.

        *saved* maps each name in ``_derived_from_X`` to its value before
        the call, or ``_ABSENT``. Each attribute the call changed gets its
        value back, an absent one is removed again; ``n_features`` stays
        when the emission parameter gives the number the call set.
        """
        for name, before in saved.items():
            current = vars(self).get(name, _ABSENT)
            if current is before:
                continue
            if name == "n_features" and self._emissions_give_n_features(
                current
            ):
                continue
            if before is _ABSENT:
                vars(self).pop(name, None)
            else:
                setattr(self, name, before)

    def _emissions_give_n_features(self, n_features):
        """
        Return whether the emission parameter gives *n_features*.

        A missing or malformed parameter gives no number.
        """
        if n_features is _ABSENT or n_features is None:
            return False
        try:
            return self._n_features_from_emissions() == n_features
        except ValueError:
            return False

    def _check_and_set_n_features(self, X):
        _, n_features = X.shape
        # None counts as not set, as in _get_n_features.
        if getattr(self, "n_features", None) is None:
            self.n_features = n_features
        elif self.n_features != n_features:
            raise ValueError(
                f"Unexpected number of dimensions, got {n_features} but "
                f"expected {self.n_features}"
            )

    def _get_n_fit_scalars_per_param(self):
        """
        Return a mapping of fittable parameter names to scalar counts.

        The names are those of ``self.params``; the counts are those of the
        corresponding scalar parameters that will actually be fitted.

        This is used to detect whether the user did not pass enough data points
        for a non-degenerate fit.
        """
        raise NotImplementedError("Must be overridden in subclass")

    def _check_sum_1(self, name, value=None):
        """
        Check that an array describes one or more distributions.

        Each row sums to 1 and has no negative entry.

        Parameters
        ----------
        name : str
            The parameter's name, used in the message.
        value : array, optional
            The values to test; by default the attribute ``name``.

        Raises
        ------
        ValueError
            If a row does not sum to 1, or has a negative entry.
        """
        if value is None:
            value = getattr(self, name)
        s = value.sum(axis=-1)
        if not _sums_to_1(s):
            raise ValueError(
                f"{name} must sum to 1 (got {s:.4f})"
                if s.ndim == 0
                else f"{name} rows must sum to 1 (got row sums of {s})"
                if s.ndim == 1
                else "Expected 1D or 2D array"
            )
        self._check_nonnegative(name, value)

    @staticmethod
    def _check_finite(name, value):
        """
        Check that an array holds no NaN and no infinity.

        Raises
        ------
        ValueError
            If an entry of ``value`` is NaN or infinite.
        """
        if not _all_finite(value):
            raise ValueError(f"{name} must contain only finite values")

    def _non_finite_mstep_value(self):
        """
        Return the name of the first value the M-step left not finite.

        The M-step is the one :meth:`fit` has just run; a value is not finite
        when it holds NaN or an infinity. Return ``None`` when every value is
        finite.

        The values are those of ``_mstep_values`` whose letter is in
        ``params``, in the order the M-step computes them. It reads the
        model, compares, and sets no floating-point flag.
        """
        for letter, attribute in self._mstep_values:
            if letter not in self.params:
                continue
            # None: a subclass whose M-step never assigns the attribute.
            value = getattr(self, attribute, None)
            if value is not None and not _all_finite(value):
                return attribute.lstrip("_")
        return None

    def _non_finite_hint(self, name) -> str:
        """
        Return a sentence for the error :meth:`fit` raises, or an empty string.

        The sentence is for when *name* was the first value not finite: a fact
        about the model that is read now, never a cause, which fit does not
        record.
        """
        return ""

    @staticmethod
    def _check_not_nan(name, value):
        """
        Check that an array holds no NaN; infinities are not tested.

        Raises
        ------
        ValueError
            If an entry of ``value`` is NaN.
        """
        # Converted to floats, as np.isnan refuses an object array.
        if np.isnan(np.asarray(value, dtype=float)).any():
            raise ValueError(f"{name} must not contain NaN")

    @staticmethod
    def _check_nonnegative(name, value):
        """
        Check that an array has no negative entry.

        Zeros, ``-0.0`` included, are valid.

        Raises
        ------
        ValueError
            If an entry of ``value`` is below 0.
        """
        if np.any(value < 0):
            raise ValueError(
                f"{name} must not have negative entries, got a minimum of "
                f"{np.min(value):.4g}"
            )

    @staticmethod
    def _check_shape(name, value, shape, also=(), broadcast=False):
        """
        Check that an array has the given shape.

        One of the shapes in ``also``, which the message does not name, passes
        as well.

        With ``broadcast``, a shape passes when ``np.broadcast_to`` takes
        it to one of them without adding an axis.

        Raises
        ------
        ValueError
            If ``value`` has another shape.
        """
        actual = np.shape(value)
        if not broadcast:
            if actual != shape and actual not in also:
                raise ValueError(
                    f"{name} must have shape {shape}, actual shape: {actual}"
                )
            return
        for target in (shape, *also):
            try:
                # More axes than the target broadcast to more axes.
                if np.broadcast_shapes(actual, target) == target:
                    return
            except ValueError:
                pass
        raise ValueError(
            f"{name} must broadcast to shape {shape}, actual shape: {actual}"
        )

    def _check(self):
        """
        Validate model parameters before fitting or predicting.

        :meth:`fit` and every prediction call it; it reads the model and
        writes nothing.

        Raises
        ------
        ValueError
            If any of the parameters are invalid, e.g. if a probability is
            negative or the rows of :attr:`startprob_` or :attr:`transmat_`
            do not sum to 1, or if a parameter is not finite.
        """
        raise NotImplementedError("Must be overridden in subclass")

    def _store_checked(self):
        """
        Store what follows from the parameters :meth:`_check` has validated.

        Called by :meth:`fit` only, never on a prediction.

        A model may also test there the values that only :meth:`fit`
        reads. The default tests ``n_threads`` and stores nothing.
        """
        # getattr: a subclass whose constructor never calls this class's.
        _n_threads_value(getattr(self, "n_threads", 1))

    def _check_for_prediction(self):
        """
        Test the values that only a prediction reads.

        Called after :meth:`_check` by every prediction, never by :meth:`fit`.

        The default tests nothing.

        Raises
        ------
        ValueError
            If such a value is invalid.
        """

    def _check_X(self, X):
        """
        Check ``X``, as ``check_array`` returned it, against the model.

        Runs after :meth:`_check`, so the parameters it reads are valid. It
        reads the model and ``X`` and writes nothing. An emission class
        overrides it; this class knows no emission distribution and checks
        nothing, so a subclass that brings its own likelihood takes ``X`` as
        it is.

        Raises
        ------
        ValueError
            If ``X`` does not fit the model; the message names ``X``.
        """

    def _compute_likelihood(self, X):
        """
        Compute per-component probability under the model.

        Parameters
        ----------
        X : array-like, shape (n_samples, n_features)
            Feature matrix of individual samples.

        Returns
        -------
        log_prob : array, shape (n_samples, n_components)
            Log probability of each sample in ``X`` for each of the
            model states.
        """
        if (
            self._compute_log_likelihood  # prevent recursion
            != __class__._compute_log_likelihood.__get__(self)
        ):
            # Probabilities equal to zero do occur, and exp(-LARGE) = 0 is OK.
            with np.errstate(under="ignore"):
                return np.exp(self._compute_log_likelihood(X))
        else:
            raise NotImplementedError("Must be overridden in subclass")

    def _compute_log_likelihood(self, X):
        """
        Compute per-component emission log probability under the model.

        Parameters
        ----------
        X : array-like, shape (n_samples, n_features)
            Feature matrix of individual samples.

        Returns
        -------
        log_prob : array, shape (n_samples, n_components)
            Emission log probability of each sample in ``X`` for each of the
            model states, i.e., ``log(p(X|state))``.
        """
        if (
            self._compute_likelihood  # prevent recursion
            != __class__._compute_likelihood.__get__(self)
        ):
            # Probabilities equal to zero do occur, and log(0) = -inf is OK.
            likelihood = self._compute_likelihood(X)
            with np.errstate(divide="ignore"):
                return np.log(likelihood)
        else:
            raise NotImplementedError("Must be overridden in subclass")

    def _generate_sample_from_state(self, state, random_state) -> Any:
        """
        Generate a random sample from a given component.

        Parameters
        ----------
        state : int
            Index of the component to condition on.
        random_state: RandomState
            A random number generator instance.  (`sample` is the only caller
            for this method and already normalizes *random_state*.)

        Returns
        -------
        X : array, shape (n_features, )
            A random sample from the emission distribution corresponding
            to a given component.
        """
        return ()

    def _initialize_sufficient_statistics(self):
        """
        Initialize sufficient statistics required for M-step.

        The method is *pure*, meaning that it doesn't change the state of
        the instance.  For extensibility computed statistics are stored
        in a dictionary.

        Returns
        -------
        nobs : int
            Number of samples in the data.
        start : array, shape (n_components, )
            An array where the i-th element corresponds to the posterior
            probability of the first sample being generated by the i-th state.
        trans : array, shape (n_components, n_components)
            An array where the (i, j)-th element corresponds to the posterior
            probability of transitioning between the i-th to j-th states.
        """
        return {
            "nobs": 0,
            "start": np.zeros(self.n_components),
            "trans": np.zeros((self.n_components, self.n_components)),
        }

    # True only while _do_estep accumulates a sequence it computed with the
    # log functions under implementation="scaling"; never kept on an instance.
    _accumulate_as_log = False

    # None, except while _do_estep computes one sequence: then a list on the
    # instance whose first item is that sequence. An emission hook may add
    # what the statistics hook reads back for it; never kept on an instance.
    # In a block, the list of a sequence whose emission hook is called on
    # its own is set for that call and again for its statistics.
    _estep_values: list[Any] | None = None

    # None, except while _do_estep accumulates a sequence whose transition
    # sums the block call computed (above one thread): then that sequence's
    # sums, on the instance, for the statistics hook to read instead of
    # computing them; never kept on an instance.
    _estep_xi_sum = None

    # None, except while _do_estep computes by blocks: then what
    # _compute_estep_factors returned, on the instance, for every sequence's
    # emission hook to read; never kept on an instance.
    _estep_factors = None

    # None, except while fit runs an E-step: then the list of the indices of
    # the sequences that E-step gave a log-probability of -inf, in order.
    _estep_zero: list[int] | None = None

    # None, except while fit runs an M-step: then the name of each parameter
    # whose rows that M-step kept -> the indices of those rows.
    _mstep_kept: dict[str, list[int]] | None = None

    # The model class whose E-step may be computed by blocks of sequences
    # (_block_estep); None: one sequence at a time.
    _estep_owner = None

    def _accumulate_sufficient_statistics(
        self, stats, X, lattice, posteriors, fwdlattice, bwdlattice
    ):
        """
        Update sufficient statistics from a given sample.

        Parameters
        ----------
        stats : dict
            Sufficient statistics as returned by
            :meth:`~.BaseHMM._initialize_sufficient_statistics`.

        X : array, shape (n_samples, n_features)
            Sample sequence.

        lattice : array, shape (n_samples, n_components)
            Probabilities OR Log Probabilities of each sample
            under each of the model states.  Depends on the choice
            of implementation of the Forward-Backward algorithm

        posteriors : array, shape (n_samples, n_components)
            Posterior probabilities of each sample being generated by each
            of the model states.

        fwdlattice, bwdlattice : array, shape (n_samples, n_components)
            forward and backward probabilities.
        """
        impl = self._by_implementation(
            log=self._accumulate_sufficient_statistics_log,
            scaling=self._accumulate_sufficient_statistics_scaling,
        )
        if self._accumulate_as_log:
            impl = self._accumulate_sufficient_statistics_log

        return impl(
            stats=stats,
            X=X,
            lattice=lattice,
            posteriors=posteriors,
            fwdlattice=fwdlattice,
            bwdlattice=bwdlattice,
        )

    def _accumulate_sufficient_statistics_scaling(
        self, stats, X, lattice, posteriors, fwdlattice, bwdlattice
    ):
        """
        Implement `_accumulate_sufficient_statistics`.

        For ``implementation = "scaling"``.
        """
        stats["nobs"] += 1
        if "s" in self.params:
            stats["start"] += posteriors[0]
        if "t" in self.params:
            n_samples, _ = lattice.shape
            # when the sample is of length 1, it contains no transitions
            # so there is no reason to update our trans. matrix estimate
            if n_samples <= 1:
                return
            xi_sum = self._estep_xi_sum
            if xi_sum is None:
                xi_sum = _hmmc.compute_scaling_xi_sum(
                    fwdlattice, self.transmat_, bwdlattice, lattice
                )
            stats["trans"] += xi_sum

    def _accumulate_sufficient_statistics_log(
        self, stats, X, lattice, posteriors, fwdlattice, bwdlattice
    ):
        """
        Implement `_accumulate_sufficient_statistics`.

        For ``implementation = "log"``.
        """
        stats["nobs"] += 1
        if "s" in self.params:
            stats["start"] += posteriors[0]
        if "t" in self.params:
            n_samples, _ = lattice.shape
            # when the sample is of length 1, it contains no transitions
            # so there is no reason to update our trans. matrix estimate
            if n_samples <= 1:
                return
            log_xi_sum = self._estep_xi_sum
            if log_xi_sum is None:
                log_xi_sum = _hmmc.compute_log_xi_sum(
                    fwdlattice, self.transmat_, bwdlattice, lattice
                )
            with np.errstate(under="ignore"):
                stats["trans"] += np.exp(log_xi_sum)

    def _do_mstep(self, stats):
        """
        Perform the M-step of EM algorithm.

        Parameters
        ----------
        stats : dict
            Sufficient statistics updated from all available samples.
        """

    def _takes_blocks(self, X):
        """
        Whether this E-step may compute *X* by blocks of sequences.

        True when the class has an owner (:func:`_block_estep`), each method
        of ``_ESTEP_HOOKS`` the owner has is the owner's on this instance,
        and numpy adds a row of the posteriors in one piece. A subclass
        that replaces one of them, or an instance that holds one, keeps the
        order in which hmmlearn 0.3.3 calls them.
        """
        owner = type(self)._estep_owner
        if owner is None or not self.n_components <= np.getbufsize():
            return False
        return all(
            getattr(self, name) == getattr(owner, name).__get__(self)
            for name in _ESTEP_HOOKS
            if hasattr(owner, name)
        )

    def _lattice_by_rows(self, X) -> bool:
        """
        Return whether the emission hook may be called on several sequences.

        That is, whether one call of the E-step's emission hook on the rows *X*
        of several sequences gives each row the values a call on its own
        sequence gives. The default does not know.
        """
        return False

    def _compute_estep_factors(self) -> Any:
        """
        Return what every sequence's emission hook may read back, or None.

        It is read while an E-step computes by blocks, and computed once
        before the first block from the parameters alone. The default holds
        nothing.
        """

    def _estep_sequence(
        self,
        compute,
        stats,
        occupancy,
        fallen,
        index,
        sub_X,
        values,
        xi_sum=None,
    ):
        """
        Accumulate the statistics of the sequence *sub_X*, number *index*.

        Its five arrays are those ``compute(sub_X)`` gives. Add its posteriors
        to *occupancy*, and *index* to *fallen* when it was computed with the
        log functions under ``implementation="scaling"``. *values* is the list
        ``_estep_values`` holds meanwhile; *xi_sum*, when not None, the
        transition sums ``_estep_xi_sum`` holds meanwhile, unless the sequence
        falls back. Return its log-likelihood.
        """
        # Written through vars: a subclass's __setattr__ never sees it.
        vars(self)["_estep_values"] = values
        try:
            fell_back = False
            try:
                lattice, logprob, posteriors, fwdlattice, bwdlattice = compute(
                    sub_X
                )
            except ValueError as exc:
                if (
                    self.implementation != "scaling"
                    or not _is_scaling_underflow(exc)
                ):
                    raise
                # The sequence is computed with the log functions, which
                # raise when they give no finite log-likelihood, and its
                # statistics with the log accumulator.
                try:
                    lattice, logprob, posteriors, fwdlattice, bwdlattice = (
                        self._fit_log(sub_X, underflow=exc)
                    )
                except ValueError as error:
                    # The hook sees one sequence; the index is known here.
                    _raise_naming_the_sequence(error, exc, index)
                    raise
                fell_back = True
                fallen.append(index)
            occupancy += posteriors.sum(axis=0)
            if fell_back:
                self._accumulate_as_log = True
            elif xi_sum is not None:
                vars(self)["_estep_xi_sum"] = xi_sum
            # Derived HMM classes will implement the following method to
            # update their probability distributions, so keep
            # a single call to this method for simplicity.
            try:
                self._accumulate_sufficient_statistics(
                    stats, sub_X, lattice, posteriors, fwdlattice, bwdlattice
                )
            finally:
                if fell_back:
                    del self._accumulate_as_log
        finally:
            vars(self).pop("_estep_values", None)
            vars(self).pop("_estep_xi_sum", None)
        zero = self._estep_zero
        if zero is not None and logprob == -np.inf:
            zero.append(index)
        return logprob

    def _estep_block(self, impl, X, sub_Xs, n_threads=1):
        """
        Compute the emission matrix, the passes and posteriors of sequences.

        The emission matrix, the forward and backward passes and the posteriors
        are those of the sequences *sub_Xs*, stacked in the rows *X*, on at
        most *n_threads* threads, a validated count.

        Return, for each sequence, a function giving its five arrays as
        *impl* does, the list ``_estep_values`` holds for it, and its
        transition sums computed by the block call (above one thread, with
        ``"t"`` in ``params``) or None; or None when a floating-point report
        the caller's error state asks for was raised, so that nothing of the
        block is used.
        """
        # The count never exceeds the sequences: a huge integer never
        # reaches the kernel, and one sequence starts no thread.
        n_threads = min(n_threads, len(sub_Xs))
        with_xi = n_threads > 1 and "t" in self.params
        startprob, transmat, log_hook, hook = self._estep_inputs()
        log = self._by_implementation(log=True, scaling=False)
        if log:
            hook = log_hook
        lengths = np.array([len(sub_X) for sub_X in sub_Xs], dtype=np.intp)
        values = [[sub_X] for sub_X in sub_Xs]
        try:
            # Every report is an error here, so that what follows the
            # block, its statistics, is computed in the caller's state in
            # hmmlearn 0.3.3's order.
            with np.errstate(**_reports_as_errors()):
                if self._lattice_by_rows(X):
                    lattice = np.ascontiguousarray(hook(X), dtype=np.float64)
                else:
                    parts = []
                    for sub_X, kept in zip(sub_Xs, values, strict=False):
                        vars(self)["_estep_values"] = kept
                        try:
                            parts.append(
                                np.ascontiguousarray(
                                    hook(sub_X), dtype=np.float64
                                )
                            )
                        finally:
                            vars(self).pop("_estep_values", None)
                    lattice = np.concatenate(parts)
                if log:
                    log_prob, fwd, bwd, xi = _hmmc.estep_log(
                        startprob,
                        transmat,
                        lattice,
                        lengths,
                        with_xi,
                        n_threads,
                    )
                    underflow = [False] * len(sub_Xs)
                    posteriors = self._compute_posteriors_log(fwd, bwd)
                else:
                    log_prob, fwd, bwd, xi, underflow = _hmmc.estep_scaling(
                        startprob,
                        transmat,
                        lattice,
                        lengths,
                        with_xi,
                        n_threads,
                    )
                    underflow = underflow.tolist()
                    posteriors = self._compute_posteriors_scaling(fwd, bwd)
        except FloatingPointError:
            return None
        log_prob = log_prob.tolist()

        def flagged(sub_X, frameprob):
            # forward_scaling raises its underflow error on these rows; if
            # it does not, the sequence is computed on its own.
            _hmmc.forward_scaling(startprob, transmat, frameprob)
            return impl(sub_X)

        def computed(sub_X, arrays):
            return arrays

        block = []
        stop = 0
        for k, kept in enumerate(values):
            start, stop = stop, stop + int(lengths[k])
            xi_sum = None
            if underflow[k]:
                compute = functools.partial(
                    flagged, frameprob=lattice[start:stop]
                )
            else:
                compute = functools.partial(
                    computed,
                    arrays=(
                        lattice[start:stop],
                        log_prob[k],
                        posteriors[start:stop],
                        fwd[start:stop],
                        bwd[start:stop],
                    ),
                )
                if with_xi:
                    xi_sum = xi[k]
            block.append((compute, kept, xi_sum))
        return block

    def _do_estep(self, X, lengths):
        impl = self._by_implementation(
            log=self._fit_log, scaling=self._fit_scaling
        )
        by_blocks = self._takes_blocks(X)

        stats = self._initialize_sufficient_statistics()
        self._estep_begin()
        curr_logprob = 0
        occupancy = np.zeros(self.n_components)
        sub_Xs = _utils.split_X_lengths(X, lengths)
        fallen = []
        if not by_blocks:
            for i, sub_X in enumerate(sub_Xs):
                curr_logprob += self._estep_sequence(
                    impl, stats, occupancy, fallen, i, sub_X, [sub_X]
                )
        else:
            n_rows = [len(sub_X) for sub_X in sub_Xs]
            starts = [0, *itertools.accumulate(n_rows)]
            # fit has tested it; a direct caller, or a subclass whose
            # _store_checked skips this class's, gets the error here.
            n_threads = _n_threads_value(getattr(self, "n_threads", 1))
            if n_threads > 1:
                # A thread beyond the processors computes nothing sooner,
                # and the block holds its sequences in memory. Read at each
                # E-step, since the process's affinity can change.
                usable = _usable_processors()
                if usable is not None:
                    n_threads = min(n_threads, usable)
            # Written through vars, as _estep_values; held for the
            # sequences computed one at a time after a report too.
            vars(self)["_estep_factors"] = self._compute_estep_factors()
            try:
                for first, stop in _estep_blocks(
                    n_rows, self.n_components, n_threads
                ):
                    block = self._estep_block(
                        impl,
                        X[starts[first] : starts[stop]],
                        sub_Xs[first:stop],
                        n_threads,
                    )
                    if block is None:
                        # A report in the block: its sequences one at a
                        # time, in the caller's error state.
                        block = [
                            (impl, [sub_X], None)
                            for sub_X in sub_Xs[first:stop]
                        ]
                    # The statistics of each sequence, in sequence order.
                    for i, (compute, values, xi_sum) in enumerate(
                        block, first
                    ):
                        curr_logprob += self._estep_sequence(
                            compute,
                            stats,
                            occupancy,
                            fallen,
                            i,
                            sub_Xs[i],
                            values,
                            xi_sum,
                        )
            finally:
                vars(self).pop("_estep_factors", None)
        if fallen:
            _warn_fallback(fallen, len(sub_Xs))
        self.state_occupancy_ = occupancy
        return stats, curr_logprob

    def _estep_begin(self):
        pass

    def _set_missing_estimates(self, mstep_runs):
        """
        Set the point estimates a prediction reads that are not set.

        That is the estimates that no M-step of this :meth:`fit` will set.
        :meth:`fit` calls it once the start has passed its checks, before the
        first iteration; *mstep_runs* tells whether an iteration follows.

        The default sets nothing: the start sets every parameter.
        """

    def _compute_lower_bound(self, curr_logprob):
        raise NotImplementedError("Must be overridden in subclass")


class BaseHMM(_AbstractHMM):
    """
    Base class for Hidden Markov Models learned from Expectation-Maximization.

    This class allows for easy evaluation of, sampling from, and maximum a
    posteriori estimation of the parameters of a HMM.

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

    Notes
    -----
    Normally, one should use a subclass of `.BaseHMM`, with its specialization
    towards a given emission model.  In rare cases, the base class can also be
    useful in itself, if one simply wants to generate a sequence of states
    using `.BaseHMM.sample`.  In that case, the feature matrix will have zero
    features.
    """

    def __init__(
        self,
        n_components=1,
        startprob_prior=1.0,
        transmat_prior=1.0,
        algorithm="viterbi",
        random_state=None,
        n_iter=10,
        tol=1e-2,
        verbose=False,
        params=string.ascii_letters,
        init_params=string.ascii_letters,
        implementation="log",
        n_threads=1,
    ):
        """
        Initialize the model.

        Parameters
        ----------
        n_components : int
            Number of states in the model.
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
            before (``init_params``) the training.  Can contain any combination
            of 's' for startprob, 't' for transmat, and other characters for
            subclass-specific emission parameters.  Defaults to all parameters.
        implementation: string, optional
            Determines if the forward-backward algorithm is implemented with
            logarithms ("log"), or using scaling ("scaling").  The default is
            to use logarithms for backwards compatability.  However, the
            scaling implementation is generally faster.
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
        self.startprob_prior = startprob_prior
        self.transmat_prior = transmat_prior
        # fit gives this monitor the model's n_iter, tol and verbose; one
        # assigned to monitor_ later is used as it is.
        self.monitor_ = self._own_monitor = ConvergenceMonitor(
            self.tol, self.n_iter, self.verbose
        )

    startprob_ = _ConvertedAttribute(np.asarray)
    transmat_ = _ConvertedAttribute(np.asarray)
    _mstep_values = (("s", "startprob_"), ("t", "transmat_"))

    def _non_finite_hint(self, name):
        # The start update takes 1 from the prior, clips at zero and
        # divides by the sum as it is: all zeros give 0 / 0.
        if name == "startprob_" and np.any(
            np.asarray(self.startprob_prior) < 1
        ):
            return (
                " startprob_prior has an entry below 1: the start update "
                "sets to zero each state whose start probability is 0 "
                "and each state in which no more sequences are expected "
                "to start than 1 minus its prior, and has nothing to "
                "normalize when that is every state."
            )
        return ""

    def get_stationary_distribution(self):
        """Compute the stationary distribution of states."""
        # The stationary distribution is proportional to the left-eigenvector
        # associated with the largest eigenvalue (i.e., 1) of the transition
        # matrix.
        check_is_fitted(self, "transmat_")
        eigvals, eigvecs = linalg.eig(_utils.as_lapack_dtype(self.transmat_.T))
        eigvec = np.real_if_close(eigvecs[:, np.argmax(eigvals)])
        return eigvec / eigvec.sum()

    def _fit_scaling(self, X):
        frameprob = self._compute_likelihood(X)
        log_prob, fwdlattice, scaling_factors = _hmmc.forward_scaling(
            self.startprob_, self.transmat_, frameprob
        )
        bwdlattice = _hmmc.backward_scaling(
            self.startprob_, self.transmat_, frameprob, scaling_factors
        )
        posteriors = self._compute_posteriors_scaling(fwdlattice, bwdlattice)
        return frameprob, log_prob, posteriors, fwdlattice, bwdlattice

    def _fit_log(self, X, *, underflow=None):
        log_frameprob = self._compute_log_likelihood(X)
        log_prob, fwdlattice = _hmmc.forward_log(
            self.startprob_, self.transmat_, log_frameprob
        )
        _raise_unless_finite(log_prob, underflow)
        bwdlattice = _hmmc.backward_log(
            self.startprob_, self.transmat_, log_frameprob
        )
        posteriors = self._compute_posteriors_log(fwdlattice, bwdlattice)
        return log_frameprob, log_prob, posteriors, fwdlattice, bwdlattice

    def _estep_inputs(self):
        """
        Return the arrays and hooks that the fit functions use.

        These are the start probabilities, the transition matrix and the
        emission hooks (log-probabilities, probabilities) that :meth:`_fit_log`
        and :meth:`_fit_scaling` use.
        """
        return (
            self.startprob_,
            self.transmat_,
            self._compute_log_likelihood,
            self._compute_likelihood,
        )

    def _do_mstep(self, stats):
        """
        Perform the M-step of EM algorithm.

        Parameters
        ----------
        stats : dict
            Sufficient statistics updated from all available samples.
        """
        # If a prior is < 1, `prior - 1 + starts['start']` can be negative.  In
        # that case maximization of (n1+e1) log p1 + ... + (ns+es) log ps under
        # the conditions sum(p) = 1 and all(p >= 0) show that the negative
        # terms can just be set to zero.
        # The ``np.where`` calls guard against updating forbidden states
        # or transitions in e.g. a left-right HMM.
        if "s" in self.params:
            startprob_ = np.maximum(
                self.startprob_prior - 1 + stats["start"], 0
            )
            self.startprob_ = np.where(self.startprob_ == 0, 0, startprob_)
            normalize(self.startprob_)
        if "t" in self.params:
            before = self.transmat_
            transmat_ = np.maximum(self.transmat_prior - 1 + stats["trans"], 0)
            self.transmat_ = np.where(before == 0, 0, transmat_)
            self._normalize_rows(
                "transmat_", self.transmat_, before, stats["trans"]
            )

    def _compute_lower_bound(self, curr_logprob):
        return curr_logprob

    def _normalize_rows(self, name, rows, before, counts):
        """
        Normalize each row of *rows*, the M-step's update of *name*, in place.

        A row that is all zeros, from *counts* that are all zeros, keeps the
        row of *before*, the value *name* had before the M-step; while fit
        runs, the indices of those rows are recorded for its warning.
        """
        # Comparisons: no floating-point flag, and a NaN row is never kept.
        empty = (rows == 0).all(axis=1) & (counts == 0).all(axis=1)
        normalize(rows, axis=1)
        if empty.any():
            rows[empty] = np.asarray(before)[empty]
            kept = self._mstep_kept
            if kept is not None:
                kept[name] = np.flatnonzero(empty).tolist()

    def _init(self, X, lengths=None):
        """
        Initialize model parameters prior to fitting.

        Parameters
        ----------
        X : array-like, shape (n_samples, n_features)
            Feature matrix of individual samples.
        """
        self._check_and_set_n_features(X)
        init = 1.0 / self.n_components
        random_state = check_random_state(self.random_state)
        if self._needs_init("s", "startprob_"):
            self.startprob_ = random_state.dirichlet(
                np.full(self.n_components, init)
            )
        if self._needs_init("t", "transmat_"):
            self.transmat_ = random_state.dirichlet(
                np.full(self.n_components, init), size=self.n_components
            )
        n_fit_scalars_per_param = self._get_n_fit_scalars_per_param()
        if n_fit_scalars_per_param is not None:
            n_fit_scalars = sum(
                n_fit_scalars_per_param[p] for p in self.params
            )
            if X.size < n_fit_scalars:
                _log.warning(
                    "Fitting a model with %d free scalar parameters with only "
                    "%d data points will result in a degenerate solution.",
                    n_fit_scalars,
                    X.size,
                )

    def _check(self):
        """
        Validate model parameters before fitting or predicting.

        It reads the model and writes nothing.

        Raises
        ------
        ValueError
            If any of the parameters are invalid, e.g. if a probability is
            negative or the rows of :attr:`startprob_` or :attr:`transmat_`
            do not sum to 1, or if a parameter is not finite.
        """
        if len(self.startprob_) != self.n_components:
            raise ValueError("startprob_ must have length n_components")
        self._check_sum_1("startprob_")

        if self.transmat_.shape != (self.n_components, self.n_components):
            raise ValueError(
                "transmat_ must have shape (n_components, n_components)"
            )
        self._check_sum_1("transmat_")

    @_logs_regularized
    def aic(self, X, lengths=None):
        """
        Akaike information criterion for the current model on the input X.

        AIC = -2*logLike + 2 * num_free_params

        https://en.wikipedia.org/wiki/Akaike_information_criterion

        Parameters
        ----------
        X : array of shape (n_samples, n_dimensions)
            The input samples.
        lengths : array-like of integers, shape (n_sequences, )
            Lengths of the individual sequences in ``X``. The sum of
            these should be ``n_samples``.

        Returns
        -------
        aic : float
            The lower the better.
        """
        n_params = sum(self._get_n_fit_scalars_per_param().values())
        return -2 * self.score(X, lengths=lengths) + 2 * n_params

    @_logs_regularized
    def bic(self, X, lengths=None):
        """
        Bayesian information criterion for the current model on the input X.

        BIC = -2*logLike + num_free_params * log(num_of_data)

        https://en.wikipedia.org/wiki/Bayesian_information_criterion

        Parameters
        ----------
        X : array of shape (n_samples, n_dimensions)
            The input samples.
        lengths : array-like of integers, shape (n_sequences, )
            Lengths of the individual sequences in ``X``. The sum of
            these should be ``n_samples``.

        Returns
        -------
        bic : float
            The lower the better.
        """
        n_params = sum(self._get_n_fit_scalars_per_param().values())
        return -2 * self.score(X, lengths=lengths) + n_params * np.log(len(X))


_BaseHMM = BaseHMM  # Backcompat name, will be deprecated in the future.


class VariationalBaseHMM(_AbstractHMM):
    """
    Base class for Hidden Markov Models learned via Variational Bayes.

    Its subclasses document the parameters, the Dirichlet priors
    ``startprob_prior`` and ``transmat_prior`` included.
    """

    def __init__(
        self,
        n_components=1,
        startprob_prior=None,
        transmat_prior=None,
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
        super().__init__(
            n_components=n_components,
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

        self.startprob_prior = startprob_prior
        self.transmat_prior = transmat_prior
        # fit gives this monitor the model's n_iter, tol and verbose; one
        # assigned to monitor_ later is used as it is.
        self.monitor_ = self._own_monitor = ConvergenceMonitor(
            self.tol, self.n_iter, self.verbose
        )

    startprob_prior_ = _ConvertedAttribute(np.asarray)
    startprob_posterior_ = _ConvertedAttribute(np.asarray)
    transmat_prior_ = _ConvertedAttribute(np.asarray)
    transmat_posterior_ = _ConvertedAttribute(np.asarray)
    startprob_ = _ConvertedAttribute(np.asarray)
    transmat_ = _ConvertedAttribute(np.asarray)
    _mstep_values = (
        ("s", "startprob_posterior_"),
        ("s", "startprob_"),
        ("t", "transmat_posterior_"),
        ("t", "transmat_"),
    )

    def _init(self, X, lengths=None):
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
        self._check_and_set_n_features(X)
        nc = self.n_components
        uniform_prior = 1 / nc
        random_state = check_random_state(self.random_state)
        if self._needs_init("s", "startprob_posterior_") or self._needs_init(
            "s", "startprob_prior_"
        ):
            if self.startprob_prior is None:
                startprob_init = uniform_prior
            else:
                startprob_init = self.startprob_prior

            self.startprob_prior_ = np.full(nc, startprob_init)
            assert lengths is not None  # fit passes them
            self.startprob_posterior_ = random_state.dirichlet(
                np.full(nc, uniform_prior)
            ) * len(lengths)

        if self._needs_init("t", "transmat_posterior_") or self._needs_init(
            "t", "transmat_prior_"
        ):
            if self.transmat_prior is None:
                transmat_init = uniform_prior
            else:
                transmat_init = self.transmat_prior
            self.transmat_prior_ = np.full((nc, nc), transmat_init)
            self.transmat_posterior_ = random_state.dirichlet(
                np.full(nc, uniform_prior), size=nc
            )
            assert lengths is not None  # fit passes them
            self.transmat_posterior_ *= sum(lengths) / nc

        n_fit_scalars_per_param = self._get_n_fit_scalars_per_param()
        if n_fit_scalars_per_param is not None:
            n_fit_scalars = sum(
                n_fit_scalars_per_param[p] for p in self.params
            )
            if X.size < n_fit_scalars:
                _log.warning(
                    "Fitting a model with %d free scalar parameters with only "
                    "%d data points will result in a degenerate solution.",
                    n_fit_scalars,
                    X.size,
                )

    # For Variational Inference, we compute the forward/backward algorithm
    # using subnormalized probabilities.
    def _fit_scaling(self, X):
        frameprob = self._compute_subnorm_likelihood(X)
        logprob, fwdlattice, scaling_factors = _hmmc.forward_scaling(
            self.startprob_subnorm_, self.transmat_subnorm_, frameprob
        )

        bwdlattice = _hmmc.backward_scaling(
            self.startprob_subnorm_,
            self.transmat_subnorm_,
            frameprob,
            scaling_factors,
        )
        posteriors = self._compute_posteriors_scaling(fwdlattice, bwdlattice)
        return frameprob, logprob, posteriors, fwdlattice, bwdlattice

    def _fit_log(self, X, *, underflow=None):
        framelogprob = self._compute_subnorm_log_likelihood(X)
        logprob, fwdlattice = _hmmc.forward_log(
            self.startprob_subnorm_, self.transmat_subnorm_, framelogprob
        )
        _raise_unless_finite(logprob, underflow)
        bwdlattice = _hmmc.backward_log(
            self.startprob_subnorm_, self.transmat_subnorm_, framelogprob
        )
        posteriors = self._compute_posteriors_log(fwdlattice, bwdlattice)
        return framelogprob, logprob, posteriors, fwdlattice, bwdlattice

    def _estep_inputs(self):
        """
        Return the subnormalized parameters and emission hooks for the fits.

        These are the subnormalized start probabilities and transition matrix
        and the emission hooks (log-probabilities, probabilities) that
        :meth:`_fit_log` and :meth:`_fit_scaling` use.
        """
        return (
            self.startprob_subnorm_,
            self.transmat_subnorm_,
            self._compute_subnorm_log_likelihood,
            self._compute_subnorm_likelihood,
        )

    def _check(self):
        """
        Validate the shapes of the parameters before fitting or predicting.

        It reads the model and writes nothing.

        The values are tested where they are read: those only :meth:`fit`
        reads by :meth:`_store_checked`, those only a prediction reads by
        :meth:`_check_for_prediction`.

        Raises
        ------
        ValueError
            If a prior or posterior of the start or transition
            probabilities has the wrong shape.
        """
        nc = self.n_components

        # The length only: a prediction reads neither array, and one of
        # shape (n_components, k) gives 0.3.3's results. fit tests the
        # shapes (_store_checked).
        for name in ("startprob_prior_", "startprob_posterior_"):
            value = getattr(self, name)
            if np.ndim(value) == 0 or len(value) != nc:
                raise ValueError(f"{name} must have length n_components")

        if self.transmat_prior_.shape != (nc, nc):
            raise ValueError(
                "transmat_prior_ must have shape (n_components, n_components)"
            )
        if self.transmat_posterior_.shape != (nc, nc):
            raise ValueError(
                "transmat_posterior_ must have shape "
                "(n_components, n_components)"
            )

    def _store_checked(self):
        # The priors and posteriors are read by fit alone. Their signs are
        # tested, their sums are not: they are concentrations, which a
        # fitted posterior gives summing to more than 1.
        super()._store_checked()
        # fit reads the start and transition arrays at these shapes, in the
        # E-step, the M-step and the lower bound, whatever params holds;
        # another shape broadcasts to a wrong bound or raises unnamed. With
        # one state, a number as the start prior and a transition prior of
        # shape (1,) give the fit of the documented shapes.
        nc = self.n_components
        one = nc == 1
        self._check_shape(
            "startprob_prior_",
            self.startprob_prior_,
            (nc,),
            also=[()] if one else [],
        )
        self._check_shape(
            "startprob_posterior_", self.startprob_posterior_, (nc,)
        )
        self._check_shape(
            "transmat_prior_",
            self.transmat_prior_,
            (nc, nc),
            also=[(1,)] if one else [],
        )
        self._check_shape(
            "transmat_posterior_", self.transmat_posterior_, (nc, nc)
        )
        for name in (
            "startprob_prior_",
            "startprob_posterior_",
            "transmat_prior_",
            "transmat_posterior_",
        ):
            self._check_finite(name, getattr(self, name))
        # After the finiteness tests, so that a value refused for both
        # keeps the message of the first.
        for name in (
            "startprob_prior_",
            "startprob_posterior_",
            "transmat_prior_",
            "transmat_posterior_",
        ):
            self._check_nonnegative(name, getattr(self, name))

    def _check_for_prediction(self):
        # A prediction reads startprob_ and transmat_, which fit only
        # writes, as the other models' probabilities: a row that does not
        # sum to 1 is refused, as in BaseHMM._check. The row sums come
        # after the finiteness and sign tests, so that a value refused for
        # both keeps the message of the first.
        super()._check_for_prediction()
        for name in ("startprob_", "transmat_"):
            value = getattr(self, name)
            self._check_finite(name, value)
            self._check_nonnegative(name, value)
        for name in ("startprob_", "transmat_"):
            self._check_sum_1(name)

    def _compute_subnorm_likelihood(self, X):
        if (
            self._compute_subnorm_log_likelihood  # prevent recursion
            != __class__._compute_subnorm_log_likelihood.__get__(self)
        ):
            return np.exp(self._compute_subnorm_log_likelihood(X))
        raise NotImplementedError("Must be overridden in subclass")

    def _compute_subnorm_log_likelihood(self, X):
        if (
            self._compute_subnorm_likelihood  # prevent recursion
            != __class__._compute_subnorm_likelihood.__get__(self)
        ):
            return np.log(self._compute_subnorm_likelihood(X))
        raise NotImplementedError("Must be overridden in subclass")

    def _accumulate_sufficient_statistics_scaling(
        self, stats, X, lattice, posteriors, fwdlattice, bwdlattice
    ):
        """
        Implement `_accumulate_sufficient_statistics`.

        For ``implementation = "scaling"``.
        """
        stats["nobs"] += 1
        if "s" in self.params:
            stats["start"] += posteriors[0]
        if "t" in self.params:
            n_samples, _ = lattice.shape
            # when the sample is of length 1, it contains no transitions
            # so there is no reason to update our trans. matrix estimate
            if n_samples <= 1:
                return

            xi_sum = self._estep_xi_sum
            if xi_sum is None:
                xi_sum = _hmmc.compute_scaling_xi_sum(
                    fwdlattice, self.transmat_subnorm_, bwdlattice, lattice
                )
            stats["trans"] += xi_sum

    def _accumulate_sufficient_statistics_log(
        self, stats, X, lattice, posteriors, fwdlattice, bwdlattice
    ):
        """
        Implement `_accumulate_sufficient_statistics`.

        For ``implementation = "log"``.
        """
        stats["nobs"] += 1
        if "s" in self.params:
            stats["start"] += posteriors[0]
        if "t" in self.params:
            n_samples, _ = lattice.shape
            # when the sample is of length 1, it contains no transitions
            # so there is no reason to update our trans. matrix estimate
            if n_samples <= 1:
                return

            log_xi_sum = self._estep_xi_sum
            if log_xi_sum is None:
                log_xi_sum = _hmmc.compute_log_xi_sum(
                    fwdlattice, self.transmat_subnorm_, bwdlattice, lattice
                )
            with np.errstate(under="ignore"):
                stats["trans"] += np.exp(log_xi_sum)

    def _estep_begin(self):
        """
        Update the subnormalized model parameters.

        Called at the beginning of each iteration of fit().
        """
        startprob_log_subnorm = special.digamma(
            self.startprob_posterior_
        ) - special.digamma(self.startprob_posterior_.sum())
        self.startprob_subnorm_ = np.exp(startprob_log_subnorm)

        transmat_log_subnorm = special.digamma(
            self.transmat_posterior_
        ) - special.digamma(self.transmat_posterior_.sum(axis=1)[:, None])
        self.transmat_subnorm_ = np.exp(transmat_log_subnorm)

    def _do_mstep(self, stats):
        """
        Perform the M-step of EM algorithm.

        Parameters
        ----------
        stats : dict
            Sufficient statistics updated from all available samples.
        """
        if "s" in self.params:
            self.startprob_posterior_ = self.startprob_prior_ + stats["start"]
            # For compatability in _AbstractHMM
            self.startprob_ = _over_total(self.startprob_posterior_)
        if "t" in self.params:
            self.transmat_posterior_ = self.transmat_prior_ + stats["trans"]
            # For compatability in _AbstractHMM
            self.transmat_ = _over_row_totals(self.transmat_posterior_)

    def _is_missing(self, letter, name, mstep_runs):
        """
        Return whether the estimate *name* stays unset.

        It is not set and no M-step of this fit will set it: its *letter* is
        not in ``params``, or no iteration runs.
        """
        return not hasattr(self, name) and not (
            mstep_runs and letter in self.params
        )

    def _set_missing_estimates(self, mstep_runs):
        # The M-step's expressions, on the posteriors the fit starts with.
        if self._is_missing("s", "startprob_", mstep_runs):
            self.startprob_ = _over_total(self.startprob_posterior_)
        if self._is_missing("t", "transmat_", mstep_runs):
            self.transmat_ = _over_row_totals(self.transmat_posterior_)

    def _compute_lower_bound(self, curr_logprob):
        """
        Compute the Variational Lower Bound as currently configured.

        Following the pattern elsewhere, derived implementations should call
        this method to get the contribution of the current log_prob,
        transmat, and startprob towards the lower bound

        Parameters
        ----------
        curr_logprob : float
                       The current log probability of the data as computed at
                       the subnormalized model parameters.

        Returns
        -------
        lower_bound: float
                     Returns the computed lower bound contribution of the
                     log_prob, startprob, and transmat.
        """
        # Get the contribution from the state transitions,
        # initial probabilities, and the likelihood of the sequences
        startprob_lower_bound = -_kl.kl_dirichlet(
            self.startprob_posterior_, self.startprob_prior_
        )
        transmat_lower_bound = 0
        for i in range(self.n_components):
            transmat_lower_bound -= _kl.kl_dirichlet(
                self.transmat_posterior_[i], self.transmat_prior_[i]
            )
        return startprob_lower_bound + transmat_lower_bound + curr_logprob
