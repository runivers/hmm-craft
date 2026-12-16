import copy
import decimal
import functools
import itertools
import pickle
import re
import types
import warnings
from typing import Any, cast

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from scipy import special
from sklearn.base import clone

from hmmcraft import (
    _hmmc,  # pyright: ignore[reportAttributeAccessIssue] C++
    base,
    hmm,
    vhmm,
)
from hmmcraft.base import BaseHMM, ConvergenceMonitor
from hmmcraft.exceptions import NumericalError
from hmmcraft.utils import normalize

from .test_sequence_lengths import new_hmm


class TestMonitor:
    def test_converged_by_iterations(self):
        m = ConvergenceMonitor(tol=1e-3, n_iter=2, verbose=False)
        assert not m.converged
        m.report(-0.01)
        assert not m.converged
        m.report(-0.1)
        assert m.converged

    def test_converged_by_log_prob(self):
        m = ConvergenceMonitor(tol=1e-3, n_iter=10, verbose=False)
        for log_prob in [-0.03, -0.02, -0.01]:
            m.report(log_prob)
            assert not m.converged

        m.report(-0.0101)
        assert m.converged

    def test_reset(self):
        m = ConvergenceMonitor(tol=1e-3, n_iter=10, verbose=False)
        m.iter = 1
        m.history.append(-0.01)
        m._reset()
        assert m.iter == 0
        assert not m.history

    def test_report_first_iteration(self, capsys):
        m = ConvergenceMonitor(tol=1e-3, n_iter=10, verbose=True)
        m.report(-0.01)
        out, err = capsys.readouterr()
        assert not out
        expected = m._template.format(iter=1, log_prob=-0.01, delta=np.nan)
        assert err.splitlines() == [expected]

    def test_report(self, capsys):
        n_iter = 10
        m = ConvergenceMonitor(tol=1e-3, n_iter=n_iter, verbose=True)
        for i in reversed(range(n_iter)):
            m.report(-0.01 * i)

        out, err = capsys.readouterr()
        assert not out
        assert len(err.splitlines()) == n_iter
        assert len(m.history) == n_iter


_MONITOR_MODELS = ["CategoricalHMM", "VariationalCategoricalHMM"]
_MONITOR_X = np.random.RandomState(0).randint(0, 3, (30, 1))


def _categorical_start(model):
    """Give a ``CategoricalHMM`` its starting parameters, others nothing."""
    if isinstance(model, hmm.CategoricalHMM):
        model.startprob_ = np.array([0.6, 0.4])
        model.transmat_ = np.array([[0.7, 0.3], [0.4, 0.6]])
        model.emissionprob_ = np.array([[0.2, 0.3, 0.5], [0.5, 0.3, 0.2]])
    return model


def _monitor_model(name, **kwargs):
    """
    A two-state model of three symbols: a ``CategoricalHMM`` from set
    parameters, or a ``VariationalCategoricalHMM`` from a seeded start.
    """
    if name == "CategoricalHMM":
        return _categorical_start(
            hmm.CategoricalHMM(2, init_params="", **kwargs)
        )
    return vhmm.VariationalCategoricalHMM(
        2, n_features=3, random_state=0, **kwargs
    )


def _clone(model):
    """scikit-learn's ``clone`` of one of the models above."""
    cloned = clone(model)
    assert isinstance(
        cloned, (hmm.CategoricalHMM, vhmm.VariationalCategoricalHMM)
    )
    return cloned


def _set_after_construction(model, how, **values):
    """Set ``values`` on ``model`` with ``set_params``, by assignment, or
    on a ``clone`` with ``set_params``; return the model to fit."""
    if how == "set_params":
        return model.set_params(**values)
    if how == "assignment":
        for name, value in values.items():
            setattr(model, name, value)
        return model
    return _categorical_start(_clone(model).set_params(**values))


@pytest.mark.parametrize("how", ["set_params", "assignment", "clone"])
@pytest.mark.parametrize(
    "built, changed, expected",
    [
        pytest.param(
            {"n_iter": 2, "tol": -np.inf},
            {"n_iter": 5},
            {"n_iter": 5, "tol": -np.inf, "iter": 5},
            id="larger-n_iter",
        ),
        pytest.param(
            {"n_iter": 5, "tol": np.inf},
            {"tol": -np.inf},
            {"n_iter": 5, "tol": -np.inf, "iter": 5},
            id="tol",
        ),
        pytest.param(
            {"n_iter": 5, "tol": -np.inf},
            {"n_iter": 2},
            {"n_iter": 2, "tol": -np.inf, "iter": 2},
            id="smaller-n_iter",
        ),
    ],
)
@pytest.mark.parametrize("name", _MONITOR_MODELS)
def test_fit_uses_n_iter_and_tol_set_after_construction(
    name, built, changed, expected, how
):
    """
    ``n_iter`` and ``tol`` set after construction reach the monitor the
    constructor built: the fit runs that many iterations and the monitor
    reports those values and that it converged.
    """
    model = _set_after_construction(
        _monitor_model(name, **built), how, **changed
    )
    model.fit(_MONITOR_X)
    monitor = model.monitor_
    assert monitor.n_iter == expected["n_iter"]
    assert monitor.tol == expected["tol"]
    assert monitor.iter == expected["iter"]
    assert len(monitor.history) == expected["iter"]
    assert monitor.converged


@pytest.mark.parametrize("built, changed", [(False, True), (True, False)])
@pytest.mark.parametrize("name", _MONITOR_MODELS)
def test_fit_prints_as_verbose_set_after_construction(
    name, built, changed, capsys
):
    """``verbose`` set after construction decides whether the iterations
    are printed to stderr, one line each."""
    model = _monitor_model(name, n_iter=3, tol=-np.inf, verbose=built)
    model.set_params(verbose=changed)
    model.fit(_MONITOR_X)
    out, err = capsys.readouterr()
    assert not out
    assert len(err.splitlines()) == (3 if changed else 0)
    assert model.monitor_.verbose is changed


@pytest.mark.parametrize("name", _MONITOR_MODELS)
def test_a_fit_after_set_params_equals_the_fit_of_the_constructed_model(
    name,
):
    """A model given ``n_iter`` and ``tol`` by ``set_params`` fits as the
    model given them by its constructor: every fitted attribute equal as
    bytes, and the monitor's values and history equal."""
    model = _monitor_model(name, n_iter=1, tol=np.inf)
    model.set_params(n_iter=5, tol=-np.inf).fit(_MONITOR_X)
    expected = _monitor_model(name, n_iter=5, tol=-np.inf).fit(_MONITOR_X)

    def fitted(m):
        return {
            key: (np.asarray(value).dtype, np.asarray(value).tobytes())
            for key, value in vars(m).items()
            if key.endswith("_") and key != "monitor_"
        }

    assert fitted(model) == fitted(expected)
    for attribute in ["iter", "converged", "n_iter", "tol"]:
        assert getattr(model.monitor_, attribute) == getattr(
            expected.monitor_, attribute
        )
    assert list(model.monitor_.history) == list(expected.monitor_.history)


class _SubclassedMonitor(ConvergenceMonitor):
    """A monitor of a class other than ``ConvergenceMonitor``."""


@pytest.mark.parametrize("monitor", ["plain", "subclass", "other-model"])
@pytest.mark.parametrize("name", _MONITOR_MODELS)
def test_a_monitor_assigned_to_the_model_is_kept(name, monitor, capsys):
    """A monitor assigned to ``monitor_``, of any class or another model's,
    is used as it is: ``set_params`` of ``n_iter``, ``tol`` and
    ``verbose`` does not reach it."""
    if monitor == "plain":
        assigned = ConvergenceMonitor(-np.inf, 3, False)
    elif monitor == "subclass":
        assigned = _SubclassedMonitor(-np.inf, 3, False)
    else:
        assigned = _monitor_model(
            name, n_iter=3, tol=-np.inf, verbose=False
        ).monitor_
    model = _monitor_model(name)
    model.monitor_ = assigned
    model.set_params(n_iter=7, tol=1.0, verbose=True).fit(_MONITOR_X)
    out, err = capsys.readouterr()
    assert model.monitor_ is assigned
    assert (assigned.tol, assigned.n_iter, assigned.verbose) == (
        -np.inf,
        3,
        False,
    )
    assert assigned.iter == 3
    assert not out
    assert not err


@pytest.mark.parametrize("name", _MONITOR_MODELS)
def test_a_constructed_model_keeps_its_monitor_across_fits(name):
    """Refitting keeps the same monitor object, with its values; its
    ``history`` holds the last fit's values only."""
    model = _monitor_model(name, n_iter=3, tol=-np.inf)
    monitor = model.monitor_
    model.fit(_MONITOR_X)
    X = _MONITOR_X[::-1]
    expected = copy.deepcopy(model)
    expected.monitor_ = ConvergenceMonitor(-np.inf, 3, False)
    model.fit(X)
    expected.fit(X)
    assert model.monitor_ is monitor
    assert (monitor.tol, monitor.n_iter, monitor.verbose) == (
        -np.inf,
        3,
        False,
    )
    assert monitor.iter == 3
    assert list(monitor.history) == list(expected.monitor_.history)


@pytest.mark.parametrize("name", _MONITOR_MODELS)
def test_values_set_on_the_constructed_monitor_are_replaced_at_fit(name):
    """``n_iter`` and ``tol`` set directly on the monitor the constructor
    built are replaced by the model's at the next fit."""
    model = _monitor_model(name, n_iter=5, tol=-np.inf)
    model.monitor_.n_iter = 2
    model.monitor_.tol = 1.0
    model.fit(_MONITOR_X)
    assert model.monitor_.n_iter == 5
    assert model.monitor_.tol == -np.inf
    assert model.monitor_.iter == 5


@pytest.mark.parametrize("name", _MONITOR_MODELS)
def test_a_refused_fit_leaves_the_monitor_as_it_was(name):
    """A fit refused before its iterations leaves the monitor's values
    and history as the last fit left them."""
    model = _monitor_model(name, n_iter=3, tol=-np.inf).fit(_MONITOR_X)
    history = list(model.monitor_.history)
    model.set_params(n_iter=5)
    with pytest.raises(ValueError, match="Largest symbol is"):
        model.fit(np.array([[0], [3], [1]]))
    assert model.monitor_.n_iter == 3
    assert model.monitor_.iter == 3
    assert list(model.monitor_.history) == history


class _IterationTwoMonitor(ConvergenceMonitor):
    """A monitor whose own ``converged`` stops the loop at iteration 2."""

    @property
    def converged(self):
        return self.iter == 2


def _monitor_with(history, tol=1e-2, cls=ConvergenceMonitor):
    """A monitor of ``n_iter`` 10 whose ``history`` is set by hand."""
    monitor = cls(tol, 10, False)
    monitor.history.extend(history)
    monitor.iter = len(history)
    return monitor


_BELOW_MARGIN = np.nextafter(-(2.0**-26), -np.inf)


@pytest.mark.parametrize(
    "monitor, converged, expected",
    [
        pytest.param(
            _monitor_with([0.0, -1.0]), False, "n_iter", id="not-converged"
        ),
        pytest.param(_monitor_with([0.0, -1.0]), True, "decrease", id="fall"),
        pytest.param(
            _monitor_with([0.0, -(2.0**-26)]), True, "tol", id="at-margin"
        ),
        pytest.param(
            _monitor_with([0.0, _BELOW_MARGIN]),
            True,
            "decrease",
            id="past-margin",
        ),
        pytest.param(_monitor_with([0.0, 0.005]), True, "tol", id="gain"),
        pytest.param(_monitor_with([0.0, 0.5]), True, "n_iter", id="cap"),
        pytest.param(_monitor_with([0.0]), True, "n_iter", id="one-value"),
        pytest.param(_monitor_with([]), True, "n_iter", id="no-value"),
        pytest.param(
            _monitor_with([0.0, -1.0], tol=-np.inf),
            True,
            "n_iter",
            id="tol-minus-inf",
        ),
        pytest.param(
            _monitor_with([0.0, -1.0], tol=-0.5),
            True,
            "decrease",
            id="negative-tol",
        ),
        pytest.param(_monitor_with([np.nan, 1.0]), True, "n_iter", id="nan"),
        pytest.param(
            _monitor_with([0.0, -1.0], cls=_IterationTwoMonitor),
            True,
            "monitor",
            id="own-converged",
        ),
        pytest.param(
            _monitor_with([0.0, -1.0], cls=_SubclassedMonitor),
            True,
            "decrease",
            id="inherited-converged",
        ),
        pytest.param(
            types.SimpleNamespace(
                converged=True, history=[0.0, -1.0], tol=1e-2
            ),
            True,
            "monitor",
            id="duck-typed",
        ),
    ],
)
def test_stop_reason_reads_why_the_loop_ended(monitor, converged, expected):
    """
    The reason ``fit`` records: ``"n_iter"`` when the loop ran out or
    stopped without the tolerance met; with the package's ``converged``
    and a last gain under ``tol``, ``"decrease"`` for a fall of more than
    2**-26 (the margin of ``report``), else ``"tol"``; ``"monitor"`` when
    the monitor's class redefines ``converged`` or has none.
    """
    assert base._stop_reason(monitor, converged) == expected


@pytest.mark.parametrize("state", ["raise", "warn"])
def test_stop_reason_at_the_cap_raises_no_flag(state):
    """
    Two values of ``-inf`` at the cap: ``converged`` stops before it
    subtracts, so the reason is ``"n_iter"`` with no floating-point
    report, under ``all="raise"`` and ``all="warn"``.
    """
    monitor = _monitor_with([-np.inf, -np.inf])
    with np.errstate(all=state), warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        assert base._stop_reason(monitor, True) == "n_iter"
    assert not w


def test_decrease_margin_is_reports_margin():
    """The margin is the square root of float64's epsilon, 2**-26."""
    assert base._DECREASE_MARGIN == 2.0**-26


def _reason_from_monitor(monitor):
    """The reason ``fit`` gives, worked out from the package's monitor."""
    history = list(monitor.history)
    if len(history) >= 2 and history[-1] - history[-2] < monitor.tol:
        return "decrease" if history[-1] - history[-2] < -(2.0**-26) else "tol"
    return "n_iter"


@pytest.mark.parametrize(
    "built, monitor, expected, iterations",
    [
        pytest.param({"n_iter": 0}, None, "n_iter", 0, id="n_iter-0"),
        pytest.param({"n_iter": 1}, None, "n_iter", 1, id="n_iter-1"),
        pytest.param(
            {"n_iter": 5, "tol": -np.inf}, None, "n_iter", 5, id="cap"
        ),
        pytest.param({"n_iter": 50, "tol": np.inf}, None, "tol", 2, id="tol"),
        pytest.param(
            {"n_iter": 2, "tol": np.inf},
            None,
            "tol",
            2,
            id="cap-and-tol",
        ),
        pytest.param(
            {"n_iter": 7, "tol": -np.inf},
            ConvergenceMonitor(np.inf, 3, False),
            "tol",
            2,
            id="assigned-monitor-tol",
        ),
        pytest.param(
            {"n_iter": 7, "tol": -np.inf},
            _IterationTwoMonitor(-np.inf, 7, False),
            "monitor",
            2,
            id="own-converged",
        ),
    ],
)
@pytest.mark.parametrize("name", _MONITOR_MODELS)
def test_fit_sets_stop_reason(name, built, monitor, expected, iterations):
    """
    After ``fit``, ``stop_reason_`` says why the iterations ended, as
    ``monitor_.history`` and the monitor's own ``tol`` give it; the
    tolerance wins at the cap; ``monitor_.iter`` is the number run.
    """
    model = _monitor_model(name, **built)
    if monitor is not None:
        model.monitor_ = copy.deepcopy(monitor)
    model.fit(_MONITOR_X)
    assert model.stop_reason_ == expected
    assert model.monitor_.iter == iterations
    if expected != "monitor":
        assert model.stop_reason_ == _reason_from_monitor(model.monitor_)


@pytest.mark.parametrize("name", _MONITOR_MODELS)
def test_a_refit_replaces_the_stop_reason(name):
    """A second ``fit`` replaces the reason of the first."""
    model = _monitor_model(name, n_iter=50, tol=np.inf).fit(_MONITOR_X)
    assert model.stop_reason_ == "tol"
    model.set_params(n_iter=0).fit(_MONITOR_X)
    assert model.stop_reason_ == "n_iter"
    assert model.monitor_.iter == 0


class _ScriptedBoundHMM(hmm.CategoricalHMM):
    """A ``CategoricalHMM`` whose value at each iteration is scripted."""

    script: tuple[float, ...] = ()

    def _compute_lower_bound(self, curr_logprob):
        return self.script[self.monitor_.iter]


@pytest.mark.parametrize(
    "script, expected",
    [((0.0, -1.0), "decrease"), ((0.0, -1e-9), "tol")],
    ids=["decrease", "within-margin"],
)
def test_fit_reports_a_decrease(script, expected):
    """
    A fit whose value falls by more than 2**-26 at its second iteration
    stops there with ``"decrease"``; a smaller fall gives ``"tol"``. The
    E- and M-steps run as usual; only the values are scripted.
    """
    model = _categorical_start(_ScriptedBoundHMM(2, init_params=""))
    model.script = script
    model.fit(_MONITOR_X)
    assert model.stop_reason_ == expected
    assert model.monitor_.iter == 2
    assert model.stop_reason_ == _reason_from_monitor(model.monitor_)


@pytest.mark.parametrize("name", _MONITOR_MODELS)
def test_a_refused_fit_leaves_no_stop_reason(name):
    """A fit refused after it accepted ``X``'s shape removes the reason
    of the last fit and sets none."""
    model = _monitor_model(name, n_iter=3).fit(_MONITOR_X)
    assert hasattr(model, "stop_reason_")
    with pytest.raises(ValueError, match="Largest symbol is"):
        model.fit(np.array([[0], [3], [1]]))
    assert not hasattr(model, "stop_reason_")


@pytest.mark.parametrize("copier", ["pickle", "deepcopy"])
@pytest.mark.parametrize("name", _MONITOR_MODELS)
def test_a_pickled_or_copied_model_follows_its_parameters(name, copier):
    """A pickled or deep-copied model keeps the monitor its constructor
    built as its own: ``set_params`` reaches it."""
    model = _monitor_model(name, n_iter=2, tol=-np.inf).fit(_MONITOR_X)
    if copier == "pickle":
        copied = pickle.loads(pickle.dumps(model))
    else:
        copied = copy.deepcopy(model)
    assert copied.monitor_ is vars(copied)["_own_monitor"]
    copied.set_params(n_iter=5).fit(_MONITOR_X)
    assert copied.monitor_.n_iter == 5
    assert copied.monitor_.iter == 5


@pytest.mark.parametrize("name", _MONITOR_MODELS)
def test_a_model_pickled_without_its_monitor_mark_keeps_the_monitor(name):
    """A model pickled by a version that did not mark the constructor's
    monitor keeps the monitor it was pickled with, whatever ``set_params``
    says; a ``clone`` of it follows its parameters."""
    fitted = _monitor_model(name, n_iter=2, tol=-np.inf).fit(_MONITOR_X)
    state = pickle.loads(pickle.dumps(fitted)).__getstate__()
    state.pop("_own_monitor", None)
    loaded = type(fitted).__new__(type(fitted))
    loaded.__setstate__(state)
    monitor = loaded.monitor_
    loaded.set_params(n_iter=5).fit(_MONITOR_X)
    assert loaded.monitor_ is monitor
    assert monitor.n_iter == 2
    assert monitor.iter == 2
    cloned = _categorical_start(_clone(loaded)).fit(_MONITOR_X)
    assert cloned.monitor_.n_iter == 5
    assert cloned.monitor_.iter == 5


class StubHMM(BaseHMM):
    """An HMM with hardcoded observation probabilities."""

    log_frameprob: np.ndarray
    frameprob: np.ndarray

    def _compute_log_likelihood(self, X):
        return self.log_frameprob


class TestBaseAgainstWikipedia:
    def setup_method(self, method):
        # Example from http://en.wikipedia.org/wiki/Forward-backward_algorithm
        self.frameprob = np.asarray(
            [[0.9, 0.2], [0.9, 0.2], [0.1, 0.8], [0.9, 0.2], [0.9, 0.2]]
        )
        self.log_frameprob = np.log(self.frameprob)
        h = StubHMM(2)
        h.transmat_ = [[0.7, 0.3], [0.3, 0.7]]
        h.startprob_ = [0.5, 0.5]
        h.log_frameprob = self.log_frameprob
        h.frameprob = self.frameprob
        self.hmm = h

    def test_do_forward_scaling_pass(self):
        log_prob, fwdlattice, _scaling_factors = _hmmc.forward_scaling(
            self.hmm.startprob_, self.hmm.transmat_, self.frameprob
        )
        ref_log_prob = -3.3725
        assert round(log_prob, 4) == ref_log_prob
        reffwdlattice = np.exp(
            [
                [0.4500, 0.1000],
                [0.3105, 0.0410],
                [0.0230, 0.0975],
                [0.0408, 0.0150],
                [0.0298, 0.0046],
            ]
        )
        assert_allclose(np.exp(fwdlattice), reffwdlattice, 4)

    def test_do_forward_pass(self):
        log_prob, fwdlattice = _hmmc.forward_log(
            self.hmm.startprob_, self.hmm.transmat_, self.log_frameprob
        )

        ref_log_prob = -3.3725
        assert round(log_prob, 4) == ref_log_prob
        reffwdlattice = np.array(
            [
                [0.4500, 0.1000],
                [0.3105, 0.0410],
                [0.0230, 0.0975],
                [0.0408, 0.0150],
                [0.0298, 0.0046],
            ]
        )
        assert_allclose(np.exp(fwdlattice), reffwdlattice, 4)

    def test_do_backward_scaling_pass(self):
        _log_prob, _fwdlattice, scaling_factors = _hmmc.forward_scaling(
            self.hmm.startprob_, self.hmm.transmat_, self.frameprob
        )
        bwdlattice = _hmmc.backward_scaling(
            self.hmm.startprob_,
            self.hmm.transmat_,
            self.frameprob,
            scaling_factors,
        )
        refbwdlattice = np.array(
            [
                [0.0661, 0.0455],
                [0.0906, 0.1503],
                [0.4593, 0.2437],
                [0.6900, 0.4100],
                [1.0000, 1.0000],
            ]
        )
        scaling_factors = np.cumprod(scaling_factors[::-1])[::-1]
        bwdlattice_scaled = bwdlattice / scaling_factors[:, None]
        # Answer will be equivalent when the scaling factor is accounted for
        assert_allclose(bwdlattice_scaled, refbwdlattice, 4)

    def test_do_backward_log_pass(self):
        bwdlattice = _hmmc.backward_log(
            self.hmm.startprob_, self.hmm.transmat_, self.log_frameprob
        )
        refbwdlattice = np.array(
            [
                [0.0661, 0.0455],
                [0.0906, 0.1503],
                [0.4593, 0.2437],
                [0.6900, 0.4100],
                [1.0000, 1.0000],
            ]
        )
        assert_allclose(np.exp(bwdlattice), refbwdlattice, 4)

    def test_do_viterbi_pass(self):
        log_prob, state_sequence = _hmmc.viterbi(
            self.hmm.startprob_, self.hmm.transmat_, self.log_frameprob
        )
        refstate_sequence = [0, 0, 1, 0, 0]
        assert_allclose(state_sequence, refstate_sequence)
        ref_log_prob = -4.4590
        assert round(log_prob, 4) == ref_log_prob

    def test_score_samples(self):
        # ``StubHMM` ignores the values in ```X``, so we just pass in an
        # array of the appropriate shape.
        log_prob, posteriors = self.hmm.score_samples(self.log_frameprob)
        assert_allclose(posteriors.sum(axis=1), np.ones(len(posteriors)))
        ref_log_prob = -3.3725
        assert round(log_prob, 4) == ref_log_prob
        refposteriors = np.array(
            [
                [0.8673, 0.1327],
                [0.8204, 0.1796],
                [0.3075, 0.6925],
                [0.8204, 0.1796],
                [0.8673, 0.1327],
            ]
        )
        assert_allclose(posteriors, refposteriors, atol=1e-4)

    def test_generate_samples(self):
        _X0, Z0 = self.hmm.sample(n_samples=10)
        _X, Z = self.hmm.sample(n_samples=10, currstate=Z0[-1])
        assert len(Z0) == len(Z) == 10
        assert Z[0] == Z0[-1]

    @pytest.mark.parametrize("n_samples", [0, -1, np.array(0), 0.5, False])
    def test_sample_refuses_fewer_than_one(self, n_samples):
        """``sample`` draws at least one sample."""
        with pytest.raises(ValueError, match="n_samples must be at least 1"):
            self.hmm.sample(n_samples)

    def test_sample_float_keeps_type_error(self):
        """A float count of at least 1 fails where it did before."""
        with pytest.raises(TypeError):
            self.hmm.sample(2.0)  # pyright: ignore[reportArgumentType] float

    @pytest.mark.parametrize(
        "n_samples, length",
        [
            (1, 1),
            (True, 1),
            (np.int64(1), 1),
            (np.array(1), 1),
            (np.array(True), 1),
            (np.True_, 1),
            (np.array(2, dtype=object), 2),
            (np.array(3), 3),
        ],
    )
    def test_sample_count_as_given(self, n_samples, length):
        """
        A count of at least 1 draws what the integer draws, whatever type
        holds it.
        """
        X, Z = self.hmm.sample(n_samples, random_state=0)
        X_int, Z_int = self.hmm.sample(length, random_state=0)
        assert len(X) == len(Z) == length
        assert X.tobytes() == X_int.tobytes()
        assert Z.tobytes() == Z_int.tobytes()


class TestBaseConsistentWithGMM:
    def setup_method(self, method):
        n_components = 8
        n_samples = 10

        self.log_frameprob = np.log(
            np.random.random((n_samples, n_components))
        )

        h = StubHMM(n_components)
        h.log_frameprob = self.log_frameprob

        # If startprob and transmat are uniform across all states (the
        # default), the transitions are uninformative - the model
        # reduces to a GMM with uniform mixing weights (in terms of
        # posteriors, not likelihoods).
        h.startprob_ = np.ones(n_components) / n_components
        h.transmat_ = np.ones((n_components, n_components)) / n_components

        self.hmm = h

    def test_score_samples(self):
        _log_prob, hmmposteriors = self.hmm.score_samples(self.log_frameprob)

        n_samples, n_components = self.log_frameprob.shape
        assert_allclose(hmmposteriors.sum(axis=1), np.ones(n_samples))

        norm = cast(np.ndarray, special.logsumexp(self.log_frameprob, axis=1))[
            :, np.newaxis
        ]
        gmmposteriors = np.exp(
            self.log_frameprob - np.tile(norm, (1, n_components))
        )
        assert_allclose(hmmposteriors, gmmposteriors)

    def test_decode(self):
        _log_prob, state_sequence = self.hmm.decode(self.log_frameprob)

        _n_samples, n_components = self.log_frameprob.shape
        norm = cast(np.ndarray, special.logsumexp(self.log_frameprob, axis=1))[
            :, np.newaxis
        ]
        gmmposteriors = np.exp(
            self.log_frameprob - np.tile(norm, (1, n_components))
        )
        gmmstate_sequence = gmmposteriors.argmax(axis=1)
        assert_allclose(state_sequence, gmmstate_sequence)


def test_base_hmm_attributes():
    n_components = 20
    startprob = np.random.random(n_components)
    startprob /= startprob.sum()
    transmat = np.random.random((n_components, n_components))
    transmat /= np.tile(transmat.sum(axis=1)[:, np.newaxis], (1, n_components))

    h = StubHMM(n_components)

    assert h.n_components == n_components

    h.startprob_ = startprob
    assert_allclose(h.startprob_, startprob)

    h.startprob_ = 2 * startprob
    with pytest.raises(ValueError, match="startprob_ must sum to 1"):
        h._check()
    h.startprob_ = []
    with pytest.raises(
        ValueError, match="startprob_ must have length n_components"
    ):
        h._check()
    h.startprob_ = np.zeros((n_components - 2, 2))
    with pytest.raises(
        ValueError, match="startprob_ must have length n_components"
    ):
        h._check()

    h.startprob_ = startprob
    h.transmat_ = transmat
    assert_allclose(h.transmat_, transmat)
    h.transmat_ = 2 * transmat
    with pytest.raises(ValueError, match="transmat_ rows must sum to 1"):
        h._check()
    h.transmat_ = []
    with pytest.raises(
        ValueError,
        match=re.escape(
            "transmat_ must have shape (n_components, n_components)"
        ),
    ):
        h._check()
    h.transmat_ = np.zeros((n_components - 2, n_components))
    with pytest.raises(
        ValueError,
        match=re.escape(
            "transmat_ must have shape (n_components, n_components)"
        ),
    ):
        h._check()

    # Rows that sum to 1 with a negative entry are not distributions.
    h.transmat_ = transmat
    negative = np.zeros(n_components)
    negative[:2] = [1.5, -0.5]
    h.startprob_ = negative
    with pytest.raises(ValueError, match="startprob_"):
        h._check()
    h.startprob_ = startprob
    h.transmat_ = transmat.copy()
    h.transmat_[0] = 0
    h.transmat_[0, :2] = [1.2, -0.2]
    with pytest.raises(ValueError, match="transmat_"):
        h._check()


def _sum_check_models():
    rs = np.random.RandomState(7)
    continuous = rs.normal(size=(40, 2)) + 3 * rs.randint(0, 2, (40, 1))
    symbols = rs.randint(0, 3, (40, 1))
    counts = rs.poisson(4, (40, 3))
    multinomial = rs.multinomial(5, [0.2, 0.3, 0.5], size=40)
    cases = [
        (
            "GaussianHMM",
            lambda: hmm.GaussianHMM(2, n_iter=4, random_state=0),
            continuous,
        ),
        (
            "CategoricalHMM",
            lambda: hmm.CategoricalHMM(2, n_iter=4, random_state=0),
            symbols,
        ),
        (
            "MultinomialHMM",
            lambda: hmm.MultinomialHMM(2, 5, n_iter=4, random_state=0),
            multinomial,
        ),
        (
            "PoissonHMM",
            lambda: hmm.PoissonHMM(2, n_iter=4, random_state=0),
            counts,
        ),
    ]
    cases += [
        (
            f"GMMHMM-{cov}",
            lambda cov=cov: hmm.GMMHMM(
                2, 2, covariance_type=cov, n_iter=4, random_state=0
            ),
            continuous,
        )
        for cov in ("spherical", "diag", "full", "tied")
    ]
    return cases


SUM_CHECK_MODELS = _sum_check_models()


@pytest.mark.parametrize(
    "factory, X",
    [c[1:] for c in SUM_CHECK_MODELS],
    ids=[c[0] for c in SUM_CHECK_MODELS],
)
def test_check_of_float64_sums_does_not_call_allclose(monkeypatch, factory, X):
    """
    The check of a fitted model, whose distributions are float64, tests
    their sums without ``np.allclose``.
    """
    model = factory().fit(X)
    calls = []
    allclose = np.allclose

    def spy(*args, **kwargs):
        calls.append(args)
        return allclose(*args, **kwargs)

    monkeypatch.setattr(np, "allclose", spy)
    model._check()
    assert calls == []


def _sum_sweep():
    """
    100,001 consecutive doubles centred on each edge of ``np.allclose``'s
    default tolerance around 1, then NaN, the infinities, the two zeros, 1
    and 2.
    """
    k = np.arange(-50_000, 50_001)
    edges = [1 - (1e-08 + 1e-05), 1 + (1e-08 + 1e-05)]
    return np.concatenate(
        [edge + k * np.spacing(edge) for edge in edges]
        + [[np.nan, np.inf, -np.inf, 0.0, -0.0, 1.0, 2.0]]
    )


def test_float64_sums_to_1_equals_allclose():
    """
    On float64 sums, the sum test gives ``np.allclose(s, 1)``'s answer for
    each value of the sweep, as a scalar and as a one-element array, and for
    seeded rows of them, without a floating-point error.
    """
    values = _sum_sweep()
    assert values.size == 200_009
    expected = np.isclose(values, 1)
    with np.errstate(all="raise"):
        scalars = [base._sums_to_1(value) for value in values]
        rows = [base._sums_to_1(values[i : i + 1]) for i in range(values.size)]
    assert_array_equal(scalars, expected)
    assert_array_equal(rows, expected)
    rng = np.random.default_rng(0)
    differ = []
    for n in (1, 2, 3, 4, 7, 8, 9, 16, 17, 33):
        for _ in range(200):
            row = rng.choice(values, size=n)
            if rng.random() < 0.5:
                row[rng.random(n) < 0.7] = 1.0
            with np.errstate(all="raise"):
                got = base._sums_to_1(row)
            if got != np.allclose(row, 1):
                differ.append(row)
    assert differ == []


def _matrix(a):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", PendingDeprecationWarning)
        return np.matrix(a)


@pytest.mark.parametrize(
    "rows",
    [
        np.array([[0.5, 0.5], [0.2, 0.8]], dtype=object),
        np.array([[0.5, 0.5], [0.2, 0.7]], dtype=object),
        np.array([[2**62, 2**62, 1]]),
        np.array([[0.5, 0.5], [0.2, 0.8]], dtype=np.float32),
        np.array([decimal.Decimal("0.5")] * 2, dtype=object),
        _matrix([[0.5, 0.5], [0.2, 0.7]]),
        np.ma.array(
            [[0.5, 0.5], [0.2, 0.7]], mask=[[False, False], [True, True]]
        ),
    ],
    ids=[
        "object",
        "object-not-1",
        "int64-wrapping",
        "float32",
        "Decimal",
        "matrix",
        "masked",
    ],
)
def test_other_sums_to_1_are_allclose(rows):
    """
    A sum that is not a float64 scalar or array gets the answer, or the
    exception, of ``np.allclose(s, 1)`` under the running numpy.
    """
    s = rows.sum(axis=-1)

    def outcome(test):
        try:
            return bool(test(s))
        except (TypeError, ValueError) as exc:
            return type(exc)

    assert outcome(base._sums_to_1) == outcome(lambda s: np.allclose(s, 1))


LEFT_RIGHT_START = np.array([1.0, 0.0, 0.0])
LEFT_RIGHT_TRANSMAT = np.array(
    [[0.5, 0.5, 0.0], [0.0, 0.5, 0.5], [0.0, 0.0, 1.0]]
)


def _with(array, index, value):
    array = array.copy()
    array[index] = value
    return array


@pytest.mark.parametrize("implementation", ["scaling", "log"])
@pytest.mark.parametrize(
    "startprob, transmat",
    [
        (LEFT_RIGHT_START, LEFT_RIGHT_TRANSMAT),
        (
            np.array([1.0, -0.0, -0.0]),
            np.where(LEFT_RIGHT_TRANSMAT == 0, -0.0, LEFT_RIGHT_TRANSMAT),
        ),
        (LEFT_RIGHT_START, _with(LEFT_RIGHT_TRANSMAT, (0, 2), 5e-324)),
        (np.array([1 + 1e-9, 0.0, 0.0]), LEFT_RIGHT_TRANSMAT),
    ],
    ids=["zeros", "negative-zeros", "denormal", "start-above-1"],
)
def test_structural_zeros_fit_and_score(startprob, transmat, implementation):
    """
    A left-right model is valid: zeros (``-0.0`` too), a denormal entry and
    a start probability above 1 within the sum's tolerance are accepted;
    ``score`` is the log of the sum over every state path, and a fit keeps
    every zero at zero.
    """
    emissionprob = np.array(
        [[0.7, 0.2, 0.1], [0.1, 0.7, 0.2], [0.2, 0.1, 0.7]]
    )
    X = np.array([[0], [2], [1]])
    # Every state is visited and left, so no row of the fit is empty.
    X_fit = np.array([[0], [0], [1], [1], [2], [2]])

    def brute_force_log_likelihood(h):
        total = 0.0
        for path in itertools.product(range(3), repeat=len(X)):
            p = h.startprob_[path[0]] * h.emissionprob_[path[0], X[0, 0]]
            for t in range(1, len(X)):
                p *= (
                    h.transmat_[path[t - 1], path[t]]
                    * h.emissionprob_[path[t], X[t, 0]]
                )
            total += p
        return np.log(total)

    h = hmm.CategoricalHMM(
        3, init_params="", n_iter=5, implementation=implementation
    )
    h.startprob_ = startprob
    h.transmat_ = transmat
    h.emissionprob_ = emissionprob
    assert_allclose(h.score(X), brute_force_log_likelihood(h), rtol=1e-12)

    h.fit(X_fit)
    assert np.all(h.startprob_[startprob == 0] == 0)
    assert np.all(h.transmat_[transmat == 0] == 0)
    assert_allclose(h.score(X), brute_force_log_likelihood(h), rtol=1e-12)


def test_stationary_distribution():
    n_components = 10
    h = StubHMM(n_components)
    transmat = np.random.random((n_components, n_components))
    transmat /= np.tile(transmat.sum(axis=1)[:, np.newaxis], (1, n_components))
    h.transmat_ = transmat
    stationary = h.get_stationary_distribution()
    assert stationary.dtype == float
    assert h.get_stationary_distribution().T @ h.transmat_ == pytest.approx(
        stationary
    )


class EqualEmissionsHMM(BaseHMM):
    """An HMM whose states emit every observation with the same probability."""

    def _compute_log_likelihood(self, X):
        return np.zeros((len(X), self.n_components))


@pytest.mark.parametrize("lengths", [None, [3, 2]])
@pytest.mark.parametrize("implementation", ["scaling", "log"])
def test_map_log_prob_is_the_log_of_the_chosen_posteriors(
    implementation, lengths
):
    h = EqualEmissionsHMM(2, implementation=implementation)
    h.startprob_ = np.full(2, 0.5)
    h.transmat_ = np.full((2, 2), 0.5)

    log_prob, _ = h.decode(np.zeros((5, 1)), lengths, algorithm="map")

    # Every posterior is one half.
    assert log_prob <= 0
    assert_allclose(log_prob, 5 * np.log(0.5), rtol=1e-12)


@pytest.mark.parametrize("implementation", ["scaling", "log"])
def test_map_log_prob_sums_the_log_of_the_largest_posteriors(implementation):
    rs = np.random.RandomState(1)
    lengths = [6, 4]
    X = rs.normal(size=(10, 2)) + 2 * rs.randint(0, 2, (10, 1))
    h = hmm.GaussianHMM(
        2, "diag", init_params="", implementation=implementation
    )
    h.startprob_ = np.array([0.6, 0.4])
    h.transmat_ = np.array([[0.7, 0.3], [0.2, 0.8]])
    h.means_ = np.array([[0.0, 0.0], [2.0, 2.0]])
    h.covars_ = np.ones((2, 2))

    log_prob, states = h.decode(X, lengths, algorithm="map")

    posteriors = np.split(h.predict_proba(X, lengths), [6])
    expected = sum(np.log(p.max(axis=1)).sum() for p in posteriors)
    assert_allclose(log_prob, expected, rtol=1e-12)
    assert log_prob < 0
    assert_allclose(states, h.predict_proba(X, lengths).argmax(axis=1))


def _occupancy_cases():
    """(id, factory, X, statistic of the class holding the state mass)."""
    rs = np.random.RandomState(7)
    continuous = rs.normal(size=(40, 2)) + 3 * rs.randint(0, 2, (40, 1))
    symbols = rs.randint(0, 3, (40, 1))
    counts = rs.poisson(4, (40, 3))
    multinomial = rs.multinomial(5, [0.2, 0.3, 0.5], size=40)
    cases = [
        (
            f"GaussianHMM-{cov}",
            lambda cls=hmm.GaussianHMM, cov=cov: cls(
                2, cov, n_iter=4, random_state=0
            ),
            continuous,
            "post",
        )
        for cov in ("spherical", "diag", "full", "tied")
    ]
    cases += [
        (
            "GMMHMM",
            lambda: hmm.GMMHMM(2, 2, n_iter=4, random_state=0),
            continuous,
            "post_sum",
        ),
        (
            "PoissonHMM",
            lambda: hmm.PoissonHMM(2, n_iter=4, random_state=0),
            counts,
            "post",
        ),
        (
            "VariationalGaussianHMM",
            lambda: vhmm.VariationalGaussianHMM(2, n_iter=4, random_state=0),
            continuous,
            "post",
        ),
        (
            "CategoricalHMM",
            lambda: hmm.CategoricalHMM(2, n_iter=4, random_state=0),
            symbols,
            None,
        ),
        (
            "MultinomialHMM",
            lambda: hmm.MultinomialHMM(2, 5, n_iter=4, random_state=0),
            multinomial,
            None,
        ),
        (
            "VariationalCategoricalHMM",
            lambda: vhmm.VariationalCategoricalHMM(
                2, n_iter=4, random_state=0
            ),
            symbols,
            None,
        ),
    ]
    return cases


OCCUPANCY_CASES = _occupancy_cases()
OCCUPANCY_IDS = [case[0] for case in OCCUPANCY_CASES]
LENGTHS = [25, 15]


def _recording(model, statistic):
    """
    Make ``model`` keep what its last M-step was given: the class's own state
    mass (``statistic``) and a sum of the posteriors of the E-step.
    """
    cls = type(model)

    class Recorder(cls):
        def _accumulate_sufficient_statistics(
            self, stats, X, lattice, posteriors, fwdlattice, bwdlattice
        ):
            if getattr(self, "recorded_sum", None) is None:
                self.recorded_sum = np.zeros(self.n_components)
            self.recorded_sum += posteriors.sum(axis=0)
            super()._accumulate_sufficient_statistics(
                stats, X, lattice, posteriors, fwdlattice, bwdlattice
            )

        def _do_mstep(self, stats):
            self.recorded_stat = (
                None if statistic is None else (stats[statistic].copy())
            )
            self.recorded_posterior_sum, self.recorded_sum = (
                self.recorded_sum,
                None,
            )
            super()._do_mstep(stats)

    model.__class__ = Recorder
    return model


def _fitted_arrays(model):
    """The fitted parameters, as arrays: what fit sets beside them (the
    monitor, the occupancy, the stop reason, the count of covariances
    factored with min_covar added) is left out."""
    return {
        k: np.asarray(v)
        for k, v in vars(model).items()
        if k.endswith("_")
        and k
        not in (
            "monitor_",
            "state_occupancy_",
            "stop_reason_",
            "n_covars_regularized_",
        )
    }


@pytest.mark.parametrize(
    "case",
    [c for c in OCCUPANCY_CASES if c[3]],
    ids=[c[0] for c in OCCUPANCY_CASES if c[3]],
)
def test_state_occupancy_equals_the_last_m_step_statistic(case):
    _, factory, X, statistic = case
    model = _recording(factory(), statistic).fit(X, LENGTHS)
    assert model.state_occupancy_.tobytes() == (model.recorded_stat.tobytes())


@pytest.mark.parametrize("case", OCCUPANCY_CASES, ids=OCCUPANCY_IDS)
def test_state_occupancy_is_the_posterior_sum_for_every_model(case):
    _, factory, X, statistic = case
    model = _recording(factory(), statistic).fit(X, LENGTHS)
    assert model.state_occupancy_.shape == (2,)
    assert model.state_occupancy_.tobytes() == (
        model.recorded_posterior_sum.tobytes()
    )
    assert_allclose(model.state_occupancy_.sum(), len(X), rtol=1e-9)


@pytest.mark.parametrize("case", OCCUPANCY_CASES, ids=OCCUPANCY_IDS)
def test_state_occupancy_leaves_the_fit_unchanged(case):
    _, factory, X, statistic = case
    plain = factory().fit(X, LENGTHS)
    recorded = _recording(factory(), statistic).fit(X, LENGTHS)
    for name, value in _fitted_arrays(plain).items():
        assert value.tobytes() == _fitted_arrays(recorded)[name].tobytes()


def test_state_occupancy_absent_after_a_fit_without_iterations():
    _, factory, X, _ = OCCUPANCY_CASES[1]
    model = factory().fit(X, LENGTHS)
    assert hasattr(model, "state_occupancy_")
    model.n_iter = 0
    model.fit(X, LENGTHS)
    assert not hasattr(model, "state_occupancy_")


def _model_cases():
    """(id, factory taking n_components, X) for every model class."""
    rs = np.random.RandomState(10)
    continuous = rs.normal(size=(20, 2)) + 3 * rs.randint(0, 2, (20, 1))
    symbols = rs.randint(0, 3, (20, 1))
    counts = rs.poisson(4, (20, 3))
    multinomial = rs.multinomial(5, [0.2, 0.3, 0.5], size=20)
    return [
        (
            "GaussianHMM",
            lambda n: hmm.GaussianHMM(n, random_state=0),
            continuous,
        ),
        ("GMMHMM", lambda n: hmm.GMMHMM(n, random_state=0), continuous),
        (
            "CategoricalHMM",
            lambda n: hmm.CategoricalHMM(n, random_state=0),
            symbols,
        ),
        (
            "MultinomialHMM",
            lambda n: hmm.MultinomialHMM(n, 5, random_state=0),
            multinomial,
        ),
        ("PoissonHMM", lambda n: hmm.PoissonHMM(n, random_state=0), counts),
        (
            "VariationalCategoricalHMM",
            lambda n: vhmm.VariationalCategoricalHMM(n, random_state=0),
            symbols,
        ),
        (
            "VariationalGaussianHMM",
            lambda n: vhmm.VariationalGaussianHMM(n, random_state=0),
            continuous,
        ),
    ]


MODEL_CASES = _model_cases()
MODEL_IDS = [case[0] for case in MODEL_CASES]


@pytest.mark.parametrize("n_components", [0, -1, 0.5])
@pytest.mark.parametrize("case", MODEL_CASES, ids=MODEL_IDS)
def test_fit_refuses_n_components_below_one(case, n_components):
    """
    ``fit`` refuses an ``n_components`` less than 1 before it starts, so
    the model keeps what it held.
    """
    _, factory, X = case
    model = factory(n_components)
    before = dict(vars(model))
    with pytest.raises(ValueError, match="n_components must be at least 1"):
        model.fit(X)
    assert vars(model).keys() == before.keys()
    assert all(vars(model)[k] is v for k, v in before.items())


@pytest.mark.parametrize("n_components", [1.5, 2.0, True])
@pytest.mark.parametrize("case", MODEL_CASES, ids=MODEL_IDS)
def test_fit_n_components_not_integer_keeps_type_error(case, n_components):
    """A float or boolean number of states fails where it did before."""
    _, factory, X = case
    with pytest.raises(TypeError):
        factory(n_components).fit(X)


@pytest.mark.parametrize("n_iter", [-1, 1.5, 10.0, "10", None, True])
@pytest.mark.parametrize("case", MODEL_CASES, ids=MODEL_IDS)
def test_fit_refuses_invalid_n_iter(case, n_iter):
    """
    ``fit`` refuses an ``n_iter`` that is not a whole number of at least 0
    before it starts, naming ``n_iter`` and the value it got.
    """
    _, factory, X = case
    model = factory(2)
    model.set_params(n_iter=n_iter)
    before = dict(vars(model))
    with pytest.raises(
        ValueError,
        match=re.escape(
            f"n_iter must be a non-negative integer, got {n_iter!r}"
        ),
    ):
        model.fit(X)
    assert vars(model).keys() == before.keys()
    assert all(vars(model)[k] is v for k, v in before.items())


@pytest.mark.parametrize("case", MODEL_CASES, ids=MODEL_IDS)
def test_one_state_model_fits(case):
    """A model with one state fits and scores a finite log-likelihood."""
    _, factory, X = case
    assert np.isfinite(factory(1).fit(X).score(X))


@pytest.mark.parametrize("name", ["CategoricalHMM", "PoissonHMM"])
def test_n_components_as_zero_dim_array_fits(name):
    """
    An ``n_components`` given as a 0-d integer array fits as the integer
    does.
    """
    _, factory, X = MODEL_CASES[MODEL_IDS.index(name)]
    expected = factory(2).fit(X)
    model = factory(np.array(2)).fit(X)
    assert model.monitor_.history == expected.monitor_.history
    assert model.transmat_.tobytes() == expected.transmat_.tobytes()


@pytest.mark.parametrize(
    "call",
    [
        lambda h, X: h.fit(X),
        lambda h, X: h.score(X),
        lambda h, X: h.score_samples(X),
        lambda h, X: h.predict_proba(X),
        lambda h, X: h.decode(X, algorithm="map"),
    ],
    ids=["fit", "score", "score_samples", "predict_proba", "decode-map"],
)
def test_unknown_implementation_raises(call):
    """Every path that reads ``implementation`` names it when it is wrong."""
    h = new_hmm("foo")
    with pytest.raises(ValueError, match="implementation"):
        call(h, np.array([[0], [1]]))


def test_unknown_implementation_raises_in_variational_fit():
    """The variational models read ``implementation`` through one place."""
    model = vhmm.VariationalGaussianHMM(
        2, implementation="foo", random_state=0
    )
    X = np.random.RandomState(10).normal(size=(20, 2))
    with pytest.raises(ValueError, match="implementation"):
        model.fit(X)


def _hand_built(name):
    """
    A two-state model with every parameter set and no ``n_features``
    (``None`` for a ``VariationalCategoricalHMM``, whose constructor sets
    it).
    """
    rs = np.random.RandomState(10)
    if name.startswith("Variational"):
        if name == "VariationalCategoricalHMM":
            h = vhmm.VariationalCategoricalHMM(2, init_params="")
            h.emissionprob_prior_ = np.full((2, 3), 1 / 3)
            h.emissionprob_posterior_ = np.array(
                [[2.0, 3.0, 5.0], [5.0, 3.0, 2.0]]
            )
            h.emissionprob_ = np.array([[0.2, 0.3, 0.5], [0.5, 0.3, 0.2]])
            X = rs.randint(0, 3, (20, 1))
        else:
            h = vhmm.VariationalGaussianHMM(2, "diag", init_params="")
            h.means_prior_ = np.zeros((2, 2))
            h.means_posterior_ = np.array([[0.0, 0.0], [3.0, 3.0]])
            h.beta_prior_ = np.ones(2)
            h.beta_posterior_ = np.array([10.0, 10.0])
            h.dof_prior_ = np.full(2, 2.0)
            h.dof_posterior_ = np.array([12.0, 12.0])
            h.scale_prior_ = np.full((2, 2), 1e-3)
            h.scale_posterior_ = np.full((2, 2), 12.0)
            h.covars_ = np.ones((2, 2))
            X = rs.normal(size=(20, 2))
        h.startprob_prior_ = np.full(2, 0.5)
        h.startprob_posterior_ = np.array([6.0, 4.0])
        h.transmat_prior_ = np.full((2, 2), 0.5)
        h.transmat_posterior_ = np.array([[7.0, 3.0], [4.0, 6.0]])
    elif name == "GaussianHMM":
        h = hmm.GaussianHMM(2, init_params="")
        h.means_ = np.array([[0.0, 0.0], [3.0, 3.0]])
        h.covars_ = np.ones((2, 2))
        X = rs.normal(size=(20, 2))
    elif name == "GMMHMM":
        h = hmm.GMMHMM(2, n_mix=2, covariance_type="diag", init_params="")
        h.weights_ = np.array([[0.5, 0.5], [0.3, 0.7]])
        h.means_ = np.array(
            [[[0.0, 0.0], [1.0, 1.0]], [[3.0, 3.0], [4.0, 4.0]]]
        )
        h.covars_ = np.ones((2, 2, 2))
        X = rs.normal(size=(20, 2))
    elif name == "CategoricalHMM":
        h = hmm.CategoricalHMM(2, init_params="")
        h.emissionprob_ = np.array([[0.2, 0.3, 0.5], [0.5, 0.3, 0.2]])
        X = rs.randint(0, 3, (20, 1))
    elif name == "MultinomialHMM":
        h = hmm.MultinomialHMM(2, 5, init_params="")
        h.emissionprob_ = np.array([[0.2, 0.3, 0.5], [0.5, 0.3, 0.2]])
        X = rs.multinomial(5, [0.2, 0.3, 0.5], size=20)
    else:
        h = hmm.PoissonHMM(2, init_params="")
        h.lambdas_ = np.array([[1.0, 2.0], [4.0, 3.0]])
        X = rs.poisson(3, (20, 2))
    h.startprob_ = np.array([0.6, 0.4])
    h.transmat_ = np.array([[0.7, 0.3], [0.4, 0.6]])
    return h, X


@pytest.mark.parametrize("criterion", ["aic", "bic"])
@pytest.mark.parametrize(
    "name", ["GaussianHMM", "CategoricalHMM", "PoissonHMM"]
)
def test_aic_bic_before_n_features(name, criterion):
    """
    ``aic`` and ``bic`` of a model built by hand take the number of
    features from its emission parameter: the value equals the one after a
    ``score``, and the ``score`` leaves ``n_features`` unset.
    """
    h, X = _hand_built(name)
    before = getattr(h, criterion)(X)
    h.score(X)
    assert getattr(h, "n_features", None) is None
    assert before == getattr(h, criterion)(X)


@pytest.mark.parametrize("name", ["MultinomialHMM", "PoissonHMM", "GMMHMM"])
def test_n_features_none_is_taken_from_emissions(name):
    """
    An ``n_features`` set to ``None`` is read from the emission parameter,
    as when it is not set: the same score, and ``n_features`` stays
    ``None``.
    """
    h, X = _hand_built(name)
    expected = h.score(X)
    h, X = _hand_built(name)
    h.n_features = None
    assert h.score(X) == expected
    assert h.n_features is None


@pytest.mark.parametrize(
    "name",
    [
        "GaussianHMM",
        "GMMHMM",
        "MultinomialHMM",
        "PoissonHMM",
        "VariationalGaussianHMM",
    ],
)
def test_fit_reads_n_features_none_as_unset(name):
    """
    ``fit`` reads an ``n_features`` set to ``None`` as not set: the model
    fits, and the fit and the number of features it stores equal, byte for
    byte, those of the same model without the attribute.
    """

    def build():
        if name == "VariationalGaussianHMM":
            _, factory, X = MODEL_CASES[MODEL_IDS.index(name)]
            return factory(2), X
        h, X = _hand_built(name)
        if name == "GMMHMM":
            # A mixture component of this start loses its last weight by
            # the tenth iteration, which divides by zero.
            h.n_iter = 5
        return h, X

    expected, X = build()
    expected.fit(X)
    h, X = build()
    h.n_features = None
    h.fit(X)
    assert _fit_state(h) == _fit_state(expected)
    assert h.n_features == expected.n_features
    assert type(h.n_features) is type(expected.n_features)


def _refused_X(name, X):
    """``X`` changed so that the model fitted on ``X`` refuses it."""
    if name in ("CategoricalHMM", "VariationalCategoricalHMM"):
        return X + 3
    if name in ("MultinomialHMM", "PoissonHMM"):
        return -1 - X
    return X[:, :1]


def _refused_then_fitted(name):
    """
    ``(model, wrong, right)``: a model with ``init_params="st"`` whose
    emission parameters have three features, 50 rows of ``X`` with four
    columns, which it refuses, and 50 rows with three, which it fits.
    """
    rs = np.random.RandomState(0)
    if name == "MultinomialHMM":
        h = hmm.MultinomialHMM(
            n_components=2, n_trials=5, init_params="st", random_state=0
        )
        h.emissionprob_ = np.array([[0.1, 0.4, 0.5], [0.6, 0.3, 0.1]])
        return (
            h,
            rs.multinomial(5, [0.25] * 4, size=50),
            rs.multinomial(5, [0.2, 0.3, 0.5], size=50),
        )
    if name == "PoissonHMM":
        h = hmm.PoissonHMM(n_components=2, init_params="st", random_state=0)
        h.lambdas_ = np.array([[3.1, 1.4, 4.5], [1.6, 5.3, 0.1]])
        return h, rs.poisson(3, size=(50, 4)), rs.poisson(3, size=(50, 3))
    if name == "GMMHMM":
        h = hmm.GMMHMM(
            n_components=2, n_mix=2, init_params="st", random_state=0
        )
        h.weights_ = np.array([[0.5, 0.5], [0.5, 0.5]])
        h.means_ = rs.normal(size=(2, 2, 3))
        h.covars_ = np.ones((2, 2, 3))
    else:
        h = hmm.GaussianHMM(n_components=2, init_params="st", random_state=0)
        h.means_ = rs.normal(size=(2, 3))
        h.covars_ = np.ones((2, 3))
    return h, rs.normal(size=(50, 4)), rs.normal(size=(50, 3))


GMM_PRIORS = [
    "weights_prior",
    "means_prior",
    "means_weight",
    "covars_prior",
    "covars_weight",
]


@pytest.mark.parametrize("case", MODEL_CASES, ids=MODEL_IDS)
def test_X_check_writes_nothing(case):
    """
    The check of ``X`` against a fitted model reads it and writes nothing,
    whether it passes ``X`` or refuses it: every attribute keeps its object
    and every array its bytes.
    """
    name, factory, X = case
    model = factory(2).fit(X)
    before = dict(vars(model))
    arrays = {
        k: v.tobytes() for k, v in before.items() if isinstance(v, np.ndarray)
    }
    model._check_X(X)
    with pytest.raises(ValueError, match="X must"):
        model._check_X(_refused_X(name, X))
    assert vars(model).keys() == before.keys()
    assert all(vars(model)[k] is v for k, v in before.items())
    assert all(vars(model)[k].tobytes() == b for k, b in arrays.items())


# Each model refuses an X of the wrong width in its own words.
WIDTH_REFUSALS = {
    "MultinomialHMM": re.escape(
        "emissionprob_ must have shape (n_components, n_features)"
    ),
    "PoissonHMM": re.escape(
        "lambdas_ must have shape (n_components, n_features)"
    ),
    "GMMHMM": re.escape(
        "means_ must have shape (n_components, n_mix, n_features)"
    ),
    "GaussianHMM": "X must have n_features=",
}


@pytest.mark.parametrize("before", ["absent", None], ids=["absent", "None"])
@pytest.mark.parametrize(
    "name", ["MultinomialHMM", "PoissonHMM", "GMMHMM", "GaussianHMM"]
)
def test_fit_after_a_refused_fit_equals_a_fresh_fit(name, before):
    """
    A ``fit`` refused on ``X`` of another width leaves ``n_features`` as it
    was before the call, absent or ``None`` (a ``GaussianHMM`` keeps the
    width of its ``means_``), and the priors of a ``GMMHMM`` as the objects
    passed, the covariance priors ``None``. A ``fit`` on ``X`` of the
    model's width then equals a new model's fit, byte for byte, and leaves
    the priors as passed.
    """
    model, wrong, right = _refused_then_fitted(name)
    if before is None:
        model.n_features = None
    priors = {p: getattr(model, p) for p in GMM_PRIORS if name == "GMMHMM"}
    with pytest.raises(ValueError, match=WIDTH_REFUSALS[name]):
        model.fit(wrong)
    if name == "GaussianHMM":
        assert model.n_features == 3
    elif before is None:
        assert model.n_features is None
    else:
        assert "n_features" not in vars(model)
    for p, value in priors.items():
        assert getattr(model, p) is value
    if name == "GMMHMM":
        assert isinstance(model, hmm.GMMHMM)
        assert model.covars_prior is None
        assert model.covars_weight is None
    model.fit(right)
    fresh, _, fresh_right = _refused_then_fitted(name)
    fresh.fit(fresh_right)
    assert _fit_state(model) == _fit_state(fresh)
    assert model.n_features == fresh.n_features
    for p, value in priors.items():
        assert getattr(model, p) is value


# The models that draw their emission start from random_state themselves.
SEEDED_EMISSIONS = ["CategoricalHMM", "MultinomialHMM", "PoissonHMM"]
# Keywords that leave fit no parameter to set: the categorical models are
# given n_features, and the MultinomialHMM is given no n_trials.
_GIVEN_PARAMETERS = {
    "CategoricalHMM": {"n_features": 3},
    "VariationalCategoricalHMM": {"n_features": 3},
    "MultinomialHMM": {"n_trials": None},
}


def _model_case(name):
    """The ``MODEL_CASES`` entry of ``name``: (id, factory, X)."""
    return MODEL_CASES[MODEL_IDS.index(name)]


def _fit_and_score(model, X):
    """The state ``_fit_state`` gives after ``fit``, and the score."""
    model.fit(X)
    return _fit_state(model), _as_bytes(model.score(X))


@pytest.mark.parametrize("case", MODEL_CASES, ids=MODEL_IDS)
def test_fit_leaves_every_constructor_parameter_as_passed(case):
    """
    ``get_params()`` after ``fit`` holds, for every parameter, the object
    passed, with its bytes: ``random_state`` stays the seed, a
    ``MultinomialHMM`` built without ``n_trials`` keeps ``None`` and the
    ``GMMHMM`` priors keep their numbers and ``None``. The categorical
    models are given ``n_features``, which ``fit`` sets when it is not.
    """
    name, factory, X = case
    model = factory(2).set_params(**_GIVEN_PARAMETERS.get(name, {}))
    before = model.get_params()
    pickled = {key: pickle.dumps(value) for key, value in before.items()}
    model.fit(X)
    after = model.get_params()
    assert after.keys() == before.keys()
    for key, value in before.items():
        assert after[key] is value, key
        assert pickle.dumps(after[key]) == pickled[key], key


@pytest.mark.parametrize("case", MODEL_CASES, ids=MODEL_IDS)
def test_a_second_fit_equals_the_first(case):
    """
    A second ``fit`` of a model seeded with an int, on the same ``X``,
    equals the first, byte for byte: every fitted array, the monitor's
    history and the score.
    """
    _, factory, X = case
    model = factory(2)
    first = _fit_and_score(model, X)
    assert _fit_and_score(model, X) == first


@pytest.mark.parametrize("name", SEEDED_EMISSIONS)
def test_a_fit_after_a_refused_fit_is_a_first_fit(name):
    """
    A ``fit`` refused after its start drew (an unknown ``implementation``,
    read by the first E-step) leaves no generator behind: the next ``fit``
    equals a new model's, byte for byte.
    """
    _, factory, X = _model_case(name)
    model = factory(2).set_params(implementation="foo")
    with pytest.raises(ValueError, match="implementation"):
        model.fit(X)
    assert model.random_state == 0
    model.implementation = "log"
    assert _fit_and_score(model, X) == _fit_and_score(factory(2), X)


@pytest.mark.parametrize("name", SEEDED_EMISSIONS)
def test_sample_without_random_state_draws_from_the_seed(name):
    """
    After ``fit``, ``sample()`` without ``random_state`` of a model seeded
    with an int draws from a new generator of that seed at each call: the
    sample of ``random_state=0``, every time.
    """
    _, factory, X = _model_case(name)
    model = factory(2).fit(X)
    seeded = _as_bytes(model.sample(20, random_state=0))
    assert _as_bytes(model.sample(20)) == seeded
    assert _as_bytes(model.sample(20)) == seeded


@pytest.mark.parametrize("name", SEEDED_EMISSIONS)
def test_sample_without_random_state_advances_a_generator_passed(name):
    """
    A model given a ``RandomState`` instance draws its samples from it,
    each call where the last one stopped: two calls differ, and each equals
    the draw of a copy of the instance taken after ``fit``.
    """
    _, factory, X = _model_case(name)
    generator = np.random.RandomState(0)
    model = factory(2).set_params(random_state=generator).fit(X)
    twin = copy.deepcopy(generator)
    first, second = _as_bytes(model.sample(20)), _as_bytes(model.sample(20))
    assert first != second
    assert _as_bytes(model.sample(20, random_state=twin)) == first
    assert _as_bytes(model.sample(20, random_state=twin)) == second


@pytest.mark.parametrize("copier", ["clone", "deepcopy", "pickle"])
@pytest.mark.parametrize("name", SEEDED_EMISSIONS)
def test_a_clone_or_pickle_of_a_fitted_model_fits_as_a_new_model(name, copier):
    """
    A ``clone``, a deep copy or an unpickled copy of a fitted model seeded
    with an int carries the seed: its ``fit`` and its ``sample()`` equal a
    new model's, byte for byte.
    """
    _, factory, X = _model_case(name)
    model = factory(2).fit(X)
    if copier == "clone":
        copied = clone(model)
    elif copier == "deepcopy":
        copied = copy.deepcopy(model)
    else:
        copied = pickle.loads(pickle.dumps(model))
    assert isinstance(copied, BaseHMM)
    assert copied.random_state == 0
    new = factory(2)
    assert _fit_and_score(copied, X) == _fit_and_score(new, X)
    assert _as_bytes(copied.sample(20)) == _as_bytes(new.sample(20))


@pytest.mark.parametrize("name", SEEDED_EMISSIONS)
def test_fit_without_random_state_leaves_none_and_draws_from_numpy(name):
    """
    With ``random_state=None``, ``fit`` draws from numpy's global generator
    and leaves ``None``: two fits after the same ``np.random.seed`` are
    equal, and a ``clone`` or an unpickled copy of the fitted model holds
    ``None``.
    """
    _, factory, X = _model_case(name)
    state = np.random.get_state()
    try:
        model = factory(2).set_params(random_state=None)
        np.random.seed(0)
        first = _fit_and_score(model, X)
        assert model.random_state is None
        np.random.seed(0)
        assert _fit_and_score(model, X) == first
    finally:
        np.random.set_state(state)
    cloned = clone(model)
    assert isinstance(cloned, BaseHMM)
    assert cloned.random_state is None
    assert pickle.loads(pickle.dumps(model)).random_state is None


@pytest.mark.parametrize("name", SEEDED_EMISSIONS)
def test_a_generator_passed_as_random_state_is_kept_and_advanced(name):
    """
    A ``RandomState`` instance given as ``random_state`` stays that object,
    and ``fit`` draws from it where the last draw stopped: a second ``fit``
    starts elsewhere and differs from the first.
    """
    _, factory, X = _model_case(name)
    generator = np.random.RandomState(0)
    model = factory(2).set_params(random_state=generator)
    first = _fit_and_score(model, X)
    assert model.random_state is generator
    assert _fit_and_score(model, X) != first
    assert model.random_state is generator


EM_NAMES = [
    "GaussianHMM",
    "GMMHMM",
    "CategoricalHMM",
    "MultinomialHMM",
    "PoissonHMM",
]
# The parameters each model converts to an array when they are assigned.
CONVERTED = {
    "GaussianHMM": ["startprob_", "transmat_", "means_"],
    "GMMHMM": ["startprob_", "transmat_", "weights_", "means_", "covars_"],
    "CategoricalHMM": ["startprob_", "transmat_", "emissionprob_"],
    "MultinomialHMM": ["startprob_", "transmat_", "emissionprob_"],
    "PoissonHMM": ["startprob_", "transmat_", "lambdas_"],
}
VARIATIONAL_NAMES = ["VariationalCategoricalHMM", "VariationalGaussianHMM"]
_VARIATIONAL_TRANSITIONS = [
    "startprob_prior_",
    "startprob_posterior_",
    "transmat_prior_",
    "transmat_posterior_",
    "startprob_",
    "transmat_",
]
CONVERTED.update(
    {
        "VariationalCategoricalHMM": [
            *_VARIATIONAL_TRANSITIONS,
            "emissionprob_prior_",
            "emissionprob_posterior_",
            "emissionprob_",
        ],
        "VariationalGaussianHMM": [
            *_VARIATIONAL_TRANSITIONS,
            "means_prior_",
            "means_posterior_",
            "beta_prior_",
            "beta_posterior_",
            "dof_prior_",
            "dof_posterior_",
            "scale_prior_",
            "scale_posterior_",
        ],
    }
)
CONVERTED_CASES = [
    (name, attr)
    for name in EM_NAMES + VARIATIONAL_NAMES
    for attr in CONVERTED[name]
]
CONVERTED_IDS = [f"{name}-{attr}" for name, attr in CONVERTED_CASES]
PREDICTIONS = {
    "score": lambda h, X: h.score(X),
    "score_samples": lambda h, X: h.score_samples(X),
    "decode-viterbi": lambda h, X: h.decode(X, algorithm="viterbi"),
    "decode-map": lambda h, X: h.decode(X, algorithm="map"),
    "predict": lambda h, X: h.predict(X),
    "predict_proba": lambda h, X: h.predict_proba(X),
    "sample": lambda h, X: h.sample(5, random_state=0),
    "aic": lambda h, X: h.aic(X),
    "bic": lambda h, X: h.bic(X),
}


def _predictions(name):
    """The predictions of the model *name*: no ``aic`` or ``bic`` for a
    variational model."""
    if name in VARIATIONAL_NAMES:
        return {
            k: v for k, v in PREDICTIONS.items() if k not in ("aic", "bic")
        }
    return PREDICTIONS


PREDICTION_CASES = [
    (name, key)
    for name in EM_NAMES + VARIATIONAL_NAMES
    for key in _predictions(name)
]


def _built(name, build):
    """
    A two-state model built by hand from arrays or from lists, or fitted,
    and an ``X`` it takes.
    """
    if build == "fitted":
        _, factory, X = MODEL_CASES[MODEL_IDS.index(name)]
        return factory(2).fit(X), X
    h, X = _hand_built(name)
    if build == "lists":
        for attr in CONVERTED[name]:
            setattr(h, attr, getattr(h, attr).tolist())
    return h, X


def _record_assignments(model):
    """
    Give *model* a subclass of its class that records the name of every
    attribute assigned or deleted; return the list it records into.
    """
    names = []
    cls = type(model)

    def __setattr__(self, name, value):
        names.append(name)
        super(recording, self).__setattr__(name, value)

    def __delattr__(self, name):
        names.append(name)
        super(recording, self).__delattr__(name)

    recording = type(
        cls.__name__,
        (cls,),
        {"__setattr__": __setattr__, "__delattr__": __delattr__},
    )
    model.__class__ = recording
    return names


def _snapshot(model):
    """The model's attributes, and the bytes of those that are arrays."""
    state = dict(vars(model))
    return state, {
        k: v.tobytes() for k, v in state.items() if isinstance(v, np.ndarray)
    }


def _assert_unchanged(model, snapshot):
    """Same names in the same order, same objects, same bytes."""
    state, arrays = snapshot
    assert list(vars(model)) == list(state)
    assert all(vars(model)[k] is v for k, v in state.items())
    assert all(vars(model)[k].tobytes() == b for k, b in arrays.items())


def _as_bytes(result):
    """A prediction's result as bytes, with its dtype and shape."""
    if isinstance(result, tuple):
        return tuple(_as_bytes(r) for r in result)
    result = np.asarray(result)
    return result.dtype.str, result.shape, result.tobytes()


@pytest.mark.parametrize("build", ["arrays", "lists", "fitted"])
@pytest.mark.parametrize(
    "name, key",
    PREDICTION_CASES,
    ids=[f"{n}-{k}" for n, k in PREDICTION_CASES],
)
def test_prediction_assigns_nothing(name, key, build):
    """
    A prediction reads the model: it assigns and deletes no attribute,
    and every attribute, ``n_features`` included, keeps its object, its
    place and its bytes, on a model built by hand from arrays or from
    lists and on a fitted one.
    """
    call = PREDICTIONS[key]
    h, X = _built(name, build)
    snapshot = _snapshot(h)
    assigned = _record_assignments(h)
    call(h, X)
    assert assigned == []
    _assert_unchanged(h, snapshot)


@pytest.mark.parametrize("call", PREDICTIONS.values(), ids=PREDICTIONS.keys())
@pytest.mark.parametrize("implementation", ["log", "scaling"])
def test_prediction_on_the_fitted_data_leaves_a_mixture_model_unchanged(
    implementation, call
):
    """
    A prediction on the very array a mixture model was fitted on assigns
    nothing and leaves every attribute as it was.
    """
    _, _, X = MODEL_CASES[MODEL_IDS.index("GMMHMM")]
    h = hmm.GMMHMM(
        2, n_mix=2, implementation=implementation, random_state=0
    ).fit(X)
    snapshot = _snapshot(h)
    assigned = _record_assignments(h)
    call(h, X)
    assert assigned == []
    _assert_unchanged(h, snapshot)


REFUSED_PARAMETERS = [
    (
        "GaussianHMM",
        "startprob_",
        [1.2, -0.2],
        "startprob_ must not have negative entries",
    ),
    (
        "GaussianHMM",
        "transmat_",
        [[0.7, 0.3], [1.2, -0.2]],
        "transmat_ must not have negative entries",
    ),
    (
        "GaussianHMM",
        "means_",
        [[0.0, np.nan], [3.0, 3.0]],
        "means_ must contain only finite values",
    ),
    (
        "GMMHMM",
        "weights_",
        [[0.5, 0.6], [0.3, 0.7]],
        "weights_ rows must sum to 1",
    ),
    (
        "GMMHMM",
        "means_",
        [[0.0, 0.0], [3.0, 3.0]],
        r"means_ must have shape \(n_components, n_mix, n_features\)",
    ),
    (
        "CategoricalHMM",
        "emissionprob_",
        [[1.2, -0.1, -0.1], [0.5, 0.3, 0.2]],
        "emissionprob_ must not have negative entries",
    ),
    (
        "CategoricalHMM",
        "emissionprob_",
        [[np.nan, 0.5, 0.5], [0.5, 0.3, 0.2]],
        "emissionprob_ rows must sum to 1",
    ),
    (
        "MultinomialHMM",
        "emissionprob_",
        [[1.2, -0.1, -0.1], [0.5, 0.3, 0.2]],
        "emissionprob_ must not have negative entries",
    ),
    (
        "MultinomialHMM",
        "emissionprob_",
        [[np.nan, 0.5, 0.5], [0.5, 0.3, 0.2]],
        "emissionprob_ rows must sum to 1",
    ),
    (
        "MultinomialHMM",
        "emissionprob_",
        [[0.3, 0.3, 0.3], [0.5, 0.3, 0.2]],
        "emissionprob_ rows must sum to 1",
    ),
    (
        "PoissonHMM",
        "lambdas_",
        [[1.0, -2.0], [4.0, 3.0]],
        "lambdas_ must not have negative entries",
    ),
    (
        "PoissonHMM",
        "lambdas_",
        [[1.0, np.nan], [4.0, 3.0]],
        "lambdas_ must contain only finite values",
    ),
    (
        "PoissonHMM",
        "lambdas_",
        [[1.0, np.inf], [4.0, 3.0]],
        "lambdas_ must contain only finite values",
    ),
    (
        "VariationalCategoricalHMM",
        "transmat_",
        [[1.2, -0.2], [0.4, 0.6]],
        "transmat_ must not have negative entries",
    ),
    (
        "VariationalCategoricalHMM",
        "startprob_",
        [np.inf, 0.4],
        "startprob_ must contain only finite values",
    ),
    (
        "VariationalCategoricalHMM",
        "emissionprob_",
        [[np.nan, 0.5, 0.5], [0.5, 0.3, 0.2]],
        "emissionprob_ must contain only finite values",
    ),
    (
        "VariationalCategoricalHMM",
        "startprob_prior_",
        0.5,
        "startprob_prior_ must have length n_components",
    ),
    (
        "VariationalCategoricalHMM",
        "startprob_posterior_",
        [6.0],
        "startprob_posterior_ must have length n_components",
    ),
    (
        "VariationalCategoricalHMM",
        "transmat_prior_",
        [1.0, 2.0],
        r"transmat_prior_ must have shape \(n_components, n_components\)",
    ),
    (
        "VariationalCategoricalHMM",
        "emissionprob_",
        [[1.2, -0.1, -0.1], [0.5, 0.3, 0.2]],
        "emissionprob_ must not have negative entries",
    ),
    (
        "VariationalGaussianHMM",
        "startprob_",
        [1.2, -0.2],
        "startprob_ must not have negative entries",
    ),
    (
        "VariationalGaussianHMM",
        "transmat_",
        [[0.7, 0.3], [np.nan, 0.6]],
        "transmat_ must contain only finite values",
    ),
    (
        "VariationalGaussianHMM",
        "means_posterior_",
        [[0.0, np.nan], [3.0, 3.0]],
        "means_posterior_ must not contain NaN",
    ),
    (
        "VariationalGaussianHMM",
        "covars_",
        [[1.0, np.nan], [1.0, 1.0]],
        "covars_ must not contain NaN",
    ),
    (
        "VariationalCategoricalHMM",
        "startprob_",
        [0.5, 0.6],
        r"startprob_ must sum to 1 \(got 1\.1000\)",
    ),
    (
        "VariationalCategoricalHMM",
        "transmat_",
        [[0.5, 0.6], [0.4, 0.6]],
        "transmat_ rows must sum to 1",
    ),
    (
        "VariationalCategoricalHMM",
        "emissionprob_",
        [[0.2, 0.3, 0.6], [0.5, 0.3, 0.2]],
        "emissionprob_ rows must sum to 1",
    ),
    (
        "VariationalGaussianHMM",
        "startprob_",
        [0.5, 0.4],
        "startprob_ must sum to 1",
    ),
    (
        "VariationalGaussianHMM",
        "transmat_",
        [[0.7, 0.2], [0.4, 0.6]],
        "transmat_ rows must sum to 1",
    ),
    (
        "VariationalGaussianHMM",
        "means_posterior_",
        [[0.0, np.inf], [3.0, 3.0]],
        "means_posterior_ must contain only finite values",
    ),
    (
        "VariationalGaussianHMM",
        "covars_",
        [[1.0, np.inf], [1.0, 1.0]],
        "covars_ must contain only finite values",
    ),
    (
        "VariationalGaussianHMM",
        "transmat_",
        [[0.5, -0.1], [0.4, 0.6]],
        "transmat_ must not have negative entries",
    ),
    (
        "VariationalCategoricalHMM",
        "emissionprob_",
        [[0.5, -0.1, 0.2], [0.5, 0.3, 0.2]],
        "emissionprob_ must not have negative entries",
    ),
]
REFUSED_IDS = [
    "GaussianHMM-negative-startprob_",
    "GaussianHMM-negative-transmat_",
    "GaussianHMM-nan-means_",
    "GMMHMM-unnormalized-weights_",
    "GMMHMM-2-D-means_",
    "CategoricalHMM-negative-emissionprob_",
    "CategoricalHMM-nan-emissionprob_",
    "MultinomialHMM-negative-emissionprob_",
    "MultinomialHMM-nan-emissionprob_",
    "MultinomialHMM-unnormalized-emissionprob_",
    "PoissonHMM-negative-lambdas_",
    "PoissonHMM-nan-lambdas_",
    "PoissonHMM-inf-lambdas_",
    "VariationalCategoricalHMM-negative-transmat_",
    "VariationalCategoricalHMM-inf-startprob_",
    "VariationalCategoricalHMM-nan-emissionprob_",
    "VariationalCategoricalHMM-scalar-startprob_prior_",
    "VariationalCategoricalHMM-short-startprob_posterior_",
    "VariationalCategoricalHMM-row-transmat_prior_",
    "VariationalCategoricalHMM-negative-emissionprob_",
    "VariationalGaussianHMM-negative-startprob_",
    "VariationalGaussianHMM-nan-transmat_",
    "VariationalGaussianHMM-nan-means_posterior_",
    "VariationalGaussianHMM-nan-covars_",
    "VariationalCategoricalHMM-unnormalized-startprob_",
    "VariationalCategoricalHMM-unnormalized-transmat_",
    "VariationalCategoricalHMM-unnormalized-emissionprob_",
    "VariationalGaussianHMM-unnormalized-startprob_",
    "VariationalGaussianHMM-unnormalized-transmat_",
    "VariationalGaussianHMM-inf-means_posterior_",
    "VariationalGaussianHMM-inf-covars_",
    "VariationalGaussianHMM-negative-unnormalized-transmat_",
    "VariationalCategoricalHMM-negative-unnormalized-emissionprob_",
]


@pytest.mark.parametrize(
    "name, attr, value, match", REFUSED_PARAMETERS, ids=REFUSED_IDS
)
@pytest.mark.parametrize("method", ["score", "decode", "sample"])
def test_refused_prediction_assigns_nothing(name, attr, value, match, method):
    """
    A prediction refuses an invalid parameter, naming it, and raises before
    it has assigned anything.
    """
    h, X = _hand_built(name)
    setattr(h, attr, np.array(value))
    snapshot = _snapshot(h)
    assigned = _record_assignments(h)
    if method == "sample":
        call = functools.partial(h.sample, 5, random_state=0)
    else:
        call = functools.partial(getattr(h, method), X)
    with pytest.raises(ValueError, match=match):
        call()
    assert assigned == []
    _assert_unchanged(h, snapshot)


@pytest.mark.parametrize("method", ["score", "decode", "sample"])
@pytest.mark.parametrize("offset", [0.9, -0.9, 1.1, -1.1])
@pytest.mark.parametrize(
    "name, attr",
    [
        ("VariationalCategoricalHMM", "startprob_"),
        ("VariationalCategoricalHMM", "transmat_"),
        ("VariationalCategoricalHMM", "emissionprob_"),
        ("VariationalGaussianHMM", "startprob_"),
        ("VariationalGaussianHMM", "transmat_"),
    ],
)
def test_prediction_takes_rows_within_the_sum_tolerance(
    name, attr, offset, method
):
    """
    A variational prediction takes a row whose sum differs from 1 by less
    than the sum test's tolerance (``np.allclose``'s defaults at 1,
    ``1e-08 + 1e-05``) and refuses one off by more, naming it.
    """
    h, X = _hand_built(name)
    value = np.array(getattr(h, attr), dtype=float)
    value.flat[0] += offset * (1e-08 + 1e-05)
    setattr(h, attr, value)
    if method == "sample":
        call = functools.partial(h.sample, 5, random_state=0)
    else:
        call = functools.partial(getattr(h, method), X)
    if abs(offset) > 1:
        with pytest.raises(ValueError, match=f"{attr} (rows )?must sum to 1"):
            call()
        return
    result = call()
    if method == "score":
        assert np.isfinite(result)
    elif method == "decode":
        assert np.isfinite(result[0])
    else:
        assert len(result[0]) == 5


FIT_ONLY_VALUES = [
    ("VariationalCategoricalHMM", "startprob_prior_", [np.nan, 0.5]),
    (
        "VariationalCategoricalHMM",
        "transmat_posterior_",
        [[7.0, -3.0], [4.0, 6.0]],
    ),
    (
        "VariationalCategoricalHMM",
        "emissionprob_posterior_",
        [[np.inf, 3.0, 5.0], [5.0, 3.0, 2.0]],
    ),
    ("VariationalGaussianHMM", "dof_prior_", [-0.3, 2.0]),
    ("VariationalGaussianHMM", "beta_posterior_", [np.nan, 10.0]),
    ("VariationalGaussianHMM", "beta_posterior_", [np.inf, 10.0]),
    ("VariationalGaussianHMM", "scale_prior_", [[np.nan, 1e-3], [1e-3, 1e-3]]),
    ("VariationalGaussianHMM", "startprob_prior_", 0.5),
    ("VariationalGaussianHMM", "startprob_prior_", [0.5]),
    ("VariationalGaussianHMM", "startprob_posterior_", [6.0]),
    ("VariationalGaussianHMM", "transmat_prior_", [1.0, 2.0]),
    ("VariationalGaussianHMM", "transmat_prior_", [[1.0], [2.0]]),
    ("VariationalGaussianHMM", "transmat_posterior_", [1.0, 1.0]),
    ("VariationalCategoricalHMM", "startprob_prior_", [[0.5], [0.5]]),
    ("VariationalCategoricalHMM", "startprob_posterior_", [[6.0], [4.0]]),
    ("GaussianHMM", "covars_prior", [[[1.0]], [[1.0]]]),
    ("GaussianHMM", "covars_weight", [1.0, 2.0]),
    ("GaussianHMM", "means_prior", [[[0.0, 0.0]]]),
]


def _shape_id(attr, value):
    """
    ``-shape-<dims>`` for a start or transition prior or posterior not of
    its two-state shape, ``-shape-scalar`` for a number; ``""`` otherwise.
    """
    documented = {"startprob": (2,), "transmat": (2, 2)}
    shape = np.shape(value)
    if documented.get(attr.split("_")[0], shape) == shape:
        return ""
    return "-shape-" + ("x".join(map(str, shape)) or "scalar")


FIT_ONLY_IDS = [
    f"{name}-{attr}"
    + ("-inf" if np.isinf(np.asarray(value, dtype=float)).any() else "")
    + _shape_id(attr, value)
    for name, attr, value in FIT_ONLY_VALUES
]


def _sign_id(value):
    """``-zero`` for a value whose smallest entry is 0, else ``-negative``."""
    return "-zero" if np.min(value) == 0 else "-negative"


# Values fit refuses by their signs.
FIT_ONLY_SIGNS = [
    ("VariationalGaussianHMM", "beta_posterior_", [0.0, 10.0]),
    ("VariationalCategoricalHMM", "startprob_posterior_", [-1.0, 4.0]),
    (
        "VariationalCategoricalHMM",
        "emissionprob_prior_",
        [[-0.3, 1 / 3, 1 / 3], [1 / 3, 1 / 3, 1 / 3]],
    ),
    ("VariationalGaussianHMM", "scale_prior_", [[-1e-3, 1e-3], [1e-3, 1e-3]]),
]


@pytest.mark.parametrize(
    "name, attr, value",
    FIT_ONLY_VALUES + FIT_ONLY_SIGNS,
    ids=FIT_ONLY_IDS + [f"{n}-{a}{_sign_id(v)}" for n, a, v in FIT_ONLY_SIGNS],
)
def test_prediction_does_not_test_what_only_fit_reads(name, attr, value):
    """
    A prediction does not read a model's priors and, for a variational
    model, posteriors, so an invalid value there is not refused: every
    prediction has the bytes of the same model without it.
    """
    expected, X = _hand_built(name)
    h, _ = _hand_built(name)
    setattr(h, attr, value)
    for call in _predictions(name).values():
        assert _as_bytes(call(h, X)) == _as_bytes(call(expected, X))


FIT_REFUSED = [
    (
        "VariationalCategoricalHMM",
        "transmat_prior_",
        [[np.nan, 0.5], [0.5, 0.5]],
        "transmat_prior_ must contain only finite",
    ),
    (
        "VariationalCategoricalHMM",
        "startprob_posterior_",
        [np.inf, 4.0],
        "startprob_posterior_ must contain only finite",
    ),
    (
        "VariationalCategoricalHMM",
        "emissionprob_posterior_",
        [[np.inf, 3.0, 5.0], [5.0, 3.0, 2.0]],
        "emissionprob_posterior_ must contain only finite",
    ),
    (
        "VariationalGaussianHMM",
        "scale_prior_",
        [[np.nan, 1e-3], [1e-3, 1e-3]],
        "scale_prior_ must contain only finite",
    ),
    (
        "VariationalGaussianHMM",
        "means_prior_",
        [[0.0, np.inf], [0.0, 0.0]],
        "means_prior_ must contain only finite",
    ),
    (
        "VariationalGaussianHMM",
        "means_posterior_",
        [[0.0, -np.inf], [3.0, 3.0]],
        "means_posterior_ must contain only finite",
    ),
    (
        "VariationalGaussianHMM",
        "dof_posterior_",
        [np.nan, 12.0],
        "dof_posterior_ must contain only finite",
    ),
    (
        "VariationalGaussianHMM",
        "beta_posterior_",
        [np.nan, 10.0],
        "beta_posterior_ must not contain NaN",
    ),
    # -inf is also below 0: the finiteness tests run first and name it.
    (
        "VariationalCategoricalHMM",
        "startprob_prior_",
        [-np.inf, 0.5],
        "startprob_prior_ must contain only finite",
    ),
    (
        "VariationalGaussianHMM",
        "dof_prior_",
        [-np.inf, 2.0],
        "dof_prior_ must contain only finite",
    ),
    (
        "VariationalCategoricalHMM",
        "emissionprob_prior_",
        [[-np.inf, 1 / 3, 1 / 3], [1 / 3, 1 / 3, 1 / 3]],
        "emissionprob_prior_ must contain only finite",
    ),
]


def _negative(name, attr, value):
    """
    The row of ``FIT_REFUSED_SIGNS`` for a value with a negative entry: the
    message of the sign test ``fit`` runs.
    """
    message = (
        f"{attr} must not have negative entries, got a minimum of "
        f"{np.min(value):.4g}"
    )
    return name, attr, value, f"^{re.escape(message)}$"


FIT_REFUSED_SIGNS = [
    _negative("VariationalCategoricalHMM", "startprob_prior_", [-0.3, 0.5]),
    _negative(
        "VariationalCategoricalHMM", "startprob_posterior_", [-1.0, 4.0]
    ),
    _negative(
        "VariationalCategoricalHMM",
        "transmat_prior_",
        [[-0.3, 0.5], [0.5, 0.5]],
    ),
    _negative(
        "VariationalCategoricalHMM",
        "transmat_posterior_",
        [[7.0, -3.0], [4.0, 6.0]],
    ),
    _negative(
        "VariationalCategoricalHMM",
        "emissionprob_prior_",
        [[-0.3, 1 / 3, 1 / 3], [1 / 3, 1 / 3, 1 / 3]],
    ),
    _negative(
        "VariationalCategoricalHMM",
        "emissionprob_posterior_",
        [[-2.0, 3.0, 5.0], [5.0, 3.0, 2.0]],
    ),
    _negative("VariationalGaussianHMM", "beta_prior_", [-1.0, 1.0]),
    _negative("VariationalGaussianHMM", "dof_prior_", [-0.3, 2.0]),
    _negative("VariationalGaussianHMM", "dof_posterior_", [-1.0, 12.0]),
    _negative(
        "VariationalGaussianHMM", "scale_prior_", [[-1e-3, 1e-3], [1e-3, 1e-3]]
    ),
    (
        "VariationalGaussianHMM",
        "beta_posterior_",
        [0.0, 10.0],
        "^beta_posterior_ must be above 0, got a minimum of 0$",
    ),
    (
        "VariationalGaussianHMM",
        "beta_posterior_",
        [-1.0, 10.0],
        "^beta_posterior_ must be above 0, got a minimum of -1$",
    ),
]


def _wrong_shape(name, attr, value):
    """
    The row of ``FIT_REFUSED_SHAPES`` for a start or transition prior or
    posterior of a two-state model given with another shape: the message
    of the shape test ``fit`` runs, or the one of the length or shape test
    a ``VariationalCategoricalHMM`` also runs on every prediction.
    """
    shape = np.shape(value)
    documented = (2,) if attr.startswith("startprob") else (2, 2)
    message = f"{attr} must have shape {documented}, actual shape: {shape}"
    if name == "VariationalCategoricalHMM":
        if documented == (2, 2):
            message = f"{attr} must have shape (n_components, n_components)"
        elif not shape or shape[0] != 2:
            message = f"{attr} must have length n_components"
    return name, attr, value, f"^{re.escape(message)}$"


FIT_REFUSED_SHAPES = [
    _wrong_shape(name, attr, value)
    for name in VARIATIONAL_NAMES
    for attr, value in [
        ("startprob_prior_", 0.5),
        ("startprob_prior_", [0.5]),
        ("startprob_prior_", [[0.5], [0.5]]),
        ("startprob_posterior_", 6.0),
        ("startprob_posterior_", [6.0]),
        ("startprob_posterior_", [[6.0], [4.0]]),
        ("transmat_prior_", [1.0, 2.0]),
        ("transmat_prior_", [[1.0], [2.0]]),
        ("transmat_prior_", [[1.0, 2.0]]),
        ("transmat_posterior_", [1.0, 1.0]),
    ]
]


@pytest.mark.parametrize(
    "name, attr, value, match",
    FIT_REFUSED + FIT_REFUSED_SIGNS + FIT_REFUSED_SHAPES,
    ids=[f"{n}-{a}" for n, a, _, _ in FIT_REFUSED]
    + [f"{n}-{a}{_sign_id(v)}" for n, a, v, _ in FIT_REFUSED_SIGNS]
    + [f"{n}-{a}{_shape_id(a, v)}" for n, a, v, _ in FIT_REFUSED_SHAPES],
)
def test_variational_fit_refuses_an_invalid_prior_or_posterior(
    name, attr, value, match
):
    """
    ``fit`` refuses a prior or posterior of a variational model with NaN,
    an infinite entry or a negative one, a ``beta_posterior_`` not above 0,
    and a start or transition one of another shape, naming it, before its
    first iteration. The model keeps the ``n_features`` the call set,
    as after any refused fit whose kept emission parameters give that
    number: two features, three symbols.
    """
    h, X = _hand_built(name)
    setattr(h, attr, value)
    with pytest.raises(ValueError, match=match):
        h.fit(X)
    expected = 2 if name == "VariationalGaussianHMM" else 3
    assert h.n_features == expected
    assert h._n_features_from_emissions() == expected
    assert list(h.monitor_.history) == []


# A constructor prior with an entry of -0.3, the params left out of the
# default being the parameter's letter.
NEGATIVE_CONSTRUCTOR_PRIORS = [
    ("categorical", "startprob_prior", -0.3, "te"),
    ("categorical", "transmat_prior", -0.3, "se"),
    ("categorical", "emissionprob_prior", -0.3, "st"),
    ("diag", "dof_prior", [-0.3, -0.3], "stm"),
    ("tied", "dof_prior", -0.3, "stm"),
    ("full", "beta_prior", [-0.3, -0.3], "stc"),
    ("spherical", "scale_prior", [-0.3, -0.3], "stm"),
    ("diag", "scale_prior", np.full((2, 2), -0.3), "stm"),
]


@pytest.mark.parametrize("n_iter", [5, 0], ids=["n_iter-5", "n_iter-0"])
@pytest.mark.parametrize(
    "default_params", [True, False], ids=["default-params", "other-params"]
)
@pytest.mark.parametrize(
    "kind, parameter, value, other_params",
    NEGATIVE_CONSTRUCTOR_PRIORS,
    ids=[f"{k}-{p}" for k, p, _, _ in NEGATIVE_CONSTRUCTOR_PRIORS],
)
def test_variational_fit_refuses_a_negative_constructor_prior(
    kind, parameter, value, other_params, default_params, n_iter
):
    """
    ``fit`` refuses a constructor prior with a negative entry, naming the
    prior it sets from it, before its first iteration, whatever ``params``
    and ``n_iter`` are; a negative ``emissionprob_prior`` before the start
    draws ``emissionprob_posterior_`` from it.
    """
    kwargs = {parameter: value, "n_iter": n_iter, "random_state": 0}
    if not default_params:
        kwargs["params"] = other_params
    if kind == "categorical":
        X = np.random.RandomState(0).randint(0, 3, (100, 1))
        h: Any = vhmm.VariationalCategoricalHMM(2, **kwargs)
    else:
        X = np.random.RandomState(10).normal(size=(100, 2))
        h = vhmm.VariationalGaussianHMM(2, kind, **kwargs)
    message = (
        f"{parameter}_ must not have negative entries, got a minimum of -0.3"
    )
    with pytest.raises(ValueError, match=f"^{re.escape(message)}$"):
        h.fit(X)
    assert list(h.monitor_.history) == []
    assert not hasattr(h, "stop_reason_")


@pytest.mark.parametrize(
    "attr, form",
    [("startprob_prior_", 1.0), ("transmat_prior_", [1.0])],
    ids=["startprob_prior_-scalar", "transmat_prior_-shape-1"],
)
def test_variational_gaussian_fit_accepts_the_one_state_forms(attr, form):
    """
    With one state, a ``VariationalGaussianHMM`` fits a
    ``startprob_prior_`` given as a number and a ``transmat_prior_`` of
    shape ``(1,)`` as it fits the documented shapes: every fitted array,
    the history and the score have the same bytes.
    """
    _, X = _hand_built("VariationalGaussianHMM")
    fitted = vhmm.VariationalGaussianHMM(1, n_iter=3, random_state=0).fit(X)
    fitted.init_params = ""
    documented = copy.deepcopy(fitted)
    given = copy.deepcopy(fitted)
    # The default prior, 1 / n_components, at the documented shape.
    assert getattr(documented, attr).tolist() == (
        [1.0] if attr == "startprob_prior_" else [[1.0]]
    )
    setattr(given, attr, form)
    documented.fit(X)
    given.fit(X)
    assert np.shape(getattr(given, attr)) == np.shape(form)
    expected = _fit_state(documented)
    del expected[attr]
    state = _fit_state(given)
    del state[attr]
    assert state == expected
    assert _as_bytes(given.score(X)) == _as_bytes(documented.score(X))


@pytest.mark.parametrize("name", VARIATIONAL_NAMES)
def test_variational_fit_expands_a_scalar_constructor_prior(name):
    """
    The constructor's ``startprob_prior`` and ``transmat_prior`` given as
    numbers are expanded by ``fit``'s start to the documented shapes: the
    fit has the bytes of the one given the same priors as full arrays.
    """
    _, X = _hand_built(name)
    cls = getattr(vhmm, name)
    numbers = cls(
        2, startprob_prior=2.0, transmat_prior=3.0, n_iter=3, random_state=0
    ).fit(X)
    arrays = cls(
        2,
        startprob_prior=np.full(2, 2.0),
        transmat_prior=np.full((2, 2), 3.0),
        n_iter=3,
        random_state=0,
    ).fit(X)
    assert numbers.startprob_prior_.shape == (2,)
    assert numbers.transmat_prior_.shape == (2, 2)
    assert _fit_state(numbers) == _fit_state(arrays)
    assert _as_bytes(numbers.score(X)) == _as_bytes(arrays.score(X))


def _variational_gaussian(covariance_type):
    """
    The hand-built ``VariationalGaussianHMM`` with the given covariance
    type: the ``diag`` model as built, or, for another type, the same model
    without its degrees of freedom and scales, which ``fit`` computes for
    that type from the data.
    """
    h, X = _hand_built("VariationalGaussianHMM")
    assert isinstance(h, vhmm.VariationalGaussianHMM)
    if covariance_type != "diag":
        h.covariance_type = covariance_type
        for name in (
            "dof_prior_",
            "dof_posterior_",
            "scale_prior_",
            "scale_posterior_",
        ):
            delattr(h, name)
        h.random_state = 0
    return h, X


@pytest.mark.parametrize(
    "covariance_type", ["spherical", "diag", "full", "tied"]
)
def test_infinite_beta_posterior_is_not_refused_by_fit(covariance_type):
    """
    ``fit`` with ``"m"`` in ``params`` replaces ``beta_posterior_`` in its
    first M-step: a ``+inf`` one is not refused; only the first bound,
    computed before that step, is NaN, and the fit gives finite parameters
    and later bounds.
    """
    h, X = _variational_gaussian(covariance_type)
    h.beta_posterior_ = np.array([np.inf, 10.0])
    h.n_iter = 3
    # The first bound takes the log-determinant of a NaN matrix. LAPACK's
    # sign for it depends on the platform: where it is negative,
    # ``_utils.logdet`` warns as well as returning NaN.
    with np.errstate(invalid="ignore"), warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore", "invalid value encountered in log", RuntimeWarning
        )
        h.fit(X)
    assert np.isnan(h.monitor_.history[0])
    assert np.isfinite(list(h.monitor_.history)[1:]).all()
    assert np.isfinite(h.means_posterior_).all()
    assert np.isfinite(h.beta_posterior_).all()


BETA_NOT_ABOVE_ZERO = [
    (value, params, 100)
    for value in [0.0, -0.0, -1.0]
    for params in ["stmc", "stc", "st"]
] + [(-np.inf, "stmc", 100), (0.0, "stmc", 0)]
_BETA_NAMES = {
    "0.0": "zero",
    "-0.0": "minus-zero",
    "-1.0": "minus-one",
    "-inf": "minus-inf",
}


@pytest.mark.parametrize(
    "value, params, n_iter",
    BETA_NOT_ABOVE_ZERO,
    ids=[
        f"{_BETA_NAMES[str(v)]}-{p}" + ("-n_iter-0" if n == 0 else "")
        for v, p, n in BETA_NOT_ABOVE_ZERO
    ],
)
@pytest.mark.parametrize(
    "covariance_type", ["spherical", "diag", "full", "tied"]
)
def test_variational_fit_refuses_a_beta_posterior_not_above_zero(
    covariance_type, value, params, n_iter
):
    """
    ``fit`` refuses a ``beta_posterior_`` with an entry of 0 or below,
    ``-0.0`` and ``-inf`` included, naming it, before its first iteration,
    whatever ``params`` and ``n_iter`` are and for every covariance type:
    the first E-step would factor a matrix scaled by its inverse.
    """
    h, X = _variational_gaussian(covariance_type)
    h.params = params
    h.n_iter = n_iter
    h.beta_posterior_ = np.array([value, 10.0])
    message = f"beta_posterior_ must be above 0, got a minimum of {value:.4g}"
    with pytest.raises(ValueError, match=f"^{re.escape(message)}$"):
        h.fit(X)
    assert list(h.monitor_.history) == []
    assert not hasattr(h, "stop_reason_")


def _spherical_hand_built():
    """
    The hand-built ``VariationalGaussianHMM`` made ``spherical``: one scale
    entry and one variance per state.
    """
    h, X = _hand_built("VariationalGaussianHMM")
    assert isinstance(h, vhmm.VariationalGaussianHMM)
    h.covariance_type = "spherical"
    h.scale_prior_ = np.full(2, 1e-3)
    h.scale_posterior_ = np.full(2, 12.0)
    h.covars_ = np.ones(2)
    return h, X


KEPT_SIGN_VALUES = [
    ("VariationalCategoricalHMM", None, None),
    ("VariationalCategoricalHMM", "startprob_prior_", [0.0, 0.5]),
    (
        "VariationalCategoricalHMM",
        "transmat_posterior_",
        [[7.0, 0.0], [4.0, 6.0]],
    ),
    (
        "VariationalCategoricalHMM",
        "emissionprob_prior_",
        [[0.0, 1 / 3, 1 / 3], [1 / 3, 1 / 3, 1 / 3]],
    ),
    (
        "VariationalCategoricalHMM",
        "emissionprob_posterior_",
        [[0.0, 3.0, 5.0], [5.0, 3.0, 2.0]],
    ),
    ("VariationalGaussianHMM", None, None),
    ("VariationalGaussianHMM", "dof_prior_", [0.0, 2.0]),
    ("VariationalGaussianHMM", "scale_prior_", [[0.0, 1e-3], [1e-3, 1e-3]]),
    ("VariationalGaussianHMM", "beta_prior_", [0.0, 1.0]),
    ("VariationalGaussianHMM", "dof_posterior_", [0.0, 12.0]),
    (
        "VariationalGaussianHMM",
        "scale_posterior_",
        [[-0.5, 12.0], [12.0, 12.0]],
    ),
    ("spherical", None, None),
    ("spherical", "scale_prior_", [0.0, 1e-3]),
    ("spherical", "scale_posterior_", [-0.5, 12.0]),
]


def _kept_sign_outcome(name, attr, value):
    """
    The fitted bytes and history, or the error's type and message, and the
    warnings of a fit of the hand-built model with ``attr`` set to
    ``value``.
    """
    if name == "spherical":
        h, X = _spherical_hand_built()
    else:
        h, X = _hand_built(name)
    if attr is not None:
        setattr(h, attr, value)
    h.n_iter = 5
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            h.fit(X)
        except ValueError as error:
            # LinAlgError and NumericalError among them.
            outcome: Any = (type(error), str(error))
        else:
            outcome = _fit_state(h)
            # As bytes: a bound of NaN is not equal to itself.
            outcome["monitor_.history"] = _as_bytes(list(h.monitor_.history))
    return outcome, [(w.category, str(w.message)) for w in caught]


@pytest.mark.parametrize(
    "name, attr, value",
    KEPT_SIGN_VALUES,
    ids=[
        (f"{n}-{a}{_sign_id(v)}" if a is not None else f"{n}-unchanged")
        for n, a, v in KEPT_SIGN_VALUES
    ],
)
def test_variational_fit_of_an_accepted_value_is_as_without_sign_tests(
    name, attr, value, monkeypatch
):
    """
    A zero entry in a variational prior or posterior other than
    ``beta_posterior_``, a negative ``diag`` or ``spherical``
    ``scale_posterior_`` and a model with no such value fit as they do
    without the sign tests: the fitted arrays and ``monitor_.history``, or
    the error's type and message, and the warnings are the same. None is
    refused: a fit that fails raises a subclass of ``ValueError``
    (``LinAlgError`` or ``NumericalError``), never ``ValueError`` itself,
    which every refusal raises.
    """
    tested = _kept_sign_outcome(name, attr, value)
    outcome, _ = tested
    if isinstance(outcome, tuple):
        assert outcome[0] is not ValueError
    monkeypatch.setattr(
        base._AbstractHMM,
        "_check_nonnegative",
        staticmethod(lambda name, value: None),
    )
    assert tested == _kept_sign_outcome(name, attr, value)


KEPT_BETA_POSTERIOR = [
    (covariance_type, params, [np.inf, 10.0], "must contain only finite")
    for covariance_type in ["spherical", "diag", "full", "tied"]
    for params in ["stc", "st"]
] + [
    ("diag", "st", [np.nan, 10.0], "must not contain NaN"),
    ("diag", "st", [-np.inf, 10.0], "must contain only finite"),
]


@pytest.mark.parametrize(
    "covariance_type, params, value, match",
    KEPT_BETA_POSTERIOR,
    ids=[
        f"{c}-{p}-"
        + (
            "nan"
            if np.isnan(v).any()
            else "minus-inf"
            if np.min(v) < 0
            else "inf"
        )
        for c, p, v, _ in KEPT_BETA_POSTERIOR
    ],
)
def test_variational_fit_refuses_an_infinite_beta_posterior_it_keeps(
    covariance_type, params, value, match
):
    """
    Without ``"m"`` in ``params`` the fit keeps ``beta_posterior_``, so an
    infinite entry is refused, naming it, before the first iteration, for
    every covariance type; a NaN is refused as NaN, and ``-inf`` as not
    finite, not as below 0.
    """
    h, X = _variational_gaussian(covariance_type)
    h.params = params
    h.beta_posterior_ = np.array(value)
    with pytest.raises(ValueError, match=f"beta_posterior_ {match}"):
        h.fit(X)
    assert list(h.monitor_.history) == []


@pytest.mark.parametrize("name, attr", CONVERTED_CASES, ids=CONVERTED_IDS)
def test_assignment_converts_to_an_array(name, attr):
    """
    A parameter is converted when it is assigned and kept under its own
    name: a list or a tuple reads back as the array of the same bytes; an
    array is kept as the same object (a copy for ``GMMHMM``'s emission
    parameters); it is missing before it is assigned and after ``del``.
    """
    h, _ = _hand_built(name)
    array = getattr(h, attr)
    for given in (array.tolist(), tuple(array.tolist())):
        setattr(h, attr, given)
        stored = getattr(h, attr)
        assert type(stored) is np.ndarray
        assert _as_bytes(stored) == _as_bytes(array)
        assert vars(h)[attr] is stored
    setattr(h, attr, array)
    copied = name == "GMMHMM" and attr not in ("startprob_", "transmat_")
    assert (getattr(h, attr) is array) is not copied
    assert _as_bytes(getattr(h, attr)) == _as_bytes(array)
    del h.__dict__[attr]
    assert not hasattr(h, attr)
    setattr(h, attr, array)
    delattr(h, attr)
    assert not hasattr(h, attr)
    assert attr not in vars(h)
    assert not hasattr(type(h)(2), attr)
    assert isinstance(getattr(type(h), attr), base._ConvertedAttribute)


@pytest.mark.parametrize("name, attr", CONVERTED_CASES, ids=CONVERTED_IDS)
def test_ragged_list_is_refused_at_assignment(name, attr):
    """
    A list that does not make an array is refused when it is assigned,
    and the parameter keeps its value.
    """
    h, _ = _hand_built(name)
    array = getattr(h, attr)
    with pytest.raises(ValueError, match="inhomogeneous"):
        setattr(h, attr, [[0.5, 0.5], [1.0]])
    assert vars(h)[attr] is array


ONE_STATE_CASES = [
    (
        "CategoricalHMM",
        "emissionprob_",
        lambda: hmm.CategoricalHMM(1),
        np.array([[0], [2], [1], [1], [0]]),
    ),
    (
        "MultinomialHMM",
        "emissionprob_",
        lambda: hmm.MultinomialHMM(1, 5),
        np.array([[1, 2, 2], [0, 0, 5], [3, 1, 1]]),
    ),
    (
        "PoissonHMM",
        "lambdas_",
        lambda: hmm.PoissonHMM(1),
        np.array([[1, 4, 0], [2, 3, 1], [0, 5, 2]]),
    ),
]


def _one_state(factory, attr, emission, implementation="log"):
    h = factory()
    h.implementation = implementation
    h.init_params = ""
    h.startprob_ = np.array([1.0])
    h.transmat_ = np.array([[1.0]])
    setattr(h, attr, emission)
    return h


@pytest.mark.parametrize(
    "name, attr, factory, X",
    ONE_STATE_CASES,
    ids=[c[0] for c in ONE_STATE_CASES],
)
def test_one_state_1d_emission_is_stored_as_one_row(name, attr, factory, X):
    """
    A one-state model given its emission parameter as one flat row stores
    it as the ``(1, n_features)`` array.
    """
    h = _one_state(factory, attr, [0.2, 0.3, 0.5])
    stored = getattr(h, attr)
    assert type(stored) is np.ndarray
    assert _as_bytes(stored) == _as_bytes(np.array([[0.2, 0.3, 0.5]]))


@pytest.mark.parametrize("implementation", ["log", "scaling"])
@pytest.mark.parametrize(
    "name, attr, factory, X",
    ONE_STATE_CASES,
    ids=[c[0] for c in ONE_STATE_CASES],
)
def test_one_state_1d_emission_predicts_as_one_row(
    name, attr, factory, X, implementation
):
    """
    A one-state model given its emission parameter as one flat list
    predicts as the model given the ``(1, n_features)`` array.
    """
    h = _one_state(factory, attr, [0.2, 0.3, 0.5], implementation)
    expected = _one_state(
        factory, attr, np.array([[0.2, 0.3, 0.5]]), implementation
    )
    for call in PREDICTIONS.values():
        assert _as_bytes(call(h, X)) == _as_bytes(call(expected, X))


@pytest.mark.parametrize("implementation", ["log", "scaling"])
@pytest.mark.parametrize(
    "name, attrs",
    [(name, (attr,)) for name, attr in CONVERTED_CASES]
    + [
        (name, tuple(CONVERTED[name])) for name in EM_NAMES + VARIATIONAL_NAMES
    ],
    ids=CONVERTED_IDS
    + [f"{name}-all" for name in EM_NAMES + VARIATIONAL_NAMES],
)
def test_list_parameters_predict_as_arrays(name, attrs, implementation):
    """
    A model given a parameter, or all of them, as lists predicts as the
    model given the arrays: every prediction has the same bytes.
    """
    expected, X = _hand_built(name)
    h, _ = _hand_built(name)
    for model in (expected, h):
        model.implementation = implementation
    for attr in attrs:
        setattr(h, attr, getattr(h, attr).tolist())
    for call in _predictions(name).values():
        assert _as_bytes(call(h, X)) == _as_bytes(call(expected, X))


@pytest.mark.parametrize("name", EM_NAMES + VARIATIONAL_NAMES)
def test_state_holding_lists_loads_as_arrays(name):
    """
    A pickled state that holds parameters as lists, as an older version
    could store them, loads with the parameters as arrays, no attribute
    added, and predicts as the model built from the arrays.
    """
    expected, X = _hand_built(name)
    state = dict(expected.__getstate__())
    for attr in CONVERTED[name]:
        state[attr] = state[attr].tolist()
    keys = [k for k in state if k != "_sklearn_version"]
    loaded = type(expected).__new__(type(expected))
    loaded.__setstate__(state)
    for attr in CONVERTED[name]:
        assert type(getattr(loaded, attr)) is np.ndarray
    assert list(vars(loaded)) == keys
    for call in _predictions(name).values():
        assert _as_bytes(call(loaded, X)) == _as_bytes(call(expected, X))


@pytest.mark.parametrize("name", EM_NAMES + VARIATIONAL_NAMES)
def test_fit_from_list_parameters_equals_fit_from_arrays(name):
    """
    ``fit`` with ``init_params=""`` from parameters given as lists gives
    the fit from the arrays: every fitted array and the score history.
    """
    expected, X = _hand_built(name)
    h, _ = _hand_built(name)
    for attr in CONVERTED[name]:
        setattr(h, attr, getattr(h, attr).tolist())
    for model in (expected, h):
        model.n_iter = 3
        model.fit(X)
    assert h.monitor_.history == expected.monitor_.history
    fitted, wanted = _fitted_arrays(h), _fitted_arrays(expected)
    assert list(fitted) == list(wanted)
    assert all(_as_bytes(fitted[k]) == _as_bytes(wanted[k]) for k in wanted)


def test_stationary_distribution_of_a_list_transmat():
    """
    ``get_stationary_distribution`` of a ``transmat_`` given as a list,
    before any prediction, equals that of the array.
    """
    transmat = np.array([[0.7, 0.3], [0.4, 0.6]])
    h = StubHMM(2)
    h.transmat_ = transmat.tolist()
    expected = StubHMM(2)
    expected.transmat_ = transmat
    assert _as_bytes(h.get_stationary_distribution()) == _as_bytes(
        expected.get_stationary_distribution()
    )


# A sequence that underflows under implementation="scaling" -------------------

UNDERFLOW_TEXT = (
    "forward pass failed with underflow; consider using "
    "implementation='log' instead"
)
# The error raised in its place when the log functions give a sequence a
# log-probability of -inf, with the index of the first such sequence of X to
# fill in.
ZERO_PROBABILITY_TEXT = (
    "forward pass failed with underflow; a sequence has probability zero "
    "under the model (the first at index {}; its log-probability is -inf)"
)


def _far_gaussian():
    """
    A two-state ``GaussianHMM`` fitted on standard normal data, and the same
    data with one sample far from both states.
    """
    X = np.random.RandomState(10).normal(size=(100, 1))
    model = hmm.GaussianHMM(2, random_state=0).fit(X)
    X[50] = 50.0
    return model, X


@pytest.mark.parametrize(
    "call",
    [
        lambda h, X: h.score(X),
        lambda h, X: h.score_samples(X),
        lambda h, X: h.predict_proba(X),
        lambda h, X: h.predict_proba(X, filtered=True),
        lambda h, X: h.decode(X, algorithm="map"),
        lambda h, X: h.decode(X, algorithm="viterbi"),
        lambda h, X: h.aic(X),
        lambda h, X: h.bic(X),
    ],
    ids=[
        "score",
        "score_samples",
        "predict_proba",
        "predict_proba-filtered",
        "decode-map",
        "decode-viterbi",
        "aic",
        "bic",
    ],
)
def test_scaling_underflow_predicts_as_log(call):
    """
    A sequence whose scaled forward pass underflows is computed with the log
    functions: every prediction equals the ``"log"`` result byte for byte.
    """
    model, X = _far_gaussian()
    model.implementation = "log"
    expected = call(model, X)
    model.implementation = "scaling"
    assert _as_bytes(call(model, X)) == _as_bytes(expected)
    assert "_accumulate_as_log" not in vars(model)


def _three_sequences():
    rs = np.random.RandomState(10)
    A, B, C = (rs.normal(size=(n, 1)) for n in (40, 30, 50))
    B[7] = 50.0
    return A, B, C


def test_scaling_underflow_leaves_the_other_sequences_unchanged():
    """
    Of three sequences, only the one that underflows is computed with the log
    functions: the posteriors of the other two are those of a scaling run
    without it, and the log-likelihood adds the three in sequence order.
    """
    model, _ = _far_gaussian()
    A, B, C = _three_sequences()
    model.implementation = "log"
    log_b, post_b = model.score_samples(B)
    model.implementation = "scaling"
    log_a, post_a = model.score_samples(A)
    log_c, post_c = model.score_samples(C)
    _, post_ac = model.score_samples(np.concatenate([A, C]), [40, 50])
    log_prob, post = model.score_samples(
        np.concatenate([A, B, C]), [40, 30, 50]
    )
    assert _as_bytes(np.concatenate([post[:40], post[70:]])) == _as_bytes(
        post_ac
    )
    assert _as_bytes(post[:40]) == _as_bytes(post_a)
    assert _as_bytes(post[70:]) == _as_bytes(post_c)
    assert _as_bytes(post[40:70]) == _as_bytes(post_b)
    assert _as_bytes(log_prob) == _as_bytes(0 + log_a + log_b + log_c)
    assert _as_bytes(model.score(np.concatenate([A, B, C]), [40, 30, 50])) == (
        _as_bytes(log_prob)
    )


def _upstream_far_data():
    """The data of ``test_underflow_from_scaling``: one sample at 10000."""
    prng = np.random.RandomState(10)
    data = np.concatenate(
        [
            prng.normal(0, 1, 100),
            prng.normal(5, 1, 100),
            prng.normal(0, 1, 100),
            prng.normal(5, 1, 100),
        ]
    )
    data[40] = 10000
    return data[:, None]


def _fixed_gaussian(cov, implementation, n_iter=1):
    h = hmm.GaussianHMM(
        2,
        n_iter=n_iter,
        covariance_type=cov,
        implementation=implementation,
        init_params="",
    )
    h.startprob_ = [0.0, 1]
    h.transmat_ = [[0.4, 0.6], [0.6, 0.4]]
    h.means_ = [[0], [5]]
    h.covars_ = {
        "spherical": [1, 1],
        "diag": [[1], [1]],
        "full": [[[1]], [[1]]],
        "tied": [[1]],
    }[cov]
    return h


def _underflow_fit_cases():
    """(id, factory(implementation), X): one fit iteration that falls back."""
    gauss = _upstream_far_data()
    clean = np.random.RandomState(10).normal(size=(200, 2))
    clean[100:] += 4
    far = clean.copy()
    far[50] = 1000.0
    counts = np.random.RandomState(10).poisson([2.0, 5.0], size=(100, 2))
    counts[30] = 1000
    multi = np.random.RandomState(10).multinomial(5, [0.3, 0.3, 0.4], size=60)
    multi[20] = [1000, 0, 0]
    symbols = np.random.RandomState(10).randint(0, 3, size=(60, 1))

    def gmm(cov):
        start = hmm.GMMHMM(
            2, n_mix=2, n_iter=1, covariance_type=cov, random_state=0
        ).fit(clean)

        def factory(implementation):
            h = hmm.GMMHMM(
                2,
                n_mix=2,
                n_iter=1,
                covariance_type=cov,
                implementation=implementation,
                init_params="",
                random_state=0,
            )
            h.startprob_, h.transmat_ = start.startprob_, start.transmat_
            h.weights_, h.means_ = start.weights_, start.means_
            h.covars_ = start.covars_
            return h

        return factory

    def poisson(implementation):
        h = hmm.PoissonHMM(
            2, n_iter=1, implementation=implementation, init_params=""
        )
        h.startprob_ = [0.5, 0.5]
        h.transmat_ = [[0.7, 0.3], [0.3, 0.7]]
        h.lambdas_ = [[2.0, 5.0], [5.0, 2.0]]
        return h

    def multinomial(implementation):
        h = hmm.MultinomialHMM(
            2, n_iter=1, implementation=implementation, init_params=""
        )
        h.startprob_ = [0.5, 0.5]
        h.transmat_ = [[0.7, 0.3], [0.3, 0.7]]
        h.emissionprob_ = [[0.3, 0.3, 0.4], [0.4, 0.4, 0.2]]
        return h

    def categorical(implementation):
        # A probability below the kernel's threshold, above zero.
        h = hmm.CategoricalHMM(
            2, n_iter=1, implementation=implementation, init_params=""
        )
        h.startprob_ = [0.5, 0.5]
        h.transmat_ = [[0.7, 0.3], [0.3, 0.7]]
        h.emissionprob_ = [[0.5, 0.5, 1e-320], [0.4, 0.6, 1e-320]]
        return h

    def variational_gaussian(cov):
        def factory(implementation):
            m = vhmm.VariationalGaussianHMM(
                2,
                covariance_type=cov,
                implementation="log",
                n_iter=5,
                random_state=0,
            ).fit(clean)
            m.implementation, m.init_params, m.n_iter = implementation, "", 1
            return m

        return factory

    def variational_categorical(implementation):
        m = vhmm.VariationalCategoricalHMM(
            2, implementation="log", n_iter=5, random_state=0
        ).fit(symbols)
        m.implementation, m.init_params, m.n_iter = implementation, "", 1
        m.emissionprob_posterior_ = m.emissionprob_posterior_.copy()
        m.emissionprob_posterior_[:, 2] = 1e-5
        return m

    covs = ("spherical", "diag", "full", "tied")
    cases = [
        (
            f"GaussianHMM-{cov}",
            lambda impl, cov=cov: _fixed_gaussian(cov, impl),
            gauss,
        )
        for cov in covs
    ]
    cases += [(f"GMMHMM-{cov}", gmm(cov), far) for cov in covs]
    cases += [
        ("PoissonHMM", poisson, counts),
        ("MultinomialHMM", multinomial, multi),
        ("CategoricalHMM", categorical, symbols),
    ]
    cases += [
        (f"VariationalGaussianHMM-{cov}", variational_gaussian(cov), far)
        for cov in covs
    ]
    cases += [("VariationalCategoricalHMM", variational_categorical, symbols)]
    return cases


UNDERFLOW_FIT_CASES = _underflow_fit_cases()
UNDERFLOW_FIT_IDS = [case[0] for case in UNDERFLOW_FIT_CASES]


def _fit_state(model):
    """Every fitted array, ``state_occupancy_`` included, and the history."""
    state: dict[str, Any] = {
        k: _as_bytes(v)
        for k, v in vars(model).items()
        if k.endswith("_") and k != "monitor_"
    }
    state["monitor_.history"] = list(model.monitor_.history)
    return state


@pytest.mark.parametrize("case", UNDERFLOW_FIT_CASES, ids=UNDERFLOW_FIT_IDS)
def test_scaling_underflow_fits_as_log(case):
    """
    An iteration of ``fit`` whose only sequence underflows computes it with
    the log functions, statistics included: the fit equals the ``"log"``
    fit byte for byte, in every model class.
    """
    _, factory, X = case
    expected = factory("log").fit(X)
    model = factory("scaling").fit(X)
    assert _fit_state(model) == _fit_state(expected)
    assert "_accumulate_as_log" not in vars(model)


def _accumulate_recorder(model, fail_when_log=False) -> Any:
    """
    Make ``model`` record the arguments of each accumulation, with whether
    the log statistics were asked for.
    """
    cls = type(model)

    class Recorder(cls):
        def _accumulate_sufficient_statistics(
            self, stats, X, lattice, posteriors, fwdlattice, bwdlattice
        ):
            as_log = self._accumulate_as_log
            self.seen.append(
                (
                    _as_bytes(
                        (X, lattice, posteriors, fwdlattice, bwdlattice)
                    ),
                    as_log,
                )
            )
            if fail_when_log and as_log:
                raise RuntimeError("accumulation failed")
            super()._accumulate_sufficient_statistics(
                stats, X, lattice, posteriors, fwdlattice, bwdlattice
            )

    model.__class__ = Recorder
    model.seen = []
    return model


@pytest.mark.parametrize("cov", ["spherical", "diag", "full", "tied"])
def test_scaling_underflow_accumulates_only_that_sequence_as_log(cov):
    """
    In a fit over three sequences of which the second underflows, the first
    and third are accumulated with the arguments of a scaling fit without
    the second, the second with those of a ``"log"`` fit of it alone, and
    the log statistics are asked for during the second call only.
    """
    data = _upstream_far_data()
    first, second, third = data[:100].copy(), data[100:250].copy(), data[250:]
    first[40] = 0.3
    second[5] = 10000
    three = _accumulate_recorder(_fixed_gaussian(cov, "scaling")).fit(
        np.concatenate([first, second, third]), [100, 150, 150]
    )
    two = _accumulate_recorder(_fixed_gaussian(cov, "scaling")).fit(
        np.concatenate([first, third]), [100, 150]
    )
    alone = _accumulate_recorder(_fixed_gaussian(cov, "log")).fit(second)
    assert [as_log for _, as_log in three.seen] == [False, True, False]
    assert three.seen[0][0] == two.seen[0][0]
    assert three.seen[2][0] == two.seen[1][0]
    assert three.seen[1][0] == alone.seen[0][0]
    assert "_accumulate_as_log" not in vars(three)
    assert set(vars(three)) == set(vars(two))


def test_scaling_underflow_flag_is_cleared_when_accumulation_raises():
    """The private flag does not outlive an accumulation that raises."""
    model = _accumulate_recorder(
        _fixed_gaussian("diag", "scaling"), fail_when_log=True
    )
    with pytest.raises(RuntimeError, match="accumulation failed"):
        model.fit(_upstream_far_data())
    assert "_accumulate_as_log" not in vars(model)
    assert model._accumulate_as_log is False


# The attributes the E-step sets on the model while it runs.
E_STEP_ATTRIBUTES = frozenset(
    (
        "_estep_values",
        "_estep_factors",
        "_accumulate_as_log",
        "_estep_xi_sum",
        "_estep_zero",
    )
)
COPIERS = {
    "pickle": lambda model: pickle.loads(pickle.dumps(model)),
    "deepcopy": copy.deepcopy,
    "copy": copy.copy,
}
PICKLE_CASES = ["GaussianHMM-full", "GMMHMM-full"]


def _underflow_fit_case(name):
    """The ``UNDERFLOW_FIT_CASES`` entry of ``name``: (id, factory, X)."""
    return UNDERFLOW_FIT_CASES[UNDERFLOW_FIT_IDS.index(name)]


def _with_start_of(model, start):
    """Give ``model`` the parameters of ``start``; return ``model``."""
    for name in ("startprob_", "transmat_", "weights_", "means_", "covars_"):
        if hasattr(start, name):
            setattr(model, name, getattr(start, name))
    return model


def _doubled_in_place(model):
    """Double the covariance array ``model`` holds, in place."""
    name = "covars_" if isinstance(model, hmm.GMMHMM) else "_covars_"
    vars(model)[name] *= 2


def _assert_same_state(copied, model):
    """``copied`` holds the keys of ``model`` in order, each value pickled
    at protocol 4 to the same bytes."""
    assert list(vars(copied)) == list(vars(model))
    for key, value in vars(model).items():
        # Protocol 5 (Python 3.14's default) also encodes an array's memory
        # layout, which a copy of a broadcast view cannot keep.
        assert pickle.dumps(vars(copied)[key], protocol=4) == pickle.dumps(
            value, protocol=4
        ), key


@pytest.mark.parametrize("name", PICKLE_CASES)
def test_a_state_holding_e_step_attributes_loads_without_them(name):
    """
    A pickled state holding every attribute the E-step sets while it runs
    (one written during ``fit`` by hmm-craft 0.5.0 could hold four), loads
    without them and without changing the caller's dict, and the loaded
    model fits and scores as a new model given the same parameters.
    """
    _, factory, X = _underflow_fit_case(name)
    fitted = factory("scaling").fit(X)
    state = dict(fitted.__getstate__())
    keys = list(state)
    factors = fitted._compute_estep_factors()
    assert factors is not None
    state.update(
        _estep_values=[X[:3]],
        _estep_factors=factors,
        _accumulate_as_log=True,
        _estep_xi_sum=np.ones((fitted.n_components, fitted.n_components)),
        _estep_zero=[0],
    )
    assert set(state) >= E_STEP_ATTRIBUTES
    given = dict(state)
    loaded = type(fitted).__new__(type(fitted))
    loaded.__setstate__(state)
    assert list(vars(loaded)) == keys
    assert list(state) == list(given)
    assert all(state[key] is value for key, value in given.items())
    # The rows after the far one: one sequence that does not fall back.
    _with_start_of(loaded, factory("scaling"))
    assert _fit_and_score(loaded, X[100:]) == _fit_and_score(
        factory("scaling"), X[100:]
    )


@pytest.mark.parametrize("copier", ["pickle", "deepcopy"])
@pytest.mark.parametrize("name", PICKLE_CASES)
def test_a_copy_of_a_model_holding_factors_scores_with_its_covariances(
    name, copier
):
    """
    A copy of a model holding the E-step's covariance factors holds none,
    and once its covariances are doubled in place it scores as a copy taken
    without them. A ``GMMHMM`` loaded with them assigns its covariances
    again, so its factors were never read: its score was already equal.
    """
    _, factory, X = _underflow_fit_case(name)
    fitted = factory("log").fit(X)
    reference = COPIERS[copier](fitted)
    factors = fitted._compute_estep_factors()
    assert factors is not None
    vars(fitted)["_estep_factors"] = factors
    copied = COPIERS[copier](fitted)
    del vars(fitted)["_estep_factors"]
    _doubled_in_place(copied)
    _doubled_in_place(reference)
    assert "_estep_factors" not in vars(copied)
    assert _as_bytes(copied.score(X)) == _as_bytes(reference.score(X))


@pytest.mark.parametrize("copier", list(COPIERS))
@pytest.mark.parametrize("case", MODEL_CASES, ids=MODEL_IDS)
def test_a_model_copied_outside_the_e_step_keeps_every_attribute(
    monkeypatch, case, copier
):
    """
    A copy taken between the E-step and the M-step of an iteration, or
    after ``fit``, holds every attribute of the model in order, each
    pickled to the same bytes, and the copy of the fitted model fits and
    scores as the model.
    """
    _, factory, X = case
    model = factory(2)
    cls = type(model)
    real = cls._do_mstep
    seen = []

    def checking(self, stats):
        # Checked here: a shallow copy shares what the fit then changes.
        assert not E_STEP_ATTRIBUTES & set(vars(self))
        _assert_same_state(COPIERS[copier](self), self)
        seen.append(True)
        return real(self, stats)

    with monkeypatch.context() as patch:
        patch.setattr(cls, "_do_mstep", checking)
        model.fit(X)
    assert seen
    copied = COPIERS[copier](model)
    _assert_same_state(copied, model)
    assert _fit_and_score(copied, X) == _fit_and_score(model, X)


def _impossible(implementation="scaling"):
    """A categorical model in which symbol 2 has probability zero."""
    h = hmm.CategoricalHMM(
        2, init_params="", implementation=implementation, n_iter=3
    )
    h.startprob_ = np.array([0.5, 0.5])
    h.transmat_ = np.array([[0.7, 0.3], [0.3, 0.7]])
    h.emissionprob_ = np.array([[0.5, 0.5, 0.0], [0.4, 0.6, 0.0]])
    return h


IMPOSSIBLE = np.array([[0], [1], [2], [1], [0]])


# The calls that raise under implementation="scaling" for an impossible
# sequence.
SCALING_ZERO_CALLS = {
    "score": lambda h, X, n: h.score(X, n),
    "score_samples": lambda h, X, n: h.score_samples(X, n),
    "predict_proba": lambda h, X, n: h.predict_proba(X, n),
    "predict_proba-filtered": (
        lambda h, X, n: h.predict_proba(X, n, filtered=True)
    ),
    "decode-map": lambda h, X, n: h.decode(X, n, algorithm="map"),
    "aic": lambda h, X, n: h.aic(X, n),
    "fit": lambda h, X, n: h.fit(X, n),
}


def _assert_scaling_zero_error(call, X, lengths, index, caplog):
    """
    ``call`` of ``_impossible()`` on ``X`` raises the NumericalError naming
    the sequence at ``index``, the kernel's error its cause, and logs no record
    of probability zero first.
    """
    h = _impossible()
    text = ZERO_PROBABILITY_TEXT.format(index)
    with (
        caplog.at_level("WARNING", logger="hmmcraft.base"),
        pytest.raises(ValueError, match=rf"^{re.escape(text)}$") as info,
    ):
        call(h, X, lengths)
    assert type(info.value) is NumericalError
    assert str(info.value) == text
    assert base._is_scaling_underflow(info.value)
    cause = info.value.__cause__
    assert type(cause) is ValueError
    assert str(cause) == UNDERFLOW_TEXT
    assert _zero_records(caplog) == []
    assert "_accumulate_as_log" not in vars(h)


@pytest.mark.parametrize("lengths", [None, [2, 5]], ids=["alone", "second"])
@pytest.mark.parametrize(
    "call", list(SCALING_ZERO_CALLS.values()), ids=list(SCALING_ZERO_CALLS)
)
def test_scaling_underflow_of_an_impossible_sequence_says_probability_zero(
    call, lengths, caplog
):
    """
    A sequence the log functions give a log-probability of -inf raises a
    NumericalError that starts with the kernel's underflow text, says the
    sequence has probability zero and gives its index among the sequences
    of ``X`` (0 alone, 1 after a possible one), with the kernel's error as
    its cause and no warning or log record of probability zero first.
    """
    X = (
        IMPOSSIBLE
        if lengths is None
        else np.concatenate([IMPOSSIBLE[:2], IMPOSSIBLE])
    )
    index = 0 if lengths is None else 1
    _assert_scaling_zero_error(call, X, lengths, index, caplog)


@pytest.mark.parametrize(
    "call", list(SCALING_ZERO_CALLS.values()), ids=list(SCALING_ZERO_CALLS)
)
def test_scaling_probability_zero_names_the_first_such_sequence(call, caplog):
    """
    Of four sequences, two possible ones then two impossible ones, the
    error names index 2, the first impossible one.
    """
    X = np.concatenate(
        [IMPOSSIBLE[:2], IMPOSSIBLE[:2], IMPOSSIBLE, IMPOSSIBLE]
    )
    _assert_scaling_zero_error(call, X, [2, 2, 5, 5], 2, caplog)


class _OtherNumericalError(NumericalError):
    pass


def _caused(error, cause):
    error.__cause__ = cause
    return error


@pytest.mark.parametrize(
    "build",
    [
        lambda u: _caused(NumericalError(base._ZERO_PROBABILITY), None),
        lambda u: _caused(
            NumericalError(base._ZERO_PROBABILITY), ValueError(UNDERFLOW_TEXT)
        ),
        lambda u: _caused(NumericalError(UNDERFLOW_TEXT), u),
        lambda u: _caused(NumericalError(base._ZERO_PROBABILITY + "."), u),
        lambda u: _caused(_OtherNumericalError(base._ZERO_PROBABILITY), u),
        lambda u: _caused(ValueError(base._ZERO_PROBABILITY), u),
    ],
    ids=[
        "no-cause",
        "another-underflow",
        "other-text",
        "longer-text",
        "subclass",
        "plain-value-error",
    ],
)
def test_only_the_probability_zero_error_of_that_underflow_is_renamed(build):
    """
    ``_raise_naming_the_sequence`` returns, leaving the caller to raise the
    error as it is, unless the error is a ``NumericalError`` (not a
    subclass, not a plain ``ValueError``) whose whole message is the
    unindexed probability-zero text and whose cause is the very underflow
    error given.
    """
    underflow = ValueError(UNDERFLOW_TEXT)
    assert (
        base._raise_naming_the_sequence(build(underflow), underflow, 3) is None
    )


def test_the_probability_zero_error_of_that_underflow_is_renamed():
    """
    The probability-zero error caused by the underflow given is raised again
    as a ``NumericalError`` naming the index, with that underflow as its
    cause.
    """
    underflow = ValueError(UNDERFLOW_TEXT)
    error = _caused(NumericalError(base._ZERO_PROBABILITY), underflow)
    text = ZERO_PROBABILITY_TEXT.format(3)
    with pytest.raises(ValueError, match=rf"^{re.escape(text)}$") as raised:
        base._raise_naming_the_sequence(error, underflow, 3)
    assert type(raised.value) is NumericalError
    assert str(raised.value) == text
    assert raised.value.__cause__ is underflow


def _underflow_records(caplog):
    return [
        r
        for r in caplog.records
        if r.name == "hmmcraft.base" and "underflowed" in r.getMessage()
    ]


def test_scaling_underflow_logs_one_warning_per_call(caplog):
    """
    A scoring call in which a sequence falls back logs one warning naming
    how many of how many sequences did and the first index, MAP ``decode``
    and filtered ``predict_proba`` included; a scaling call without
    underflow logs none.
    """
    model, _ = _far_gaussian()
    A, B, C = _three_sequences()
    model.implementation = "scaling"
    with caplog.at_level("WARNING", logger="hmmcraft.base"):
        model.score(np.concatenate([A, C]), [40, 50])
        assert _underflow_records(caplog) == []
        model.score(np.concatenate([A, B, C]), [40, 30, 50])
        records = _underflow_records(caplog)
        caplog.clear()
        model.decode(np.concatenate([A, B, C]), [40, 30, 50], "map")
        map_records = _underflow_records(caplog)
        caplog.clear()
        model.predict_proba(
            np.concatenate([A, B, C]), [40, 30, 50], filtered=True
        )
        filtered_records = _underflow_records(caplog)
    for found in (records, map_records, filtered_records):
        assert len(found) == 1
        assert found[0].levelname == "WARNING"
        assert "1 of 3 sequences" in found[0].getMessage()
        assert "index 1" in found[0].getMessage()


def test_scaling_underflow_logs_one_warning_per_e_step(caplog):
    """An E-step in which sequences fall back logs one warning."""
    data = _upstream_far_data()
    with caplog.at_level("WARNING", logger="hmmcraft.base"):
        _fixed_gaussian("diag", "scaling").fit(data, [200, 200])
        records = _underflow_records(caplog)
        assert len(records) == 1
        assert "1 of 2 sequences" in records[0].getMessage()
        caplog.clear()
        _fixed_gaussian("diag", "scaling").fit(data[200:])
        assert _underflow_records(caplog) == []


# A sequence of probability zero ----------------------------------------------

# The record logged for sequences of probability zero, with the count, the
# number of sequences and the first index to fill in.
ZERO_RECORD = (
    "{} of {} sequences have probability zero under the model (the first "
    "at index {}); their log-probability is -inf, their decoded states are "
    "undefined, and so are their posteriors (with filtered=True, from the "
    "first sample at which the samples so far have probability zero)."
)


def _cycle(implementation="log"):
    """
    A three-state cycle 0 -> 1 -> 2 -> 0, each state as likely to start and
    each emitting its own symbol: symbol 2 right after symbol 0 needs a
    transition of probability zero.
    """
    h = hmm.CategoricalHMM(3, init_params="", implementation=implementation)
    h.startprob_ = np.array([1 / 3, 1 / 3, 1 / 3])
    h.transmat_ = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]])
    h.emissionprob_ = np.eye(3)
    return h


CYCLE_IMPOSSIBLE = np.array([[0], [2]])
CYCLE_POSSIBLE = np.array([[0], [1], [2]])


def _zero_records(caplog):
    return [
        r
        for r in caplog.records
        if r.name == "hmmcraft.base" and "probability zero" in r.getMessage()
    ]


def _predict_map(h, X, lengths):
    h.algorithm = "map"
    return h.predict(X, lengths)


CYCLE_CALLS = {
    "decode-viterbi": lambda h, X, n: h.decode(X, n, algorithm="viterbi"),
    "decode-map": lambda h, X, n: h.decode(X, n, algorithm="map"),
    "predict": lambda h, X, n: h.predict(X, n),
    "predict-map": _predict_map,
    "score_samples": lambda h, X, n: h.score_samples(X, n),
    "predict_proba": lambda h, X, n: h.predict_proba(X, n),
    "predict_proba-filtered": (
        lambda h, X, n: h.predict_proba(X, n, filtered=True)
    ),
}
# The calls that return under implementation="scaling" for an impossible
# sequence: Viterbi runs in log space under either implementation.
CYCLE_SCALING_CALLS = ("decode-viterbi", "predict")


def _check_impossible_values(name, result):
    """
    Assert the values *name* gives on ``CYCLE_IMPOSSIBLE``: 0.3.3's, and for
    the filtered posteriors the first sample's state, then NaN from the
    impossible second sample on.
    """
    nan_rows = np.full((2, 3), np.nan)
    if name == "decode-viterbi":
        log_prob, states = result
        assert log_prob == -np.inf
        assert states.dtype == np.intp
        assert states.tolist() == [2, 0]
    elif name == "decode-map":
        log_prob, states = result
        assert np.isnan(log_prob)
        assert states.dtype == np.intp
        assert states.tolist() == [0, 0]
    elif name in ("predict", "predict-map"):
        assert result.dtype == np.intp
        assert result.tolist() == ([2, 0] if name == "predict" else [0, 0])
    elif name == "score_samples":
        log_prob, posteriors = result
        assert log_prob == -np.inf
        assert posteriors.dtype == np.float64
        assert_array_equal(posteriors, nan_rows)
    elif name == "predict_proba-filtered":
        assert result.dtype == np.float64
        assert_array_equal(result, [[1.0, 0.0, 0.0], [np.nan] * 3])
    else:
        assert result.dtype == np.float64
        assert_array_equal(result, nan_rows)


@pytest.mark.parametrize(
    "name, implementation",
    [(name, "log") for name in CYCLE_CALLS]
    + [(name, "scaling") for name in CYCLE_SCALING_CALLS],
    ids=[f"{name}-log" for name in CYCLE_CALLS]
    + [f"{name}-scaling" for name in CYCLE_SCALING_CALLS],
)
def test_a_sequence_of_probability_zero_logs_one_warning_with_its_values(
    name, implementation, caplog
):
    """
    A call on a sequence the model gives probability zero returns 0.3.3's
    values (a Viterbi path the model cannot take with log-probability -inf,
    NaN posteriors, MAP states from them with a NaN log-probability; the
    filtered posteriors are NaN from the impossible sample on) and
    logs one ``WARNING`` on ``hmmcraft.base`` with the count, the number of
    sequences and the first index. Runs under
    ``np.errstate(invalid="ignore")``: the posteriors subtract -inf from
    -inf.
    """
    h = _cycle(implementation)
    with (
        np.errstate(invalid="ignore"),
        caplog.at_level("WARNING", logger="hmmcraft.base"),
    ):
        result = CYCLE_CALLS[name](h, CYCLE_IMPOSSIBLE, None)
    records = _zero_records(caplog)
    _check_impossible_values(name, result)
    if name == "predict_proba":
        with np.errstate(invalid="ignore"):
            _, posteriors = h.score_samples(CYCLE_IMPOSSIBLE)
        assert _as_bytes(result) == _as_bytes(posteriors)
    assert len(records) == 1
    assert records[0].levelname == "WARNING"
    assert records[0].getMessage() == ZERO_RECORD.format(1, 1, 0)


@pytest.mark.parametrize("implementation", ["log", "scaling"])
@pytest.mark.parametrize(
    "call",
    [*CYCLE_CALLS.values(), lambda h, X, n: h.score(X, n)],
    ids=[*CYCLE_CALLS, "score"],
)
def test_a_possible_sequence_logs_no_probability_zero_warning(
    call, implementation, caplog
):
    """A sequence of nonzero probability logs no probability-zero record."""
    with caplog.at_level("WARNING", logger="hmmcraft.base"):
        call(_cycle(implementation), CYCLE_POSSIBLE, None)
    assert _zero_records(caplog) == []


def _states_or_posteriors(result):
    """The per-sample array of a call's result."""
    return result[1] if isinstance(result, tuple) else result


@pytest.mark.parametrize(
    "layout, expected",
    [
        ("PIP", (1, 3, 1)),
        ("PIPI", (2, 4, 1)),
    ],
    ids=["one-of-three", "two-of-four"],
)
@pytest.mark.parametrize(
    "name, implementation",
    [
        ("decode-viterbi", "log"),
        ("decode-viterbi", "scaling"),
        ("decode-map", "log"),
        ("predict", "log"),
        ("predict-map", "log"),
        ("score_samples", "log"),
        ("predict_proba", "log"),
        ("predict_proba-filtered", "log"),
    ],
    ids=lambda v: v,
)
def test_impossible_sequences_among_others_are_counted_and_the_first_named(
    name, implementation, layout, expected, caplog
):
    """
    With ``lengths``, a call logs one record for the sequences of
    probability zero, giving their count, the number of sequences and the
    index of the first; the rows of every sequence are those of the same
    call on that sequence alone. Runs under ``np.errstate(invalid="ignore")``:
    the posteriors of an impossible sequence subtract -inf from -inf.
    """
    sequences = {"P": CYCLE_POSSIBLE, "I": CYCLE_IMPOSSIBLE}
    parts = [sequences[c] for c in layout]
    call = CYCLE_CALLS[name]
    with np.errstate(invalid="ignore"):
        with caplog.at_level("WARNING", logger="hmmcraft.base"):
            rows = _states_or_posteriors(
                call(
                    _cycle(implementation),
                    np.concatenate(parts),
                    [len(p) for p in parts],
                )
            )
        records = _zero_records(caplog)
        alone = [
            _states_or_posteriors(call(_cycle(implementation), p, None))
            for p in parts
        ]
    ends = np.cumsum([len(p) for p in parts])
    for part_rows, part_alone in zip(
        np.split(rows, ends[:-1]), alone, strict=True
    ):
        assert _as_bytes(part_rows) == _as_bytes(part_alone)
    assert len(records) == 1
    assert records[0].getMessage() == ZERO_RECORD.format(*expected)


@pytest.mark.parametrize(
    "call, expected",
    [
        (lambda h, X: h.score(X), -np.inf),
        (lambda h, X: h.aic(X), np.inf),
        (lambda h, X: h.bic(X), np.inf),
    ],
    ids=["score", "aic", "bic"],
)
def test_score_of_a_sequence_of_probability_zero_logs_nothing(
    call, expected, caplog
):
    """
    ``score``, ``aic`` and ``bic`` of a sequence of probability zero under
    ``"log"`` return what 0.3.3 does (a score of -inf, so an infinite
    criterion) and log no probability-zero record: the infinity speaks for
    itself.
    """
    with caplog.at_level("WARNING", logger="hmmcraft.base"):
        value = call(_cycle(), CYCLE_IMPOSSIBLE)
    assert value == expected
    assert _zero_records(caplog) == []


class _NanCategoricalHMM(hmm.CategoricalHMM):
    """A categorical model whose likelihood is zero and log-likelihood NaN."""

    def _compute_likelihood(self, X):
        return np.zeros((len(X), self.n_components))

    def _compute_log_likelihood(self, X):
        return np.full((len(X), self.n_components), np.nan)


def test_a_nan_log_likelihood_is_not_probability_zero(caplog):
    """
    A NaN log-likelihood logs no probability-zero record under ``"log"``
    (``score_samples`` and Viterbi ``decode``), and under ``"scaling"``
    raises the kernel's underflow error again, without a cause. Runs under
    ``np.errstate(invalid="ignore")``: the posteriors are computed from NaN.
    """
    h = _NanCategoricalHMM(3, init_params="")
    h.startprob_ = np.array([1 / 3, 1 / 3, 1 / 3])
    h.transmat_ = np.full((3, 3), 1 / 3)
    h.emissionprob_ = np.eye(3)
    with (
        np.errstate(invalid="ignore"),
        caplog.at_level("WARNING", logger="hmmcraft.base"),
    ):
        log_prob, _ = h.score_samples(CYCLE_POSSIBLE)
        assert np.isnan(log_prob)
        h.decode(CYCLE_POSSIBLE, algorithm="viterbi")
    assert _zero_records(caplog) == []
    h.implementation = "scaling"
    with pytest.raises(ValueError, match=re.escape(UNDERFLOW_TEXT)) as info:
        h.score_samples(CYCLE_POSSIBLE)
    assert str(info.value) == UNDERFLOW_TEXT
    assert info.value.__cause__ is None


# The cycle fitted on two sequences, the second of probability zero: the first
# M-step divides 0 by 0 in startprob_, and every M-step after it.
CYCLE_FIT_X = np.concatenate(
    [np.tile(CYCLE_POSSIBLE, (5, 1)), CYCLE_IMPOSSIBLE]
)
CYCLE_FIT_LENGTHS = [15, 2]
CYCLE_FIT_ZERO_TEXT = (
    "startprob_ was not finite (NaN or infinite) after the M-step of "
    "iteration 1, and every M-step since left a value that is not finite; "
    "fit ended at iteration 10 with startprob_ not finite. In the E-step of "
    "iteration 1, a sequence had probability zero under the model (the "
    "first at index 1; its log-probability was -inf)."
)
START_PRIOR_HINT = (
    " startprob_prior has an entry below 1: the start update sets to zero "
    "each state whose start probability is 0 and each state in which no "
    "more sequences are expected to start than 1 minus its prior, and has "
    "nothing to normalize when that is every state."
)


def _cycle_with_start_prior(implementation):
    h = _cycle(implementation)
    h.startprob_prior = 0.5
    return h


# id, implementation, model, call, its message, the text of its cause or
# None.
CYCLE_FIT_ZERO_CASES = [
    ("log-fit", "log", _cycle, "fit", CYCLE_FIT_ZERO_TEXT, None),
    (
        "log-fit-startprob_prior",
        "log",
        _cycle_with_start_prior,
        "fit",
        CYCLE_FIT_ZERO_TEXT + START_PRIOR_HINT,
        None,
    ),
    (
        "scaling-score_samples",
        "scaling",
        _cycle,
        "score_samples",
        ZERO_PROBABILITY_TEXT.format(1),
        UNDERFLOW_TEXT,
    ),
    (
        "scaling-fit",
        "scaling",
        _cycle,
        "fit",
        ZERO_PROBABILITY_TEXT.format(1),
        UNDERFLOW_TEXT,
    ),
]


@pytest.mark.parametrize(
    "implementation, build, call, message, cause",
    [case[1:] for case in CYCLE_FIT_ZERO_CASES],
    ids=[case[0] for case in CYCLE_FIT_ZERO_CASES],
)
def test_fit_and_scaling_name_the_sequence_of_probability_zero(
    implementation, build, call, message, cause
):
    """
    The cycle on two sequences, the second of probability zero. Under
    ``"log"``, ``fit`` raises the ``NumericalError`` naming ``startprob_``,
    then the iteration whose E-step gave that sequence a log-probability of
    -inf and its index, before the sentence on a start prior below 1. Under
    ``"scaling"``, ``score_samples`` and ``fit`` raise the ``NumericalError``
    naming the sequence by its index, the kernel's underflow error its
    cause. The model keeps no E-step attribute. Error state
    ``all="ignore"``: the M-step divides 0 by 0.
    """
    model = build(implementation)
    with (
        np.errstate(all="ignore"),
        pytest.raises(ValueError, match=rf"^{re.escape(message)}$") as raised,
    ):
        getattr(model, call)(CYCLE_FIT_X, CYCLE_FIT_LENGTHS)
    assert type(raised.value) is NumericalError
    assert str(raised.value) == message
    found = raised.value.__cause__
    assert (None if found is None else str(found)) == cause
    assert "_estep_zero" not in vars(model)


def test_log_fit_names_the_first_of_two_sequences_of_probability_zero():
    """
    Under ``"log"``, with the sequences at index 1 and 3 of four of
    probability zero, ``fit``'s error names index 1. Error state
    ``all="ignore"``.
    """
    X = np.concatenate([CYCLE_FIT_X, CYCLE_POSSIBLE, CYCLE_IMPOSSIBLE])
    with (
        np.errstate(all="ignore"),
        pytest.raises(
            ValueError, match=rf"^{re.escape(CYCLE_FIT_ZERO_TEXT)}$"
        ),
    ):
        _cycle().fit(X, [15, 2, 3, 2])


def test_a_fit_that_returns_with_probability_zero_still_returns(caplog):
    """
    A ``"log"`` fit in which a sequence has probability zero in every E-step
    and whose M-step leaves every value finite (``params=""``) returns the
    model, its parameters as they were, and logs no probability-zero record.
    Error state ``all="ignore"``.
    """
    model = _cycle()
    model.params = ""
    before = {
        name: getattr(model, name).copy()
        for name in ("startprob_", "transmat_", "emissionprob_")
    }
    with (
        np.errstate(all="ignore"),
        caplog.at_level("WARNING", logger="hmmcraft.base"),
    ):
        assert model.fit(CYCLE_FIT_X, CYCLE_FIT_LENGTHS) is model
    for name, value in before.items():
        assert_array_equal(getattr(model, name), value)
    assert _zero_records(caplog) == []
    assert "_estep_zero" not in vars(model)


# The E-step's private list ---------------------------------------------------


def _sequence_recorder(model):
    """
    Make ``model`` record, at each accumulation, whether the E-step's
    private list holds the sequence being accumulated.
    """
    cls = type(model)

    class Recorder(cls):
        def _accumulate_sufficient_statistics(self, stats, X, *args):
            self.seen.append(vars(self)["_estep_values"][0] is X)
            super()._accumulate_sufficient_statistics(stats, X, *args)

    model.__class__ = Recorder
    model.seen = []
    return model


@pytest.mark.parametrize("implementation", ["log", "scaling"])
@pytest.mark.parametrize("name", ["GaussianHMM", "GMMHMM"])
def test_e_step_values_hold_the_sequence_while_it_is_computed(
    name, implementation
):
    """
    While ``_do_estep`` computes a sequence, its private list on the
    instance holds that sequence first.
    """
    _, factory, X = MODEL_CASES[MODEL_IDS.index(name)]
    model = factory(2)
    model.implementation = implementation
    model.n_iter = 1
    _sequence_recorder(model).fit(X, [12, 8])
    assert model.seen == [True, True]
    assert "_estep_values" not in vars(model)


class _RaisingStatistics(hmm.GMMHMM):
    def _accumulate_sufficient_statistics(self, *args, **kwargs):
        raise RuntimeError("accumulation failed")


class _RaisingLikelihood(hmm.GMMHMM):
    def _compute_log_likelihood(self, X):
        raise RuntimeError("likelihood failed")


def _estep_values_cases():
    """(id, model, X, the error fit raises or None)."""
    cases = [(name, factory(2), X, None) for name, factory, X in MODEL_CASES]
    _, _, X = MODEL_CASES[MODEL_IDS.index("GMMHMM")]
    cases += [
        (
            "GMMHMM-statistics-raise",
            _RaisingStatistics(2, n_mix=2, random_state=0),
            X,
            RuntimeError,
        ),
        (
            "GMMHMM-likelihood-raise",
            _RaisingLikelihood(2, n_mix=2, random_state=0),
            X,
            RuntimeError,
        ),
        ("impossible-scaling", _impossible(), IMPOSSIBLE, ValueError),
    ]
    return cases


@pytest.mark.parametrize(
    "case",
    _estep_values_cases(),
    ids=[case[0] for case in _estep_values_cases()],
)
def test_e_step_values_are_removed_after_a_fit_and_when_a_hook_raises(case):
    """
    The E-step's private list does not outlive ``fit``, also when a hook
    raises; every name ``fit`` adds to the instance ends in an underscore,
    but ``n_features``, which the start sets, and for a ``GMMHMM``
    ``_broadcast_priors``, the priors as its M-step reads them.
    """
    _, model, X, error = case
    before = set(vars(model))
    if error is None:
        model.fit(X)
    else:
        with pytest.raises(error):
            model.fit(X)
    assert "_estep_values" not in vars(model)
    assert type(model)._estep_values is None
    added = {
        name for name in set(vars(model)) - before if not name.endswith("_")
    }
    allowed = {"n_features"}
    if isinstance(model, hmm.GMMHMM):
        allowed.add("_broadcast_priors")
    assert added <= allowed


# A value the last M-step left NaN or infinite --------------------------------


def _finite_values(value):
    """Whether ``value``, as floats, holds no NaN and no infinity."""
    return bool(np.all(np.isfinite(np.asarray(value, dtype=float))))


def _without_reads(model):
    """
    Make ``model`` fit as a loop that reads nothing after an M-step: its
    ``_non_finite_mstep_value`` finds no value that is not finite.
    """
    cls = type(model)

    class WithoutReads(cls):
        def _non_finite_mstep_value(self):
            """Read nothing."""

    model.__class__ = WithoutReads
    return model


def _counting_reads(model):
    """Make ``model`` count the calls of ``_non_finite_mstep_value``."""
    cls = type(model)

    class CountingReads(cls):
        reads = 0

        def _non_finite_mstep_value(self):
            self.reads += 1
            return super()._non_finite_mstep_value()

    model.__class__ = CountingReads
    return model


def _fit_outcome(model, X, lengths, state, caplog):
    """
    Fit ``model`` under the error state ``state`` and return what can be
    seen of it: the error, the fitted arrays and the history as bytes, the
    warnings and the ``hmmcraft.base`` log records.
    """
    caplog.clear()
    error = None
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with (
            caplog.at_level("DEBUG", logger="hmmcraft.base"),
            np.errstate(**state),
        ):
            try:
                model.fit(X, lengths)
            except (ValueError, FloatingPointError, RuntimeWarning) as exc:
                error = (type(exc), str(exc))
    arrays = {
        name: (value.dtype, value.shape, value.tobytes())
        for name, value in _fitted_arrays(model).items()
    }
    history = np.asarray(list(model.monitor_.history)).tobytes()
    return (
        error,
        arrays,
        history,
        [(w.category, str(w.message)) for w in caught],
        [
            (r.levelno, r.getMessage())
            for r in caplog.records
            if r.name == "hmmcraft.base"
        ],
    )


ERROR_STATES = [{}, {"all": "raise"}, {"all": "ignore"}]
ERROR_STATE_IDS = ["suite", "all=raise", "all=ignore"]


@pytest.mark.parametrize("state", ERROR_STATES, ids=ERROR_STATE_IDS)
@pytest.mark.parametrize("case", OCCUPANCY_CASES, ids=OCCUPANCY_IDS)
def test_a_finite_fit_is_the_fit_without_reads(case, state, caplog):
    """
    A fit whose values are finite after every M-step returns what a loop
    that reads nothing after an M-step returns: the fitted arrays and the
    history as bytes, the warnings and the log records, or the same error,
    under the suite's error state (``all="warn"``), ``all="raise"`` and
    ``all="ignore"``: the reads are comparisons and set no floating-point
    flag.
    """
    _, factory, X, _ = case
    got = _fit_outcome(factory(), X, LENGTHS, state, caplog)
    expected = _fit_outcome(
        _without_reads(factory()), X, LENGTHS, state, caplog
    )
    assert got == expected


@pytest.mark.parametrize("case", OCCUPANCY_CASES, ids=OCCUPANCY_IDS)
def test_fit_reads_the_m_step_values_once_per_iteration(case):
    """``fit`` reads the M-step's values after each of its M-steps."""
    _, factory, X, _ = case
    model = _counting_reads(factory()).fit(X, LENGTHS)
    assert model.monitor_.iter == 4
    assert model.reads == model.monitor_.iter


def _start_prior_below_one(n_iter=3):
    """
    A two-state ``CategoricalHMM`` whose ``startprob_prior`` of 0.2 sets
    every start probability to 0 in its first start update, which then
    divides 0 by 0.
    """
    model = hmm.CategoricalHMM(
        n_components=2,
        startprob_prior=0.2,
        n_iter=n_iter,
        init_params="",
        params="st",
    )
    model.startprob_ = np.array([0.6, 0.4])
    model.transmat_ = np.array([[0.7, 0.3], [0.4, 0.6]])
    model.emissionprob_ = np.array([[0.1, 0.4, 0.5], [0.6, 0.3, 0.1]])
    return model, np.array([[1, 0, 2, 1, 2, 0]]).T


def test_fit_raises_when_a_start_prior_below_one_leaves_no_start():
    """
    ``fit`` runs its three iterations and raises ``ValueError`` naming
    ``startprob_``, the iteration it was first not finite and the start
    prior; the model and its history are those the loop left. Error state
    ``all="ignore"``: the suite turns the warning of the 0 / 0 into an
    error.
    """
    model, X = _start_prior_below_one()
    with (
        np.errstate(all="ignore"),
        pytest.raises(
            ValueError,
            match=r"^startprob_\b.*\biteration 1\b.*\bstartprob_prior\b",
        ),
    ):
        model.fit(X)
    history = list(model.monitor_.history)
    assert len(history) == 3
    assert history[0] == -6.880135753982005
    assert np.isnan(history[1:]).all()
    assert np.isnan(np.asarray(model.startprob_)).all()


def test_start_prior_below_one_keeps_the_error_of_all_raise():
    """
    Under ``all="raise"`` the start update's 0 / 0 raises
    ``FloatingPointError`` in the first M-step, as before.
    """
    model, X = _start_prior_below_one()
    with np.errstate(all="raise"), pytest.raises(FloatingPointError):
        model.fit(X)
    assert list(model.monitor_.history) == []


NON_FINITE_START = np.array([0.5, 0.5])
NON_FINITE_TRANSMAT = np.full((2, 2), 0.5)
NON_FINITE_SYMBOLS = np.array([[0, 1, 0, 1, 1, 0]]).T
NON_FINITE_POINTS = np.array([[0.0], [0.5], [1.0], [4.0], [4.5], [5.0]])


def _with_start(model):
    model.startprob_ = NON_FINITE_START
    model.transmat_ = NON_FINITE_TRANSMAT
    return model


def _categorical(n_iter, **kwargs):
    model = _with_start(
        hmm.CategoricalHMM(
            2, init_params="", n_iter=n_iter, tol=-np.inf, **kwargs
        )
    )
    model.emissionprob_ = np.array([[0.7, 0.3], [0.2, 0.8]])
    return model, NON_FINITE_SYMBOLS, None


def _multinomial_without_mass(n_iter):
    # State 1 gives the second symbol probability 0 and every row holds it.
    model = _with_start(
        hmm.MultinomialHMM(
            2, n_trials=3, init_params="", n_iter=n_iter, tol=-np.inf
        )
    )
    model.emissionprob_ = np.array([[0.5, 0.5], [1.0, 0.0]])
    return model, np.array([[2, 1], [1, 2], [1, 2], [2, 1]]), None


def _poisson_without_mass(n_iter, **kwargs):
    # State 1 has rate 0 for a feature whose counts are all positive.
    model = _with_start(
        hmm.PoissonHMM(2, init_params="", n_iter=n_iter, tol=-np.inf, **kwargs)
    )
    model.lambdas_ = np.array([[1.0, 1.0], [0.0, 1.0]])
    return model, np.array([[1, 0], [2, 1], [1, 3], [1, 1]]), None


def _gaussian(
    n_iter,
    covariance_type="diag",
    params="stmc",
    cls=hmm.GaussianHMM,
    **kwargs,
):
    model = _with_start(
        cls(
            2,
            covariance_type,
            init_params="",
            params=params,
            n_iter=n_iter,
            tol=-np.inf,
            **kwargs,
        )
    )
    model.means_ = np.array([[0.5], [4.5]])
    model.covars_ = {
        "diag": np.ones((2, 1)),
        "full": np.ones((2, 1, 1)),
        "tied": np.ones((1, 1)),
    }[covariance_type]
    return model, NON_FINITE_POINTS, None


def _gmm_without_mass(n_iter, params="stmcw"):
    # State 1 is so far from every sample that its posterior is 0.
    model = _with_start(
        hmm.GMMHMM(
            2,
            n_mix=2,
            init_params="",
            params=params,
            n_iter=n_iter,
            tol=-np.inf,
        )
    )
    model.weights_ = np.full((2, 2), 0.5)
    model.means_ = np.array([[[0.0], [5.0]], [[1e6], [2e6]]])
    model.covars_ = np.ones((2, 2, 1))
    return model, NON_FINITE_POINTS, None


def _variational_categorical_zero_row(n_iter):
    model = vhmm.VariationalCategoricalHMM(
        2, n_features=2, init_params="", n_iter=n_iter, tol=-np.inf
    )
    model.startprob_prior_ = model.startprob_posterior_ = np.ones(2)
    model.transmat_prior_ = model.transmat_posterior_ = np.ones((2, 2))
    model.emissionprob_prior_ = np.ones((2, 2))
    model.emissionprob_posterior_ = np.array([[1.0, 2.0], [0.0, 0.0]])
    return model, NON_FINITE_SYMBOLS, None


def _variational_gaussian_negative_determinant(n_iter):
    # A fitted model whose first scale matrix is given an inverse with a
    # negative determinant: its likelihood is NaN.
    _, _, X, _ = OCCUPANCY_CASES[OCCUPANCY_IDS.index("VariationalGaussianHMM")]
    model = vhmm.VariationalGaussianHMM(
        2, "full", n_iter=4, random_state=0
    ).fit(X, LENGTHS)
    model.init_params, model.n_iter = "", n_iter
    model.scale_posterior_ = np.array(model.scale_posterior_)
    model.scale_posterior_[0] = [[1.0, 2.0], [2.0, 1.0]]
    return model, X, LENGTHS


NON_FINITE_FITS = {
    "CategoricalHMM-infinite-startprob_prior": (
        lambda n: _categorical(n, startprob_prior=np.inf),
        "startprob_",
    ),
    "CategoricalHMM-infinite-transmat_prior": (
        lambda n: _categorical(n, transmat_prior=np.inf),
        "transmat_",
    ),
    "CategoricalHMM-infinite-emissionprob_prior": (
        lambda n: _categorical(n, emissionprob_prior=np.inf),
        "emissionprob_",
    ),
    "MultinomialHMM-state-without-mass": (
        _multinomial_without_mass,
        "emissionprob_",
    ),
    "PoissonHMM-state-without-mass": (_poisson_without_mass, "lambdas_"),
    "PoissonHMM-state-without-mass-lambdas_prior": (
        lambda n: _poisson_without_mass(n, lambdas_prior=1.0),
        "lambdas_",
    ),
    "GaussianHMM-infinite-means_prior": (
        lambda n: _gaussian(n, means_prior=np.inf, means_weight=1.0),
        "means_",
    ),
    "GaussianHMM-infinite-covars_prior": (
        lambda n: _gaussian(n, covars_prior=np.inf),
        "covars_",
    ),
    "GMMHMM-state-without-mass": (_gmm_without_mass, "weights_"),
    "GMMHMM-state-without-mass-mc": (
        lambda n: _gmm_without_mass(n, params="mc"),
        "means_",
    ),
    "VariationalCategoricalHMM-zero-posterior-row": (
        _variational_categorical_zero_row,
        "startprob_posterior_",
    ),
    "VariationalGaussianHMM-negative-determinant": (
        _variational_gaussian_negative_determinant,
        "startprob_posterior_",
    ),
}


# The likelihood of the variational Gaussian row warns through ``warnings``.
NON_FINITE_NAMES = [
    pytest.param(
        name,
        marks=pytest.mark.filterwarnings(
            "ignore:invalid value encountered in log:RuntimeWarning"
        )
        if name.startswith("VariationalGaussianHMM")
        else (),
    )
    for name in NON_FINITE_FITS
]


@pytest.mark.parametrize("n_iter", [1, 3])
@pytest.mark.parametrize("name", NON_FINITE_NAMES)
def test_fit_raises_naming_the_value_first_not_finite(name, n_iter):
    """
    A fit that ends with a value its M-step wrote NaN or infinite raises
    ``ValueError`` naming the value that was first not finite, in the order
    the M-step computes them, and the iteration, also after NaN has spread
    to the other values; it says that every M-step since left a value not
    finite only when there was one since; it removes an earlier
    ``stop_reason_`` and sets none. Error state ``all="ignore"``: the suite
    turns the warnings of these divisions into errors.
    """
    build, first = NON_FINITE_FITS[name]
    model, X, lengths = build(n_iter)
    model.stop_reason_ = "tol"
    with (
        np.errstate(all="ignore"),
        pytest.raises(
            ValueError, match=rf"^{first}\b.*\biteration 1\b"
        ) as raised,
    ):
        model.fit(X, lengths)
    message = str(raised.value)
    assert ("every M-step since" in message) == (n_iter > 1)
    if n_iter == 1:
        assert "; fit ended after that M-step." in message
        assert message.count("iteration 1") == 1
    else:
        assert re.search(rf"\bended at iteration {n_iter}\b", message)
    if name == "CategoricalHMM-infinite-startprob_prior":
        # No entry below 1: the sentence on the prior is left out.
        assert "startprob_prior" not in message
    assert model.monitor_.iter == n_iter
    assert not _finite_values(getattr(model, first))
    # A fit that raises sets no reason and leaves none of an earlier fit.
    assert not hasattr(model, "stop_reason_")


def _far_mean_full(n_iter, cls=hmm.GaussianHMM):
    # State 1 is so far from every sample that it gets no posterior mass.
    model, X, _ = _gaussian(n_iter, "full", "c", cls)
    model.means_ = np.array([[0.5], [1e6]])
    return model, X


def test_full_covariance_without_mass_raises_naming_it():
    """
    A ``full`` state without posterior mass, ``params="c"``: its covariance
    is infinite after the first M-step, and a fit of one iteration raises
    naming ``covars_``. Error state ``all="ignore"``.
    """
    model, X = _far_mean_full(1)
    with (
        np.errstate(all="ignore"),
        pytest.raises(ValueError, match=r"^covars_\b.*\biteration 1\b"),
    ):
        model.fit(X)


@pytest.mark.parametrize(
    "build",
    [
        pytest.param(lambda: _far_mean_full(3), id="full-state-without-mass"),
        pytest.param(
            lambda: _gaussian(2, "tied", covars_prior=np.inf)[:2],
            id="tied-infinite-covars_prior",
        ),
    ],
)
def test_an_e_step_error_after_a_non_finite_m_step_is_named(build):
    """
    A ``full`` or ``tied`` fit whose covariance is not finite after the
    first M-step stops in the second E-step on SciPy's error: ``fit``
    raises the ``NumericalError`` naming ``covars_`` and that E-step, with
    SciPy's error as its cause. Error state ``all="ignore"``.
    """
    model, X = build()
    with (
        np.errstate(all="ignore"),
        pytest.raises(
            ValueError,
            match=r"^covars_\b.*\bfit ended in the E-step of iteration 2\.$",
        ) as raised,
    ):
        model.fit(X)
    assert type(raised.value) is NumericalError
    cause = raised.value.__cause__
    assert type(cause) is ValueError
    assert "must not contain infs or NaNs" in str(cause)
    assert model.monitor_.iter == 1


def _full_states_without_mass(n_iter):
    model = hmm.GaussianHMM(
        3,
        "full",
        means_weight=1,
        init_params="mc",
        n_iter=n_iter,
        random_state=0,
    )
    model.startprob_ = np.array([1.0, 0.0, 0.0])
    model.transmat_ = np.eye(3)
    return model, np.random.RandomState(10).normal(size=(100, 1))


@pytest.mark.parametrize("n_iter", [1, 2])
def test_full_e_step_error_after_a_non_finite_m_step_is_named(n_iter):
    """
    Three ``full`` states, two of which never receive mass: their
    covariance is not finite after the first M-step. One iteration raises
    at the end of the loop, naming the iteration once; two raise in the
    second E-step, naming it, with SciPy's error as the cause; both raise
    ``NumericalError``. Error state ``all="ignore"``.
    """
    model, X = _full_states_without_mass(n_iter)
    with (
        np.errstate(all="ignore"),
        pytest.raises(ValueError, match=r"^covars_ was not finite") as raised,
    ):
        model.fit(X)
    assert type(raised.value) is NumericalError
    message = str(raised.value)
    start = (
        "covars_ was not finite (NaN or infinite) after the M-step of "
        "iteration 1; fit ended "
    )
    cause = raised.value.__cause__
    if n_iter == 1:
        assert message == start + "after that M-step."
        assert message.count("iteration") == 1
        assert cause is None
    else:
        assert message == start + "in the E-step of iteration 2."
        assert type(cause) is ValueError
        assert str(cause) == "array must not contain infs or NaNs"
    assert model.monitor_.iter == 1


def test_an_e_step_error_with_finite_parameters_is_raised_as_before():
    """
    An E-step error after M-steps that left every value finite, here a
    sequence of probability zero under ``"scaling"`` in the first E-step,
    is raised as it is, a ``NumericalError`` with its own cause.
    """
    model = _with_start(
        hmm.CategoricalHMM(
            2, init_params="", n_iter=2, implementation="scaling"
        )
    )
    model.emissionprob_ = np.array([[1.0, 0.0], [1.0, 0.0]])
    text = (
        "forward pass failed with underflow; a sequence has probability zero "
        "under the model (the first at index 0; its log-probability is -inf)"
    )
    with pytest.raises(ValueError, match=rf"^{re.escape(text)}$") as raised:
        model.fit(np.array([[0], [1], [0]]))
    assert type(raised.value) is NumericalError
    assert str(raised.value.__cause__).startswith(
        "forward pass failed with underflow"
    )


class _EStepRaisingFloatingPointError(hmm.GaussianHMM):
    def _do_estep(self, X, lengths):
        if not _finite_values(self.covars_):
            raise FloatingPointError("invalid value")
        return super()._do_estep(X, lengths)


def test_only_a_value_error_of_the_e_step_is_named():
    """
    An E-step error that is not a ``ValueError``, here a
    ``FloatingPointError``, after a covariance that is not finite is raised
    as it is. Error state ``all="ignore"``.
    """
    model, X = _far_mean_full(3, _EStepRaisingFloatingPointError)
    with np.errstate(all="ignore"), pytest.raises(FloatingPointError):
        model.fit(X)
    assert model.monitor_.iter == 1


class _EStepRaisingAfterNonFiniteStart(hmm.CategoricalHMM):
    def _do_estep(self, X, lengths):
        if not _finite_values(self.startprob_):
            raise ValueError("boom")
        return super()._do_estep(X, lengths)


def test_an_e_step_error_after_probability_zero_names_the_sequence():
    """
    The cycle on two sequences, the second of probability zero, under
    ``"log"``: the first M-step leaves ``startprob_`` NaN and the second
    E-step raises. ``fit`` raises the ``NumericalError`` naming
    ``startprob_`` and that E-step, then the sequence the first E-step gave a
    log-probability of -inf, with the E-step's error as its cause; the model
    keeps no E-step attribute. Error state ``all="ignore"``.
    """
    model = _EStepRaisingAfterNonFiniteStart(3, init_params="")
    model.startprob_ = np.array([1 / 3, 1 / 3, 1 / 3])
    model.transmat_ = np.array(
        [[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]]
    )
    model.emissionprob_ = np.eye(3)
    with (
        np.errstate(all="ignore"),
        pytest.raises(ValueError, match=r"^startprob_ was not") as raised,
    ):
        model.fit(CYCLE_FIT_X, CYCLE_FIT_LENGTHS)
    assert type(raised.value) is NumericalError
    assert str(raised.value) == (
        "startprob_ was not finite (NaN or infinite) after the M-step of "
        "iteration 1; fit ended in the E-step of iteration 2. In the E-step "
        "of iteration 1, a sequence had probability zero under the model "
        "(the first at index 1; its log-probability was -inf)."
    )
    cause = raised.value.__cause__
    assert type(cause) is ValueError
    assert str(cause) == "boom"
    assert model.monitor_.iter == 1
    assert "_estep_zero" not in vars(model)


# The three endings of the message, each with and without a sequence of
# probability zero: (first, last, estep), the first value at iteration 2,
# then the message without it.
NON_FINITE_ENDINGS = {
    "one-iteration": (
        ("covars_", 2),
        ("covars_", 2),
        None,
        (
            "covars_ was not finite (NaN or infinite) after the M-step of "
            "iteration 2; fit ended after that M-step."
        ),
    ),
    "streak": (
        ("transmat_", 2),
        ("startprob_", 5),
        None,
        (
            "transmat_ was not finite (NaN or infinite) after the M-step of "
            "iteration 2, and every M-step since left a value that is not "
            "finite; fit ended at iteration 5 with startprob_ not finite."
        ),
    ),
    "e-step": (
        ("startprob_", 2),
        ("startprob_", 3),
        4,
        (
            "startprob_ was not finite (NaN or infinite) after the M-step "
            "of iteration 2, and every M-step since left a value that is "
            "not finite; fit ended in the E-step of iteration 4 with "
            "startprob_ not finite."
        ),
    ),
}


@pytest.mark.parametrize("zero", [None, 3], ids=["no-zero", "zero-3"])
@pytest.mark.parametrize("ending", list(NON_FINITE_ENDINGS))
def test_non_finite_fit_message_without_probability_zero_is_unchanged(
    ending, zero
):
    """
    ``_non_finite_fit_message`` gives each ending as it is without a
    sequence of probability zero, and with one adds the sentence naming the
    iteration of the first value not finite and the sequence's index after
    the ending and before the hint.
    """
    first, last, estep, text = NON_FINITE_ENDINGS[ending]
    if zero is not None:
        text += (
            " In the E-step of iteration 2, a sequence had "
            "probability zero under the model (the first at index 3; its "
            "log-probability was -inf)."
        )
    assert (
        base._non_finite_fit_message(first, last, " Hint.", estep, zero)
        == text + " Hint."
    )
    assert (
        base._non_finite_fit_message(first, last, "", estep=estep, zero=zero)
        == text
    )


def _overflow_gaussian(n_iter):
    """
    Ten samples from -3 to 3 and one at 1.3e154: the variance of the state
    that takes the far sample overflows to infinity in every second
    M-step, from the second, and is finite again after the next.
    """
    model = _with_start(
        hmm.GaussianHMM(
            2,
            "diag",
            means_weight=1,
            params="mc",
            init_params="",
            n_iter=n_iter,
            tol=-np.inf,
        )
    )
    model.means_ = np.array([[100.0], [0.0]])
    model.covars_ = np.array([[4.0], [1.0]])
    X = np.concatenate([np.linspace(-3.0, 3.0, 10), [1.3e154]])[:, None]
    return model, X


@pytest.mark.parametrize("n_iter", [1, 3, 5])
def test_a_fit_finite_at_its_end_returns_whatever_came_before(n_iter, caplog):
    """
    A fit whose values were infinite after an earlier M-step and are finite
    after its last returns what a loop that reads nothing returns, finite.
    Error state ``all="ignore"``: the suite turns the overflow warning into
    an error.
    """
    state = {"all": "ignore"}
    model, X = _overflow_gaussian(n_iter)
    got = _fit_outcome(model, X, None, state, caplog)
    expected = _fit_outcome(
        _without_reads(_overflow_gaussian(n_iter)[0]), X, None, state, caplog
    )
    assert got == expected
    assert got[0] is None
    assert all(_finite_values(v) for v in _fitted_arrays(model).values())


@pytest.mark.parametrize("n_iter", [2, 4, 10])
def test_a_fit_infinite_at_its_end_raises_naming_its_last_iteration(
    n_iter, caplog
):
    """
    The same fit ending after an M-step that left the variance infinite
    raises ``NumericalError`` naming ``covars_`` and that iteration; the
    model holds what a loop that reads nothing leaves. Error state
    ``all="ignore"``.
    """
    state = {"all": "ignore"}
    model, X = _overflow_gaussian(n_iter)
    got = _fit_outcome(model, X, None, state, caplog)
    expected = _fit_outcome(
        _without_reads(_overflow_gaussian(n_iter)[0]), X, None, state, caplog
    )
    assert got[0] is not None
    assert got[0][0] is NumericalError
    assert re.match(rf"^covars_\b.*\biteration {n_iter}\b", got[0][1])
    # The streak is the last M-step alone.
    assert "every M-step since" not in got[0][1]
    assert expected[0] is None
    assert got[1:] == expected[1:]
    assert np.isinf(np.asarray(model.covars_)).any()


def test_a_value_params_leaves_out_is_not_read():
    """
    A NaN ``startprob_`` assigned before a fit that does not update it
    (``params`` without ``"s"``) is no value of the M-step: ``fit``
    returns, as before.
    """
    model = vhmm.VariationalCategoricalHMM(
        2, n_iter=2, random_state=0, params="te"
    )
    model.startprob_ = np.array([np.nan, np.nan])
    model.fit(np.array([[0, 1, 0, 1, 1, 0, 2, 2, 1, 0]]).T)
    assert np.isnan(model.startprob_).all()
    assert np.isfinite(model.monitor_.history).all()


class _MStepWithoutStart(vhmm.VariationalCategoricalHMM):
    """An M-step of its own that never assigns ``startprob_``."""

    def _do_mstep(self, stats):
        self.startprob_posterior_ = self.startprob_prior_ + stats["start"]
        self.transmat_posterior_ = self.transmat_prior_ + stats["trans"]
        self.transmat_ = (
            self.transmat_posterior_
            / (self.transmat_posterior_.sum(axis=1)[:, None])
        )
        self.emissionprob_posterior_ = self.emissionprob_prior_ + stats["obs"]


def test_a_value_the_m_step_never_assigns_is_skipped():
    """A subclass whose M-step assigns no ``startprob_`` fits, as before."""
    model = _MStepWithoutStart(2, n_iter=2, random_state=0)
    model.fit(np.array([[0, 1, 0, 1, 1, 0, 2, 2, 1, 0]]).T)
    assert not hasattr(model, "startprob_")
    assert len(model.monitor_.history) == 2


# A state without mass keeps its rows -----------------------------------------

WITHOUT_MASS_CLASSES = [
    "CategoricalHMM",
    "GaussianHMM",
    "GMMHMM",
    "MultinomialHMM",
    "PoissonHMM",
]
# The record fit logs for each parameter whose rows an M-step kept.
KEPT_ROWS_RECORD = (
    "In the M-step of iteration {}, the update of {} gave a row of zeros to "
    "the states {}, whose expected counts were all zero; each keeps the row "
    "it had before that M-step."
)


def _without_mass(name, implementation, params="st"):
    """
    ``(model, X)``: a three-state model of class *name* that starts in
    state 0 and never leaves it (``transmat_`` the identity), on 30 samples
    drawn with ``RandomState(0)``, three iterations: states 1 and 2 get no
    posterior mass and no expected transition out of them. ``"two-state"``
    is a ``CategoricalHMM`` on ``NON_FINITE_SYMBOLS`` that never visits its
    state 1, two iterations.
    """
    keywords = {
        "init_params": "",
        "params": params,
        "tol": -np.inf,
        "implementation": implementation,
    }
    if name == "two-state":
        model = hmm.CategoricalHMM(2, n_iter=2, **keywords)
        model.startprob_ = np.array([1.0, 0.0])
        model.transmat_ = np.array([[1.0, 0.0], [0.5, 0.5]])
        model.emissionprob_ = np.full((2, 2), 0.5)
        return model, NON_FINITE_SYMBOLS
    rs = np.random.RandomState(0)
    if name == "CategoricalHMM":
        model = hmm.CategoricalHMM(3, n_iter=3, **keywords)
        model.emissionprob_ = np.full((3, 3), 1 / 3)
        X = rs.randint(0, 3, (30, 1))
    elif name == "GaussianHMM":
        model = hmm.GaussianHMM(3, n_iter=3, **keywords)
        model.means_ = np.zeros((3, 1))
        model.covars_ = np.ones((3, 1))
        X = rs.randn(30, 1)
    elif name == "GMMHMM":
        model = hmm.GMMHMM(3, 1, n_iter=3, **keywords)
        model.weights_ = np.ones((3, 1))
        model.means_ = np.zeros((3, 1, 1))
        model.covars_ = np.ones((3, 1, 1))
        X = rs.randn(30, 1)
    elif name == "MultinomialHMM":
        model = hmm.MultinomialHMM(3, 2, n_iter=3, **keywords)
        model.emissionprob_ = np.full((3, 3), 1 / 3)
        X = rs.multinomial(2, [1 / 3] * 3, size=30)
    else:
        model = hmm.PoissonHMM(3, n_iter=3, **keywords)
        model.lambdas_ = np.full((3, 1), 2.0)
        X = rs.poisson(2.0, (30, 1))
    model.startprob_ = np.array([1.0, 0.0, 0.0])
    model.transmat_ = np.eye(3)
    return model, X


@pytest.mark.parametrize("implementation", ["log", "scaling"])
@pytest.mark.parametrize("name", [*WITHOUT_MASS_CLASSES, "two-state"])
def test_a_state_without_transitions_keeps_its_transmat_row(
    name, implementation
):
    """
    A state with no expected transition out of it keeps the ``transmat_``
    row it had before the M-step, the start's here, byte for byte; the
    other rows and ``startprob_`` are updated, and ``score`` and
    ``predict`` take the fitted model.
    """
    model, X = _without_mass(name, implementation)
    start = np.array(model.transmat_)
    startprob = np.array(model.startprob_)
    model.fit(X)
    transmat = np.asarray(model.transmat_)
    assert transmat.dtype == start.dtype
    assert transmat.tobytes() == start.tobytes()
    assert_array_equal(model.startprob_, startprob)
    assert np.isfinite(model.score(X))
    assert_array_equal(model.predict(X), np.zeros(len(X), dtype=int))
    assert "_mstep_kept" not in vars(model)


@pytest.mark.parametrize(
    "name, params, expected",
    [
        (
            "CategoricalHMM",
            "ste",
            [
                (iteration, parameter, "[1, 2]")
                for iteration in (1, 2, 3)
                for parameter in ("transmat_", "emissionprob_")
            ],
        ),
        (
            "two-state",
            "st",
            [(1, "transmat_", "[1]"), (2, "transmat_", "[1]")],
        ),
    ],
    ids=["three-states", "two-states"],
)
def test_fit_warns_naming_the_states_whose_rows_were_kept(
    name, params, expected, caplog
):
    """
    At each iteration, the last included, ``fit`` logs one warning per
    parameter whose rows its M-step kept, in the M-step's order, naming the
    iteration, the parameter and the states.
    """
    model, X = _without_mass(name, "log", params)
    with caplog.at_level("WARNING", logger="hmmcraft.base"):
        model.fit(X)
    assert [
        (r.levelname, r.getMessage())
        for r in caplog.records
        if r.name == "hmmcraft.base"
    ] == [("WARNING", KEPT_ROWS_RECORD.format(*e)) for e in expected]


@pytest.mark.parametrize("state", ERROR_STATES, ids=ERROR_STATE_IDS)
def test_a_fit_where_every_state_has_mass_is_unchanged(state, caplog):
    """
    When every state has expected transitions and counts, one iteration
    sets ``startprob_``, ``transmat_`` and ``emissionprob_`` to the clipped
    and normalized statistics of the E-step, byte for byte, as before, and
    logs no kept row, under the suite's error state (``all="warn"``),
    ``all="raise"`` and ``all="ignore"``.
    """
    model = hmm.CategoricalHMM(2, n_features=3, init_params="", n_iter=1)
    model.startprob_ = np.array([0.6, 0.4])
    model.transmat_ = np.array([[0.7, 0.3], [0.4, 0.6]])
    model.emissionprob_ = np.array([[0.1, 0.4, 0.5], [0.6, 0.3, 0.1]])
    X = np.random.RandomState(0).randint(0, 3, (20, 1))
    with np.errstate(**state):
        stats, _ = copy.deepcopy(model)._do_estep(X, np.array([20]))
    startprob = np.maximum(model.startprob_prior - 1 + stats["start"], 0)
    startprob = np.where(model.startprob_ == 0, 0, startprob)
    normalize(startprob)
    transmat = np.maximum(model.transmat_prior - 1 + stats["trans"], 0)
    transmat = np.where(model.transmat_ == 0, 0, transmat)
    normalize(transmat, axis=1)
    emission = np.maximum(model.emissionprob_prior - 1 + stats["obs"], 0)
    normalize(emission, axis=1)
    with (
        caplog.at_level("WARNING", logger="hmmcraft.base"),
        np.errstate(**state),
    ):
        model.fit(X)
    for name, expected in (
        ("startprob_", startprob),
        ("transmat_", transmat),
        ("emissionprob_", emission),
    ):
        assert np.asarray(getattr(model, name)).tobytes() == (
            expected.tobytes()
        ), name
    assert not [r for r in caplog.records if "row of zeros" in r.getMessage()]


@pytest.mark.parametrize(
    "prior, counts, start, expected",
    [
        (1.0, [0.0, 0.0], [0.3, 0.7], [[0.8, 0.2], [0.3, 0.7]]),
        (0.5, [0.0, 0.0], [0.3, 0.7], [[0.875, 0.125], [0.3, 0.7]]),
        (0.5, [0.2, 0.1], [0.3, 0.7], [[0.875, 0.125], [0.0, 0.0]]),
        (2.0, [0.0, 0.0], [0.3, 0.7], [[5 / 7, 2 / 7], [0.5, 0.5]]),
        (1.0, [0.0, 0.0], [0.0, 1.0], [[0.8, 0.2], [0.0, 1.0]]),
        (1.0, [0.0, 2.0], [0.3, 0.7], [[0.8, 0.2], [0.0, 1.0]]),
    ],
    ids=[
        "no-count",
        "no-count-prior-below-1",
        "clipped-count",
        "prior-above-1",
        "forbidden-entry",
        "one-count",
    ],
)
def test_the_transition_update_keeps_only_a_row_without_expected_counts(
    prior, counts, start, expected
):
    """
    The transition update gives row 1 its row from before the update only
    when the row's expected transitions are all zero and so is its update;
    a row that a prior below 1 clips to zeros from positive counts stays
    zeros, a prior above 1 gives the row the prior, and a row with one
    count is normalized. Row 0, from the counts ``[4, 1]``, is normalized.
    Called outside ``fit``, the update records nothing on the model.
    """
    model = hmm.CategoricalHMM(2, params="t", transmat_prior=prior)
    model.transmat_ = np.array([[0.5, 0.5], start])
    model._do_mstep({"trans": np.array([[4.0, 1.0], counts])})
    transmat = np.asarray(model.transmat_)
    assert_allclose(transmat[0], expected[0], rtol=1e-15)
    assert transmat[1].tobytes() == np.array(expected[1]).tobytes()
    assert "_mstep_kept" not in vars(model)


def test_a_row_a_prior_below_1_clips_to_zeros_is_kept_as_zeros(caplog):
    """
    A ``transmat_prior`` below 1 clips state 1's row, which has expected
    transitions, to zeros in the first M-step, which logs nothing for it;
    from the next iteration on no expected transition leaves the state, so
    it keeps that row of zeros and the warning names it at each iteration.
    Every prediction then refuses the model, as before.
    """
    model = hmm.CategoricalHMM(
        2,
        init_params="",
        params="t",
        n_iter=3,
        tol=-np.inf,
        transmat_prior=0.5,
    )
    model.startprob_ = np.array([0.99, 0.01])
    model.transmat_ = np.array([[0.9, 0.1], [0.5, 0.5]])
    model.emissionprob_ = np.array([[0.6, 0.4], [0.4, 0.6]])
    X = np.array([[0, 1, 0, 0, 1, 0]]).T
    with caplog.at_level("WARNING", logger="hmmcraft.base"):
        model.fit(X)
    assert np.asarray(model.transmat_).tobytes() == (
        np.array([[1.0, 0.0], [0.0, 0.0]]).tobytes()
    )
    assert [
        r.getMessage() for r in caplog.records if r.name == "hmmcraft.base"
    ] == [KEPT_ROWS_RECORD.format(i, "transmat_", "[1]") for i in (2, 3)]
    with pytest.raises(ValueError, match=r"^transmat_ rows must sum to 1"):
        model.score(X)


class _MStepThatRaises(hmm.CategoricalHMM):
    def _do_mstep(self, stats):
        super()._do_mstep(stats)
        raise ValueError("boom")


def test_an_m_step_that_raises_leaves_no_record_of_kept_rows(caplog):
    """
    An M-step that raises after it kept a row leaves nothing of the kept
    rows on the model, and ``fit`` logs no kept row: the error is raised as
    it is.
    """
    model = _MStepThatRaises(
        2, init_params="", params="st", n_iter=2, tol=-np.inf
    )
    model.startprob_ = np.array([1.0, 0.0])
    model.transmat_ = np.array([[1.0, 0.0], [0.5, 0.5]])
    model.emissionprob_ = np.full((2, 2), 0.5)
    with (
        caplog.at_level("WARNING", logger="hmmcraft.base"),
        pytest.raises(ValueError, match=r"^boom$"),
    ):
        model.fit(NON_FINITE_SYMBOLS)
    assert "_mstep_kept" not in vars(model)
    assert not [r for r in caplog.records if "row of zeros" in r.getMessage()]


# The point estimates of a variational model that no M-step sets --------------

VI_SYMBOLS = np.array([[0, 1, 0, 1, 1, 0, 2, 2, 1, 0]]).T
# point estimate -> its letter in ``params``
_VI_LETTERS = {"startprob_": "s", "transmat_": "t", "emissionprob_": "e"}


def _vi_model(kind, params, n_iter, **kwargs):
    """
    ``(model, X)``: a ``VariationalCategoricalHMM`` on ``VI_SYMBOLS`` when
    *kind* is ``"categorical"``, else a ``VariationalGaussianHMM`` of that
    covariance type on 100 normal samples of two features; two states.
    """
    if kind == "categorical":
        model = vhmm.VariationalCategoricalHMM(
            2, n_iter=n_iter, random_state=0, params=params, **kwargs
        )
        return model, VI_SYMBOLS
    model = vhmm.VariationalGaussianHMM(
        2, kind, n_iter=n_iter, random_state=0, params=params, **kwargs
    )
    return model, np.random.RandomState(10).normal(size=(100, 2))


def _every_letter(kind):
    return "ste" if kind == "categorical" else "stmc"


def _estimates_by_hand(model):
    """
    The point estimates of the variational *model* computed from its
    posteriors as its M-step computes them: the start posterior over its
    total, each row of a matrix over its own.
    """
    start = np.asarray(model.startprob_posterior_)
    trans = np.asarray(model.transmat_posterior_)
    estimates = {
        "startprob_": start / start.sum(),
        "transmat_": trans / trans.sum(axis=1)[:, None],
    }
    if isinstance(model, vhmm.VariationalCategoricalHMM):
        emission = np.asarray(model.emissionprob_posterior_)
        estimates["emissionprob_"] = emission / emission.sum(axis=1)[:, None]
    return estimates


def _missing_estimates(model, params, n_iter):
    """The names of the estimates of *model* no M-step of the fit sets."""
    names = ["startprob_", "transmat_"]
    if isinstance(model, vhmm.VariationalCategoricalHMM):
        names.append("emissionprob_")
    return {
        name for name in names if n_iter < 1 or _VI_LETTERS[name] not in params
    }


def _without_missing_estimates(model):
    """
    Make ``model`` fit as a loop with no step before it: its
    ``_set_missing_estimates`` sets nothing.
    """
    cls = type(model)

    class WithoutMissingEstimates(cls):
        def _set_missing_estimates(self, mstep_runs):
            """Set nothing."""

    model.__class__ = WithoutMissingEstimates
    return model


def _recording_missing_estimates(model):
    """
    Make ``model`` record the attributes its ``_set_missing_estimates``
    adds; return the list they are appended to.
    """
    cls = type(model)
    added = []

    class RecordingMissingEstimates(cls):
        def _set_missing_estimates(self, mstep_runs):
            before = set(vars(self))
            super()._set_missing_estimates(mstep_runs)
            added.extend(sorted(set(vars(self)) - before))

    model.__class__ = RecordingMissingEstimates
    return added


VI_KINDS = ["categorical", "spherical", "diag", "full", "tied"]
VI_LETTER_CASES = [
    (kind, params, n_iter)
    for kind in VI_KINDS
    for params in (
        ("te", "se", "st") if kind == "categorical" else ("tmc", "smc")
    )
    for n_iter in (1, 5)
] + [(kind, _every_letter(kind), 0) for kind in VI_KINDS]


@pytest.mark.parametrize(
    "kind, params, n_iter",
    VI_LETTER_CASES,
    ids=["-".join(map(str, case)) for case in VI_LETTER_CASES],
)
def test_a_variational_fit_sets_the_estimates_no_m_step_sets(
    kind, params, n_iter
):
    """
    ``fit`` of a variational model sets each point estimate a prediction
    reads whose letter is not in ``params``, and each one when ``n_iter`` is
    0: the posterior the fit starts with over its total, each row over its
    own for ``transmat_`` and ``emissionprob_``, as the M-step computes it.
    The model then predicts, scores and samples. After ``n_iter=0`` the
    monitor has run no iteration and ``state_occupancy_`` is not set.
    """
    model, X = _vi_model(kind, params, n_iter)
    assert model.fit(X) is model
    expected = _estimates_by_hand(model)
    missing = _missing_estimates(model, params, n_iter)
    assert missing
    for name in missing:
        value = getattr(model, name)
        assert (value.dtype, value.shape, value.tobytes()) == (
            expected[name].dtype,
            expected[name].shape,
            expected[name].tobytes(),
        ), name
    assert model.predict(X).shape == (len(X),)
    assert np.isfinite(model.score(X))
    assert np.isfinite(model.predict_proba(X)).all()
    sample, states = model.sample(5, random_state=0)
    assert np.isfinite(sample).all()
    assert states.shape == (5,)
    if n_iter == 0:
        assert model.monitor_.iter == 0
        assert not model.monitor_.history
        assert model.monitor_.converged
        assert not hasattr(model, "state_occupancy_")


@pytest.mark.parametrize("state", ERROR_STATES, ids=ERROR_STATE_IDS)
@pytest.mark.parametrize("kind", ["categorical", "diag", "full"])
def test_a_fit_with_every_letter_is_the_fit_without_that_step(
    kind, state, caplog
):
    """
    A variational fit with every letter in ``params`` and iterations to run
    sets no estimate before the loop and returns what the loop with no such
    step returns: the error, the fitted arrays and the history as bytes, the
    warnings and the log records, under the suite's error state
    (``all="warn"``), ``all="raise"`` and ``all="ignore"``.
    """
    model, X = _vi_model(kind, _every_letter(kind), 5)
    added = _recording_missing_estimates(model)
    got = _fit_outcome(model, X, None, state, caplog)
    plain = _without_missing_estimates(
        _vi_model(kind, _every_letter(kind), 5)[0]
    )
    expected = _fit_outcome(plain, X, None, state, caplog)
    assert added == []
    assert got == expected


VI_RETURNING_CASES = [
    ("categorical", "te", 5),
    ("categorical", "st", 5),
    ("full", "tmc", 5),
    ("diag", "tmc", 5),
    ("categorical", "ste", 0),
    ("full", "stmc", 0),
]


@pytest.mark.parametrize("state", ERROR_STATES, ids=ERROR_STATE_IDS)
@pytest.mark.parametrize(
    "kind, params, n_iter",
    VI_RETURNING_CASES,
    ids=["-".join(map(str, case)) for case in VI_RETURNING_CASES],
)
def test_a_fit_with_a_letter_left_out_keeps_its_other_arrays(
    kind, params, n_iter, state, caplog
):
    """
    A variational fit with a letter left out of ``params``, or with no
    iteration, adds the estimates no M-step sets and changes nothing else:
    every other fitted array and the history as bytes, the error, the
    warnings and the log records are those of the loop with no step before
    it, under the suite's error state (``all="warn"``), ``all="raise"`` and
    ``all="ignore"``.
    """
    model, X = _vi_model(kind, params, n_iter)
    got = _fit_outcome(model, X, None, state, caplog)
    plain = _without_missing_estimates(_vi_model(kind, params, n_iter)[0])
    expected = _fit_outcome(plain, X, None, state, caplog)
    added = set(got[1]) - set(expected[1])
    missing = _missing_estimates(model, params, n_iter)
    if got[0] is None:
        assert added == missing
    else:
        assert added <= missing
    arrays = {k: v for k, v in got[1].items() if k not in added}
    assert (got[0], arrays, *got[2:]) == expected


VI_REFIT_CASES = [
    ("categorical", "te", 5),
    ("categorical", "se", 5),
    ("categorical", "st", 5),
    ("categorical", "ste", 0),
    ("full", "tmc", 5),
    ("full", "smc", 5),
]


@pytest.mark.parametrize(
    "kind, params, n_iter",
    VI_REFIT_CASES,
    ids=["-".join(map(str, case)) for case in VI_REFIT_CASES],
)
def test_a_refit_keeps_an_estimate_it_does_not_update(kind, params, n_iter):
    """
    A variational model fitted with every letter, then fitted again with a
    letter left out of ``params`` or with no iteration, keeps the first
    fit's value of each estimate the second fit does not update, though the
    second fit drew its posterior again.
    """
    model, X = _vi_model(kind, _every_letter(kind), 5)
    model.fit(X)
    before = {
        name: getattr(model, name).copy() for name in _estimates_by_hand(model)
    }
    model.set_params(params=params, n_iter=n_iter)
    model.fit(X)
    from_posteriors = _estimates_by_hand(model)
    kept = _missing_estimates(model, params, n_iter)
    assert kept
    for name in kept:
        value = getattr(model, name)
        assert value.tobytes() == before[name].tobytes(), name
        assert value.tobytes() != from_posteriors[name].tobytes(), name


@pytest.mark.parametrize("state", ERROR_STATES, ids=ERROR_STATE_IDS)
def test_a_kept_posterior_with_a_zero_total_reports_nothing_in_fit(state):
    """
    A start posterior whose total is zero, kept by a fit with no iteration,
    gives a NaN ``startprob_`` and no warning in ``fit``, under the suite's
    error state (``all="warn"``), ``all="raise"`` and ``all="ignore"``; a
    prediction refuses it, naming ``startprob_``.
    """
    model, X = _vi_model("categorical", "te", 0, init_params="te")
    model.startprob_prior_ = np.full(2, 0.5)
    model.startprob_posterior_ = np.zeros(2)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with np.errstate(**state):
            assert model.fit(X) is model
    assert not caught
    assert np.isnan(np.asarray(model.startprob_)).all()
    with pytest.raises(
        ValueError, match=r"^startprob_ must contain only finite values$"
    ):
        model.predict(X)


def test_an_object_start_prior_fits_with_finite_values():
    """
    A start prior of object dtype gives an object ``startprob_``; its
    values are finite and ``fit`` returns, as before.
    """
    model, X, _ = _categorical(
        3, startprob_prior=np.array([1.5, 1.5], dtype=object)
    )
    model.fit(X)
    assert np.asarray(model.startprob_).dtype == object
    assert _finite_values(model.startprob_)


_STATE = {
    "_own_monitor",
    "monitor_",
    "startprob_",
    "state_occupancy_",
    "stop_reason_",
    "transmat_",
}
_GAUSSIAN = _STATE | {
    "_covars_",
    "means_",
    "n_features",
    "n_covars_regularized_",
}
_GMM = _STATE | {
    "n_covars_regularized_",
    "_broadcast_priors",
    "covars_",
    "means_",
    "n_features",
    "weights_",
}
_VARIATIONAL = _STATE | {
    "startprob_posterior_",
    "startprob_prior_",
    "startprob_subnorm_",
    "transmat_posterior_",
    "transmat_prior_",
    "transmat_subnorm_",
}
_VARIATIONAL_GAUSSIAN = _VARIATIONAL | {
    "_covars_",
    "beta_posterior_",
    "beta_prior_",
    "dof_posterior_",
    "dof_prior_",
    "means_posterior_",
    "means_prior_",
    "n_features",
    "scale_posterior_",
    "scale_prior_",
}
_VARIATIONAL_CATEGORICAL = _VARIATIONAL | {
    "emissionprob_",
    "emissionprob_log_subnorm_",
    "emissionprob_posterior_",
    "emissionprob_prior_",
}


@pytest.mark.parametrize(
    "cls, kwargs, kind, expected",
    [
        (hmm.GaussianHMM, {"covariance_type": "diag"}, "gaussian", _GAUSSIAN),
        (hmm.GaussianHMM, {"covariance_type": "tied"}, "gaussian", _GAUSSIAN),
        (
            hmm.GMMHMM,
            {"n_mix": 2, "covariance_type": "diag"},
            "gaussian",
            _GMM,
        ),
        (
            hmm.GMMHMM,
            {"n_mix": 2, "covariance_type": "tied"},
            "gaussian",
            _GMM,
        ),
        (
            vhmm.VariationalGaussianHMM,
            {"covariance_type": "full"},
            "gaussian",
            _VARIATIONAL_GAUSSIAN,
        ),
        (
            vhmm.VariationalGaussianHMM,
            {"covariance_type": "tied"},
            "gaussian",
            _VARIATIONAL_GAUSSIAN,
        ),
        (hmm.CategoricalHMM, {}, "categorical", _STATE | {"emissionprob_"}),
        (
            hmm.MultinomialHMM,
            {"n_trials": 5},
            "multinomial",
            _STATE | {"emissionprob_", "n_features"},
        ),
        (hmm.PoissonHMM, {}, "poisson", _STATE | {"lambdas_", "n_features"}),
        (
            vhmm.VariationalCategoricalHMM,
            {},
            "categorical",
            _VARIATIONAL_CATEGORICAL,
        ),
    ],
    ids=[
        "gaussian-diag",
        "gaussian-tied",
        "gmm-diag",
        "gmm-tied",
        "variational-gaussian-full",
        "variational-gaussian-tied",
        "categorical",
        "multinomial",
        "poisson",
        "variational-categorical",
    ],
)
def test_fitted_model_holds_its_parameters_and_nothing_else(
    cls, kwargs, kind, expected
):
    """
    Besides its constructor's parameters, a model holds only its monitor
    before ``fit`` and, after a seeded ``fit``, the fitted parameters of
    its class: no attribute appears or vanishes.
    """
    rng = np.random.RandomState(0)
    X = {
        "gaussian": rng.normal(size=(60, 2)),
        "categorical": rng.randint(0, 3, size=(60, 1)),
        "multinomial": rng.multinomial(5, [0.2, 0.3, 0.5], size=60),
        "poisson": rng.poisson(3, size=(60, 2)),
    }[kind]
    model = cls(2, random_state=1, n_iter=3, **kwargs)
    params = set(model.get_params())
    assert set(vars(model)) - params == {"_own_monitor", "monitor_"}
    model.fit(X, [20, 40])
    assert set(vars(model)) - params == expected
