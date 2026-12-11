"""
Tests of the bit-equality check itself.

A check that cannot fail is not a check: every test of ``compare`` builds
two small dumps with the script's own writer, in memory-sized numpy arrays and
with no package installed, perturbs one side by the smallest possible amount
and expects ``compare_dumps`` to name exactly that difference. The exceptions
are tested the other way round: each excuses its own shape of difference and
nothing else. The tests of the cases of the branches 0.6.0 added fit them with
the installed package, to show that each reaches its branch; without the
package they are skipped.

Run with ``python -m pytest scripts/test_bit_equality.py``.
"""

import copy
import hashlib
import json
import pickle
import re
import sys
import types
import warnings
from collections import Counter

import bit_equality as be
import numpy as np
import pytest
import threadpoolctl

LENGTHS = [4, 2]
NC, NF = 3, 2
ENVIRONMENT = {
    "package": "hmmlearn",
    "package_version": "0.3.3",
    "extension_sha256": "a",
    "script_sha256": "s",
    "python": "3.12.3",
    "numpy": "1.26.0",
    "scipy": "1.11.2",
    "scikit_learn": "1.3.1",
    "threadpoolctl": "3.8.0",
    "machine": "Linux x86_64",
    "thread_variables": dict.fromkeys(be.THREAD_VARIABLES, "1"),
    "threadpool_info": [],
    "pickles_loaded": False,
}
DATA_SHA256 = {"d": "0" * 64}
MASS = np.array([1.0, 2.0, 3.0])
# The classes whose fit sets n_covars_regularized_.
REGULARIZED_CLASSES = ("GaussianHMM", "GMMHMM")
# Every exception named against hmmlearn 0.3.3, the reference of these dumps
# unless a test gives another.
ALL_HMMLEARN = tuple(
    e for e, n in be.EXCEPTIONS.items() if n.reference == be.HMMLEARN_REFERENCE
)
ALL_BUT_E6 = tuple(e for e in ALL_HMMLEARN if e != "E6")
ALL_BUT_E8 = tuple(e for e in ALL_HMMLEARN if e != "E8")
ALL_BUT_E9 = tuple(e for e in ALL_HMMLEARN if e != "E9")
ALL_BUT_E10 = tuple(e for e in ALL_HMMLEARN if e != "E10")
ALL_BUT_E11 = tuple(e for e in ALL_HMMLEARN if e != "E11")
ALL_BUT_E12 = tuple(e for e in ALL_HMMLEARN if e != "E12")
ALL_BUT_E13 = tuple(e for e in ALL_HMMLEARN if e != "E13")
ALL_BUT_E14 = tuple(e for e in ALL_HMMLEARN if e != "E14")


def _release_environment(version):
    """``ENVIRONMENT`` as a dump of this package at ``version`` records it."""
    return dict(
        copy.deepcopy(ENVIRONMENT),
        package="hmmcraft",
        package_version=version,
    )


def _posteriors():
    rs = np.random.RandomState(0)
    return rs.dirichlet(np.ones(NC), size=sum(LENGTHS))


def _map_logprob(posteriors, logged):
    total = 0
    for part in np.split(posteriors, np.cumsum(LENGTHS))[:-1]:
        peak = np.max(part, axis=1)
        total += (np.log(peak) if logged else peak).sum()
    return np.asarray(total)


def fit_case(name, cov="diag", params="stmc", cls="GaussianHMM", nf=NF):
    """One fitted case of a Gaussian model, with the keys ``dump`` writes."""
    rs = np.random.RandomState(1)
    post = _posteriors()
    if cov == "spherical":
        covars, full = rs.rand(NC) + 1, np.tile(np.eye(nf), (NC, 1, 1))
    else:
        covars, full = rs.rand(NC, nf) + 1, np.tile(np.eye(nf), (NC, 1, 1))
    arrays = {
        "means_": rs.rand(NC, nf),
        "_covars_": covars,
        "covars_": full,
        "transmat_": rs.rand(NC, NC),
        "startprob_": rs.rand(NC),
        "monitor_history": rs.rand(3),
        "score": np.asarray(rs.rand()),
        "decode_viterbi_logprob": np.asarray(rs.rand()),
        "decode_viterbi_states": rs.randint(0, NC, sum(LENGTHS)),
        "decode_map_logprob": _map_logprob(post, logged=False),
        "decode_map_states": post.argmax(axis=1),
        "predict_proba": post,
        "sample_X": rs.rand(5, nf),
        "sample_states": rs.randint(0, NC, 5),
        "m01_post_sum_last": MASS.copy(),
        "m01_stat_last": MASS.copy(),
    }
    # Set after the draws, so the stream of the other arrays is unchanged:
    # the last gain, 0.005, is under the tolerance, so fit gave "tol".
    arrays["monitor_history"] = np.array([-3.0, -2.0, -1.995])
    arrays["monitor_iter"] = np.asarray(3)
    model_params = {"n_iter": 10, "tol": 0.01}
    if cls in REGULARIZED_CLASSES:
        model_params["covariance_type"] = cov
        if cov in ("full", "tied"):
            # No covariance matrix failed to factor.
            arrays[be.UNFACTORED_KEY] = np.asarray(0, dtype=np.int64)
    meta = {
        "name": name,
        "kind": "fit",
        "cls": cls,
        "cov": cov,
        "params": params,
        "data": "d",
        "lengths": LENGTHS,
        "n_features": nf,
        "index": 0,
        "stat_key": "post",
        "stat_defined": "m" in params,
    }
    return {
        "meta": meta,
        "arrays": arrays,
        "errors": {},
        "params": model_params,
    }


def make_dump(path, cases, environment=None, data_sha256=None, left_out=None):
    # ``left_out`` is passed only when set, so a dump of no left-out case is
    # written as ``write_dump``'s default writes it.
    extra = {} if left_out is None else {"left_out": left_out}
    be.write_dump(
        path,
        environment or copy.deepcopy(ENVIRONMENT),
        data_sha256 or DATA_SHA256,
        cases,
        **extra,
    )
    return path


def run(tmp_path, ref_cases, fork_cases, allow=(), **kwargs):
    ref = make_dump(
        tmp_path / "ref",
        ref_cases,
        kwargs.get("ref_env"),
        kwargs.get("ref_data"),
        kwargs.get("ref_left_out"),
    )
    fork = make_dump(
        tmp_path / "fork",
        fork_cases,
        kwargs.get("fork_env"),
        kwargs.get("fork_data"),
        kwargs.get("fork_left_out"),
    )
    return be.compare_dumps(ref, fork, allow)


def pair(**kwargs):
    ref = fit_case("c", **kwargs)
    return ref, copy.deepcopy(ref)


def with_additions(fork, reason="tol", regularized=True):
    """
    ``fork`` with the attributes this package adds to a fitted model; a
    ``GaussianHMM`` or ``GMMHMM`` also gets ``n_covars_regularized_`` (0),
    unless ``regularized`` is false.
    """
    fork["arrays"]["state_occupancy_"] = MASS.copy()
    fork["arrays"]["stop_reason_"] = np.asarray(reason)
    if regularized and fork["meta"]["cls"] in REGULARIZED_CLASSES:
        fork["arrays"]["n_covars_regularized_"] = np.asarray(0, dtype=np.int64)
    return fork


def test_identical_dumps_are_equal(tmp_path):
    ref, fork = pair()
    result = run(tmp_path, [ref], [fork])
    assert result.code == 0
    assert result.differences == []
    assert result.n_arrays > 10
    assert not result.fired


def test_one_ulp_in_one_array_fails(tmp_path):
    ref, fork = pair()
    value = fork["arrays"]["means_"]
    value[1, 0] = np.nextafter(value[1, 0], np.inf)
    result = run(tmp_path, [ref], [fork])
    assert result.code == 1
    assert [(d.case, d.key) for d in result.differences] == [("c", "means_")]
    text = result.differences[0].text
    assert "(1, 0)" in text
    assert "np." not in text


def test_one_flipped_state_fails(tmp_path):
    ref, fork = pair()
    states = fork["arrays"]["decode_viterbi_states"]
    states[2] = (states[2] + 1) % NC
    result = run(tmp_path, [ref], [fork])
    assert result.code == 1
    assert [d.key for d in result.differences] == ["decode_viterbi_states"]


def test_shape_change_outside_an_exception_fails(tmp_path):
    ref, fork = pair(cov="diag")
    fork["arrays"]["_covars_"] = fork["arrays"]["_covars_"].reshape(NF, NC)
    result = run(tmp_path, [ref], [fork], allow=("E1", "E2", "E3"))
    assert result.code == 1
    assert [d.key for d in result.differences] == ["_covars_"]


def test_dtype_change_fails(tmp_path):
    ref, fork = pair()
    fork["arrays"]["means_"] = fork["arrays"]["means_"].astype(np.float32)
    result = run(tmp_path, [ref], [fork])
    assert [d.key for d in result.differences] == ["means_"]


def test_nan_is_compared_by_its_bits(tmp_path):
    ref, fork = pair()
    ref["arrays"]["score"] = np.asarray(np.nan)
    fork["arrays"]["score"] = np.asarray(np.nan)
    assert run(tmp_path, [ref], [fork]).code == 0
    other = np.asarray(np.nan).view(np.uint64) | np.uint64(1)
    fork["arrays"]["score"] = other.view(np.float64)
    result = run(tmp_path / "again", [ref], [fork])
    assert [d.key for d in result.differences] == ["score"]


def test_missing_key_fails(tmp_path):
    ref, fork = pair()
    del fork["arrays"]["transmat_"]
    result = run(tmp_path, [ref], [fork], allow=ALL_BUT_E6)
    assert result.code == 1
    assert [d.key for d in result.differences] == ["transmat_"]


def test_extra_fork_key_fails_unless_named(tmp_path):
    ref, fork = pair()
    fork["arrays"]["posterior_mass_"] = np.ones(NC)
    result = run(tmp_path, [ref], [fork], allow=ALL_BUT_E6)
    assert [d.key for d in result.differences] == ["posterior_mass_"]


@pytest.mark.parametrize(
    "name, default, other",
    [
        ("covars_floor", None, 0.5),
        ("kmeans_params", None, {"n_init": 1}),
        ("kmeans_params", None, {}),
        ("n_threads", 1, 2),
    ],
    ids=["covars_floor", "kmeans_params", "kmeans_params-empty", "n_threads"],
)
def test_extra_fork_parameter_fails_unless_named(
    tmp_path, name, default, other
):
    ref, fork = pair()
    with_additions(fork)
    fork["params"][name] = default
    assert run(tmp_path, [ref], [fork]).code == 1
    assert run(tmp_path / "e6", [ref], [fork], allow=("E6",)).code == 0
    fork["params"][name] = other
    assert run(tmp_path / "set", [ref], [fork], allow=("E6",)).code == 1


def test_state_occupancy_is_checked_against_the_recorded_sums(tmp_path):
    ref, fork = pair()
    with_additions(fork)
    assert run(tmp_path, [ref], [fork]).code == 1
    assert run(tmp_path / "e6", [ref], [fork], allow=("E6",)).code == 0
    value = fork["arrays"]["state_occupancy_"]
    value[2] = np.nextafter(value[2], np.inf)
    result = run(tmp_path / "ulp", [ref], [fork], allow=("E6",))
    assert result.code == 1
    assert {d.key for d in result.differences} == {"state_occupancy_"}
    del fork["arrays"]["state_occupancy_"]
    result = run(tmp_path / "gone", [ref], [fork], allow=("E6",))
    assert [d.key for d in result.differences] == ["state_occupancy_"]


def test_state_occupancy_skips_the_class_statistic_where_it_is_undefined(
    tmp_path,
):
    ref, fork = pair(params="stc")
    ref["arrays"]["m01_stat_last"] = np.zeros(NC)
    fork["arrays"]["m01_stat_last"] = np.zeros(NC)
    with_additions(fork)
    assert run(tmp_path, [ref], [fork], allow=("E6",)).code == 0


@pytest.mark.parametrize("reason", ["tol", "n_iter", "decrease", "monitor"])
@pytest.mark.parametrize("params", ["stmc", "stc"], ids=["plain", "e4"])
def test_stop_reason_is_checked_by_e6(tmp_path, params, reason):
    """
    Against hmmlearn 0.3.3, E6 excuses ``stop_reason_`` only where it equals
    the reason recomputed from the fork's history, count and parameters, as
    E19 does: ``"tol"`` here. A ``GaussianHMM`` fitted with ``"c"`` but not
    ``"m"`` (E4) leaves the key to E6.
    """
    ref, fork = pair(params=params)
    if params == "stc":
        fork["arrays"]["means_"] = fork["arrays"]["means_"] + 1
    with_additions(fork, reason)
    result = run(tmp_path, [ref], [fork], allow=("E4", "E6"))
    assert result.fired["E4"] == (params == "stc")
    if reason == "tol":
        assert result.code == 0, result.differences
        # state_occupancy_, stop_reason_ and n_covars_regularized_.
        assert result.fired["E6"] == 3
    else:
        assert result.code == 1
        assert [d.key for d in result.differences] == ["stop_reason_"]


def test_stop_reason_after_a_fit_that_raised_is_reported_by_e6(tmp_path):
    """Against hmmlearn 0.3.3, a ``stop_reason_`` left by a fit that raised
    is a difference, E6 allowed; without it, the same fit is equal."""
    ref, fork = pair()
    for side in (ref, fork):
        side["errors"] = {"fit": ["ValueError", "boom"]}
        side["params"] = None
    assert run(tmp_path / "absent", [ref], [fork], allow=("E6",)).code == 0
    with_additions(fork, regularized=False)
    del fork["arrays"]["state_occupancy_"]
    result = run(tmp_path / "set", [ref], [fork], allow=("E6",))
    assert [(d.key, d.text) for d in result.differences] == [
        ("stop_reason_", "set by a fit that raised")
    ]


def test_exception_not_allowed_fails(tmp_path):
    ref, fork = _spherical_pair()
    result = run(tmp_path, [ref], [fork])
    assert result.code == 1
    assert {d.key for d in result.differences} == {"_covars_", "covars_"}
    assert run(tmp_path / "e1", [ref], [fork], allow=("E1",)).code == 0
    assert run(tmp_path / "e2", [ref], [fork], allow=("E2", "E3")).code == 1


def _spherical_pair(nf=3):
    """Reference with 0.3.3's spherical layouts, fork with the documented."""
    ref = fit_case("c", cov="spherical", nf=nf)
    fork = copy.deepcopy(ref)
    variances = np.array([0.5, 1.5, 2.5])
    ref["arrays"]["_covars_"] = np.tile(variances[:, None], (1, nf))
    ref["arrays"]["covars_"] = np.concatenate(
        [v * np.eye(nf)[None] for v in variances.repeat(nf)]
    )
    fork["arrays"]["_covars_"] = variances
    fork["arrays"]["covars_"] = variances[:, None, None] * np.eye(nf)
    return ref, fork


def test_exception_applies_only_where_named(tmp_path):
    ref, fork = pair(cov="diag")
    fork["arrays"]["_covars_"] = fork["arrays"]["_covars_"][:, 0]
    result = run(tmp_path / "diag", [ref], [fork], allow=("E1",))
    assert [d.key for d in result.differences] == ["_covars_"]
    ref, fork = _spherical_pair()
    result = run(tmp_path / "spherical", [ref], [fork], allow=("E1",))
    assert result.code == 0
    assert result.fired["E1"] == 2
    column = fork["arrays"]["_covars_"]
    column[1] = np.nextafter(column[1], np.inf)
    result = run(tmp_path / "ulp", [ref], [fork], allow=("E1",))
    assert {d.key for d in result.differences} == {"_covars_"}


def test_e1_needs_every_column_to_hold_the_variance(tmp_path):
    ref, fork = _spherical_pair()
    value = ref["arrays"]["_covars_"]
    value[1, 2] = np.nextafter(value[1, 2], np.inf)
    result = run(tmp_path, [ref], [fork], allow=("E1",))
    assert "_covars_" in {d.key for d in result.differences}


def test_e1_on_covars_takes_the_first_matrix_of_each_state(tmp_path):
    ref, fork = _spherical_pair()
    ref["arrays"]["covars_"][3] = 9 * np.eye(3)
    result = run(tmp_path, [ref], [fork], allow=("E1",))
    assert {d.key for d in result.differences} == {"covars_"}


def test_e2_excuses_only_rows_of_the_first_state(tmp_path):
    ref, fork = _spherical_pair()
    states = np.array([0, 1, 0, 2, 1])
    for side in (ref, fork):
        side["arrays"]["sample_states"] = states
    ref["arrays"]["sample_X"] = np.arange(15.0).reshape(5, 3)
    fork["arrays"]["sample_X"] = ref["arrays"]["sample_X"].copy()
    fork["arrays"]["sample_X"][[1, 3, 4]] += 1
    result = run(tmp_path, [ref], [fork], allow=("E1", "E2"))
    assert result.code == 0
    assert result.fired["E2"] == 1
    fork["arrays"]["sample_X"][2, 0] += 1
    result = run(tmp_path / "state0", [ref], [fork], allow=("E1", "E2"))
    assert [d.key for d in result.differences] == ["sample_X"]
    fork["arrays"]["sample_X"][2, 0] = ref["arrays"]["sample_X"][2, 0]
    fork["arrays"]["sample_states"] = states[::-1].copy()
    result = run(tmp_path / "states", [ref], [fork], allow=("E1", "E2"))
    assert "sample_states" in {d.key for d in result.differences}


def test_map_rule_is_exact(tmp_path):
    ref, fork = pair()
    post = ref["arrays"]["predict_proba"]
    fork["arrays"]["decode_map_logprob"] = _map_logprob(post, logged=True)
    result = run(tmp_path / "ok", [ref], [fork], allow=("E3",))
    assert result.code == 0
    assert result.fired["E3"] == 1
    value = fork["arrays"]["decode_map_logprob"]
    fork["arrays"]["decode_map_logprob"] = np.nextafter(value, np.inf)
    result = run(tmp_path / "fork", [ref], [fork], allow=("E3",))
    assert [d.key for d in result.differences] == ["decode_map_logprob"]
    fork["arrays"]["decode_map_logprob"] = _map_logprob(post, logged=True)
    value = ref["arrays"]["decode_map_logprob"]
    ref["arrays"]["decode_map_logprob"] = np.nextafter(value, np.inf)
    result = run(tmp_path / "ref", [ref], [fork], allow=("E3",))
    assert [d.key for d in result.differences] == ["decode_map_logprob"]


def test_map_rule_does_not_excuse_a_changed_state_sequence(tmp_path):
    ref, fork = pair()
    fork["arrays"]["decode_map_logprob"] = _map_logprob(
        ref["arrays"]["predict_proba"], logged=True
    )
    states = fork["arrays"]["decode_map_states"]
    states[0] = (states[0] + 1) % NC
    result = run(tmp_path, [ref], [fork], allow=("E3",))
    assert [d.key for d in result.differences] == ["decode_map_states"]


@pytest.mark.parametrize("lacking", ["fork", "reference"])
def test_a_map_decode_one_package_lacks_is_a_difference(tmp_path, lacking):
    """A MAP decode that one package did not record (its decode raised) is a
    difference under E3 too, where the reference has the posteriors."""
    ref, fork = pair()
    side = fork if lacking == "fork" else ref
    del side["arrays"]["decode_map_logprob"]
    result = run(tmp_path, [ref], [fork], allow=("E3",))
    assert result.code == 1
    assert [(d.case, d.key) for d in result.differences] == [
        ("c", "decode_map_logprob")
    ]


def test_e4_needs_a_fit_that_does_not_raise_and_is_finite(tmp_path):
    ref, fork = pair(params="stc")
    ref["errors"] = {"fit": ["ValueError", "array must not contain infs"]}
    ref["arrays"] = {"means_": ref["arrays"]["means_"]}
    ref["params"] = None
    assert run(tmp_path / "off", [ref], [fork]).code == 1
    result = run(tmp_path / "on", [ref], [fork], allow=("E4",))
    assert result.code == 0
    assert result.fired["E4"] == 1
    fork["arrays"]["_covars_"][0, 0] = np.inf
    result = run(tmp_path / "inf", [ref], [fork], allow=("E4",))
    assert result.code == 1
    fork["arrays"]["_covars_"][0, 0] = 1.0
    fork["errors"] = {"fit": ["ValueError", "array must not contain infs"]}
    result = run(tmp_path / "raised", [ref], [fork], allow=("E4",))
    assert result.code == 1


def test_e4_applies_only_where_covariances_are_fitted_without_means(tmp_path):
    ref, fork = pair(params="stmc")
    fork["arrays"]["means_"] = fork["arrays"]["means_"] + 1
    result = run(tmp_path / "stmc", [ref], [fork], allow=("E4",))
    assert [d.key for d in result.differences] == ["means_"]
    ref, fork = pair(params="st")
    fork["arrays"]["means_"] = fork["arrays"]["means_"] + 1
    assert run(tmp_path / "st", [ref], [fork], allow=("E4",)).code == 1


@pytest.mark.parametrize(
    "name, default, other",
    [("covars_floor", None, 0.5), ("kmeans_params", None, {"n_init": 1})],
    ids=["covars_floor", "kmeans_params"],
)
def test_e4_leaves_a_fork_parameter_to_e6(tmp_path, name, default, other):
    """E4 excuses the fitted arrays, not a ``GaussianHMM`` parameter the
    fork adds: its value is still compared, by E6."""
    ref, fork = pair(params="stc")
    fork["arrays"]["means_"] = fork["arrays"]["means_"] + 1
    with_additions(fork)
    fork["params"][name] = default
    result = run(tmp_path / "default", [ref], [fork], allow=("E4", "E6"))
    assert result.code == 0
    fork["params"][name] = other
    result = run(tmp_path / "set", [ref], [fork], allow=("E4", "E6"))
    assert [d.key for d in result.differences] == ["params:" + name]


def test_e4_leaves_the_global_generator_compared(tmp_path):
    """E4 excuses the fitted arrays, not the state of numpy's global
    generator: a fit that moved it is reported with every exception
    allowed."""
    ref, fork = pair(params="stc")
    ref["arrays"].update(_global_state(be.GLOBAL_SEED, 0))
    with_additions(fork)
    fork["arrays"]["means_"] = fork["arrays"]["means_"] + 1
    fork["arrays"].update(_global_state(be.GLOBAL_SEED, 8))
    result = run(tmp_path, [ref], [fork], allow=ALL_HMMLEARN)
    assert result.code == 1
    assert {d.key for d in result.differences} == GLOBAL_KEYS
    assert result.fired["E4"] == 1


def test_e4_stays_silent_when_the_two_fits_are_equal(tmp_path):
    ref, fork = pair(params="stc")
    result = run(tmp_path, [ref], [fork], allow=("E4",))
    assert result.code == 0
    assert not result.fired


def test_same_exception_type_required_when_the_reference_raised(tmp_path):
    ref, fork = pair()
    for side in (ref, fork):
        side["errors"] = {"fit": ["ValueError", "boom"]}
        side["params"] = None
    assert run(tmp_path / "same", [ref], [fork]).code == 0
    fork["errors"] = {"fit": ["RuntimeError", "boom"]}
    result = run(tmp_path / "type", [ref], [fork])
    assert result.code == 1
    assert result.differences[0].key == "errors:fit"
    fork["errors"] = {}
    result = run(tmp_path / "none", [ref], [fork])
    assert result.code == 1


def test_a_probe_that_raises_on_one_side_only_fails(tmp_path):
    ref, fork = pair()
    fork["errors"] = {"decode_map": ["ValueError", "x"]}
    del fork["arrays"]["decode_map_states"]
    del fork["arrays"]["decode_map_logprob"]
    result = run(tmp_path, [ref], [fork])
    assert result.code == 1
    assert "errors:decode_map" in {d.key for d in result.differences}


def _normalize_pair(axis, zero):
    source = np.array([[1.0, 0.0, 2.0], [3.0, 0.0, 2.0]])
    expected = np.array([[0.25, 0.0, 0.5], [0.75, 0.0, 0.5]])
    ref_result = expected.copy()
    ref_result[:, 1] = np.nan if zero == "nan" else 0.0
    kind = {
        "name": "n",
        "kind": "normalize",
        "options": {"axis": axis},
        "dtype": "float64",
    }
    ref = {
        "meta": kind,
        "arrays": {"input": source, "result": ref_result},
        "errors": {},
        "params": None,
    }
    fork = {
        "meta": kind,
        "arrays": {"input": source, "result": expected},
        "errors": {},
        "params": None,
    }
    return ref, fork


def test_e5_excuses_a_zero_slice_on_axis_zero_only(tmp_path):
    ref, fork = _normalize_pair(0, "nan")
    assert run(tmp_path / "off", [ref], [fork]).code == 1
    result = run(tmp_path / "on", [ref], [fork], allow=("E5",))
    assert result.code == 0
    assert result.fired["E5"] == 1
    ref, fork = _normalize_pair(1, "nan")
    assert run(tmp_path / "axis1", [ref], [fork], allow=("E5",)).code == 1
    ref, fork = _normalize_pair(0, "nan")
    fork["arrays"]["result"][0, 0] = 0.5
    assert run(tmp_path / "other", [ref], [fork], allow=("E5",)).code == 1
    ref, fork = _normalize_pair(0, "zero")
    assert run(tmp_path / "equal", [ref], [fork], allow=("E5",)).code == 0


def test_e1_applies_to_fill_covars_results(tmp_path):
    variances = np.array([0.1, 0.2])
    source = np.tile(variances[:, None], (1, 3))
    meta = {
        "name": "f",
        "kind": "fill_covars",
        "dtype": "float64",
        "options": {
            "covariance_type": "spherical",
            "n_components": 2,
            "n_features": 3,
        },
    }
    ref_result = np.concatenate(
        [v * np.eye(3)[None] for v in variances.repeat(3)]
    )
    fork_result = variances[:, None, None] * np.eye(3)
    ref = {
        "meta": meta,
        "arrays": {"input": source, "result": ref_result},
        "errors": {},
        "params": None,
    }
    fork = {
        "meta": meta,
        "arrays": {"input": source, "result": fork_result},
        "errors": {},
        "params": None,
    }
    assert run(tmp_path / "off", [ref], [fork]).code == 1
    assert run(tmp_path / "on", [ref], [fork], allow=("E1",)).code == 0
    fork_result[1] = np.nextafter(fork_result[1], np.inf)
    assert run(tmp_path / "ulp", [ref], [fork], allow=("E1",)).code == 1


def test_pickled_case_is_compared_with_its_reference_case(tmp_path):
    ref, fork = pair()
    fork_pickled = copy.deepcopy(fork)
    fork_pickled["meta"] = dict(fork["meta"], name="pickled:c", kind="pickled")
    fork_pickled["arrays"] = {
        k: v
        for k, v in fork["arrays"].items()
        if k in ("score", "predict_proba", "covars_")
    }
    result = run(tmp_path / "ok", [ref], [fork, fork_pickled])
    assert result.code == 0
    value = fork_pickled["arrays"]["score"]
    fork_pickled["arrays"]["score"] = np.nextafter(value, np.inf)
    result = run(tmp_path / "ulp", [ref], [fork, fork_pickled])
    assert [(d.case, d.key) for d in result.differences] == [
        ("pickled:c", "score")
    ]


def test_environment_mismatch_refuses(tmp_path):
    ref, fork = pair()
    env = copy.deepcopy(ENVIRONMENT)
    env["numpy"] = "2.5.4"
    result = run(tmp_path, [ref], [fork], fork_env=env)
    assert result.code == 2
    assert any("numpy" in text for text in result.refused)


@pytest.mark.parametrize(
    "field",
    ["python", "scipy", "scikit_learn", "threadpoolctl", "script_sha256"],
)
def test_every_version_and_the_script_must_match(tmp_path, field):
    ref, fork = pair()
    env = copy.deepcopy(ENVIRONMENT)
    env[field] = "other"
    assert run(tmp_path, [ref], [fork], fork_env=env).code == 2


def test_more_than_one_thread_refuses(tmp_path):
    ref, fork = pair()
    env = copy.deepcopy(ENVIRONMENT)
    env["thread_variables"]["OMP_NUM_THREADS"] = "4"
    assert run(tmp_path, [ref], [fork], fork_env=env).code == 2


def test_different_inputs_refuse(tmp_path):
    ref, fork = pair()
    result = run(tmp_path, [ref], [fork], fork_data={"d": "1" * 64})
    assert result.code == 2


def test_different_case_lists_refuse(tmp_path):
    ref, fork = pair()
    other = fit_case("other")
    assert run(tmp_path, [ref, other], [fork]).code == 2


def test_identical_dumps_of_two_releases_are_bit_equal(tmp_path):
    """Two dumps of this package, a release and a later build, compare as
    any two dumps do: equal bytes give exit 0 with no exception fired, and
    the result names both packages and versions."""
    ref, fork = pair()
    result = run(
        tmp_path,
        [ref],
        [fork],
        ref_env=_release_environment("0.6.0"),
        fork_env=_release_environment("0.6.0.post3+g0123abc"),
    )
    assert result.code == 0
    assert not result.fired
    text = be.format_result(result)
    assert text.startswith("reference: hmmcraft 0.6.0, ")
    assert "\nfork: hmmcraft 0.6.0.post3+g0123abc, " in text
    assert text.endswith("result: bit-equal (exit 0)")


def test_one_ulp_fails_against_a_release_of_this_package(tmp_path):
    """Against a release of this package, with no exception, one ulp in one
    array is a difference."""
    ref, fork = pair()
    value = fork["arrays"]["means_"]
    value[1, 0] = np.nextafter(value[1, 0], np.inf)
    result = run(
        tmp_path,
        [ref],
        [fork],
        ref_env=_release_environment("0.6.0"),
        fork_env=_release_environment("0.6.0.post3+g0123abc"),
    )
    assert result.code == 1
    assert [(d.case, d.key) for d in result.differences] == [("c", "means_")]


@pytest.mark.parametrize(
    "allow",
    [
        ("E6",),
        tuple(
            e
            for e, n in be.EXCEPTIONS.items()
            if n.reference == be.HMMLEARN_REFERENCE
        ),
    ],
    ids=["one", "every"],
)
def test_a_release_reference_refuses_every_exception(tmp_path, allow):
    """The exceptions named against hmmlearn 0.3.3, against a reference made
    by this package: ``--allow`` is refused (exit 2, no case compared) with
    one reason naming them and the reference; the same dumps with no
    exception compare."""
    ref, fork = pair()
    ref_dir = make_dump(tmp_path / "ref", [ref], _release_environment("0.6.0"))
    fork_dir = make_dump(
        tmp_path / "fork", [fork], _release_environment("0.6.0.post1")
    )
    result = be.compare_dumps(ref_dir, fork_dir, allow)
    assert result.code == 2
    assert result.n_cases == 0
    (reason,) = result.refused
    assert "hmmlearn 0.3.3" in reason
    assert "the reference is hmmcraft 0.6.0" in reason
    assert reason.startswith(", ".join(allow) + " ")
    argv = ["compare", str(ref_dir), str(fork_dir)]
    assert be.main([*argv, "--allow", ",".join(allow)]) == 2
    assert be.main(argv) == 0


# Exceptions named against a release, cases that name a release ------------

HMMLEARN = "hmmlearn 0.3.3"
HMMLEARN_IDS = tuple(f"E{n}" for n in range(1, 15))
FORK_BUILD = "0.6.0.post3+g0123abc"


def _rule_e99(case, key):
    """The test entry's rule: ``means_`` moved by one ulp at ``[1, 0]``."""
    if key != "means_":
        return False
    a, b = case.ref["arrays"][key], case.fork["arrays"][key]
    if a.dtype != b.dtype or a.shape != b.shape:
        return False
    moved = a != b
    if moved.sum() != 1 or not moved[1, 0]:
        return False
    if np.nextafter(a[1, 0], b[1, 0]) != b[1, 0]:
        return False
    case.excuse("E99", key)
    return True


@pytest.fixture
def release_entry(monkeypatch):
    """An entry ``E99`` named against hmmcraft 0.6.0, with its rule."""
    entry = be.Named("hmmcraft 0.6.0", "test", "means_ moved by one ulp")
    monkeypatch.setitem(be.EXCEPTIONS, "E99", entry)
    monkeypatch.setattr(be, "_KEY_RULES", (*be._KEY_RULES, ("E99", _rule_e99)))


def _one_ulp(case, key, index):
    value = case["arrays"][key]
    value[index] = np.nextafter(value[index], np.inf)


@pytest.mark.parametrize(
    "since, package, version, runs",
    [
        (None, "hmmcraft", "0.6.0", True),
        ("0.7.0", "hmmlearn", "0.3.3", False),
        ("0.7.0", "hmmcraft", "0.6.0", False),
        ("0.10.0", "hmmcraft", "0.9.0", False),
        ("0.7.0", "hmmcraft", "0.7.0", True),
        ("0.7.0", "hmmcraft", "0.10.0", True),
        ("0.6.0", "hmmcraft", "0.6.0", True),
        ("0.7.0", "hmmcraft", "0.6.0.post3+g0123abc", True),
        ("0.7.0", "hmmcraft", "0.6.0.post3+g0123abc.d20260101", True),
        ("0.7.0", "hmmcraft", "0+unknown", True),
    ],
)
def test_runs_case_by_release(since, package, version, runs):
    """A case whose first release is ``since`` runs in a dump of this package
    at a release no older than it, never in hmmlearn's, and always in a build
    between two releases, whose recorded version is not three numbers."""
    assert be.runs_case(since, package, version) is runs


def test_split_by_release_keeps_the_index():
    """A case is left out of a release older than its ``since``, the first
    release that runs it, and of hmmlearn's, with its ``since`` recorded; the
    others keep the index they had in the full list."""
    cases = [
        fit_case("a")["meta"],
        fit_case("b")["meta"],
        fit_case("c")["meta"],
    ]
    cases[1]["since"] = "0.7.0"
    fits = list(enumerate(cases))
    kept, left_out = be._split_by_release(fits, "hmmcraft", "0.6.0")
    assert [(i, c["name"]) for i, c in kept] == [(0, "a"), (2, "c")]
    assert left_out == {"b": "0.7.0"}
    kept, left_out = be._split_by_release(fits, "hmmcraft", FORK_BUILD)
    assert [i for i, _ in kept] == [0, 1, 2]
    assert left_out == {}
    kept, left_out = be._split_by_release(fits, "hmmlearn", "0.3.3")
    assert [i for i, _ in kept] == [0, 2]
    assert left_out == {"b": "0.7.0"}


def test_a_release_entry_excuses_its_shape_and_nothing_else(
    tmp_path, release_entry
):
    """An entry named against the reference excuses its own shape of
    difference, only when allowed, and nothing beside it."""
    envs = {
        "ref_env": _release_environment("0.6.0"),
        "fork_env": _release_environment(FORK_BUILD),
    }
    ref, fork = pair()
    _one_ulp(fork, "means_", (1, 0))
    result = run(tmp_path / "on", [ref], [fork], allow=("E99",), **envs)
    assert result.code == 0, result.differences
    assert result.fired["E99"] == 1
    assert be.format_result(result).endswith(
        "result: equal apart from the named exceptions (exit 0)"
    )
    result = run(tmp_path / "off", [ref], [fork], **envs)
    assert result.code == 1
    assert [(d.case, d.key) for d in result.differences] == [("c", "means_")]
    _one_ulp(fork, "transmat_", (0, 1))
    result = run(tmp_path / "beside", [ref], [fork], allow=("E99",), **envs)
    assert result.code == 1
    assert [(d.case, d.key) for d in result.differences] == [
        ("c", "transmat_")
    ]
    ref, fork = pair()
    _one_ulp(fork, "means_", (0, 1))
    result = run(tmp_path / "elsewhere", [ref], [fork], allow=("E99",), **envs)
    assert result.code == 1
    assert [(d.case, d.key) for d in result.differences] == [("c", "means_")]


@pytest.mark.parametrize(
    "allow, version, named, other",
    [
        (("E99",), HMMLEARN, "E99", "hmmcraft 0.6.0"),
        (("E99",), "hmmcraft 0.5.0", "E99", "hmmcraft 0.6.0"),
        (("E99",), "hmmcraft 0.6.0.post1", "E99", "hmmcraft 0.6.0"),
        (("E6", "E99"), "hmmcraft 0.6.0", "E6", HMMLEARN),
    ],
    ids=["E99-hmmlearn", "E99-older", "E99-build", "both"],
)
def test_an_entry_is_refused_against_another_reference(
    tmp_path, release_entry, allow, version, named, other
):
    """``--allow`` naming an entry of another reference is refused (exit 2,
    no case compared), with one reason naming that entry and its reference
    and no entry of the dump's own reference."""
    package, package_version = version.split(" ")
    env = dict(
        copy.deepcopy(ENVIRONMENT),
        package=package,
        package_version=package_version,
    )
    ref, fork = pair()
    result = run(
        tmp_path,
        [ref],
        [fork],
        allow=allow,
        ref_env=env,
        fork_env=_release_environment(FORK_BUILD),
    )
    assert result.code == 2
    assert result.n_cases == 0
    (reason,) = result.refused
    assert named in reason
    assert other in reason
    assert version in reason
    if len(allow) > 1:
        assert "E99" not in reason


def _new_case(since="0.7.0", name="new"):
    case = fit_case(name)
    case["meta"]["since"] = since
    return case


@pytest.mark.parametrize(
    "ref_env, allow",
    [(None, HMMLEARN_IDS), (_release_environment("0.6.0"), ())],
    ids=["hmmlearn", "release"],
)
def test_a_case_left_out_by_the_reference_is_reported(
    tmp_path, ref_env, allow
):
    """A case the reference left out for its ``since`` is reported once,
    apart from the differences, and not compared; the verdict holds."""
    ref, fork = pair()
    if ref_env is None:
        # Against hmmlearn, E6 wants this package's state occupancy.
        fork = with_additions(fork)
    result = run(
        tmp_path,
        [ref],
        [fork, _new_case()],
        allow=allow,
        ref_env=ref_env,
        fork_env=_release_environment(FORK_BUILD),
        ref_left_out={"new": "0.7.0"},
    )
    assert result.code == 0, result.refused
    assert result.n_cases == 1
    assert result.left_out == [("reference", "0.7.0", "new")]
    text = be.format_result(result)
    label = HMMLEARN if ref_env is None else "hmmcraft 0.6.0"
    line = (
        f"left out of the reference ({label}): 1 case(s) since 0.7.0, e.g. new"
    )
    assert text.splitlines().count(line) == 1
    plain = run(
        tmp_path / "plain",
        [ref],
        [fork],
        allow=allow,
        ref_env=ref_env,
        fork_env=_release_environment(FORK_BUILD),
    )
    assert text.splitlines()[-1] == be.format_result(plain).splitlines()[-1]


def test_a_moved_array_fails_beside_a_left_out_case(tmp_path):
    """A left-out case excuses nothing in the cases compared."""
    ref, fork = pair()
    _one_ulp(fork, "means_", (1, 0))
    result = run(
        tmp_path,
        [ref],
        [fork, _new_case()],
        ref_env=_release_environment("0.6.0"),
        fork_env=_release_environment(FORK_BUILD),
        ref_left_out={"new": "0.7.0"},
    )
    assert result.code == 1
    assert [(d.case, d.key) for d in result.differences] == [("c", "means_")]
    text = be.format_result(result)
    assert (
        "left out of the reference (hmmcraft 0.6.0): 1 case(s) since 0.7.0, "
        "e.g. new"
    ) in text.splitlines()


@pytest.mark.parametrize(
    "stray_since, ref_left_out",
    [
        (None, {}),
        ("0.6.0", {}),
        ("0.7.0", {"stray": "0.8.0"}),
        ("reference-only", {}),
    ],
    ids=["no-since", "ran-by-reference", "other-since", "reference-only"],
)
def test_a_case_on_one_side_only_is_refused_unless_left_out(
    tmp_path, stray_since, ref_left_out
):
    """A case on one side only, which the other dump did not record leaving
    out for the ``since`` the case carries, makes the dumps not comparable;
    the reason names it and no case that was left out."""
    ref, fork = pair()
    ref_cases, fork_cases = [ref], [fork, _new_case()]
    if stray_since == "reference-only":
        ref_cases.append(fit_case("stray"))
    else:
        stray = fit_case("stray")
        if stray_since is not None:
            stray["meta"]["since"] = stray_since
        fork_cases.append(stray)
    result = run(
        tmp_path,
        ref_cases,
        fork_cases,
        ref_env=_release_environment("0.6.0"),
        fork_env=_release_environment(FORK_BUILD),
        ref_left_out={"new": "0.7.0", **ref_left_out},
    )
    assert result.code == 2
    assert result.n_cases == 0
    (reason,) = result.refused
    assert "the case lists differ" in reason
    assert "stray" in reason
    assert "new" not in reason


def test_a_case_left_out_of_both_dumps_is_reported(tmp_path):
    """Two dumps that both left a case out compare, and say so."""
    ref, fork = pair()
    result = run(
        tmp_path,
        [ref],
        [fork],
        ref_left_out={"new": "0.7.0"},
        fork_left_out={"new": "0.7.0"},
    )
    assert result.code == 0, result.refused
    assert result.left_out == [("both", "0.7.0", "new")]
    assert (
        "left out of both dumps: 1 case(s) since 0.7.0, e.g. new"
        in be.format_result(result).splitlines()
    )


@pytest.mark.parametrize("left_out", [False, True], ids=["same", "left-out"])
def test_a_common_case_with_another_recipe_refuses(tmp_path, left_out):
    """A case both dumps ran with different recipes makes them not
    comparable, whether or not a case was left out beside it."""
    ref, fork = pair()
    fork["meta"]["params"] = "stm"
    fork_cases = [fork, _new_case()] if left_out else [fork]
    result = run(
        tmp_path,
        [ref],
        fork_cases,
        ref_env=_release_environment("0.6.0"),
        fork_env=_release_environment(FORK_BUILD),
        ref_left_out={"new": "0.7.0"} if left_out else None,
    )
    assert result.code == 2
    assert result.n_cases == 0
    assert result.refused == ["the recipe of case c differs"]


def test_since_names_a_release_and_only_fit_cases_carry_it():
    """A ``since`` is a release of three numbers, on fit cases only: an
    underflow or a utility case is dumped whatever the release."""
    for case in be.build_cases():
        if "since" in case:
            parts = case["since"].split(".")
            assert len(parts) == 3, case["name"]
            assert all(p.isdecimal() for p in parts), case["name"]
    for case in be.build_underflow_cases() + be.build_utility_cases():
        assert "since" not in case, case["name"]


def test_dump_refuses_to_run_with_threads_unpinned(tmp_path, monkeypatch):
    for name in be.THREAD_VARIABLES:
        monkeypatch.setenv(name, "1")
    monkeypatch.setenv("OPENBLAS_NUM_THREADS", "2")
    with pytest.raises(SystemExit, match="refusing to run"):
        be.dump("hmmcraft", tmp_path / "out")
    assert not (tmp_path / "out").exists()


def _pin_threads_but_one(monkeypatch):
    """Thread variables that make ``dump`` stop before it imports a
    package."""
    for name in be.THREAD_VARIABLES:
        monkeypatch.setenv(name, "1")
    monkeypatch.setenv("OPENBLAS_NUM_THREADS", "2")


@pytest.mark.parametrize("source", ["hmmcraft", "empty"])
def test_load_pickles_refuses_a_dump_hmmlearn_did_not_make(
    tmp_path, monkeypatch, source
):
    """Only a dump made with ``--package hmmlearn`` writes pickled models:
    ``--load-pickles`` given any other directory exits 2 and writes
    nothing."""
    _pin_threads_but_one(monkeypatch)
    ref = tmp_path / "ref"
    if source == "hmmcraft":
        make_dump(ref, [fit_case("c")], _release_environment("0.6.0"))
    else:
        ref.mkdir()
    out = tmp_path / "out"
    argv = ["dump", "--package", "hmmcraft", "--out", str(out)]
    with pytest.raises(SystemExit) as info:
        be.main([*argv, "--load-pickles", str(ref)])
    assert info.value.code == 2
    assert not out.exists()


def test_load_pickles_takes_a_hmmlearn_dump(tmp_path, monkeypatch):
    """A dump hmmlearn made passes the ``--load-pickles`` guard: the run
    goes on to the thread check."""
    _pin_threads_but_one(monkeypatch)
    ref = make_dump(tmp_path / "ref", [fit_case("c")])
    out = tmp_path / "out"
    argv = ["dump", "--package", "hmmcraft", "--out", str(out)]
    with pytest.raises(SystemExit, match="refusing to run"):
        be.main([*argv, "--load-pickles", str(ref)])
    assert not out.exists()


@pytest.mark.parametrize(
    "argv",
    [
        ["--package", "hmmlearn", "--n-threads", "2"],
        ["--package", "hmmcraft", "--n-threads", "0"],
    ],
    ids=["reference-above-one", "below-one"],
)
def test_dump_refuses_a_thread_count_the_package_cannot_take(tmp_path, argv):
    """hmmlearn has no ``n_threads``; no package takes fewer than one."""
    with pytest.raises(SystemExit) as info:
        be.main(["dump", "--out", str(tmp_path / "out"), *argv])
    assert info.value.code == 2
    assert not (tmp_path / "out").exists()


def test_model_keywords_name_n_threads_only_above_one():
    """A case's constructor keywords; ``n_threads`` is among them only when
    the dump asks for more than one thread, so that the reference's
    constructors never receive it."""
    case = next(
        c
        for c in be.build_cases()
        if c["cls"] == "GaussianHMM"
        and c["start"] == "fixed"
        and c["tol"] == "default"
    )
    keywords = be._model_keywords(case)
    assert keywords == {
        "n_components": be.N_COMPONENTS,
        "n_iter": be.N_ITER,
        "implementation": case["impl"],
        "random_state": be.MODEL_SEED,
        "init_params": "",
        "covariance_type": case["cov"],
        "params": case["params"],
    }
    assert be._threaded(case, 1) is case
    assert be._model_keywords(be._threaded(case, 1)) == keywords
    assert be._model_keywords(be._threaded(case, 4)) == dict(
        keywords, n_threads=4
    )


def test_cli_exit_status_follows_the_result(tmp_path, capsys):
    ref, fork = pair()
    ref_dir = make_dump(tmp_path / "ref", [ref])
    fork["arrays"]["means_"][0, 0] += 1
    fork_dir = make_dump(tmp_path / "fork", [fork])
    assert be.main(["compare", str(ref_dir), str(fork_dir)]) == 1
    out = capsys.readouterr().out
    assert "means_" in out
    # An id never given: ids are not reused once an entry is deleted.
    unknown = "E0"
    assert unknown not in be.EXCEPTIONS
    with pytest.raises(SystemExit):
        be.main(["compare", str(ref_dir), str(fork_dir), "--allow", unknown])


def test_data_are_reproducible_and_pure_numpy():
    first, second = be.make_data(), be.make_data()
    assert set(first) == {
        "gauss3",
        "gauss1",
        "collapse",
        "flat",
        "gmm",
        "cat",
        "multi",
        "pois",
    }
    for name in first:
        assert first[name]["X"].tobytes() == second[name]["X"].tobytes()
        assert first[name]["lengths"].sum() == len(first[name]["X"])
    rows = first["collapse"]["X"][be._COLLAPSE_ROWS]
    assert (rows == rows[0]).all()
    assert not (first["gauss3"]["X"][be._COLLAPSE_ROWS] == rows[0]).all()


def test_cases_have_unique_names_and_cover_the_table():
    names = [c["name"] for c in be.build_cases()]
    assert len(names) == len(set(names))
    for cov in be.COVARIANCE_TYPES:
        assert f"GaussianHMM|gauss3|{cov}|fixed|log|stc" in names
    assert any(n.startswith("VariationalCategoricalHMM") for n in names)
    assert json.dumps(be.build_cases())


# A computation that takes the rows of many sequences in blocks of up to this
# many rows takes several on the short-sequence family.
BLOCK_ROWS = 4096
N_TWO_SEQUENCE_CASES = 374
# The cases before the added families: the two-sequence and the short ones.
N_OLD_CASES = 428
ADDED_FAMILIES = {
    "prior": 22,
    "lr": 28,
    "wide": 16,
    "set_params": 42,
    "letters": 22,
    "refit": 12,
    "leftover": 4,
}
# The cases of the branches 0.6.0 added, after the added families, and the
# cases added to show a change named against 0.6.0 (kept-rows, E17); each
# names that release as its ``since``.
NAMED_FAMILIES = {
    "empty-state": 34,
    "empty-component": 14,
    "per-state-prior": 2,
    "kept-means": 6,
    "kept-rows": 2,
}
N_NAMED_CASES = sum(NAMED_FAMILIES.values())
N_ADDED_CASES = sum(ADDED_FAMILIES.values()) + N_NAMED_CASES
# SHA-256 of the JSON of the first N_OLD_CASES recipes (keys sorted), and
# ``_digest`` of the old data families (names sorted, X then lengths), taken
# before the added families existed: adding them moves no old case.
OLD_RECIPES_SHA256 = (
    "aa6a1c61fe2b8053b8c5d428be4e53804d93b444a573584fa1a26d2fccf9acca"
)
OLD_DATA_SHA256 = (
    "acae410e6ce4205a32b615d016b65336b0a7303dd0915feab27f0dd782dd6109"
)


def _short_cases():
    return [
        (index, c)
        for index, c in enumerate(be.build_cases())
        if c["data"].startswith("short-")
    ]


def test_short_sequence_family_covers_every_class():
    cases = be.build_cases()
    short = _short_cases()
    assert short
    assert {c["cls"] for _, c in short} == set(be._CLASSES)
    for cls in be._COVARIANCE_CLASSES:
        assert {c["cov"] for _, c in short if c["cls"] == cls} == set(
            be.COVARIANCE_TYPES
        )
    assert {c["impl"] for _, c in short} == set(be.IMPLEMENTATIONS)
    # Appended after every two-sequence case, so those keep their numbers.
    assert [i for i, _ in short] == list(
        range(N_TWO_SEQUENCE_CASES, N_OLD_CASES)
    )
    assert not any(
        c["data"].startswith("short-") for c in cases[:N_TWO_SEQUENCE_CASES]
    )
    names = [c["name"] for c in cases]
    assert len(names) == len(set(names))
    state = np.random.get_state()
    first, second = be.make_short_data(), be.make_short_data()
    after = np.random.get_state()
    assert all(_same_state(a, b) for a, b in zip(state, after, strict=False))
    assert {c["data"] for _, c in short} == set(first)
    for name, family in first.items():
        assert name.startswith("short-")
        lengths = family["lengths"]
        assert 1 in lengths
        assert len(lengths) == 220
        assert lengths.sum() > BLOCK_ROWS
        assert lengths.sum() == len(family["X"])
        assert family["X"].tobytes() == second[name]["X"].tobytes()
        assert lengths.tobytes() == second[name]["lengths"].tobytes()


def test_one_ulp_in_a_short_sequence_case_fails(tmp_path):
    gaussian = [(i, c) for i, c in _short_cases() if c["cls"] == "GaussianHMM"]
    assert gaussian
    index, recipe = gaussian[0]
    lengths = np.asarray(be.SHORT_LENGTHS)
    ref = fit_case(
        recipe["name"], cov=recipe["cov"], params=recipe["params"], nf=3
    )
    ref["meta"] = dict(
        ref["meta"],
        **recipe,
        index=index,
        lengths=lengths.tolist(),
        n_features=3,
    )
    ref["arrays"]["predict_proba"] = np.random.RandomState(0).dirichlet(
        np.ones(NC), size=int(lengths.sum())
    )
    fork = copy.deepcopy(ref)
    old = fit_case("old")
    starts = np.cumsum(lengths) - lengths
    row = int(starts[(lengths == 1) & (starts >= BLOCK_ROWS)][0])
    value = fork["arrays"]["predict_proba"]
    value[row, 0] = np.nextafter(value[row, 0], np.inf)
    for allow in ((), ALL_BUT_E6):
        result = run(
            tmp_path / str(len(allow)),
            [old, ref],
            [copy.deepcopy(old), fork],
            allow=allow,
        )
        assert result.code == 1
        assert [(d.case, d.key) for d in result.differences] == [
            (recipe["name"], "predict_proba")
        ]
        assert f"({row}, 0)" in result.differences[0].text


def _added_cases(family=None):
    return [
        (index, c)
        for index, c in enumerate(be.build_cases())
        if "family" in c and family in (None, c["family"])
    ]


def _old_data_digest(data):
    return be._digest(
        *[a for n in sorted(data) for a in (data[n]["X"], data[n]["lengths"])]
    )


@pytest.mark.parametrize("family", list(ADDED_FAMILIES))
def test_one_ulp_in_an_added_family_case_fails(tmp_path, family):
    """One ulp in one fitted array of the first case of an added family is
    the one difference ``compare`` reports, with or without the exceptions,
    beside an old case that is equal."""
    cases = _added_cases(family)
    assert cases, f"no {family} case"
    index, recipe = cases[0]
    ref = fit_case(
        recipe["name"],
        cov=recipe["cov"] or "diag",
        params=recipe["params"] or "stmc",
        cls=recipe["cls"],
    )
    ref["meta"] = dict(
        ref["meta"], **recipe, index=index, lengths=LENGTHS, n_features=NF
    )
    fork = copy.deepcopy(ref)
    value = fork["arrays"]["transmat_"]
    value[0, 1] = np.nextafter(value[0, 1], np.inf)
    old = fit_case("old")
    for allow in ((), ALL_BUT_E6):
        result = run(
            tmp_path / str(len(allow)),
            [old, ref],
            [copy.deepcopy(old), fork],
            allow=allow,
        )
        assert result.code == 1
        assert [(d.case, d.key) for d in result.differences] == [
            (recipe["name"], "transmat_")
        ]
        assert "(0, 1)" in result.differences[0].text


class _ProbedModel:
    """The read-only calls ``_probe`` makes, each with a fixed result."""

    covars_ = np.eye(NF)[None]

    def score(self, X, lengths=None):
        return -1.5

    def decode(self, X, lengths=None, algorithm="viterbi"):
        return -2.5, np.zeros(len(X), dtype=int)

    def predict_proba(self, X, lengths=None):
        return np.full((len(X), NC), 1 / NC)

    def sample(self, n_samples, random_state=None):
        return np.zeros((n_samples, NF)), np.zeros(n_samples, dtype=int)


class _ScoredModel(_ProbedModel):
    """A model with information criteria: each counts the rows given."""

    def aic(self, X, lengths=None):
        return 10.0 + len(X)

    def bic(self, X, lengths=None):
        return 20.0 + len(X)


def test_probe_records_aic_and_bic_where_the_model_has_them(tmp_path):
    """``_probe`` records ``aic`` and ``bic`` of a model that has them and
    neither a key nor an error for one that has not; the pickled cases
    compare their errors, and one ulp in ``aic`` is the one difference."""
    X = np.zeros((sum(LENGTHS), NF))
    arrays, errors = {}, {}
    be._probe(_ScoredModel(), X, LENGTHS, arrays, errors)
    assert errors == {}
    assert arrays["aic"].tobytes() == np.asarray(16.0).tobytes()
    assert arrays["bic"].tobytes() == np.asarray(26.0).tobytes()
    plain_arrays, plain_errors = {}, {}
    be._probe(_ProbedModel(), X, LENGTHS, plain_arrays, plain_errors)
    assert plain_errors == {}
    assert set(arrays) - set(plain_arrays) == {"aic", "bic"}
    assert {"aic", "bic"} <= set(be._PROBE_STEPS)

    ref, fork = pair()
    for side in (ref, fork):
        side["arrays"]["aic"] = np.asarray(16.0)
        side["arrays"]["bic"] = np.asarray(26.0)
    fork["arrays"]["aic"] = np.nextafter(fork["arrays"]["aic"], np.inf)
    result = run(tmp_path / "ulp", [ref], [fork])
    assert [(d.case, d.key) for d in result.differences] == [("c", "aic")]

    ref, fork = pair()
    pickled = copy.deepcopy(fork)
    pickled["meta"] = dict(fork["meta"], name="pickled:c", kind="pickled")
    pickled["arrays"] = {"score": fork["arrays"]["score"]}
    pickled["errors"] = {"bic": ["ValueError", "x"]}
    result = run(tmp_path / "pickled", [ref], [fork, pickled])
    assert [(d.case, d.key) for d in result.differences] == [
        ("pickled:c", "errors:bic")
    ]


def test_added_families_follow_every_old_case():
    """The added cases come after every old one, which keep their recipes,
    names and indexes; each family has its count and every name is new."""
    cases = be.build_cases()
    old, added = cases[:N_OLD_CASES], cases[N_OLD_CASES:]
    assert len(added) == N_ADDED_CASES
    assert not any("family" in c for c in old)
    assert Counter(c["family"] for c in added) == {
        **ADDED_FAMILIES,
        **NAMED_FAMILIES,
    }
    assert [i for i, _ in _added_cases()] == list(
        range(N_OLD_CASES, N_OLD_CASES + N_ADDED_CASES)
    )
    digest = hashlib.sha256(json.dumps(old, sort_keys=True).encode())
    assert digest.hexdigest() == OLD_RECIPES_SHA256
    names = [c["name"] for c in cases]
    assert len(names) == len(set(names))
    assert all(c["kind"] == "fit" for c in added)
    assert json.dumps(added)


def _all_data():
    return {**be.make_data(), **be.make_added_data()}


def test_prior_keywords_take_the_documented_shapes():
    """The prior keywords of each added case, at the shapes the classes
    document: a Dirichlet prior of 10 * p + 2 on probabilities p, the
    generating means and covariances, mixture weights that leave no weight
    negative, equal Poisson entries; the weak sets below one; for the cases
    of 0.6.0's branches, mixture weights of 1 / n_mix, Poisson entries of
    one per state, unequal, and Poisson entries of weight zero."""
    data = _all_data()
    nc = be.N_COMPONENTS
    seen = Counter()
    for _, case in _added_cases():
        truth = data[case["data"]]["truth"]
        kw = be._prior_keywords(case, truth)
        prior, cls, cov = case.get("prior"), case["cls"], case["cov"]
        seen[prior] += 1
        if prior is None:
            assert kw == {}
            continue
        if prior == "weak-emission":
            assert set(kw) == {"emissionprob_prior"}
            assert kw["emissionprob_prior"].shape == (nc, 4)
            assert (kw["emissionprob_prior"] == 1 / 4).all()
            continue
        if prior == "weak-weights":
            assert cls == "GMMHMM"
            assert set(kw) == {"weights_prior"}
            assert kw["weights_prior"].shape == (nc, 2)
            assert (kw["weights_prior"] == 1 / 2).all()
            continue
        if prior in ("per-state", "no-weight"):
            assert cls == "PoissonHMM"
            assert set(kw) == {"lambdas_prior", "lambdas_weight"}
            for value in kw.values():
                assert value.shape == (nc,)
            if prior == "per-state":
                assert np.array_equal(
                    kw["lambdas_prior"], 2.0 * truth["lambdas"].mean(axis=1)
                )
                assert len(set(kw["lambdas_prior"])) == nc
                assert (kw["lambdas_weight"] == 2.0).all()
            else:
                assert (kw["lambdas_prior"] == 2.0).all()
                assert (kw["lambdas_weight"] == 0.0).all()
            continue
        assert kw["startprob_prior"].shape == (nc,)
        assert kw["transmat_prior"].shape == (nc, nc)
        if prior == "weak":
            assert set(kw) == {"startprob_prior", "transmat_prior"}
            assert (kw["startprob_prior"] == 1 / nc).all()
            assert (kw["transmat_prior"] == 1 / nc).all()
            continue
        assert prior == "strong"
        assert np.array_equal(
            kw["startprob_prior"], 10 * truth["startprob"] + 2.0
        )
        assert np.array_equal(
            kw["transmat_prior"], 10 * truth["transmat"] + 2.0
        )
        rest = {k: v for k, v in kw.items() if not k.startswith(("st", "tr"))}
        if cls == "GaussianHMM":
            nf = truth["means"].shape[1]
            shape = {
                "full": (nc, nf, nf),
                "tied": (nf, nf),
                "diag": (nc, nf),
                "spherical": (nc, 1),
            }[cov]
            assert set(rest) == {
                "means_prior",
                "means_weight",
                "covars_prior",
                "covars_weight",
            }
            assert np.array_equal(rest["means_prior"], truth["means"])
            assert rest["means_weight"] == 2.0
            assert rest["covars_prior"].shape == shape
            weight = 2.0 + nf if cov in ("full", "tied") else 2.0
            assert rest["covars_weight"] == weight
        elif cls == "GMMHMM":
            assert set(rest) == {
                "weights_prior",
                "means_prior",
                "means_weight",
                "covars_prior",
            }
            assert rest["weights_prior"].shape == (nc, 2)
            assert (rest["weights_prior"] >= 1).all()
            assert rest["means_prior"].shape == truth["mix_means"].shape
            assert rest["means_weight"] == 2.0
            assert rest["covars_prior"] == 1.0
        elif cls == "PoissonHMM":
            assert set(rest) == {"lambdas_prior", "lambdas_weight"}
            for value in rest.values():
                assert value.shape == (nc,)
                assert (value == value[0]).all()
        elif cls == "CategoricalHMM":
            assert set(rest) == {"emissionprob_prior"}
            assert np.array_equal(
                rest["emissionprob_prior"], 10 * truth["emission"] + 2.0
            )
        else:
            assert cls == "MultinomialHMM"
            assert rest == {}
    assert set(seen) == {
        None,
        "strong",
        "weak",
        "weak-emission",
        "weak-weights",
        "per-state",
        "no-weight",
    }


def test_added_data_are_reproducible_and_leave_the_old_untouched():
    """The added families are drawn from their own generators: twice the
    same bytes, the global generator untouched, the old families as before;
    the left-to-right truth has zeros, the four-feature family has sequences
    of one sample."""
    old = {**be.make_data(), **be.make_short_data()}
    assert _old_data_digest(old) == OLD_DATA_SHA256
    state = np.random.get_state()
    first, second = be.make_added_data(), be.make_added_data()
    after = np.random.get_state()
    assert all(_same_state(a, b) for a, b in zip(state, after, strict=False))
    assert _old_data_digest({**be.make_data(), **be.make_short_data()}) == (
        OLD_DATA_SHA256
    )
    assert set(first) == {"lr-gauss3", "lr-cat", "wide4"}
    assert not set(first) & set(old)
    for name, family in first.items():
        assert family["X"].tobytes() == second[name]["X"].tobytes()
        assert family["lengths"].tobytes() == second[name]["lengths"].tobytes()
        assert family["lengths"].sum() == len(family["X"])
    for name in ("lr-gauss3", "lr-cat"):
        truth = first[name]["truth"]
        assert (truth["startprob"] == 0).any()
        assert (truth["transmat"] == 0).any()
        assert first[name]["lengths"].tolist() == [10] * 10
    wide = first["wide4"]
    assert wide["X"].shape[1] == 4
    assert (wide["lengths"] == 1).sum() == 4
    assert wide["truth"]["covs"].shape == (be.N_COMPONENTS, 4, 4)


class _ConstructorRecorder:
    """Records its constructor and ``set_params`` calls; takes attributes."""

    calls = None

    def __init__(self, **kw):
        self.calls.append(("init", kw))

    def set_params(self, **kw):
        self.calls.append(("set_params", kw))
        return self


def _same_keywords(a, b):
    return set(a) == set(b) and all(np.array_equal(a[k], b[k]) for k in a)


def test_set_params_cases_build_through_set_params(monkeypatch):
    """A ``set_params`` case gives the constructor only the keywords that
    reach the convergence monitor (``n_iter``, ``tol``, ``verbose``) and
    ``set_params`` every other one, priors and ``n_threads`` included; its
    twin among the prior cases gives the constructor the same keywords."""
    calls = []
    monkeypatch.setattr(_ConstructorRecorder, "calls", calls)
    module = types.SimpleNamespace(
        **dict.fromkeys(be._CLASSES, _ConstructorRecorder)
    )
    modules = {"hmm": module, "vhmm": module}
    data = _all_data()
    recipes = {c["name"]: c for c in be.build_cases()}
    built = [
        (i, c)
        for i, c in _added_cases("set_params")
        if c["build"] == "set_params"
    ]
    assert len(built) == 32
    for _, case in built:
        for n_threads, tol in ((1, "default"), (4, "default"), (1, "neginf")):
            variant = be._threaded(dict(case, tol=tol), n_threads)
            truth = data[case["data"]]["truth"]
            expected = dict(
                be._model_keywords(variant),
                **be._prior_keywords(variant, truth),
            )
            del calls[:]
            be.build_model(modules, variant, data[case["data"]])
            monitor = {
                k: expected.pop(k) for k in ("n_iter", "tol") if k in expected
            }
            assert [kind for kind, _ in calls] == ["init", "set_params"]
            assert calls[0][1] == monitor
            assert _same_keywords(calls[1][1], expected)
            assert ("n_threads" in calls[1][1]) == (n_threads != 1)
        twin = recipes[case["name"].removesuffix("|set_params")]
        del calls[:]
        be.build_model(modules, case, data[case["data"]])
        be.build_model(modules, twin, data[twin["data"]])
        assert [kind for kind, _ in calls] == ["init", "set_params", "init"]
        assert _same_keywords(calls[0][1] | calls[1][1], calls[2][1])


def _set_params_monitor_cases():
    return [
        c
        for _, c in _added_cases("set_params")
        if c["build"] == "set_params-monitor"
    ]


def test_set_params_monitor_cases_build_through_set_params(monkeypatch):
    """
    A ``set_params-monitor`` case gives the constructor only ``n_iter=1``,
    and ``tol=inf`` where the case sets ``tol``, and ``set_params`` every
    keyword of the case, ``n_iter`` and ``tol`` included; its twin, named in
    ``twin``, is built with the same keywords. The twins are the eight
    four-feature ``GaussianHMM`` fits and one ``set_params`` case of each
    variational class.
    """
    calls = []
    monkeypatch.setattr(_ConstructorRecorder, "calls", calls)
    module = types.SimpleNamespace(
        **dict.fromkeys(be._CLASSES, _ConstructorRecorder)
    )
    modules = {"hmm": module, "vhmm": module}
    data = _all_data()
    recipes = {c["name"]: c for c in be.build_cases()}
    cases = _set_params_monitor_cases()
    assert len(cases) == 10
    twins = []
    for case in cases:
        truth = data[case["data"]]["truth"]
        expected = dict(
            be._model_keywords(case), **be._prior_keywords(case, truth)
        )
        stale = {"n_iter": 1}
        if "tol" in expected:
            stale["tol"] = np.inf
        del calls[:]
        be.build_model(modules, case, data[case["data"]])
        assert [kind for kind, _ in calls] == ["init", "set_params"]
        assert calls[0][1] == stale
        assert _same_keywords(calls[1][1], expected)
        twin = recipes[case["twin"]]
        twins.append(twin)
        del calls[:]
        be.build_model(modules, twin, data[twin["data"]])
        given = {}
        for _, kw in calls:
            given.update(kw)
        assert _same_keywords(given, expected)
        for key in ("cls", "data", "cov", "start", "impl", "params", "tol"):
            assert case[key] == twin[key]
        assert case["name"].removesuffix("|set_params-monitor") == twin[
            "name"
        ].removesuffix("|set_params")
    wide = [
        c["name"] for _, c in _added_cases("wide") if c["cls"] == "GaussianHMM"
    ]
    assert len(wide) == 8
    assert [t["name"] for t in twins[:8]] == wide
    assert all(t["tol"] == "neginf" for t in twins[:8])
    variational = twins[8:]
    assert [(t["cls"], t["cov"], t["impl"]) for t in variational] == [
        ("VariationalGaussianHMM", "full", "log"),
        ("VariationalCategoricalHMM", None, "log"),
    ]
    assert all(t["build"] == "set_params" for t in variational)
    assert all("tol" not in be._model_keywords(t) for t in variational)


def test_threadpool_info_is_recorded_in_a_fixed_order(monkeypatch, tmp_path):
    # threadpoolctl lists the loaded libraries in the order they were found,
    # which changes between runs; two dumps of the same code must not.
    libraries = [
        {"filepath": path, "internal_api": api, "num_threads": 1}
        for path, api in [
            ("/lib/b.so", "openblas"),
            ("/lib/a.so", "openmp"),
            ("/lib/c.so", "openblas"),
        ]
    ]
    extension = tmp_path / "_hmmc.so"
    extension.write_bytes(b"x")
    package = types.ModuleType("fakepackage")
    package._hmmc = types.ModuleType("fakepackage._hmmc")
    package._hmmc.__file__ = str(extension)
    monkeypatch.setitem(sys.modules, "fakepackage", package)
    monkeypatch.setitem(sys.modules, "fakepackage._hmmc", package._hmmc)
    monkeypatch.setitem(be.DISTRIBUTIONS, "fakepackage", "numpy")
    recorded = []
    for order in (libraries, libraries[::-1], libraries[1:] + libraries[:1]):
        monkeypatch.setattr(
            threadpoolctl, "threadpool_info", lambda order=order: list(order)
        )
        recorded.append(be._environment("fakepackage", {})["threadpool_info"])
    assert recorded[0] == recorded[1] == recorded[2]
    assert sorted(lib["filepath"] for lib in libraries) == [
        lib["filepath"] for lib in recorded[0]
    ]


def test_verdict_says_bit_equal_only_when_no_exception_fired(tmp_path):
    ref, fork = pair()
    result = run(tmp_path / "none", [ref], [fork], allow=("E3",))
    assert result.code == 0
    assert not result.fired
    assert be.format_result(result).endswith("result: bit-equal (exit 0)")
    fork["arrays"]["decode_map_logprob"] = _map_logprob(
        ref["arrays"]["predict_proba"], logged=True
    )
    result = run(tmp_path / "fired", [ref], [fork], allow=("E3",))
    assert result.code == 0
    assert result.fired["E3"] == 1
    last = be.format_result(result).splitlines()[-1]
    assert last == "result: equal apart from the named exceptions (exit 0)"


# E7: a sequence that underflows with implementation="scaling" ---------------

UNDERFLOW = [
    "ValueError",
    (
        "forward pass failed with underflow; consider "
        "using implementation='log' instead"
    ),
]
ONE_SEQUENCE = [6]
E7_PREDICT_ERRORS = ("score", "decode_map", "predict_proba")


def _underflow_meta(step, expect="fallback", kind="underflow"):
    return {
        "name": "u",
        "kind": kind,
        "step": step,
        "cls": "GaussianHMM",
        "data": "d",
        "clean": None,
        "cov": "diag",
        "start": "fixed",
        "impl": "scaling",
        "params": None,
        "tol": "default",
        "expect": expect,
        "lengths": ONE_SEQUENCE,
        "n_features": NF,
    }


def underflow_predict_pair():
    """
    A prediction case on one sequence: the log twin under the plain keys,
    the scaling run under ``scaling:``. The reference raises the underflow
    error in each scaled step but Viterbi; the fork returns the log twin.
    """
    rs = np.random.RandomState(2)
    post = rs.dirichlet(np.ones(NC), size=ONE_SEQUENCE[0])
    viterbi = {
        "decode_viterbi_logprob": np.asarray(rs.rand()),
        "decode_viterbi_states": rs.randint(0, NC, ONE_SEQUENCE[0]),
    }
    twin = dict(
        viterbi,
        score=np.asarray(rs.rand()),
        decode_map_states=post.argmax(axis=1),
        predict_proba=post,
    )
    ref_arrays = dict(
        twin, decode_map_logprob=be._map_sum(post, ONE_SEQUENCE, logged=False)
    )
    fork_arrays = dict(
        twin, decode_map_logprob=be._map_sum(post, ONE_SEQUENCE, logged=True)
    )
    for key, value in viterbi.items():
        ref_arrays["scaling:" + key] = value.copy()
    fork_arrays.update(
        {
            "scaling:" + key: np.copy(value)
            for key, value in list(fork_arrays.items())
        }
    )
    ref = {
        "meta": _underflow_meta("predict"),
        "arrays": ref_arrays,
        "errors": {"scaling:" + s: list(UNDERFLOW) for s in E7_PREDICT_ERRORS},
        "params": None,
    }
    fork = {
        "meta": _underflow_meta("predict"),
        "arrays": copy.deepcopy(fork_arrays),
        "errors": {},
        "params": None,
    }
    return ref, fork


def underflow_fit_pair():
    """A fit case: the reference raised the underflow error, the fork fit."""
    fitted = fit_case("u")
    ref = {
        "meta": _underflow_meta("fit"),
        "arrays": {
            "means_": fitted["arrays"]["means_"].copy(),
            "monitor_history": np.zeros(0),
        },
        "errors": {"fit": list(UNDERFLOW)},
        "params": None,
    }
    fork = with_additions(
        dict(copy.deepcopy(fitted), meta=_underflow_meta("fit"))
    )
    return ref, fork


def test_e7_excuses_a_prediction_equal_to_the_log_twin(tmp_path):
    ref, fork = underflow_predict_pair()
    result = run(tmp_path / "off", [ref], [fork], allow=("E3",))
    assert result.code == 1
    result = run(tmp_path / "on", [ref], [fork], allow=("E3", "E7"))
    assert result.code == 0, result.differences
    assert result.fired["E7"] == 7
    assert result.fired["E3"] == 1


@pytest.mark.parametrize(
    "key",
    [
        "scaling:score",
        "scaling:predict_proba",
        "scaling:decode_map_logprob",
        "scaling:decode_map_states",
    ],
)
def test_e7_fails_on_one_ulp_or_one_state(tmp_path, key):
    ref, fork = underflow_predict_pair()
    value = fork["arrays"][key]
    if value.dtype.kind == "f":
        value.reshape(-1)[0] = np.nextafter(value.reshape(-1)[0], np.inf)
    else:
        value[0] = (value[0] + 1) % NC
    result = run(tmp_path, [ref], [fork], allow=("E3", "E7"))
    assert result.code == 1
    keys = {d.key for d in result.differences}
    assert "E7" in keys
    assert key in keys
    assert any(key in d.text for d in result.differences if d.key == "E7")


@pytest.mark.parametrize("reference", ["value", "text", "type"])
def test_e7_needs_the_reference_to_raise_the_underflow_error(
    tmp_path, reference
):
    ref, fork = underflow_predict_pair()
    if reference == "value":
        del ref["errors"]["scaling:score"]
        ref["arrays"]["scaling:score"] = fork["arrays"]["scaling:score"]
    elif reference == "text":
        ref["errors"]["scaling:score"] = ["ValueError", "shape mismatch"]
    else:
        ref["errors"]["scaling:score"] = ["RuntimeError", UNDERFLOW[1]]
    result = run(tmp_path, [ref], [fork], allow=("E3", "E7"))
    assert result.code == 1
    assert "E7" in {d.key for d in result.differences}


def test_e7_fails_when_the_fork_raises_as_before(tmp_path):
    ref, fork = underflow_predict_pair()
    fork["errors"] = copy.deepcopy(ref["errors"])
    for step in (
        "score",
        "predict_proba",
        "decode_map_logprob",
        "decode_map_states",
    ):
        del fork["arrays"]["scaling:" + step]
    result = run(tmp_path, [ref], [fork], allow=("E3", "E7"))
    assert result.code == 1
    assert "E7" in {d.key for d in result.differences}
    assert not result.fired["E7"]


def test_e7_fails_on_a_non_finite_value_equal_to_its_twin(tmp_path):
    ref, fork = underflow_predict_pair()
    for arrays in (ref["arrays"], fork["arrays"]):
        arrays["score"] = np.asarray(-np.inf)
    fork["arrays"]["scaling:score"] = np.asarray(-np.inf)
    result = run(tmp_path, [ref], [fork], allow=("E3", "E7"))
    assert result.code == 1
    assert {d.key for d in result.differences} == {
        "E7",
        "scaling:score",
        "errors:scaling:score",
    }


def test_e7_excuses_a_fit_that_returns_finite(tmp_path):
    ref, fork = underflow_fit_pair()
    assert run(tmp_path / "off", [ref], [fork], allow=("E6",)).code == 1
    result = run(tmp_path / "on", [ref], [fork], allow=("E6", "E7"))
    assert result.code == 0, result.differences
    assert result.fired["E7"] == 1


@pytest.mark.parametrize("change", ["fork-raised", "fork-inf", "other-text"])
def test_e7_fit_fails_outside_its_shape(tmp_path, change):
    ref, fork = underflow_fit_pair()
    if change == "fork-raised":
        fork["errors"] = {"fit": list(UNDERFLOW)}
    elif change == "fork-inf":
        fork["arrays"]["means_"][0, 0] = np.inf
    else:
        ref["errors"] = {"fit": ["ValueError", "shape mismatch"]}
    result = run(tmp_path, [ref], [fork], allow=("E6", "E7"))
    assert result.code == 1
    assert "E7" in {d.key for d in result.differences}
    assert not result.fired["E7"]


def test_e7_does_not_apply_to_an_ordinary_fit(tmp_path):
    ref, fork = underflow_fit_pair()
    for side in (ref, fork):
        side["meta"] = dict(
            side["meta"],
            kind="fit",
            stat_key="post",
            stat_defined=True,
            index=0,
        )
    result = run(tmp_path, [ref], [fork], allow=ALL_HMMLEARN)
    assert result.code == 1
    assert not result.fired["E7"]


def test_e7_does_not_apply_where_the_error_is_expected(tmp_path):
    ref, fork = underflow_predict_pair()
    for side in (ref, fork):
        side["meta"] = dict(side["meta"], expect="error")
    fork["errors"] = copy.deepcopy(ref["errors"])
    fork["arrays"] = copy.deepcopy(ref["arrays"])
    for allow in ((), ALL_HMMLEARN):
        assert (
            run(
                tmp_path / f"same{len(allow)}", [ref], [fork], allow=allow
            ).code
            == 0
        )
    ref, fork = underflow_predict_pair()
    for side in (ref, fork):
        side["meta"] = dict(side["meta"], expect="error")
    for allow in ((), ALL_HMMLEARN):
        result = run(
            tmp_path / f"fork{len(allow)}", [ref], [fork], allow=allow
        )
        assert result.code == 1
        assert not result.fired["E7"]


def test_underflow_cases_have_unique_names_and_cover_the_classes():
    cases = be.build_underflow_cases()
    names = [c["name"] for c in cases]
    assert len(cases) == 33
    assert len(names) == len(set(names))
    assert not set(names) & {c["name"] for c in be.build_cases()}
    assert len(be.build_cases()) == N_OLD_CASES + N_ADDED_CASES
    assert len(be.build_cases()) - len(_short_cases()) == (
        N_TWO_SEQUENCE_CASES + N_ADDED_CASES
    )
    assert {c["cls"] for c in cases} == set(be._CLASSES)
    for cls in be._COVARIANCE_CLASSES:
        assert {c["cov"] for c in cases if c["cls"] == cls} == set(
            be.COVARIANCE_TYPES
        )
    assert {c["step"] for c in cases} == {"predict", "fit"}
    assert sum(c["expect"] == "error" for c in cases) == 2
    assert all(
        c["kind"] == "underflow" and c["impl"] == "scaling" for c in cases
    )
    assert json.dumps(cases)


def test_underflow_data_differ_from_their_source_in_one_row():
    data = be.make_data()
    before = {name: d["X"].tobytes() for name, d in data.items()}
    state = np.random.get_state()
    far = be.make_underflow_data(data)
    after = np.random.get_state()
    assert all(_same_state(a, b) for a, b in zip(state, after, strict=False))
    assert {name: d["X"].tobytes() for name, d in data.items()} == before
    assert set(far) == {"far-gauss3", "far-gmm", "far-pois"}
    for name, family in far.items():
        source = data[name[len("far-") :]]
        changed = (family["X"] != source["X"]).any(axis=1)
        assert changed.nonzero()[0].tolist() == [be._FAR_ROW]
        assert family["lengths"].tobytes() == source["lengths"].tobytes()
        assert family["truth"] is source["truth"]


def _same_state(a, b):
    return np.array_equal(a, b) if isinstance(a, np.ndarray) else a == b


def _script(name):
    return (be.Path(be.__file__).parent / name).read_text()


def _named_against(reference):
    return [e for e, n in be.EXCEPTIONS.items() if n.reference == reference]


def _ci_reference():
    """``hmmcraft <version>`` of the release ``ci_bit_equality.sh`` names."""
    lines = _script("ci_bit_equality.sh").splitlines()
    (tag,) = [x for x in lines if x.startswith("ref_tag=")]
    return "hmmcraft " + tag.split("=", 1)[1].removeprefix("v")


def test_report_script_allows_every_exception():
    """The comparison with hmmlearn 0.3.3 allows every exception named
    against it."""
    script = _script("ci_hmmlearn_report.sh")
    (line,) = [x for x in script.splitlines() if x.startswith("allow=")]
    assert line.split("=", 1)[1].split(",") == _named_against(HMMLEARN)


def test_ci_script_allows_the_entries_of_its_reference():
    """The blocking comparison, against a release of this package, allows
    exactly the exceptions named against that release, and loads no
    pickled model."""
    commands = [
        line
        for line in _script("ci_bit_equality.sh").splitlines()
        if not line.lstrip().startswith("#")
    ]
    (line,) = [x for x in commands if x.startswith("allow=")]
    allow = [a for a in line.split("=", 1)[1].split(",") if a]
    assert allow == _named_against(_ci_reference())
    assert [x for x in commands if "--allow" in x] == [
        '    "$work/dump_ref" "$work/dump_fork" --allow "$allow"'
    ]
    assert not [x for x in commands if "--load-pickles" in x]


@pytest.mark.parametrize(
    "version, refused",
    [
        ("0.6.0", True),
        ("0.5.0", True),
        ("0.7.0", False),
        ("0.10.0", False),
        ("0.7.0.dev3", False),
        ("0.6.0.dev3", False),
        ("0.6.0.post3+g0123abc", False),
        ("0.6.0.post3+g0123abc.d20260101", False),
        ("0+unknown", False),
    ],
)
def test_a_release_older_than_since_is_refused(version, refused):
    """A fork that is a release older than ``since`` is refused, with a
    message naming both versions; that release, a newer one and a build
    between two releases are not."""
    refusal = be.fork_version_refusal(version, "0.7.0")
    if refused:
        assert f"hmm-craft {version} " in refusal
        assert " 0.7.0" in refusal
    else:
        assert refusal is None


@pytest.mark.parametrize("version", ["0.5.0", "0.6.0", FORK_BUILD])
def test_no_since_refuses_no_version(version):
    """Cases that name no first release refuse no version."""
    assert be.fork_version_refusal(version, None) is None


@pytest.mark.parametrize(
    "sinces, newest",
    [
        (["0.9.0", "0.10.0", None], "0.10.0"),
        (["0.6.0", "0.6.0"], "0.6.0"),
        ([None], None),
        ([], None),
    ],
)
def test_newest_since_compares_releases_as_numbers(sinces, newest):
    """The newest ``since`` of the cases, by release number, not text."""
    cases = [{} if s is None else {"since": s} for s in sinces]
    assert be.newest_since(cases) == newest


def test_cli_check_version_refuses_a_release_older_than_the_cases(capsys):
    """``check-version`` exits 1 and names both versions for a release older
    than the newest ``since`` of the cases, and 0 for that release and a
    build between two releases."""
    since = be.newest_since(be.build_cases())
    assert be.main(["check-version", "0.5.0"]) == 1
    err = capsys.readouterr().err
    assert "hmm-craft 0.5.0 " in err
    assert f" {since}" in err
    assert be.main(["check-version", since]) == 0
    assert be.main(["check-version", FORK_BUILD]) == 0
    assert capsys.readouterr().err == ""


def test_ci_script_refuses_a_fork_older_than_its_cases():
    """The blocking comparison asks ``check-version`` about the fork's
    version once it has read it, before any dump, and exits on a refusal."""
    commands = [
        line
        for line in _script("ci_bit_equality.sh").splitlines()
        if not line.lstrip().startswith("#")
    ]
    (read,) = [
        i for i, x in enumerate(commands) if x.startswith("fork_version=")
    ]
    (call,) = [i for i, x in enumerate(commands) if "check-version" in x]
    dumps = [i for i, x in enumerate(commands) if "bit_equality.py dump" in x]
    assert read < call - 1 < min(dumps)
    assert commands[call - 1 : call + 1] == [
        '"$work/fork/bin/python" -I "$root/scripts/bit_equality.py" \\',
        '    check-version "$fork_version" || exit 1',
    ]


def test_every_entry_names_hmmlearn_or_the_ci_reference():
    """Each entry is a difference from hmmlearn 0.3.3 or from the release
    the blocking comparison uses: moving that reference leaves an entry of
    the release before failing here until it is removed."""
    references = {n.reference for n in be.EXCEPTIONS.values()}
    assert references <= {HMMLEARN, _ci_reference()}


def test_contraction_script_reads_the_report_script():
    """``measure_contraction.sh`` reads the hmmlearn tag, its commit and the
    exceptions from the report script, which names each once."""
    contraction = _script("measure_contraction.sh").splitlines()
    (gate,) = [x for x in contraction if x.startswith("gate=")]
    assert gate == "gate=$root/scripts/ci_hmmlearn_report.sh"
    report = _script("ci_hmmlearn_report.sh").splitlines()
    for name in ("tag=", "tag_commit=", "allow="):
        assert len([x for x in report if x.startswith(name)]) == 1
    assert [x for x in report if x.startswith("tag=")] == ["tag=0.3.3"]


# E14: a sequence of probability zero with implementation="scaling" ---------

# The fork's error, naming the first sequence of the case, of the class E18
# names.
ZERO_PROBABILITY = [
    "NumericalError",
    (
        "forward pass failed with underflow; a sequence has probability "
        "zero under the model (the first at index 0; its log-probability is "
        "-inf)"
    ),
]
# The keys E14 may excuse, by the case's step.
E14_KEYS = {
    "predict": tuple("errors:scaling:" + s for s in E7_PREDICT_ERRORS),
    "fit": ("errors:fit",),
}


def zero_probability_pair(step):
    """
    A ``"zero"`` underflow case: both sides hold the same arrays, the
    reference raises the underflow error in each scaled step but Viterbi
    (or in the fit), the fork the error that says the sequence has
    probability zero.
    """
    if step == "predict":
        ref, _ = underflow_predict_pair()
        steps = ["scaling:" + s for s in E7_PREDICT_ERRORS]
    else:
        ref, _ = underflow_fit_pair()
        steps = ["fit"]
    ref["meta"] = _underflow_meta(step, expect="error")
    ref["errors"] = {s: list(UNDERFLOW) for s in steps}
    fork = copy.deepcopy(ref)
    fork["errors"] = {s: list(ZERO_PROBABILITY) for s in steps}
    return ref, fork


@pytest.mark.parametrize("step", ["predict", "fit"])
def test_e14_excuses_the_probability_zero_text(tmp_path, step):
    ref, fork = zero_probability_pair(step)
    result = run(tmp_path / "off", [ref], [fork], allow=ALL_BUT_E14)
    assert result.code == 1
    assert {d.key for d in result.differences} == set(E14_KEYS[step])
    result = run(tmp_path / "on", [ref], [fork], allow=ALL_HMMLEARN)
    assert result.code == 0, result.differences
    assert result.fired["E14"] == len(E14_KEYS[step])
    assert result.fired["E7"] == 0


def _break_e14(ref, fork, change):
    """Move the pair outside E14's shape; return the key reported."""
    if change == "fork-text":
        fork["errors"]["scaling:score"] = ["ValueError", "shape mismatch"]
        return "errors:scaling:score"
    if change == "fork-type":
        fork["errors"]["scaling:score"] = ["RuntimeError", ZERO_PROBABILITY[1]]
        return "errors:scaling:score"
    if change == "fork-value-error":
        fork["errors"]["scaling:score"] = ["ValueError", ZERO_PROBABILITY[1]]
        return "errors:scaling:score"
    if change == "reference-text":
        ref["errors"]["scaling:score"] = ["ValueError", "shape mismatch"]
        return "errors:scaling:score"
    if change == "fork-returns":
        del fork["errors"]["scaling:score"]
        fork["arrays"]["scaling:score"] = np.asarray(-np.inf)
        return "errors:scaling:score"
    if change == "one-ulp":
        value = fork["arrays"]["score"]
        fork["arrays"]["score"] = np.asarray(np.nextafter(value, np.inf))
        return "score"
    # The pair on a step outside the list.
    for side, error in ((ref, UNDERFLOW), (fork, ZERO_PROBABILITY)):
        side["errors"]["scaling:decode_viterbi"] = list(error)
        for key in list(side["arrays"]):
            if key.startswith("scaling:decode_viterbi"):
                del side["arrays"][key]
    return "errors:scaling:decode_viterbi"


@pytest.mark.parametrize(
    "change",
    [
        "fork-text",
        "fork-type",
        "fork-value-error",
        "reference-text",
        "fork-returns",
        "one-ulp",
        "other-step",
    ],
)
def test_e14_fails_outside_its_shape(tmp_path, change):
    ref, fork = zero_probability_pair("predict")
    key = _break_e14(ref, fork, change)
    result = run(tmp_path, [ref], [fork], allow=ALL_HMMLEARN)
    assert result.code == 1
    assert key in {d.key for d in result.differences}


def test_e14_does_not_apply_to_a_fallback_case(tmp_path):
    ref, fork = zero_probability_pair("predict")
    for side in (ref, fork):
        side["meta"] = _underflow_meta("predict")
    result = run(tmp_path, [ref], [fork], allow=ALL_HMMLEARN)
    assert result.code == 1
    assert not result.fired["E14"]


# E15: the error of an E-step after a non-finite M-step is named ----------

RELEASE = "hmmcraft 0.6.0"
# The error the reference raises where E15 applies: numpy's finiteness check,
# called by SciPy's factorization in the E-step.
NOT_FINITE_INPUT = ["ValueError", "array must not contain infs or NaNs"]
NAMED_E_STEP = (
    "weights_ was not finite (NaN or infinite) after the M-step of "
    "iteration 1; fit ended in the E-step of iteration 2."
)
NAMED_E_STEP_STREAK = (
    "means_ was not finite (NaN or infinite) after the M-step of "
    "iteration 1, and every M-step since left a value that is not finite; "
    "fit ended in the E-step of iteration 4 with covars_ not finite."
)
NAMED_E_STEP_HINT = (
    "startprob_ was not finite (NaN or infinite) after the M-step of "
    "iteration 2; fit ended in the E-step of iteration 3. startprob_prior "
    "has an entry below 1: the start update sets to zero each state."
)


def named_e_step_pair(text=NAMED_E_STEP):
    """
    A ``GMMHMM`` fit case: the reference's fit raised numpy's error for an
    array not finite, the fork's the ``NumericalError`` naming the parameter;
    every array equal.
    """
    ref, fork = pair(cls="GMMHMM", cov="full")
    ref["errors"] = {"fit": list(NOT_FINITE_INPUT)}
    fork["errors"] = {"fit": ["NumericalError", text]}
    return ref, fork


def run_release(tmp_path, ref, fork, allow=("E15", "E18")):
    """Compare against a dump of this package's release 0.6.0."""
    return run(
        tmp_path,
        [ref],
        [fork],
        allow=allow,
        ref_env=_release_environment("0.6.0"),
        fork_env=_release_environment(FORK_BUILD),
    )


def test_e15_is_named_against_the_previous_release():
    assert be.EXCEPTIONS["E15"].reference == RELEASE
    assert be.EXCEPTIONS["E15"].item == "hmm-craft issue 135"


@pytest.mark.parametrize(
    "text",
    [NAMED_E_STEP, NAMED_E_STEP_STREAK, NAMED_E_STEP_HINT],
    ids=["one-m-step", "streak", "hint"],
)
def test_e15_excuses_the_named_e_step_error(tmp_path, text):
    ref, fork = named_e_step_pair(text)
    result = run_release(tmp_path / "off", ref, fork, allow=())
    assert result.code == 1
    assert [d.key for d in result.differences] == ["errors:fit"]
    result = run_release(tmp_path / "on", ref, fork)
    assert result.code == 0, result.differences
    assert result.fired == Counter({"E15": 1, "E18": 1})


def test_e15_needs_e18_for_the_class(tmp_path):
    """E15 excuses the message, E18 the class: without E18 the fork's
    ``NumericalError`` is reported and nothing is excused."""
    ref, fork = named_e_step_pair()
    result = run_release(tmp_path, ref, fork, allow=("E15", "E16", "E17"))
    assert result.code == 1
    assert [d.key for d in result.differences] == ["errors:fit"]
    assert not result.fired


def _break_e15(ref, fork, change):
    """Move the pair outside E15's shape; return the key reported."""
    text = fork["errors"]["fit"][1]
    changed = {
        "fork-char": text.replace("E-step", "e-step"),
        "fork-trailing": text + "x",
        "fork-leading": " " + text,
        "fork-newline": text + "\n",
        "fork-iteration": text.replace("iteration 2.", "iteration 3."),
        "fork-iteration-word": text.replace("iteration 2.", "iteration two."),
        "fork-name": text.replace("weights_ ", "", 1),
        "fork-loop-end": text.replace(
            "in the E-step of iteration 2", "after that M-step"
        ),
        "fork-streak-unnamed": text.replace(
            "iteration 1;",
            "iteration 1, and every M-step since left a value that is not "
            "finite;",
        ).replace("iteration 2.", "iteration 4."),
    }
    if change in changed:
        fork["errors"]["fit"][1] = changed[change]
        return "errors:fit"
    if change == "fork-type":
        fork["errors"]["fit"][0] = "FloatingPointError"
        return "errors:fit"
    if change == "fork-value-error":
        fork["errors"]["fit"][0] = "ValueError"
        return "errors:fit"
    if change == "fork-returns":
        del fork["errors"]["fit"]
        return "errors:fit"
    if change == "reference-text":
        ref["errors"]["fit"] = ["ValueError", "shape mismatch"]
        return "errors:fit"
    if change == "reference-covars":
        ref["errors"]["fit"] = [
            "ValueError",
            "'covars' must be symmetric, positive-definite",
        ]
        return "errors:fit"
    if change == "reference-type":
        ref["errors"]["fit"][0] = "LinAlgError"
        return "errors:fit"
    if change == "one-ulp":
        _one_ulp(fork, "means_", (1, 0))
        return "means_"
    # The pair on another step's error.
    for side in (ref, fork):
        side["errors"]["score"] = side["errors"].pop("fit")
    return "errors:score"


@pytest.mark.parametrize(
    "change",
    [
        "fork-char",
        "fork-trailing",
        "fork-leading",
        "fork-newline",
        "fork-iteration",
        "fork-iteration-word",
        "fork-name",
        "fork-loop-end",
        "fork-streak-unnamed",
        "fork-type",
        "fork-value-error",
        "fork-returns",
        "reference-text",
        "reference-covars",
        "reference-type",
        "one-ulp",
        "other-step",
    ],
)
def test_e15_fails_outside_its_shape(tmp_path, change):
    """Outside E15's shape the difference is reported; the same pair before
    the change is excused, so the rule is in force."""
    ref, fork = named_e_step_pair()
    assert run_release(tmp_path / "intact", ref, fork).code == 0
    key = _break_e15(ref, fork, change)
    result = run_release(tmp_path / "changed", ref, fork)
    assert result.code == 1
    keys = {d.key for d in result.differences}
    assert key in keys
    if key == "means_":
        # The error is still excused; the array is not.
        assert keys == {"means_"}
        assert result.fired == Counter({"E15": 1, "E18": 1})
    else:
        assert not result.fired


def test_e15_applies_only_to_a_fit_case(tmp_path):
    ref, fork = named_e_step_pair()
    assert run_release(tmp_path / "fit", ref, fork).code == 0
    for side in (ref, fork):
        side["meta"]["kind"] = "underflow"
        side["meta"]["step"] = "fit"
        side["meta"]["expect"] = "error"
    result = run_release(tmp_path / "underflow", ref, fork)
    assert result.code == 1
    assert {d.key for d in result.differences} == {"errors:fit"}
    assert not result.fired["E15"]


def test_e15_is_refused_against_hmmlearn(tmp_path):
    """E15 is a difference from this package's 0.6.0: against hmmlearn
    0.3.3 ``--allow E15`` is refused (exit 2, no case compared)."""
    ref, fork = named_e_step_pair()
    result = run(
        tmp_path,
        [ref],
        [fork],
        allow=("E15",),
        fork_env=_release_environment(FORK_BUILD),
    )
    assert result.code == 2
    assert result.n_cases == 0
    reason = (
        f"E15 is a difference from {RELEASE}; the reference is "
        f"{HMMLEARN}: allow only the exceptions named against it"
    )
    assert result.refused == [reason]


def test_e15_is_refused_against_a_build(tmp_path):
    """A reference that is not the release, a build after it, refuses E15:
    the exception holds against that release only."""
    ref, fork = named_e_step_pair()
    result = run(
        tmp_path,
        [ref],
        [fork],
        allow=("E15",),
        ref_env=_release_environment("0.6.0.post1"),
        fork_env=_release_environment(FORK_BUILD),
    )
    assert result.code == 2
    assert result.n_cases == 0


# E16: the "scaling" error names the sequence of probability zero ---------

# 0.6.0's error where E16 applies.
ZERO_PROBABILITY_060 = [
    "ValueError",
    (
        "forward pass failed with underflow; a sequence has probability "
        "zero under the model (its log-probability is -inf)"
    ),
]


def zero_probability_release_pair(step):
    """
    A ``"zero"`` underflow case against 0.6.0: both sides hold the same
    arrays, the reference raises 0.6.0's probability-zero error in each
    scaled step but Viterbi (or in the fit), the fork the one naming the
    sequence.
    """
    ref, fork = zero_probability_pair(step)
    ref["errors"] = {s: list(ZERO_PROBABILITY_060) for s in ref["errors"]}
    return ref, fork


def test_e16_is_named_against_the_previous_release():
    assert be.EXCEPTIONS["E16"].reference == RELEASE
    assert be.EXCEPTIONS["E16"].item == "hmm-craft issue 164"


@pytest.mark.parametrize("step", ["predict", "fit"])
def test_e16_excuses_the_error_naming_the_sequence(tmp_path, step):
    """E16 excuses the message, E18 the class, each error counted under
    both; E18 alone excuses nothing, as the message changed."""
    ref, fork = zero_probability_release_pair(step)
    result = run_release(tmp_path / "off", ref, fork, allow=("E15", "E18"))
    assert result.code == 1
    assert {d.key for d in result.differences} == set(E14_KEYS[step])
    assert not result.fired
    result = run_release(
        tmp_path / "on", ref, fork, allow=("E15", "E16", "E18")
    )
    assert result.code == 0, result.differences
    n = len(E14_KEYS[step])
    assert result.fired == Counter({"E16": n, "E18": n})


def test_e16_needs_e18_for_the_class(tmp_path):
    """Without E18 the fork's ``NumericalError`` is reported in each step
    and E16 excuses nothing."""
    ref, fork = zero_probability_release_pair("predict")
    result = run_release(tmp_path, ref, fork, allow=("E15", "E16", "E17"))
    assert result.code == 1
    assert {d.key for d in result.differences} == set(E14_KEYS["predict"])
    assert not result.fired


def _break_e16(ref, fork, change):
    """Move the pair outside E16's shape; return the key reported."""
    key = "errors:scaling:score"
    text = fork["errors"]["scaling:score"][1]
    changed = {
        "fork-index": text.replace("index 0", "index 1"),
        "fork-trailing": text + "x",
        "fork-old-text": ZERO_PROBABILITY_060[1] + " ",
    }
    if change in changed:
        fork["errors"]["scaling:score"][1] = changed[change]
        return key
    if change == "fork-type":
        fork["errors"]["scaling:score"][0] = "RuntimeError"
        return key
    if change == "fork-value-error":
        fork["errors"]["scaling:score"][0] = "ValueError"
        return key
    if change == "fork-returns":
        del fork["errors"]["scaling:score"]
        fork["arrays"]["scaling:score"] = np.asarray(-np.inf)
        return key
    if change == "reference-hmmlearn":
        ref["errors"]["scaling:score"] = list(UNDERFLOW)
        return key
    if change == "reference-text":
        ref["errors"]["scaling:score"] = ["ValueError", "shape mismatch"]
        return key
    if change == "one-ulp":
        value = fork["arrays"]["score"]
        fork["arrays"]["score"] = np.asarray(np.nextafter(value, np.inf))
        return "score"
    if change == "log-step":
        # The pair on the log twin's step, which E14 never excuses.
        for side in (ref, fork):
            side["errors"]["score"] = side["errors"].pop("scaling:score")
            del side["arrays"]["score"]
        return "errors:score"
    # The pair on a step outside the list.
    for side, error in ((ref, ZERO_PROBABILITY_060), (fork, ZERO_PROBABILITY)):
        side["errors"]["scaling:decode_viterbi"] = list(error)
        for name in list(side["arrays"]):
            if name.startswith("scaling:decode_viterbi"):
                del side["arrays"][name]
    return "errors:scaling:decode_viterbi"


@pytest.mark.parametrize(
    "change",
    [
        "fork-index",
        "fork-trailing",
        "fork-old-text",
        "fork-type",
        "fork-value-error",
        "fork-returns",
        "reference-hmmlearn",
        "reference-text",
        "one-ulp",
        "log-step",
        "other-step",
    ],
)
def test_e16_fails_outside_its_shape(tmp_path, change):
    """Outside E16's shape the difference is reported; the same pair before
    the change is excused, so the rule is in force."""
    ref, fork = zero_probability_release_pair("predict")
    allow = ("E15", "E16", "E18")
    assert run_release(tmp_path / "intact", ref, fork, allow=allow).code == 0
    key = _break_e16(ref, fork, change)
    result = run_release(tmp_path / "changed", ref, fork, allow=allow)
    assert result.code == 1
    keys = {d.key for d in result.differences}
    assert key in keys
    if key == "score":
        # The errors are still excused; the array is not.
        assert keys == {"score"}
        n = len(E14_KEYS["predict"])
        assert result.fired == Counter({"E16": n, "E18": n})


def test_e16_does_not_apply_to_a_fallback_case(tmp_path):
    ref, fork = zero_probability_release_pair("predict")
    for side in (ref, fork):
        side["meta"] = _underflow_meta("predict")
    result = run_release(tmp_path, ref, fork, allow=("E15", "E16", "E18"))
    assert result.code == 1
    assert not result.fired


def test_e16_is_refused_against_hmmlearn(tmp_path):
    """E16 is a difference from this package's 0.6.0: against hmmlearn
    0.3.3 ``--allow E16`` is refused (exit 2, no case compared)."""
    ref, fork = zero_probability_pair("predict")
    result = run(
        tmp_path,
        [ref],
        [fork],
        allow=("E16",),
        fork_env=_release_environment(FORK_BUILD),
    )
    assert result.code == 2
    assert result.n_cases == 0
    reason = (
        f"E16 is a difference from {RELEASE}; the reference is "
        f"{HMMLEARN}: allow only the exceptions named against it"
    )
    assert result.refused == [reason]


# E17: a state without mass keeps its rows --------------------------------

# 0.6.0's error where E17 applies: the first state's transmat_ row is zeros.
ROW_SUMS_060 = [
    "ValueError",
    "transmat_ rows must sum to 1 (got row sums of [0. 1. 1.])",
]
# The prediction steps 0.6.0 refused where E17 applies -> the keys each
# records.
E17_STEPS = {
    "score": ("score",),
    "decode_viterbi": ("decode_viterbi_logprob", "decode_viterbi_states"),
    "decode_map": ("decode_map_logprob", "decode_map_states"),
    "predict_proba": ("predict_proba",),
    "sample": ("sample_X", "sample_states"),
    "aic": ("aic",),
    "bic": ("bic",),
}
E17_KEYS = {"transmat_"} | {
    key
    for step, keys in E17_STEPS.items()
    for key in ("errors:" + step, *keys)
}


def _unreachable(ref, fork, data):
    for side in (ref, fork):
        side["meta"]["start"] = "unreachable"
        side["meta"]["data"] = data


def kept_row_pair(**kwargs):
    """
    An ``"unreachable"`` fit case against 0.6.0: the reference's
    ``transmat_`` row 0 is all zeros and each prediction step raised 0.6.0's
    row-sums error; the fork's row 0 is the start's, and the fork records
    each prediction, on its side only.
    """
    ref, fork = pair(**kwargs)
    _unreachable(ref, fork, "gauss3")
    fork["arrays"]["transmat_"][0] = be._e17_start("transmat_")[0]
    ref["arrays"]["transmat_"][0] = 0.0
    fork["arrays"]["aic"] = np.asarray(12.5)
    fork["arrays"]["bic"] = np.asarray(20.25)
    for step, keys in E17_STEPS.items():
        ref["errors"][step] = list(ROW_SUMS_060)
        for key in keys:
            ref["arrays"].pop(key, None)
    return ref, fork


def kept_nan_pair(named=False):
    """
    An ``"unreachable"`` ``GMMHMM`` fit case against 0.6.0 whose fit raised
    on both sides, so neither records a prediction: the reference's
    ``transmat_`` row 0 is all zeros, the fork's all NaN. With *named*, the
    fork raised the error E15 and E18 excuse; else the same error as the
    reference.
    """
    ref, fork = pair(cls="GMMHMM", cov="full")
    _unreachable(ref, fork, "gmm")
    ref["arrays"]["transmat_"][0] = 0.0
    fork["arrays"]["transmat_"][0] = np.nan
    ref["errors"]["fit"] = list(NOT_FINITE_INPUT)
    fork["errors"]["fit"] = (
        ["NumericalError", NAMED_E_STEP] if named else list(NOT_FINITE_INPUT)
    )
    for side in (ref, fork):
        for keys in E17_STEPS.values():
            for key in keys:
                side["arrays"].pop(key, None)
    return ref, fork


def test_e17_is_named_against_the_previous_release():
    assert be.EXCEPTIONS["E17"].reference == RELEASE
    assert be.EXCEPTIONS["E17"].item == "hmm-craft issue 134"


@pytest.mark.parametrize(
    "cls, data, emission",
    [
        ("GaussianHMM", "gauss3", False),
        ("GMMHMM", "gmm", False),
        ("PoissonHMM", "pois", False),
        ("CategoricalHMM", "cat", True),
    ],
    ids=["gauss3", "gmm", "pois", "cat"],
)
def test_e17_start_is_the_start_of_the_unreachable_cases(cls, data, emission):
    """The rows E17 lets the fork keep are those ``build_model`` gives an
    ``"unreachable"`` case of each family, byte for byte."""
    model = types.SimpleNamespace()
    case = {"cls": cls, "cov": "diag", "start": "unreachable"}
    be._set_fixed_start(model, case, be.make_data()[data]["truth"])
    be._move_fixed_start(model, case)
    expected = be._e17_start("transmat_")
    assert model.transmat_.tobytes() == expected.tobytes()
    if emission:
        expected = be._e17_start("emissionprob_")
        assert model.emissionprob_.tobytes() == expected.tobytes()


def test_e17_excuses_a_kept_row_and_the_predictions_it_allows(tmp_path):
    ref, fork = kept_row_pair()
    result = run_release(tmp_path / "off", ref, fork, allow=("E15", "E16"))
    assert result.code == 1
    assert {d.key for d in result.differences} == E17_KEYS
    assert len(result.differences) == 18
    result = run_release(
        tmp_path / "on", ref, fork, allow=("E15", "E16", "E17")
    )
    assert result.code == 0, result.differences
    assert result.fired == Counter({"E17": 18})


def test_e17_excuses_a_kept_emission_row(tmp_path):
    """A ``CategoricalHMM`` case: the ``emissionprob_`` row 0.6.0 left all
    zeros is excused when it is the start's, as the ``transmat_`` row, and
    so are the predictions, symbols drawn by ``sample`` included."""
    ref, fork = kept_row_pair(cls="CategoricalHMM")
    _unreachable(ref, fork, "cat")
    start = be._e17_start("emissionprob_")
    fork["arrays"]["emissionprob_"] = np.random.RandomState(2).rand(NC, 4)
    fork["arrays"]["emissionprob_"][0] = start[0]
    ref["arrays"]["emissionprob_"] = fork["arrays"]["emissionprob_"].copy()
    ref["arrays"]["emissionprob_"][0] = 0.0
    fork["arrays"]["sample_X"] = np.array([[0], [3], [1], [2], [2]])
    allow = ("E15", "E16", "E17")
    result = run_release(tmp_path / "on", ref, fork, allow=allow)
    assert result.code == 0, result.differences
    assert result.fired == Counter({"E17": 19})
    fork["arrays"]["emissionprob_"][0] = start[1]
    result = run_release(tmp_path / "other-row", ref, fork, allow=allow)
    assert result.code == 1
    assert {d.key for d in result.differences} == {"emissionprob_"}


@pytest.mark.parametrize("named", [False, True], ids=["same-error", "E15"])
def test_e17_excuses_a_nan_row_of_a_fit_that_raised(tmp_path, named):
    ref, fork = kept_nan_pair(named)
    result = run_release(
        tmp_path / "off", ref, fork, allow=("E15", "E16", "E18")
    )
    assert result.code == 1
    assert [d.key for d in result.differences] == ["transmat_"]
    result = run_release(
        tmp_path / "on", ref, fork, allow=("E15", "E16", "E17", "E18")
    )
    assert result.code == 0, result.differences
    named_fired = {"E15": 1, "E18": 1} if named else {}
    assert result.fired == Counter({"E17": 1, **named_fired})


@pytest.mark.parametrize(
    "allow",
    [("E16", "E17", "E18"), ("E15", "E16", "E17")],
    ids=["without-E15", "without-E18"],
)
def test_e17_needs_the_fit_error_excused_for_a_nan_row(tmp_path, allow):
    """Without E15, or without E18 for its class, the fork's named error is
    reported, and the NaN row of that fit with it."""
    ref, fork = kept_nan_pair(named=True)
    result = run_release(tmp_path, ref, fork, allow=allow)
    assert result.code == 1
    assert {d.key for d in result.differences} == {"errors:fit", "transmat_"}


def test_e17_excuses_a_nan_row_after_e18_excused_the_fit_error(tmp_path):
    """A fit that raised the same message on both sides, 0.6.0's as
    ``ValueError`` and the fork's as ``NumericalError``: once E18 excuses
    the class, the fit counts as raised and E17 excuses the NaN row; without
    E18 both are reported."""
    ref, fork = kept_nan_pair()
    ref["errors"]["fit"] = ["ValueError", LOOP_END]
    fork["errors"]["fit"] = ["NumericalError", LOOP_END]
    allow = ("E15", "E16", "E17")
    result = run_release(tmp_path / "off", ref, fork, allow=allow)
    assert result.code == 1
    assert {d.key for d in result.differences} == {"errors:fit", "transmat_"}
    result = run_release(tmp_path / "on", ref, fork, allow=(*allow, "E18"))
    assert result.code == 0, result.differences
    assert result.fired == Counter({"E17": 1, "E18": 1})


# The bits of a quiet NaN, of the same NaN with its sign bit set, and of a
# NaN with another payload.
NAN_BITS = 0x7FF8000000000000
NEGATIVE_NAN_BITS = 0xFFF8000000000000
OTHER_NAN_BITS = 0x7FF8000000000001


def _set_bits(case, key, index, bits):
    """Write the float64 of ``bits`` at ``index`` of the array ``key``."""
    case["arrays"][key][index] = np.array([bits], np.uint64).view(np.float64)[
        0
    ]


def _nan_sign_pair(ref, fork):
    """Make entries of two arrays NaN on both sides, the fork's with the sign
    bit set; return the keys."""
    for key, index in (("means_", (1, 0)), ("monitor_history", (2,))):
        _set_bits(ref, key, index, NAN_BITS)
        _set_bits(fork, key, index, NEGATIVE_NAN_BITS)
    return {"means_", "monitor_history"}


@pytest.mark.parametrize("named", [False, True], ids=["same-error", "E15"])
def test_e17_excuses_a_nan_sign_in_a_case_of_its_nan_row(tmp_path, named):
    """Where E17 excused a NaN row, an entry that is NaN on both sides and
    differs only in the sign bit is excused too, in any array of the case;
    without E17 it is reported."""
    ref, fork = kept_nan_pair(named)
    keys = _nan_sign_pair(ref, fork)
    result = run_release(
        tmp_path / "off", ref, fork, allow=("E15", "E16", "E18")
    )
    assert result.code == 1
    assert {d.key for d in result.differences} == keys | {"transmat_"}
    result = run_release(
        tmp_path / "on", ref, fork, allow=("E15", "E16", "E17", "E18")
    )
    assert result.code == 0, result.differences
    assert result.fired["E17"] == 1 + len(keys)


@pytest.mark.parametrize("kept", ["nan", "start"])
def test_e17_takes_a_nan_sign_in_another_row_only_beside_a_nan_row(
    tmp_path, kept
):
    """A ``transmat_`` row NaN on both sides, the fork's with the sign bit
    set, is excused beside a kept row turned NaN, and reported beside a kept
    start row."""
    ref, fork = kept_nan_pair()
    if kept == "start":
        fork["arrays"]["transmat_"][0] = be._e17_start("transmat_")[0]
    for index in ((1, 0), (1, 2)):
        _set_bits(ref, "transmat_", index, NAN_BITS)
        _set_bits(fork, "transmat_", index, NEGATIVE_NAN_BITS)
    result = run_release(tmp_path, ref, fork, allow=("E15", "E16", "E17"))
    if kept == "nan":
        assert result.code == 0, result.differences
        assert result.fired == Counter({"E17": 1})
    else:
        assert result.code == 1
        assert {d.key for d in result.differences} == {"transmat_"}


def test_e17_excuses_a_nan_sign_beside_an_emission_nan_row(tmp_path):
    """A kept ``emissionprob_`` row turned NaN is a NaN row too: beside it,
    with ``transmat_`` keeping the start's row, a NaN that differs only in
    the sign bit is excused."""
    ref, fork = kept_nan_pair()
    _unreachable(ref, fork, "cat")
    fork["arrays"]["transmat_"][0] = be._e17_start("transmat_")[0]
    emissionprob = np.random.RandomState(2).rand(NC, 4)
    ref["arrays"]["emissionprob_"] = emissionprob
    fork["arrays"]["emissionprob_"] = emissionprob.copy()
    ref["arrays"]["emissionprob_"][0] = 0.0
    fork["arrays"]["emissionprob_"][0] = np.nan
    keys = _nan_sign_pair(ref, fork)
    result = run_release(tmp_path, ref, fork, allow=("E15", "E16", "E17"))
    assert result.code == 0, result.differences
    assert result.fired == Counter({"E17": 2 + len(keys)})


@pytest.mark.parametrize("emission", ["sign-only", "kept-start-row"])
def test_e17_takes_a_nan_sign_in_emissionprob_beside_a_transmat_nan_row(
    tmp_path, emission
):
    """Beside a ``transmat_`` row turned NaN, an ``emissionprob_`` row NaN on
    both sides, the fork's with the sign bit set, is excused, whether or not
    another of its rows is a kept start row; without the NaN row it is
    reported."""
    ref, fork = kept_nan_pair()
    _unreachable(ref, fork, "cat")
    emissionprob = np.random.RandomState(2).rand(NC, 4)
    ref["arrays"]["emissionprob_"] = emissionprob
    fork["arrays"]["emissionprob_"] = emissionprob.copy()
    if emission == "kept-start-row":
        ref["arrays"]["emissionprob_"][0] = 0.0
        start = be._e17_start("emissionprob_")
        fork["arrays"]["emissionprob_"][0] = start[0]
    for index in ((2, 1), (2, 3)):
        _set_bits(ref, "emissionprob_", index, NAN_BITS)
        _set_bits(fork, "emissionprob_", index, NEGATIVE_NAN_BITS)
    allow = ("E15", "E16", "E17")
    result = run_release(tmp_path / "nan-row", ref, fork, allow=allow)
    assert result.code == 0, result.differences
    assert result.fired == Counter({"E17": 2})
    fork["arrays"]["transmat_"][0] = be._e17_start("transmat_")[0]
    result = run_release(tmp_path / "start-row", ref, fork, allow=allow)
    assert result.code == 1
    assert {d.key for d in result.differences} == {"emissionprob_"}


@pytest.mark.parametrize(
    "change",
    [
        "nan-and-finite",
        "finite-sign",
        "other-payload",
        "same-sign-other-payload",
        "one-ulp",
    ],
)
def test_e17_reports_more_than_a_nan_sign(tmp_path, change):
    """In a case of E17's NaN row, an entry NaN on one side and finite on
    the other, a finite entry of the other sign, NaN on both with another
    payload, or any other change, is reported; the NaN row is still
    excused."""
    ref, fork = kept_nan_pair()
    _nan_sign_pair(ref, fork)
    if change == "nan-and-finite":
        fork["arrays"]["means_"][1, 0] = 0.5
    elif change == "finite-sign":
        ref["arrays"]["means_"][1, 0] = 0.5
        fork["arrays"]["means_"][1, 0] = -0.5
    elif change == "other-payload":
        _set_bits(fork, "means_", (1, 0), OTHER_NAN_BITS | NEGATIVE_NAN_BITS)
    elif change == "same-sign-other-payload":
        _set_bits(fork, "means_", (1, 0), OTHER_NAN_BITS)
    else:
        _one_ulp(fork, "means_", (0, 0))
    result = run_release(tmp_path, ref, fork, allow=("E15", "E16", "E17"))
    assert result.code == 1
    assert {d.key for d in result.differences} == {"means_"}
    assert result.fired["E17"] == 2


@pytest.mark.parametrize(
    "case",
    ["fit-returned", "kept-start-row", "not-unreachable", "no-row-moved"],
)
def test_e17_reports_a_nan_sign_outside_its_nan_row(tmp_path, case):
    """A NaN that differs only in the sign bit is reported where E17's NaN
    row did not apply: a fit that returned, a fit that raised whose kept
    row is the start's, a case E17 does not cover, and a case whose rows are
    equal."""
    if case == "fit-returned":
        ref, fork = kept_row_pair()
    elif case == "kept-start-row":
        ref, fork = kept_nan_pair()
        start = be._e17_start("transmat_")
        fork["arrays"]["transmat_"][0] = start[0]
    elif case == "not-unreachable":
        ref, fork = kept_nan_pair()
        for side in (ref, fork):
            side["meta"]["start"] = "fixed"
    else:
        ref, fork = kept_nan_pair()
        ref["arrays"]["transmat_"] = fork["arrays"]["transmat_"].copy()
    keys = _nan_sign_pair(ref, fork)
    result = run_release(tmp_path, ref, fork, allow=("E15", "E16", "E17"))
    assert result.code == 1
    reported = {d.key for d in result.differences}
    assert keys <= reported
    assert reported - keys <= {"transmat_"}


def _break_e17(ref, fork, change):
    """Move the pair outside E17's shape; return the key reported."""
    transmat = fork["arrays"]["transmat_"]
    if change == "one-ulp-kept-row":
        transmat[0, 1] = np.nextafter(transmat[0, 1], np.inf)
        return "transmat_"
    if change == "one-ulp-other-row":
        transmat[1, 0] = np.nextafter(transmat[1, 0], np.inf)
        return "transmat_"
    if change == "reference-row-not-zero":
        ref["arrays"]["transmat_"][0, 2] = 5e-324
        return "transmat_"
    if change == "reference-row-negative-zero":
        ref["arrays"]["transmat_"][0, 1] = -0.0
        return "transmat_"
    if change == "fork-row-uniform":
        transmat[0] = 1 / 3
        return "transmat_"
    if change == "fork-row-nan-without-fit-error":
        transmat[0] = np.nan
        return "transmat_"
    if change == "reference-error-text":
        ref["errors"]["score"] = [
            "ValueError",
            "transmat_ rows must sum to 1 (got row sums of [1. 0. 1.])",
        ]
        return "errors:score"
    if change == "fork-prediction-error":
        # The score is still recorded: the error alone is outside the shape.
        fork["errors"]["score"] = ["ValueError", "score refused"]
        return "errors:score"
    if change == "fork-score-nan":
        fork["arrays"]["score"] = np.asarray(np.nan)
        return "score"
    if change == "fork-state-out-of-range":
        fork["arrays"]["decode_viterbi_states"][0] = NC
        return "decode_viterbi_states"
    if change == "fork-key-missing":
        del fork["arrays"]["decode_map_states"]
        return "errors:decode_map"
    if change == "start-fixed":
        for side in (ref, fork):
            side["meta"]["start"] = "fixed"
        return "transmat_"
    if change == "data-lr-gauss3":
        for side in (ref, fork):
            side["meta"]["data"] = "lr-gauss3"
        return "transmat_"
    if change == "kind-underflow":
        for side in (ref, fork):
            side["meta"].update(kind="underflow", step="fit", expect="error")
        return "transmat_"
    # one-ulp-means
    _one_ulp(fork, "means_", (1, 0))
    return "means_"


@pytest.mark.parametrize(
    "change",
    [
        "one-ulp-kept-row",
        "one-ulp-other-row",
        "reference-row-not-zero",
        "reference-row-negative-zero",
        "fork-row-uniform",
        "fork-row-nan-without-fit-error",
        "reference-error-text",
        "fork-prediction-error",
        "fork-score-nan",
        "fork-state-out-of-range",
        "fork-key-missing",
        "start-fixed",
        "data-lr-gauss3",
        "kind-underflow",
        "one-ulp-means",
    ],
)
def test_e17_fails_outside_its_shape(tmp_path, change):
    """Outside E17's shape the difference is reported; the same pair before
    the change is excused, so the rule is in force."""
    ref, fork = kept_row_pair()
    allow = ("E15", "E16", "E17")
    assert run_release(tmp_path / "intact", ref, fork, allow=allow).code == 0
    key = _break_e17(ref, fork, change)
    result = run_release(tmp_path / "changed", ref, fork, allow=allow)
    assert result.code == 1
    keys = {d.key for d in result.differences}
    assert key in keys
    if key == "means_":
        # The rows and the predictions are still excused; the array is not.
        assert keys == {"means_"}
        assert result.fired == Counter({"E17": 18})
    elif key == "transmat_":
        # Without the kept row, no prediction is excused either.
        assert keys == E17_KEYS
        assert not result.fired["E17"]


def test_e17_is_refused_against_hmmlearn(tmp_path):
    """E17 is a difference from this package's 0.6.0: against hmmlearn
    0.3.3 ``--allow E17`` is refused (exit 2, no case compared)."""
    ref, fork = kept_row_pair()
    result = run(
        tmp_path,
        [ref],
        [fork],
        allow=("E17",),
        fork_env=_release_environment(FORK_BUILD),
    )
    assert result.code == 2
    assert result.n_cases == 0
    reason = (
        f"E17 is a difference from {RELEASE}; the reference is "
        f"{HMMLEARN}: allow only the exceptions named against it"
    )
    assert result.refused == [reason]


def test_e17_is_refused_against_a_build(tmp_path):
    """A reference that is not the release, a build after it, refuses E17:
    the exception holds against that release only."""
    ref, fork = kept_row_pair()
    result = run(
        tmp_path,
        [ref],
        [fork],
        allow=("E17",),
        ref_env=_release_environment("0.6.0.post1"),
        fork_env=_release_environment(FORK_BUILD),
    )
    assert result.code == 2
    assert result.n_cases == 0


# E18: a numerical failure raises NumericalError --------------------------

# The messages of the errors whose class E18 excuses, as this package raises
# them.
CHOLESKY = "'covars' must be symmetric, positive-definite"
LOOP_END = (
    "weights_ was not finite (NaN or infinite) after the M-step of "
    "iteration 1; fit ended after that M-step."
)
LOOP_END_STREAK = (
    "means_ was not finite (NaN or infinite) after the M-step of "
    "iteration 1, and every M-step since left a value that is not finite; "
    "fit ended at iteration 3 with covars_ not finite."
)
LOOP_END_HINT = (
    "lambdas_ was not finite (NaN or infinite) after the M-step of "
    "iteration 2; fit ended after that M-step. lambdas_weight is 0."
)
ZERO_PROBABILITY_INDEX_2 = ZERO_PROBABILITY[1].replace("index 0", "index 2")
# An argument error with the same words: an assigned covariance refused.
COMPONENT_REFUSED = (
    "component 0 of 'full' covars must be symmetric, positive-definite"
)
E18_MESSAGES = {
    "cholesky": CHOLESKY,
    "loop-end": LOOP_END,
    "loop-end-streak": LOOP_END_STREAK,
    "loop-end-hint": LOOP_END_HINT,
    "zero-probability": ZERO_PROBABILITY[1],
    "zero-probability-index-2": ZERO_PROBABILITY_INDEX_2,
}


def numerical_error_pair(message=LOOP_END, step="fit"):
    """
    A fit case against 0.6.0 whose *step* raised *message* on both sides,
    0.6.0's as ``ValueError``, the fork's as ``NumericalError``; every array
    equal.
    """
    ref, fork = pair(cls="GMMHMM", cov="diag")
    ref["errors"] = {step: ["ValueError", message]}
    fork["errors"] = {step: ["NumericalError", message]}
    return ref, fork


def test_e18_is_named_against_the_previous_release():
    assert be.EXCEPTIONS["E18"].reference == RELEASE
    assert be.EXCEPTIONS["E18"].item == "hmm-craft issue 269"
    assert "E18" not in ALL_HMMLEARN


@pytest.mark.parametrize("step", ["fit", "score"])
@pytest.mark.parametrize(
    "message", E18_MESSAGES.values(), ids=E18_MESSAGES.keys()
)
def test_e18_excuses_the_class_of_a_numerical_error(tmp_path, message, step):
    ref, fork = numerical_error_pair(message, step)
    result = run_release(tmp_path / "off", ref, fork, allow=())
    assert result.code == 1
    assert [d.key for d in result.differences] == ["errors:" + step]
    result = run_release(tmp_path / "on", ref, fork, allow=("E18",))
    assert result.code == 0, result.differences
    assert result.fired == Counter({"E18": 1})


def _break_e18(ref, fork, change):
    """Move the pair outside E18's shape; return the key reported."""
    key = "errors:fit"
    messages = {
        # Another message on the fork's side only.
        "different-message": (LOOP_END, CHOLESKY),
        "trailing": (LOOP_END + "x", LOOP_END + "x"),
        "not-numerical": ("shape mismatch", "shape mismatch"),
        # An argument error: an assigned covariance refused.
        "argument-error": (
            "'tied' covars must be symmetric, positive-definite",
            "'tied' covars must be symmetric, positive-definite",
        ),
        "argument-error-component": (COMPONENT_REFUSED, COMPONENT_REFUSED),
        # Messages of the families E15 and E16 change.
        "e-step-variant": (NAMED_E_STEP, NAMED_E_STEP),
        "unindexed-zero": (ZERO_PROBABILITY_060[1], ZERO_PROBABILITY_060[1]),
    }
    if change in messages:
        ref["errors"]["fit"][1], fork["errors"]["fit"][1] = messages[change]
        return key
    classes = {
        "reverse": ("NumericalError", "ValueError"),
        "fork-other-class": ("ValueError", "FloatingPointError"),
        "reference-other-class": ("LinAlgError", "NumericalError"),
        "both-numerical": ("NumericalError", "NumericalError"),
    }
    if change in classes:
        ref["errors"]["fit"][0], fork["errors"]["fit"][0] = classes[change]
        return key
    if change == "fork-returns":
        del fork["errors"]["fit"]
        return key
    # one-ulp
    _one_ulp(fork, "means_", (1, 0))
    return "means_"


@pytest.mark.parametrize(
    "change",
    [
        "different-message",
        "trailing",
        "not-numerical",
        "argument-error",
        "argument-error-component",
        "e-step-variant",
        "unindexed-zero",
        "reverse",
        "fork-other-class",
        "reference-other-class",
        "fork-returns",
        "one-ulp",
    ],
)
def test_e18_fails_outside_its_shape(tmp_path, change):
    """Outside E18's shape the difference is reported; the same pair before
    the change is excused, so the rule is in force."""
    ref, fork = numerical_error_pair()
    allow = ("E15", "E16", "E17", "E18")
    assert run_release(tmp_path / "intact", ref, fork, allow=allow).code == 0
    key = _break_e18(ref, fork, change)
    result = run_release(tmp_path / "changed", ref, fork, allow=allow)
    assert result.code == 1
    keys = {d.key for d in result.differences}
    if key == "means_":
        # The error is still excused; the array is not.
        assert keys == {"means_"}
        assert result.fired == Counter({"E18": 1})
    else:
        assert keys == {key}
        assert not result.fired


def test_e18_leaves_an_equal_numerical_error_alone(tmp_path):
    """Both sides ``NumericalError`` with the same message: equal, nothing
    to excuse."""
    ref, fork = numerical_error_pair()
    _break_e18(ref, fork, "both-numerical")
    result = run_release(tmp_path, ref, fork, allow=("E18",))
    assert result.code == 0, result.differences
    assert not result.fired


def test_e18_is_refused_against_hmmlearn(tmp_path):
    """E18 is a difference from this package's 0.6.0: against hmmlearn
    0.3.3 ``--allow E18`` is refused (exit 2, no case compared)."""
    ref, fork = numerical_error_pair()
    result = run(
        tmp_path,
        [ref],
        [fork],
        allow=("E18",),
        fork_env=_release_environment(FORK_BUILD),
    )
    assert result.code == 2
    assert result.n_cases == 0
    reason = (
        f"E18 is a difference from {RELEASE}; the reference is "
        f"{HMMLEARN}: allow only the exceptions named against it"
    )
    assert result.refused == [reason]


# E19: fit sets stop_reason_ --------------------------------------------------

# float64's machine epsilon is 2**-52: the margin of a decrease is 2**-26.
MARGIN = 2.0**-26


def stop_reason_pair(
    history=(-3.0, -2.0, -1.995), count=3, reason="tol", **params
):
    """
    A fit case of this package's 0.6.0, which has ``state_occupancy_``, and
    the fork's equal fit with ``stop_reason_`` set to ``reason``; the
    history, ``monitor_iter`` and ``params`` (``n_iter``, ``tol``) are those
    of both sides.
    """
    ref = fit_case("c")
    ref["arrays"]["monitor_history"] = np.array(history, dtype=float)
    ref["arrays"]["monitor_iter"] = np.asarray(count)
    ref["params"].update(params)
    ref["arrays"]["state_occupancy_"] = MASS.copy()
    fork = with_additions(copy.deepcopy(ref), reason, regularized=False)
    return ref, fork


def test_e19_is_named_against_the_previous_release():
    assert be.EXCEPTIONS["E19"].reference == RELEASE
    assert be.EXCEPTIONS["E19"].item == "hmm-craft issue 267"
    assert "E19" not in ALL_HMMLEARN


@pytest.mark.parametrize(
    "history, count, n_iter, tol, reason",
    [
        pytest.param([-3.0, -2.0, -1.995], 3, 10, 0.01, "tol", id="tol"),
        pytest.param([-3.0, -2.0, -2.5], 3, 10, 0.01, "decrease", id="fall"),
        pytest.param([0.0, -MARGIN], 3, 10, 0.01, "tol", id="margin"),
        pytest.param(
            [0.0, np.nextafter(-MARGIN, -np.inf)],
            3,
            10,
            0.01,
            "decrease",
            id="beyond-margin",
        ),
        pytest.param([0.0, -MARGIN / 2], 3, 10, 0.01, "tol", id="in-margin"),
        pytest.param([-3.0, -2.0, -1.0], 10, 10, 0.01, "n_iter", id="cap"),
        pytest.param([], 0, 0, 0.01, "n_iter", id="n_iter-0"),
        pytest.param([-3.0], 1, 1, 0.01, "n_iter", id="n_iter-1"),
        pytest.param(
            [-3.0, -2.0, -1.995], 10, 10, 0.01, "tol", id="cap-and-tol"
        ),
        pytest.param(
            [0.0, -1.0], 5, 5, -np.inf, "n_iter", id="negative-infinite-tol"
        ),
        pytest.param([0.0, -1.0], 3, 10, -0.5, "decrease", id="negative-tol"),
        pytest.param(
            [np.nan, np.nan], 10, 10, 0.01, "n_iter", id="nan-at-the-cap"
        ),
        pytest.param(
            [-np.inf, -np.inf], 10, 10, 0.01, "n_iter", id="inf-at-the-cap"
        ),
    ],
)
def test_e19_excuses_the_reason_fit_gives(
    tmp_path, history, count, n_iter, tol, reason
):
    """
    ``stop_reason_``, only in the fork, is one difference without E19; with
    it the value recomputed from the history, the count and the parameters
    ``n_iter`` and ``tol`` is excused, the margin of a decrease the square
    root of float64's machine epsilon.
    """
    ref, fork = stop_reason_pair(
        history, count, reason, n_iter=n_iter, tol=tol
    )
    result = run_release(tmp_path / "off", ref, fork, allow=())
    assert result.code == 1
    assert [(d.key, d.text) for d in result.differences] == [
        ("stop_reason_", "only in the fork")
    ]
    result = run_release(tmp_path / "on", ref, fork, allow=("E19",))
    assert result.code == 0, result.differences
    assert result.fired == Counter({"E19": 1})


def _break_e19(ref, fork, change):
    """Move the pair outside E19's shape."""
    arrays = fork["arrays"]
    if change == "wrong-reason":
        arrays["stop_reason_"] = np.asarray("n_iter")
    elif change == "monitor":
        arrays["stop_reason_"] = np.asarray("monitor")
    elif change == "unknown":
        arrays["stop_reason_"] = np.asarray("converged")
    elif change == "missing":
        del arrays["stop_reason_"]
    elif change == "short-of-the-cap":
        for side in (ref, fork):
            side["arrays"]["monitor_history"] = np.array([-3.0, -2.0, -1.0])
        arrays["stop_reason_"] = np.asarray("n_iter")
    elif change == "float":
        arrays["stop_reason_"] = np.asarray(1.0)
    elif change == "one-d":
        arrays["stop_reason_"] = np.asarray(["tol"])
    elif change == "no-tol":
        for side in (ref, fork):
            del side["params"]["tol"]
    elif change == "no-history":
        for side in (ref, fork):
            del side["arrays"]["monitor_history"]
    elif change == "raised":
        for side in (ref, fork):
            side["errors"] = {"fit": ["ValueError", "boom"]}
            side["params"] = None


@pytest.mark.parametrize(
    "change, text",
    [
        ("wrong-reason", "'n_iter', expected 'tol'"),
        ("monitor", "names a monitor of its own; no case assigns one"),
        ("unknown", "'converged', expected 'tol'"),
        ("missing", "missing in the fork"),
        (
            "short-of-the-cap",
            "'n_iter', but 3 of 10 iterations ran without the tolerance met",
        ),
        ("float", "not a 0-d string: float64 ()"),
        ("one-d", "not a 0-d string: <U3 (1,)"),
        ("no-tol", "cannot be recomputed: tol missing"),
        ("no-history", "cannot be recomputed: monitor_history missing"),
        ("raised", "set by a fit that raised"),
    ],
)
def test_e19_fails_outside_its_shape(tmp_path, change, text):
    """
    A reason other than the recomputed one, ``"monitor"`` (no case assigns
    a monitor), a value that is not a 0-d string, a returned fit without
    the key or without what recomputes it, and the key after a fit that
    raised are each reported under ``stop_reason_``; the same pair before
    the change is excused, so the rule is in force.
    """
    ref, fork = stop_reason_pair()
    allow = ("E15", "E16", "E17", "E18", "E19")
    assert run_release(tmp_path / "intact", ref, fork, allow=allow).code == 0
    _break_e19(ref, fork, change)
    result = run_release(tmp_path / "changed", ref, fork, allow=allow)
    assert result.code == 1
    assert [(d.key, d.text) for d in result.differences] == [
        ("stop_reason_", text)
    ]
    assert not result.fired


def test_e19_leaves_a_fit_that_raised_without_the_key_alone(tmp_path):
    """A fit that raised on both sides with the same error, no
    ``stop_reason_``: equal, nothing fires."""
    ref, fork = stop_reason_pair()
    del fork["arrays"]["stop_reason_"]
    for side in (ref, fork):
        side["errors"] = {"fit": ["ValueError", "boom"]}
        side["params"] = None
    result = run_release(tmp_path, ref, fork, allow=("E19",))
    assert result.code == 0, result.differences
    assert not result.fired


@pytest.mark.parametrize(
    "kind, step, fired",
    [
        ("underflow", "fit", 1),
        ("underflow", "predict", 0),
    ],
    ids=["underflow-fit", "underflow-predict"],
)
def test_e19_applies_to_a_fit_case_and_an_underflow_fit(
    tmp_path, kind, step, fired
):
    """E19 checks the reason of an underflow case's fit as of a fit case;
    in an underflow case that predicts the key is reported as it is."""
    ref, fork = stop_reason_pair()
    for side in (ref, fork):
        side["meta"].update(kind=kind, step=step)
    result = run_release(tmp_path, ref, fork, allow=("E19",))
    assert result.fired == Counter({"E19": fired} if fired else {})
    keys = [d.key for d in result.differences]
    assert keys == ([] if fired else ["stop_reason_"])


def test_e19_fires_nothing_in_a_pickled_model(tmp_path):
    """A pickled model's case holds only the predictions: no
    ``stop_reason_``, and E19 fires for its fit alone."""
    ref, fork = stop_reason_pair()
    pickled_ref, pickled_fork = _pickled(ref), _pickled(fork)
    result = run(
        tmp_path / "pickled",
        [ref, pickled_ref],
        [fork, pickled_fork],
        allow=("E19",),
        ref_env=_release_environment("0.6.0"),
        fork_env=_release_environment(FORK_BUILD),
    )
    assert result.code == 0, result.differences
    assert result.fired == Counter({"E19": 1})
    assert result.examples["E19"] == ["c"]


def test_e19_is_refused_against_hmmlearn(tmp_path):
    """E19 is a difference from this package's 0.6.0: against hmmlearn
    0.3.3 ``--allow E19`` is refused (exit 2, no case compared)."""
    ref, fork = stop_reason_pair()
    result = run(
        tmp_path,
        [ref],
        [fork],
        allow=("E19",),
        fork_env=_release_environment(FORK_BUILD),
    )
    assert result.code == 2
    assert result.n_cases == 0
    reason = (
        f"E19 is a difference from {RELEASE}; the reference is "
        f"{HMMLEARN}: allow only the exceptions named against it"
    )
    assert result.refused == [reason]


# E20: fit sets n_covars_regularized_ -----------------------------------------

RELEASE_ALLOW = ("E15", "E16", "E17", "E18", "E19", "E20")


def regularized_pair(cls="GaussianHMM", cov="full", count=0):
    """
    A fit case of this package's 0.6.0 and the fork's equal fit with its
    additions, ``n_covars_regularized_`` set to ``count``; for ``full`` and
    ``tied`` both sides' recounts give ``count``.
    """
    ref = fit_case("c", cls=cls, cov=cov)
    ref["arrays"]["state_occupancy_"] = MASS.copy()
    if cov in ("full", "tied"):
        ref["arrays"][be.UNFACTORED_KEY] = np.asarray(count, dtype=np.int64)
    fork = with_additions(copy.deepcopy(ref))
    fork["arrays"]["n_covars_regularized_"] = np.asarray(count, dtype=np.int64)
    return ref, fork


def test_e20_is_named_against_the_previous_release():
    assert be.EXCEPTIONS["E20"].reference == RELEASE
    assert be.EXCEPTIONS["E20"].item == "hmm-craft issue 271"
    assert "E20" not in ALL_HMMLEARN


@pytest.mark.parametrize(
    "cls, cov, count",
    [
        ("GaussianHMM", "spherical", 0),
        ("GaussianHMM", "diag", 0),
        ("GaussianHMM", "full", 0),
        ("GaussianHMM", "full", 7),
        ("GaussianHMM", "tied", 2),
        ("GMMHMM", "diag", 0),
        ("GMMHMM", "full", 12),
        ("GMMHMM", "tied", 0),
    ],
)
def test_e20_excuses_the_count_the_recount_gives(tmp_path, cls, cov, count):
    """
    ``n_covars_regularized_``, only in the fork, is one difference without
    E20; with it, a count equal to both sides' recount (0 for a spherical
    or diagonal model) is excused.
    """
    ref, fork = regularized_pair(cls, cov, count)
    result = run_release(tmp_path / "off", ref, fork, allow=("E19",))
    assert result.code == 1
    assert [(d.key, d.text) for d in result.differences] == [
        ("n_covars_regularized_", "only in the fork")
    ]
    result = run_release(tmp_path / "on", ref, fork, allow=RELEASE_ALLOW)
    assert result.code == 0, result.differences
    assert result.fired == Counter({"E19": 1, "E20": 1})


def _break_e20(ref, fork, change):
    """Move the pair outside E20's shape."""
    arrays = fork["arrays"]
    if change == "wrong-count":
        arrays["n_covars_regularized_"] = np.asarray(3)
    elif change == "off-by-one":
        arrays["n_covars_regularized_"] = np.asarray(5)
    elif change == "float":
        arrays["n_covars_regularized_"] = np.asarray(4.0)
    elif change == "bool":
        arrays["n_covars_regularized_"] = np.asarray(True)
    elif change == "one-d":
        arrays["n_covars_regularized_"] = np.asarray([4])
    elif change == "negative":
        arrays["n_covars_regularized_"] = np.asarray(-1)
    elif change == "missing":
        del arrays["n_covars_regularized_"]
    elif change == "recount-missing":
        for side in (ref, fork):
            del side["arrays"][be.UNFACTORED_KEY]
    elif change == "no-covariance-type":
        for side in (ref, fork):
            del side["params"]["covariance_type"]
    elif change == "poisson":
        for side in (ref, fork):
            side["meta"]["cls"] = "PoissonHMM"
    elif change == "raised":
        for side in (ref, fork):
            side["errors"] = {"fit": ["ValueError", "boom"]}
            side["params"] = None
        del arrays["stop_reason_"]


@pytest.mark.parametrize(
    "change, text",
    [
        ("wrong-count", "3, the fork's recount gives 4"),
        ("off-by-one", "5, the fork's recount gives 4"),
        ("float", "not a 0-d integer: float64 ()"),
        ("bool", "not a 0-d integer: bool ()"),
        ("one-d", "not a 0-d integer: int64 (1,)"),
        ("negative", "-1, a negative count"),
        ("missing", "missing in the fork"),
        ("recount-missing", "no recount recorded to check"),
        ("no-covariance-type", "cannot be checked: covariance_type None"),
        ("poisson", "set on a PoissonHMM, which does not record it"),
        ("raised", "set by a fit that raised"),
    ],
)
def test_e20_fails_outside_its_shape(tmp_path, change, text):
    """
    A count other than the recount, one off, a value that is not a
    non-negative 0-d integer (a bool included), a returned fit without the
    key or without the recount that checks it, the key on a class that
    does not record it or after a fit that raised are each reported under
    ``n_covars_regularized_``; the same pair before the change is excused,
    so the rule is in force.
    """
    ref, fork = regularized_pair(count=4)
    intact = run_release(tmp_path / "intact", ref, fork, allow=RELEASE_ALLOW)
    assert intact.code == 0, intact.differences
    _break_e20(ref, fork, change)
    result = run_release(tmp_path / "changed", ref, fork, allow=RELEASE_ALLOW)
    assert result.code == 1
    assert [(d.key, d.text) for d in result.differences] == [
        ("n_covars_regularized_", text)
    ]
    assert not result.fired["E20"]


@pytest.mark.parametrize("cov", ["spherical", "diag"])
def test_e20_wants_zero_for_a_model_that_factors_nothing(tmp_path, cov):
    """A spherical or diagonal model factors no covariance: a count other
    than 0 is reported, after the same pair with 0 is excused."""
    ref, fork = regularized_pair(cov=cov)
    intact = run_release(tmp_path / "intact", ref, fork, allow=RELEASE_ALLOW)
    assert intact.code == 0, intact.differences
    fork["arrays"]["n_covars_regularized_"] = np.asarray(1, dtype=np.int64)
    result = run_release(tmp_path / "changed", ref, fork, allow=RELEASE_ALLOW)
    assert [(d.key, d.text) for d in result.differences] == [
        ("n_covars_regularized_", f"1 for a {cov} model, expected 0")
    ]


def test_e20_compares_the_count_with_the_references_recount(tmp_path):
    """The two recounts are compared as any recorded array, and the count
    must equal the reference's recount too."""
    ref, fork = regularized_pair(count=4)
    ref["arrays"][be.UNFACTORED_KEY] = np.asarray(5, dtype=np.int64)
    result = run_release(tmp_path, ref, fork, allow=RELEASE_ALLOW)
    assert result.code == 1
    texts = {d.key: d.text for d in result.differences}
    assert set(texts) == {be.UNFACTORED_KEY, "n_covars_regularized_"}
    assert texts["n_covars_regularized_"] == (
        "4, the reference's recount gives 5"
    )


# class, covariance type, parameters, covariance matrices
UNDERFLOW_MATRICES = [
    ("GaussianHMM", "full", {"n_components": NC}, NC),
    ("GaussianHMM", "tied", {"n_components": NC}, 1),
    ("GMMHMM", "full", {"n_components": NC, "n_mix": 2}, NC * 2),
    ("GMMHMM", "tied", {"n_components": NC, "n_mix": 2}, NC),
]


@pytest.mark.parametrize(
    "cls, cov, params, matrices",
    UNDERFLOW_MATRICES,
    ids=[f"{c}-{t}" for c, t, _, _ in UNDERFLOW_MATRICES],
)
def test_e20_bounds_the_count_of_an_underflow_fit(
    tmp_path, cls, cov, params, matrices
):
    """
    The fit of an underflow case runs no recording subclass: its count is
    excused from 0 to one per covariance matrix and iteration (3 here),
    and reported above that bound or below 0.
    """
    ref, fork = regularized_pair(cls, cov)
    bound = 3 * matrices
    for side in (ref, fork):
        side["meta"].update(kind="underflow", step="fit", expect="fallback")
        side["params"].update(params)
        del side["arrays"][be.UNFACTORED_KEY]
    for count in (0, bound):
        fork["arrays"]["n_covars_regularized_"] = np.asarray(count)
        result = run_release(tmp_path / f"{count}", ref, fork, RELEASE_ALLOW)
        assert result.code == 0, result.differences
        assert result.fired["E20"] == 1
    for count, text in (
        (
            bound + 1,
            (
                f"{bound + 1} above {bound}, {matrices} covariance matrices "
                "in each of 3 iterations"
            ),
        ),
        (-1, "-1, a negative count"),
    ):
        fork["arrays"]["n_covars_regularized_"] = np.asarray(count)
        result = run_release(tmp_path / f"{count}", ref, fork, RELEASE_ALLOW)
        assert [(d.key, d.text) for d in result.differences] == [
            ("n_covars_regularized_", text)
        ]


def test_e20_leaves_an_underflow_prediction_alone(tmp_path):
    """In an underflow case that predicts, E20 does not apply: the key is
    reported as it is."""
    ref, fork = regularized_pair()
    for side in (ref, fork):
        side["meta"].update(
            kind="underflow", step="predict", expect="fallback"
        )
    result = run_release(tmp_path, ref, fork, allow=RELEASE_ALLOW)
    assert not result.fired["E20"]
    assert "n_covars_regularized_" in {d.key for d in result.differences}


def test_e20_fires_nothing_in_a_pickled_model(tmp_path):
    """A pickled model's case holds only the predictions: E20 fires for
    its fit alone."""
    ref, fork = regularized_pair(count=4)
    pickled_ref, pickled_fork = _pickled(ref), _pickled(fork)
    result = run(
        tmp_path,
        [ref, pickled_ref],
        [fork, pickled_fork],
        allow=RELEASE_ALLOW,
        ref_env=_release_environment("0.6.0"),
        fork_env=_release_environment(FORK_BUILD),
    )
    assert result.code == 0, result.differences
    assert result.fired["E20"] == 1
    assert result.examples["E20"] == ["c"]


def test_e20_is_refused_against_hmmlearn(tmp_path):
    """E20 is a difference from this package's 0.6.0: against hmmlearn
    0.3.3 ``--allow E20`` is refused (exit 2, no case compared)."""
    ref, fork = regularized_pair()
    result = run(
        tmp_path,
        [ref],
        [fork],
        allow=("E20",),
        fork_env=_release_environment(FORK_BUILD),
    )
    assert result.code == 2
    assert result.n_cases == 0


@pytest.mark.parametrize("params", ["stmc", "stc"], ids=["plain", "e4"])
@pytest.mark.parametrize("count", [4, 5], ids=["equal", "differs"])
def test_e6_checks_the_count_against_hmmlearn(tmp_path, params, count):
    """
    Against hmmlearn 0.3.3, E6 checks ``n_covars_regularized_`` as E20
    does. Where E4 lets the fit differ (``"c"`` without ``"m"``), the
    reference's recount is not read: a count equal to the fork's own
    recount is excused, whatever 0.3.3's gives; otherwise it must equal
    both.
    """
    ref, fork = regularized_pair(count=4)
    ref["meta"]["params"] = fork["meta"]["params"] = params
    ref["meta"]["stat_defined"] = fork["meta"]["stat_defined"] = "m" in params
    if params == "stc":
        fork["arrays"]["means_"] = fork["arrays"]["means_"] + 1
    ref["arrays"][be.UNFACTORED_KEY] = np.asarray(count, dtype=np.int64)
    del ref["arrays"]["state_occupancy_"]
    result = run(tmp_path, [ref], [fork], allow=("E4", "E6"))
    if params == "stc" or count == 4:
        assert result.code == 0, result.differences
        assert result.fired["E4"] == (params == "stc")
    else:
        texts = {d.key: d.text for d in result.differences}
        assert set(texts) == {be.UNFACTORED_KEY, "n_covars_regularized_"}
        assert texts["n_covars_regularized_"] == (
            "4, the reference's recount gives 5"
        )


def test_unfactored_covars_counts_the_matrices_cholesky_refuses():
    """
    The recount counts the matrices whose plain Cholesky factorization
    raises ``LinAlgError`` in the attribute named, in every shape the two
    classes store (a tied ``GaussianHMM``'s one matrix, a full
    ``GMMHMM``'s one per state and component); a NaN matrix, which scipy
    refuses with ``ValueError``, is not counted.
    """
    eye, zeros = np.eye(2), np.zeros((2, 2))
    nan = np.full((2, 2), np.nan)
    gaussian = types.SimpleNamespace(_covars_=np.stack([eye, zeros, nan]))
    tied = types.SimpleNamespace(_covars_=zeros)
    mixture = types.SimpleNamespace(
        covars_=np.stack([np.stack([eye, zeros]), np.stack([zeros, zeros])])
    )
    assert be._unfactored_covars(gaussian, "_covars_") == 1
    assert be._unfactored_covars(tied, "_covars_") == 1
    assert be._unfactored_covars(mixture, "covars_") == 3


@pytest.mark.parametrize("cov", ["full", "tied"])
def test_the_recording_subclass_recounts_what_fit_counts(cov):
    """
    With the package installed, the recording subclass's recount of a fit
    whose covariances of zeros are factored with ``1e-7`` added equals the
    count ``fit`` sets, which the rule accepts. Skipped without the
    package, or with a build that sets no ``n_covars_regularized_``.
    """
    hmm = pytest.importorskip("hmmcraft.hmm")
    recorder = be._recording_class(hmm.GaussianHMM, "post")
    model = recorder(
        2, cov, n_iter=3, tol=-np.inf, init_params="", params="st"
    )
    model.startprob_ = [0.5, 0.5]
    model.transmat_ = [[0.9, 0.1], [0.1, 0.9]]
    model.means_ = [[0.0], [1.5]]
    model.covars_ = [[[1.0]], [[1.0]]] if cov == "full" else [[1.0]]
    model._covars_ = np.zeros_like(model._covars_)
    X = np.random.RandomState(0).standard_normal((40, 1))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.fit(X)
    if "n_covars_regularized_" not in vars(model):
        pytest.skip("this build of the package sets no n_covars_regularized_")
    matrices = 2 if cov == "full" else 1
    assert model._rec_unfactored == matrices * 3
    arrays = be._model_arrays(model)
    value = arrays["n_covars_regularized_"]
    assert value.dtype.kind == "i"
    assert value.item() == model._rec_unfactored
    arrays[be.UNFACTORED_KEY] = np.asarray(model._rec_unfactored)
    fork = {
        "meta": {"name": "c", "kind": "fit", "cls": "GaussianHMM"},
        "arrays": arrays,
        "errors": {},
        "params": be._params_json(model),
    }
    case = be._Case("c", fork, fork, (), be.Result())
    assert be._regularized_problem(case, value) is None


# E8: a PoissonHMM fit with a prior ---------------------------------------

E8_MOVED = (
    "lambdas_",
    "startprob_",
    "transmat_",
    "monitor_history",
    "score",
    "aic",
    "bic",
    "decode_viterbi_logprob",
    "decode_viterbi_states",
    "decode_map_logprob",
    "decode_map_states",
    "predict_proba",
    "sample_X",
    "sample_states",
    "m01_post_sum_last",
    "m01_stat_last",
)


def poisson_case(prior=2.0, weight=2.0):
    """
    A fitted ``PoissonHMM`` case with the keys ``dump`` writes for one, and
    ``lambdas_prior`` and ``lambdas_weight`` in its parameters.
    """
    case = fit_case("p", cls="PoissonHMM")
    arrays = case["arrays"]
    arrays["lambdas_"] = arrays.pop("means_") + 1
    del arrays["_covars_"], arrays["covars_"]
    rs = np.random.RandomState(3)
    arrays.update(
        aic=np.asarray(rs.rand()),
        bic=np.asarray(rs.rand()),
        n_features=np.asarray(NF),
        monitor_iter=np.asarray(3),
        monitor_converged=np.asarray(True),
        random_state_key=rs.randint(0, 2**31, 4).astype(np.uint32),
        random_state_pos=np.asarray(4),
        global_random_key=rs.randint(0, 2**31, 4).astype(np.uint32),
        global_random_pos=np.asarray(5),
    )
    case["meta"]["cov"] = None
    case["params"] = {
        "n_iter": 10,
        "tol": 0.01,
        "lambdas_prior": prior,
        "lambdas_weight": weight,
    }
    return case


def poisson_prior_pair(prior=2.0, weight=2.0):
    """
    The reference fit and a fork fit of it whose every array the per-state
    rate update moves, all but the first log-likelihood, which comes before
    any M-step.
    """
    ref = poisson_case(prior, weight)
    fork = copy.deepcopy(ref)
    arrays = fork["arrays"]
    for key in E8_MOVED:
        value = arrays[key]
        if value.dtype.kind == "f":
            moved = np.nextafter(value, np.inf)
        else:
            moved = (value + 1) % NC
        if key == "monitor_history":
            moved[0] = value[0]
        arrays[key] = moved
    arrays["state_occupancy_"] = arrays["m01_post_sum_last"].copy()
    arrays["stop_reason_"] = np.asarray("tol")
    return ref, fork


def test_e8_excuses_a_poisson_fit_with_a_prior_only_when_allowed(tmp_path):
    ref, fork = poisson_prior_pair()
    result = run(tmp_path / "off", [ref], [fork], allow=ALL_BUT_E8)
    assert result.code == 1
    assert not result.fired["E8"]
    assert {d.key for d in result.differences} >= set(E8_MOVED)
    result = run(tmp_path / "on", [ref], [fork], allow=ALL_HMMLEARN)
    assert result.code == 0, result.differences
    assert result.fired["E8"] == len(E8_MOVED)
    assert result.examples["E8"] == ["p"]


def _break_e8(ref, fork, change):
    if change == "fork-raised":
        fork["errors"] = {"score": ["ValueError", "boom"]}
    elif change == "reference-raised":
        ref["errors"] = {"score": ["ValueError", "boom"]}
    elif change == "fork-nan":
        fork["arrays"]["lambdas_"][0, 0] = np.nan
    elif change == "first-log-likelihood":
        value = fork["arrays"]["monitor_history"]
        value[0] = np.nextafter(value[0], np.inf)
    elif change == "shape":
        fork["arrays"]["sample_X"] = fork["arrays"]["sample_X"][:-1]
    elif change == "monitor-iter":
        fork["arrays"]["monitor_iter"] = np.asarray(4)
    elif change == "random-state":
        fork["arrays"]["random_state_pos"] = np.asarray(5)
    elif change == "parameter":
        fork["params"]["lambdas_weight"] = 3.0


@pytest.mark.parametrize(
    "change, key",
    [
        pytest.param("fork-raised", "E8", id="fork-raised"),
        pytest.param("reference-raised", "E8", id="reference-raised"),
        pytest.param("fork-nan", "E8", id="fork-nan"),
        pytest.param("first-log-likelihood", "E8", id="first-log-likelihood"),
        pytest.param("shape", "E8", id="shape"),
        pytest.param("monitor-iter", "monitor_iter", id="monitor-iter"),
        pytest.param("random-state", "random_state_pos", id="random-state"),
        pytest.param("parameter", "params:lambdas_weight", id="parameter"),
    ],
)
def test_e8_fails_outside_its_shape(tmp_path, change, key):
    """
    E8 excuses nothing when a side raised, a fork array is not finite, the
    first log-likelihood or an array's shape differs; the number of
    iterations, the random state and the parameters are never excused.
    """
    ref, fork = poisson_prior_pair()
    _break_e8(ref, fork, change)
    result = run(tmp_path, [ref], [fork], allow=ALL_HMMLEARN)
    assert result.code == 1
    keys = {d.key for d in result.differences}
    if key == "E8":
        assert "E8" in keys
        assert not result.fired["E8"]
    else:
        assert keys == {key}
        assert result.fired["E8"] == len(E8_MOVED)


@pytest.mark.parametrize(
    "zero",
    [0.0, [0.0, 0.0, 0.0], None],
    ids=["scalar", "array", "none"],
)
def test_e8_does_not_apply_to_a_poisson_fit_without_a_prior(tmp_path, zero):
    """
    E8 excuses nothing in a ``PoissonHMM`` fit whose prior parameters are
    zero, as a scalar or an array, or ``None``.
    """
    ref, fork = poisson_prior_pair(prior=zero, weight=zero)
    result = run(tmp_path, [ref], [fork], allow=ALL_HMMLEARN)
    assert result.code == 1
    assert not result.fired["E8"]


def test_e8_does_not_apply_to_another_class(tmp_path):
    ref, fork = poisson_prior_pair()
    for side in (ref, fork):
        side["meta"]["cls"] = "GaussianHMM"
    result = run(tmp_path, [ref], [fork], allow=ALL_HMMLEARN)
    assert result.code == 1
    assert not result.fired["E8"]


def test_e8_does_not_apply_to_a_pickled_model(tmp_path):
    ref, fork = poisson_prior_pair()
    fork_fit = with_additions(copy.deepcopy(ref))
    fork["meta"] = dict(fork["meta"], name="pickled:p", kind="pickled")
    fork["arrays"] = {
        k: fork["arrays"][k] for k in ("score", "predict_proba", "lambdas_")
    }
    result = run(tmp_path, [ref], [fork_fit, fork], allow=ALL_HMMLEARN)
    assert result.code == 1
    assert {d.case for d in result.differences} == {"pickled:p"}
    assert not result.fired["E8"]


def test_e8_stays_silent_when_the_two_fits_are_equal(tmp_path):
    ref = poisson_case()
    fork = with_additions(copy.deepcopy(ref))
    result = run(tmp_path, [ref], [fork], allow=ALL_HMMLEARN)
    assert result.code == 0, result.differences
    assert not result.fired["E8"]


# E9: a GMMHMM start that draws from random_state ----------------------------

GLOBAL_KEYS = {"global_random_key", "global_random_pos"}


def _global_state(seed, draws):
    """The global generator's two recorded keys after ``draws`` normals."""
    rs = np.random.RandomState(seed)
    rs.standard_normal(draws)
    _, key, pos, _, _ = rs.get_state()
    return {"global_random_key": key, "global_random_pos": np.asarray(pos)}


def gmm_fit_pair():
    """
    A ``GMMHMM`` fit given ``random_state=0``: the reference drew from
    numpy's global generator, the fork left it as the dump seeded it.
    """
    ref = fit_case("g", cls="GMMHMM")
    ref["params"] = {
        "n_iter": 10,
        "tol": 0.01,
        "covariance_type": "diag",
        "random_state": 0,
    }
    ref["arrays"].update(
        random_state_key=np.arange(4, dtype=np.uint32),
        random_state_pos=np.asarray(4),
        **_global_state(be.GLOBAL_SEED, 8),
    )
    fork = with_additions(copy.deepcopy(ref))
    fork["arrays"].update(_global_state(be.GLOBAL_SEED, 0))
    return ref, fork


def gmm_underflow_fit_pair():
    """An underflow fit of a ``GMMHMM``, built as ``underflow_fit_pair``."""
    ref, fork = underflow_fit_pair()
    for side in (ref, fork):
        side["meta"]["cls"] = "GMMHMM"
    fork["params"] = {
        "n_iter": 10,
        "tol": 0.01,
        "covariance_type": "diag",
        "random_state": 0,
    }
    ref["arrays"].update(_global_state(be.GLOBAL_SEED, 8))
    fork["arrays"].update(_global_state(be.GLOBAL_SEED, 0))
    return ref, fork


def test_e9_excuses_the_global_generator_of_a_gmm_fit_only_when_allowed(
    tmp_path,
):
    ref, fork = gmm_fit_pair()
    result = run(tmp_path / "off", [ref], [fork], allow=ALL_BUT_E9)
    assert result.code == 1
    assert {d.key for d in result.differences} == GLOBAL_KEYS
    assert not result.fired["E9"]
    result = run(tmp_path / "on", [ref], [fork], allow=ALL_HMMLEARN)
    assert result.code == 0, result.differences
    assert result.fired["E9"] == 2
    assert result.examples["E9"] == ["g"]


def test_e7_leaves_the_global_generator_of_an_underflow_fit_compared(
    tmp_path,
):
    """
    E7 excuses every result of an underflow fit but the global generator's
    state; E9 excuses that state for a ``GMMHMM`` given ``random_state``.
    """
    ref, fork = gmm_underflow_fit_pair()
    result = run(tmp_path / "off", [ref], [fork], allow=("E7",))
    assert result.code == 1
    assert {d.key for d in result.differences} == GLOBAL_KEYS
    assert result.fired["E7"] == 1
    result = run(tmp_path / "on", [ref], [fork], allow=("E7", "E9"))
    assert result.code == 0, result.differences
    assert result.fired["E7"] == 1
    assert result.fired["E9"] == 2


def _break_e9(ref, fork, change):
    if change == "fork-moved":
        fork["arrays"].update(_global_state(be.GLOBAL_SEED + 1, 8))
    elif change == "another-class":
        for side in (ref, fork):
            side["meta"]["cls"] = "GaussianHMM"
    elif change == "random-state-none":
        for side in (ref, fork):
            side["params"]["random_state"] = None
    elif change == "fit-raised":
        fork["params"] = None
        fork["errors"] = {"fit": ["ValueError", "boom"]}
        # A fit that raised sets no reason and no count.
        del fork["arrays"]["stop_reason_"]
        del fork["arrays"]["n_covars_regularized_"]
    elif change == "one-ulp":
        value = fork["arrays"]["means_"]
        value[0, 0] = np.nextafter(value[0, 0], np.inf)
    elif change == "model-random-state":
        fork["arrays"]["random_state_pos"] = np.asarray(5)
    elif change == "one-key-moved":
        # Both sides keep the seeded position: only the key is compared.
        ref["arrays"]["global_random_pos"] = fork["arrays"][
            "global_random_pos"
        ]
        moved = _global_state(be.GLOBAL_SEED + 1, 8)["global_random_key"]
        fork["arrays"]["global_random_key"] = moved
    elif change == "fork-lacks-key":
        del fork["arrays"]["global_random_pos"]


@pytest.mark.parametrize(
    "change, keys, fired",
    [
        pytest.param("fork-moved", {"E9", *GLOBAL_KEYS}, 0, id="fork-moved"),
        pytest.param("another-class", GLOBAL_KEYS, 0, id="another-class"),
        pytest.param(
            "random-state-none", GLOBAL_KEYS, 0, id="random-state-none"
        ),
        pytest.param(
            "fit-raised",
            {"errors:fit", "params", "state_occupancy_", *GLOBAL_KEYS},
            0,
            id="fit-raised",
        ),
        pytest.param("one-ulp", {"means_"}, 2, id="one-ulp"),
        pytest.param(
            "model-random-state",
            {"random_state_pos"},
            2,
            id="model-random-state",
        ),
        pytest.param(
            "one-key-moved",
            {"E9", "global_random_key"},
            0,
            id="one-key-moved",
        ),
        pytest.param(
            "fork-lacks-key",
            {"E9", "global_random_pos"},
            1,
            id="fork-lacks-key",
        ),
    ],
)
def test_e9_fails_outside_its_shape(tmp_path, change, keys, fired):
    """
    E9 excuses only the two keys of the global generator, only in a
    ``GMMHMM`` fit given ``random_state``, and only where the fork left that
    generator as the dump seeded it; every other difference stays.
    """
    ref, fork = gmm_fit_pair()
    _break_e9(ref, fork, change)
    result = run(tmp_path, [ref], [fork], allow=ALL_HMMLEARN)
    assert result.code == 1
    assert {d.key for d in result.differences} == keys
    assert result.fired["E9"] == fired


def test_e9_does_not_apply_to_a_pickled_model(tmp_path):
    ref, fork = gmm_fit_pair()
    fork_fit = with_additions(copy.deepcopy(ref))
    fork["meta"] = dict(fork["meta"], name="pickled:g", kind="pickled")
    fork["arrays"] = {
        k: fork["arrays"][k] for k in ("score", "means_", *GLOBAL_KEYS)
    }
    result = run(tmp_path, [ref], [fork_fit, fork], allow=ALL_HMMLEARN)
    assert result.code == 1
    assert {d.case for d in result.differences} == {"pickled:g"}
    assert {d.key for d in result.differences} == GLOBAL_KEYS
    assert not result.fired["E9"]


def test_e9_stays_silent_when_the_two_fits_are_equal(tmp_path):
    ref, _ = gmm_fit_pair()
    fork = with_additions(copy.deepcopy(ref))
    result = run(tmp_path, [ref], [fork], allow=ALL_HMMLEARN)
    assert result.code == 0, result.differences
    assert not result.fired["E9"]


# E10: aic and bic of a GMMHMM count the free weights of every state ---------

# The free scalars 0.3.3's aic and bic count in the case below.
N_REF = 33


def _criteria(score, n_params):
    """``aic`` and ``bic`` as the packages compute them, on ``LENGTHS``."""
    return {
        "aic": np.asarray(-2 * score + 2 * n_params),
        "bic": np.asarray(-2 * score + n_params * np.log(sum(LENGTHS))),
    }


def gmm_criteria_pair(n_components=3, n_mix=2):
    """
    A ``GMMHMM`` fit whose ``aic`` and ``bic`` count
    ``(n_components - 1) * (n_mix - 1)`` more free scalars in the fork.
    """
    ref = fit_case("g", cls="GMMHMM")
    ref["params"] = {
        "n_iter": 10,
        "tol": 0.01,
        "covariance_type": "diag",
        "n_components": n_components,
        "n_mix": n_mix,
    }
    ref["arrays"]["score"] = np.asarray(-1234.5678)
    ref["arrays"].update(_criteria(ref["arrays"]["score"], N_REF))
    fork = with_additions(copy.deepcopy(ref))
    extra = (n_components - 1) * (n_mix - 1)
    fork["arrays"].update(_criteria(ref["arrays"]["score"], N_REF + extra))
    return ref, fork


@pytest.mark.parametrize(
    "n_components, n_mix", [(3, 2), (2, 10)], ids=["3x2", "2x10"]
)
def test_e10_excuses_the_weights_of_every_state_only_when_allowed(
    tmp_path, n_components, n_mix
):
    """
    ``aic`` and ``bic`` that count ``(n_components - 1) * (n_mix - 1)`` more
    free scalars are two differences without E10 and none with it.
    """
    ref, fork = gmm_criteria_pair(n_components, n_mix)
    result = run(tmp_path / "off", [ref], [fork], allow=ALL_BUT_E10)
    assert result.code == 1
    assert {d.key for d in result.differences} == {"aic", "bic"}
    assert not result.fired["E10"]
    result = run(tmp_path / "on", [ref], [fork], allow=ALL_HMMLEARN)
    assert result.code == 0, result.differences
    assert result.fired["E10"] == 2
    assert result.examples["E10"] == ["g"]


def test_e10_excuses_a_pickled_model(tmp_path):
    """E10 covers the model 0.3.3 pickled from a ``GMMHMM`` fit as well."""
    ref, fork = gmm_criteria_pair()
    pickled = copy.deepcopy(fork)
    pickled["meta"] = dict(fork["meta"], name="pickled:g", kind="pickled")
    pickled["arrays"] = {k: fork["arrays"][k] for k in ("score", "aic", "bic")}
    result = run(tmp_path, [ref], [fork, pickled], allow=ALL_HMMLEARN)
    assert result.code == 0, result.differences
    assert result.fired["E10"] == 4
    assert result.examples["E10"] == ["g", "pickled:g"]


def _break_e10(ref, fork, change):
    if change == "fork-aic-ulp":
        fork["arrays"]["aic"] = np.nextafter(fork["arrays"]["aic"], np.inf)
    elif change == "fork-bic-ulp":
        fork["arrays"]["bic"] = np.nextafter(fork["arrays"]["bic"], np.inf)
    elif change == "fork-one-more":
        fork["arrays"].update(_criteria(ref["arrays"]["score"], N_REF + 3))
    elif change == "reference-aic-ulp":
        ref["arrays"]["aic"] = np.nextafter(ref["arrays"]["aic"], np.inf)
    elif change == "reference-bic-ulp":
        ref["arrays"]["bic"] = np.nextafter(ref["arrays"]["bic"], np.inf)
    elif change == "reference-nan":
        ref["arrays"]["aic"] = np.asarray(np.nan)
    elif change == "another-class":
        for side in (ref, fork):
            side["meta"]["cls"] = "GaussianHMM"
    elif change == "another-key":
        ref["arrays"]["decode_viterbi_logprob"] = ref["arrays"]["bic"]
        fork["arrays"]["decode_viterbi_logprob"] = fork["arrays"]["bic"]
    elif change == "fork-score":
        value = fork["arrays"]["score"]
        fork["arrays"]["score"] = np.nextafter(value, np.inf)
    elif change == "no-n-mix":
        for side in (ref, fork):
            del side["params"]["n_mix"]
    elif change.startswith("reference-no-"):
        del ref["arrays"][change.removeprefix("reference-no-")]
    elif change.startswith("fork-no-"):
        del fork["arrays"][change.removeprefix("fork-no-")]


@pytest.mark.parametrize(
    "change, keys, fired",
    [
        pytest.param("fork-aic-ulp", {"aic"}, 1, id="fork-aic-ulp"),
        pytest.param("fork-bic-ulp", {"bic"}, 1, id="fork-bic-ulp"),
        pytest.param("fork-one-more", {"aic", "bic"}, 0, id="fork-one-more"),
        pytest.param("reference-aic-ulp", {"aic"}, 1, id="reference-aic-ulp"),
        pytest.param("reference-bic-ulp", {"bic"}, 1, id="reference-bic-ulp"),
        pytest.param("reference-nan", {"aic", "bic"}, 0, id="reference-nan"),
        pytest.param("another-class", {"aic", "bic"}, 0, id="another-class"),
        pytest.param(
            "another-key", {"decode_viterbi_logprob"}, 2, id="another-key"
        ),
        pytest.param("fork-score", {"score"}, 2, id="fork-score"),
        pytest.param("no-n-mix", {"aic", "bic"}, 0, id="no-n-mix"),
        pytest.param(
            "reference-no-score",
            {"score", "aic", "bic"},
            0,
            id="reference-no-score",
        ),
        pytest.param(
            "reference-no-aic", {"aic", "bic"}, 0, id="reference-no-aic"
        ),
        pytest.param("reference-no-bic", {"bic"}, 1, id="reference-no-bic"),
        pytest.param("fork-no-bic", {"bic"}, 1, id="fork-no-bic"),
    ],
)
def test_e10_fails_outside_its_shape(tmp_path, change, keys, fired):
    """
    E10 excuses only ``aic`` and ``bic`` of a ``GMMHMM``, and only values
    equal to the bit to the reference's score with
    ``(n_components - 1) * (n_mix - 1)`` more free scalars than the
    reference's own value counts; every other difference stays.
    """
    ref, fork = gmm_criteria_pair()
    _break_e10(ref, fork, change)
    result = run(tmp_path, [ref], [fork], allow=ALL_HMMLEARN)
    assert result.code == 1
    assert {d.key for d in result.differences} == keys
    assert result.fired["E10"] == fired


@pytest.mark.parametrize(
    "n_components, n_mix", [(1, 3), (3, 1)], ids=["1x3", "3x1"]
)
def test_e10_excuses_nothing_where_its_term_is_zero(
    tmp_path, n_components, n_mix
):
    """
    With one state or one component ``(n_components - 1) * (n_mix - 1)`` is
    0: ``aic`` and ``bic`` equal to the reference's are equal, and two more
    free scalars are two differences that E10 does not excuse.
    """
    ref, fork = gmm_criteria_pair(n_components, n_mix)
    result = run(tmp_path / "equal", [ref], [fork], allow=ALL_HMMLEARN)
    assert result.code == 0, result.differences
    assert not result.fired["E10"]
    fork["arrays"].update(_criteria(ref["arrays"]["score"], N_REF + 2))
    result = run(tmp_path / "more", [ref], [fork], allow=ALL_HMMLEARN)
    assert result.code == 1
    assert {d.key for d in result.differences} == {"aic", "bic"}
    assert not result.fired["E10"]


def test_e10_stays_silent_when_the_two_fits_are_equal(tmp_path):
    """Equal ``aic`` and ``bic`` are equal, not excused."""
    ref, _ = gmm_criteria_pair()
    fork = with_additions(copy.deepcopy(ref))
    result = run(tmp_path, [ref], [fork], allow=ALL_HMMLEARN)
    assert result.code == 0, result.differences
    assert not result.fired["E10"]


# E11: set_params reaches the monitor the constructor built ----------------

# The keys in which 0.3.3's fit of a set_params-monitor case, stopped by
# the constructor's monitor, differs from its fit of the twin.
E11_MOVED = {"transmat_", "monitor_history", "score"}


def monitor_cases():
    """
    The twin ``t`` and the ``set_params-monitor`` case ``m``: their
    reference results, ``m``'s a shorter fit than ``t``'s, and the fork's,
    ``m``'s equal to the twin's reference.
    """
    twin = fit_case("t")
    own = copy.deepcopy(twin)
    own["meta"].update(
        name="m",
        index=1,
        family="set_params",
        build="set_params-monitor",
        twin="t",
    )
    own["arrays"]["transmat_"] = own["arrays"]["transmat_"] + 0.25
    own["arrays"]["monitor_history"] = own["arrays"]["monitor_history"][:1]
    own["arrays"]["score"] = own["arrays"]["score"] - 1.0
    fork_twin = with_additions(copy.deepcopy(twin))
    fork = with_additions(copy.deepcopy(twin))
    fork["meta"] = copy.deepcopy(own["meta"])
    return [twin, own], [fork_twin, fork]


def _pickled(case, keys=("score", "predict_proba")):
    pickled = copy.deepcopy(case)
    name = "pickled:" + case["meta"]["name"]
    pickled["meta"] = dict(case["meta"], name=name, kind="pickled")
    pickled["arrays"] = {k: case["arrays"][k] for k in keys}
    return pickled


def test_e11_compares_a_monitor_case_with_its_twin_only_when_allowed(
    tmp_path,
):
    """
    Without E11 a ``set_params-monitor`` case is compared with its own
    reference and shows every key that moved; with E11 it is compared with
    its twin's reference, is equal, and E11 fires once.
    """
    ref, fork = monitor_cases()
    result = run(tmp_path / "off", ref, fork, allow=ALL_BUT_E11)
    assert result.code == 1
    assert {(d.case, d.key) for d in result.differences} == {
        ("m", key) for key in E11_MOVED
    }
    assert not result.fired["E11"]
    result = run(tmp_path / "on", ref, fork, allow=ALL_HMMLEARN)
    assert result.code == 0, result.differences
    assert result.fired["E11"] == 1
    assert result.examples["E11"] == ["m"]
    (line,) = [x for x in be.format_result(result).splitlines() if "E11" in x]
    assert line.endswith(
        "compared 1 case(s) with their twin's reference, e.g. m"
    )
    assert "excused" not in line


def _break_e11(ref, fork, change):
    twin, own = ref
    case = fork[1]
    if change == "fork-ulp":
        value = case["arrays"]["transmat_"]
        value[0, 1] = np.nextafter(value[0, 1], np.inf)
    elif change == "fork-equals-own-reference":
        fork[1] = with_additions(copy.deepcopy(own))
    elif change == "parameter":
        case["params"] = {"n_iter": 1, "tol": 0.01, "covariance_type": "diag"}
    elif change == "reference-equals-twin":
        own["arrays"] = copy.deepcopy(twin["arrays"])
    elif change == "twin-absent":
        for side in (own, case):
            side["meta"]["twin"] = "absent"
    elif change in ("set_params", "plain"):
        for side in (own, case):
            if change == "plain":
                del side["meta"]["build"]
            else:
                side["meta"]["build"] = "set_params"


@pytest.mark.parametrize(
    "change, keys, fired",
    [
        pytest.param("fork-ulp", {"transmat_"}, 0, id="fork-ulp"),
        # The own reference's one log-likelihood, at 3 of 10 iterations,
        # gives no reason: E6 reports the fork's too.
        pytest.param(
            "fork-equals-own-reference",
            E11_MOVED | {"stop_reason_"},
            0,
            id="fork-equals-own-reference",
        ),
        pytest.param("parameter", {"params:n_iter"}, 0, id="parameter"),
        pytest.param(
            "reference-equals-twin", {"E11"}, 0, id="reference-equals-twin"
        ),
        pytest.param("twin-absent", E11_MOVED, 0, id="twin-absent"),
        pytest.param("set_params", E11_MOVED, 0, id="set_params-case"),
        pytest.param("plain", E11_MOVED, 0, id="plain-case"),
    ],
)
def test_e11_fails_outside_its_shape(tmp_path, change, keys, fired):
    """
    E11 swaps the reference of a ``set_params-monitor`` fit whose twin is in
    the reference dump, and excuses no key: a difference from the twin, a
    parameter included, stays; a fork equal to its own reference fails; a
    reference equal to its twin's is a problem; a case without its twin, a
    ``set_params`` case and a plain case are compared with their own
    reference.
    """
    ref, fork = monitor_cases()
    _break_e11(ref, fork, change)
    result = run(tmp_path, ref, fork, allow=ALL_HMMLEARN)
    assert result.code == 1
    assert {d.case for d in result.differences} == {"m"}
    assert {d.key for d in result.differences} == keys
    assert result.fired["E11"] == fired
    if change == "reference-equals-twin":
        (difference,) = result.differences
        assert "shows no move" in difference.text


def test_e11_compares_a_pickled_model_with_its_own_reference(tmp_path):
    """
    The model 0.3.3 pickled from a ``set_params-monitor`` fit is compared
    with 0.3.3's own result for that fit, under E11 too: equal to it, it is
    equal though it differs from the twin; one ulp from it is the one
    difference.
    """
    ref, fork = monitor_cases()
    pickled = _pickled(ref[1])
    result = run(tmp_path / "ok", ref, [*fork, pickled], allow=ALL_HMMLEARN)
    assert result.code == 0, result.differences
    assert result.fired["E11"] == 1
    assert result.examples["E11"] == ["m"]
    value = pickled["arrays"]["score"]
    pickled["arrays"]["score"] = np.nextafter(value, np.inf)
    result = run(tmp_path / "ulp", ref, [*fork, pickled], allow=ALL_HMMLEARN)
    assert [(d.case, d.key) for d in result.differences] == [
        ("pickled:m", "score")
    ]


def test_letters_cases_leave_one_letter_out():
    """
    The ``letters`` family, appended before the ``refit`` and ``leftover``
    families, fits each variational class from its seeded start with one
    letter left out of ``params`` (``"s"``, ``"t"`` and, for the categorical
    class, ``"e"``), every covariance type and both implementations, built
    by the constructor with the default ``tol`` and no prior.
    """
    cases = be.build_cases()
    letters = _added_cases("letters")
    end = (
        len(cases)
        - ADDED_FAMILIES["refit"]
        - ADDED_FAMILIES["leftover"]
        - N_NAMED_CASES
    )
    assert [i for i, _ in letters] == list(range(end - len(letters), end))
    got = sorted(
        (c["cls"], c["data"], c["cov"] or "-", c["impl"], c["params"])
        for _, c in letters
    )
    expected = sorted(
        [
            ("VariationalCategoricalHMM", "cat", "-", impl, params)
            for impl in be.IMPLEMENTATIONS
            for params in ("te", "se", "st")
        ]
        + [
            ("VariationalGaussianHMM", "gauss3", cov, impl, params)
            for cov in be.COVARIANCE_TYPES
            for impl in be.IMPLEMENTATIONS
            for params in ("tmc", "smc")
        ]
    )
    assert got == expected
    for _, case in letters:
        assert case["start"] == "seeded"
        assert case["tol"] == "default"
        assert case["prior"] is None
        assert "build" not in case
        assert be._model_keywords(case)["params"] == case["params"]


class _PosteriorModel:
    """A model with the three posteriors; its fit records ``transmat_``."""

    def __init__(self):
        rs = np.random.RandomState(0)
        self.startprob_posterior_ = rs.rand(be.N_COMPONENTS) + 1
        self.transmat_posterior_ = rs.rand(be.N_COMPONENTS, be.N_COMPONENTS)
        self.emissionprob_posterior_ = rs.rand(be.N_COMPONENTS, 4)
        self.transmat_at_fit = None

    def fit(self, X, lengths=None):
        self.transmat_at_fit = getattr(self, "transmat_", None)
        return self


_REFERENCE = {"vhmm": types.ModuleType("hmmlearn.vhmm")}
_PACKAGE = {"vhmm": types.ModuleType("hmmcraft.vhmm")}


@pytest.mark.parametrize("params", ["te", "se", "st", "ste"])
def test_the_reference_is_given_the_estimates(params):
    """
    For a ``letters`` case, hmmlearn's model is given a uniform
    ``transmat_`` before its fit when ``"t"`` is left out, and after it each
    point estimate whose letter is left out: the posterior over its total,
    each row over its own for the matrices. This package's model, and a
    model of another family, are given nothing.
    """
    X = np.zeros((sum(LENGTHS), 1))
    case = {"family": "letters", "params": params}
    model = _PosteriorModel()
    be._fit(_REFERENCE, model, case, X, LENGTHS)
    if "t" in params:
        assert model.transmat_at_fit is None
    else:
        uniform = np.full(
            (be.N_COMPONENTS, be.N_COMPONENTS), 1 / be.N_COMPONENTS
        )
        assert model.transmat_at_fit.tobytes() == uniform.tobytes()
    start = model.startprob_posterior_
    trans = model.transmat_posterior_
    emission = model.emissionprob_posterior_
    expected = {
        "s": ("startprob_", start / start.sum()),
        "t": ("transmat_", trans / trans.sum(axis=1)[:, None]),
        "e": ("emissionprob_", emission / emission.sum(axis=1)[:, None]),
    }
    for letter, (name, value) in expected.items():
        if letter in params:
            assert not hasattr(model, name), name
        else:
            assert getattr(model, name).tobytes() == value.tobytes(), name
    for modules, family in ((_PACKAGE, "letters"), (_REFERENCE, "prior")):
        model = _PosteriorModel()
        be._fit(modules, model, dict(case, family=family), X, LENGTHS)
        assert model.transmat_at_fit is None
        for name in ("startprob_", "transmat_", "emissionprob_"):
            assert not hasattr(model, name), name


# E12: random_state and n_trials stay as passed -----------------------------

GENERATOR_KEYS = ("random_state_key", "random_state_pos", "random_state_gauss")
E12_CLASSES = ("CategoricalHMM", "MultinomialHMM", "PoissonHMM")
SAMPLE_KEYS = ("sample_unseeded_X", "sample_unseeded_states")
# The keys in which 0.3.3's second fit of a refit case differs from its fit
# of the twin.
E12_MOVED = {"transmat_", "monitor_history", "score"}


def discrete_case(name="d", cls="CategoricalHMM", **meta):
    """
    A fitted case of a discrete model as 0.3.3 records it: ``random_state``
    a generator, whose state the arrays hold.
    """
    case = fit_case(name, cls=cls)
    arrays = case["arrays"]
    arrays["emissionprob_"] = arrays.pop("means_")
    del arrays["_covars_"], arrays["covars_"]
    rs = np.random.RandomState(2)
    arrays.update(
        random_state_key=rs.randint(0, 2**31, 624).astype(np.uint32),
        random_state_pos=np.asarray(17),
        random_state_gauss=np.asarray([0.0, 0.0]),
    )
    case["meta"].update(cov=None, stat_key=None, stat_defined=False, **meta)
    case["params"] = {
        "n_iter": 10,
        "tol": 0.01,
        "random_state": "<RandomState>",
    }
    return case


def as_fork(ref):
    """
    This package's result for ``ref``: the seed as passed, no generator
    state, and ``state_occupancy_``.
    """
    fork = with_additions(copy.deepcopy(ref))
    for key in GENERATOR_KEYS:
        fork["arrays"].pop(key, None)
    if fork["params"] is not None:
        fork["params"]["random_state"] = be.MODEL_SEED
    return fork


@pytest.mark.parametrize("cls", E12_CLASSES)
def test_e12_excuses_the_seed_and_the_generator_only_when_allowed(
    tmp_path, cls
):
    """
    Without E12 the seed held as passed and the generator state 0.3.3 holds
    are differences; with E12 they are excused and nothing else is.
    """
    ref = discrete_case(cls=cls)
    fork = as_fork(ref)
    result = run(tmp_path / "off", [ref], [fork], allow=ALL_BUT_E12)
    assert {d.key for d in result.differences} == {
        "params:random_state",
        *GENERATOR_KEYS,
    }
    assert not result.fired["E12"]
    result = run(tmp_path / "on", [ref], [fork], allow=ALL_HMMLEARN)
    assert result.code == 0, result.differences
    assert result.fired["E12"] == 4
    assert result.examples["E12"] == ["d"]


def _break_e12(ref, fork, change):
    if change == "other-seed":
        fork["params"]["random_state"] = 1
    elif change == "generator-in-fork":
        fork["arrays"]["random_state_pos"] = np.asarray(18)
    elif change == "generator-as-parameter":
        fork["params"]["random_state"] = "<RandomState>"
    elif change == "other-class":
        # A class outside E12 whose fit records no n_covars_regularized_.
        for side in (ref, fork):
            side["meta"]["cls"] = "VariationalCategoricalHMM"


@pytest.mark.parametrize(
    "change, keys",
    [
        pytest.param(
            "other-seed",
            {"params:random_state", *GENERATOR_KEYS},
            id="other-seed",
        ),
        pytest.param(
            "generator-in-fork", {"random_state_pos"}, id="generator-in-fork"
        ),
        pytest.param(
            "generator-as-parameter",
            set(GENERATOR_KEYS),
            id="generator-as-parameter",
        ),
        pytest.param(
            "other-class",
            {"params:random_state", *GENERATOR_KEYS},
            id="other-class",
        ),
    ],
)
def test_e12_fails_outside_its_shape(tmp_path, change, keys):
    """
    E12 excuses the seed only where this package holds ``MODEL_SEED``, a
    generator key only where this package's model holds no generator and
    its parameter is that seed, and neither for a class that never held a
    generator in ``random_state``.
    """
    ref = discrete_case()
    fork = as_fork(ref)
    _break_e12(ref, fork, change)
    result = run(tmp_path, [ref], [fork], allow=ALL_HMMLEARN)
    assert result.code == 1
    assert {d.key for d in result.differences} == keys


def test_e12_does_not_apply_to_a_pickled_model(tmp_path):
    """
    The model 0.3.3 pickled is compared with 0.3.3's own result without
    E12: a seed where 0.3.3's model held a generator stays a difference.
    """
    ref = discrete_case()
    pickled = _pickled(ref)
    pickled["params"]["random_state"] = be.MODEL_SEED
    result = run(tmp_path, [ref], [as_fork(ref), pickled], allow=ALL_HMMLEARN)
    assert [(d.case, d.key) for d in result.differences] == [
        ("pickled:d", "params:random_state")
    ]


def test_e12_excuses_the_generator_of_a_fit_that_raised_in_both(tmp_path):
    """
    A fit that raised in both packages, with no parameters recorded, may
    lack the generator state 0.3.3's model kept; the error stays compared.
    """
    ref = discrete_case("u")
    ref["meta"].update(kind="underflow", step="fit", expect="error")
    ref["errors"] = {"fit": ["ValueError", "underflow"]}
    ref["params"] = None
    fork = as_fork(ref)
    del fork["arrays"]["state_occupancy_"], fork["arrays"]["stop_reason_"]
    result = run(tmp_path / "on", [ref], [fork], allow=ALL_HMMLEARN)
    assert result.code == 0, result.differences
    assert result.fired["E12"] == 3
    fork["errors"] = {"fit": ["ValueError", "other"]}
    result = run(tmp_path / "err", [ref], [fork], allow=ALL_HMMLEARN)
    assert [d.key for d in result.differences] == ["errors:fit"]


def multinomial_pair():
    """
    A ``MultinomialHMM`` fit built with ``n_trials=None``: 0.3.3 holds the
    row totals, all ``N_TRIALS``, this package ``None``.
    """
    ref = discrete_case("m", cls="MultinomialHMM", n_trials=None)
    ref["params"]["n_trials"] = [be.N_TRIALS] * sum(LENGTHS)
    fork = as_fork(ref)
    fork["params"]["n_trials"] = None
    return ref, fork


def test_e12_excuses_n_trials_left_none_only_when_allowed(tmp_path):
    ref, fork = multinomial_pair()
    result = run(tmp_path / "off", [ref], [fork], allow=ALL_BUT_E12)
    assert "params:n_trials" in {d.key for d in result.differences}
    result = run(tmp_path / "on", [ref], [fork], allow=ALL_HMMLEARN)
    assert result.code == 0, result.differences
    assert result.fired["E12"] == 5


@pytest.mark.parametrize(
    "change", ["one-total-off", "one-total-fewer", "built-with-5", "fork-5"]
)
def test_e12_n_trials_fails_outside_its_shape(tmp_path, change):
    """
    The row totals are excused only for a fit built with ``n_trials=None``
    whose 0.3.3 totals are ``N_TRIALS`` for every sample and whose
    ``n_trials`` here is ``None``.
    """
    ref, fork = multinomial_pair()
    if change == "one-total-off":
        ref["params"]["n_trials"][0] = be.N_TRIALS - 1
    elif change == "one-total-fewer":
        ref["params"]["n_trials"].pop()
    elif change == "built-with-5":
        for side in (ref, fork):
            del side["meta"]["n_trials"]
    else:
        fork["params"]["n_trials"] = be.N_TRIALS
    result = run(tmp_path, [ref], [fork], allow=ALL_HMMLEARN)
    assert [d.key for d in result.differences] == ["params:n_trials"]


def sample_pair():
    """
    A ``sample`` case: 0.3.3's sample without ``random_state`` continues
    its generator and differs from its sample with ``MODEL_SEED``; this
    package's equals that seeded sample.
    """
    ref = discrete_case("s", family="refit", build="sample")
    rs = np.random.RandomState(7)
    seeded_X, seeded_states = rs.rand(5, 1), rs.randint(0, NC, 5)
    ref["arrays"].update(
        sample_model_seed_X=seeded_X,
        sample_model_seed_states=seeded_states,
        sample_unseeded_X=seeded_X + 1,
        sample_unseeded_states=(seeded_states + 1) % NC,
    )
    fork = as_fork(ref)
    fork["arrays"]["sample_unseeded_X"] = seeded_X.copy()
    fork["arrays"]["sample_unseeded_states"] = seeded_states.copy()
    return ref, fork


def test_e12_excuses_a_sample_drawn_from_the_seed_only_when_allowed(tmp_path):
    ref, fork = sample_pair()
    result = run(tmp_path / "off", [ref], [fork], allow=ALL_BUT_E12)
    assert set(SAMPLE_KEYS) <= {d.key for d in result.differences}
    result = run(tmp_path / "on", [ref], [fork], allow=ALL_HMMLEARN)
    assert result.code == 0, result.differences
    assert result.fired["E12"] == 6


@pytest.mark.parametrize(
    "change, keys",
    [
        pytest.param("one-ulp", {"sample_unseeded_X", "E12"}, id="one-ulp"),
        pytest.param(
            "one-state", {"sample_unseeded_states", "E12"}, id="one-state"
        ),
        pytest.param("reference-repeats", {"E12"}, id="reference-repeats"),
        pytest.param(
            "other-class",
            {"params:random_state", *GENERATOR_KEYS, *SAMPLE_KEYS},
            id="other-class",
        ),
        pytest.param("plain-case", set(SAMPLE_KEYS), id="plain-case"),
    ],
)
def test_e12_sample_fails_outside_its_shape(tmp_path, change, keys):
    """
    The sample without ``random_state`` is excused only where it equals,
    byte for byte, 0.3.3's sample with ``MODEL_SEED`` and 0.3.3's own two
    samples differ: a reference that repeats its sample shows no move.
    """
    ref, fork = sample_pair()
    if change == "one-ulp":
        value = fork["arrays"]["sample_unseeded_X"]
        value[2, 0] = np.nextafter(value[2, 0], np.inf)
    elif change == "one-state":
        value = fork["arrays"]["sample_unseeded_states"]
        value[3] = (value[3] + 1) % NC
    elif change == "reference-repeats":
        for name in ("X", "states"):
            ref["arrays"]["sample_unseeded_" + name] = ref["arrays"][
                "sample_model_seed_" + name
            ].copy()
    elif change == "other-class":
        # A class outside E12 whose fit records no n_covars_regularized_.
        for side in (ref, fork):
            side["meta"]["cls"] = "VariationalCategoricalHMM"
    else:
        for side in (ref, fork):
            del side["meta"]["build"]
    result = run(tmp_path, [ref], [fork], allow=ALL_HMMLEARN)
    assert result.code == 1
    assert {d.key for d in result.differences} == keys
    if change == "reference-repeats":
        (difference,) = result.differences
        assert "shows no move" in difference.text


@pytest.mark.parametrize("cls", ["CategoricalHMM", "MultinomialHMM"])
def test_e12_requires_a_sample_case_to_show_the_move(tmp_path, cls):
    """
    Under E12 a ``sample`` case whose result equals 0.3.3's, a sample
    without ``random_state`` that continues the model's generator and, for
    a ``MultinomialHMM`` built with ``n_trials=None``, the row totals in
    ``n_trials``, is a difference: the package keeps what it should not.
    """
    meta = {"family": "refit", "build": "sample"}
    if cls == "MultinomialHMM":
        meta["n_trials"] = None
    ref = discrete_case("s", cls=cls, **meta)
    if cls == "MultinomialHMM":
        ref["params"]["n_trials"] = [be.N_TRIALS] * sum(LENGTHS)
    rs = np.random.RandomState(7)
    seeded_X = rs.rand(5, 1)
    ref["arrays"].update(
        sample_model_seed_X=seeded_X,
        sample_model_seed_states=rs.randint(0, NC, 5),
        sample_unseeded_X=seeded_X + 1,
        sample_unseeded_states=rs.randint(0, NC, 5),
    )
    fork = with_additions(copy.deepcopy(ref))
    result = run(tmp_path / "on", [ref], [fork], allow=ALL_HMMLEARN)
    texts = sorted(d.text for d in result.differences)
    assert {d.key for d in result.differences} == {"E12"}
    assert len(texts) == (2 if cls == "MultinomialHMM" else 1)
    assert any("sample without random_state" in t for t in texts)
    result = run(tmp_path / "off", [ref], [fork], allow=ALL_BUT_E12)
    assert result.code == 0, result.differences


def refit_cases():
    """
    The twin ``t`` and the ``refit`` case ``r``: their reference results,
    ``r``'s a second fit that started elsewhere, and this package's, ``r``'s
    equal to the twin's reference.
    """
    twin = discrete_case("t")
    own = copy.deepcopy(twin)
    own["meta"].update(
        name="r", index=1, family="refit", build="refit", twin="t"
    )
    own["arrays"]["transmat_"] = own["arrays"]["transmat_"] + 0.25
    own["arrays"]["monitor_history"] = own["arrays"]["monitor_history"] - 1
    own["arrays"]["score"] = own["arrays"]["score"] - 1.0
    own["arrays"]["random_state_pos"] = np.asarray(18)
    fork = as_fork(twin)
    fork["meta"] = copy.deepcopy(own["meta"])
    return [twin, own], [as_fork(twin), fork]


def test_e12_compares_a_refit_case_with_its_twin_only_when_allowed(tmp_path):
    """
    Without E12 a ``refit`` case is compared with its own reference and
    shows every key that moved; with E12 it is compared with its twin's
    reference, the seed and the generator excused as in any case, and
    ``compare`` prints both counts.
    """
    ref, fork = refit_cases()
    result = run(tmp_path / "off", ref, fork, allow=ALL_BUT_E12)
    assert {d.key for d in result.differences if d.case == "r"} == {
        *E12_MOVED,
        "params:random_state",
        *GENERATOR_KEYS,
    }
    result = run(tmp_path / "on", ref, fork, allow=ALL_HMMLEARN)
    assert result.code == 0, result.differences
    assert result.fired["E12"] == 8
    assert sorted(result.examples["E12"]) == ["r", "t"]
    assert result.swapped["E12"] == 1
    (line,) = [x for x in be.format_result(result).splitlines() if "E12" in x]
    assert "excused 8 difference(s) in 2 case(s)" in line
    assert "compared 1 case(s) with their twin's reference" in line


def _break_e12_refit(ref, fork, change):
    twin, own = ref
    case = fork[1]
    if change == "fork-ulp":
        value = case["arrays"]["transmat_"]
        value[0, 1] = np.nextafter(value[0, 1], np.inf)
    elif change == "fork-equals-own-reference":
        fork[1] = as_fork(own)
    elif change == "reference-equals-twin":
        own["arrays"] = copy.deepcopy(twin["arrays"])
    elif change == "twin-absent":
        for side in (own, case):
            side["meta"]["twin"] = "absent"
    elif change == "plain":
        for side in (own, case):
            del side["meta"]["build"]


@pytest.mark.parametrize(
    "change, keys",
    [
        pytest.param("fork-ulp", {"transmat_"}, id="fork-ulp"),
        pytest.param(
            "fork-equals-own-reference",
            E12_MOVED,
            id="fork-equals-own-reference",
        ),
        pytest.param("reference-equals-twin", {"E12"}, id="reference-equals"),
        pytest.param("twin-absent", E12_MOVED, id="twin-absent"),
        pytest.param("plain", E12_MOVED, id="plain-case"),
    ],
)
def test_e12_refit_fails_outside_its_shape(tmp_path, change, keys):
    """
    E12 swaps the reference of a ``refit`` fit whose twin is in the
    reference dump and excuses no fitted key: a difference from the twin
    stays; a fork equal to its own reference fails; a reference equal to its
    twin's is a problem; a case without its twin and a plain case are
    compared with their own reference.
    """
    ref, fork = refit_cases()
    _break_e12_refit(ref, fork, change)
    result = run(tmp_path, ref, fork, allow=ALL_HMMLEARN)
    assert result.code == 1
    assert {d.case for d in result.differences} == {"r"}
    assert {d.key for d in result.differences} == keys
    assert not result.swapped["E12"]


def test_e12_compares_a_pickled_refit_model_with_its_own_reference(tmp_path):
    """
    The model 0.3.3 pickled from a ``refit`` fit is compared with 0.3.3's
    own result for that fit: equal to it, it is equal though it differs
    from the twin; one ulp from it is the one difference.
    """
    ref, fork = refit_cases()
    pickled = _pickled(ref[1])
    result = run(tmp_path / "ok", ref, [*fork, pickled], allow=ALL_HMMLEARN)
    assert result.code == 0, result.differences
    value = pickled["arrays"]["score"]
    pickled["arrays"]["score"] = np.nextafter(value, np.inf)
    result = run(tmp_path / "ulp", ref, [*fork, pickled], allow=ALL_HMMLEARN)
    assert [(d.case, d.key) for d in result.differences] == [
        ("pickled:r", "score")
    ]


def test_refit_cases_fit_three_classes_twice_or_sample_without_a_seed():
    """
    The ``refit`` family, appended before the ``leftover`` family, fits
    ``CategoricalHMM``, ``MultinomialHMM`` and ``PoissonHMM`` from the
    seeded start of their main case, with both implementations, twice
    (``refit``, whose twin is that main case) or once with two more samples
    (``sample``); only the ``MultinomialHMM`` ``sample`` cases are built
    with ``n_trials=None``.
    """
    cases = be.build_cases()
    by_name = {c["name"]: c for c in cases}
    refit = _added_cases("refit")
    end = len(cases) - ADDED_FAMILIES["leftover"] - N_NAMED_CASES
    assert [i for i, _ in refit] == list(range(end - len(refit), end))
    got = sorted(
        (c["cls"], c["data"], c["impl"], c["build"]) for _, c in refit
    )
    expected = sorted(
        (cls, data, impl, build)
        for cls, data in (
            ("CategoricalHMM", "cat"),
            ("MultinomialHMM", "multi"),
            ("PoissonHMM", "pois"),
        )
        for impl in be.IMPLEMENTATIONS
        for build in ("refit", "sample")
    )
    assert got == expected
    for _, case in refit:
        assert case["name"].endswith("|" + case["build"])
        assert case["start"] == "seeded"
        assert case["tol"] == "default"
        assert case["prior"] is None
        assert case["params"] is None
        keywords = be._model_keywords(case)
        assert keywords["random_state"] == be.MODEL_SEED
        if case["build"] == "refit":
            twin = by_name[case["twin"]]
            assert "family" not in twin
            assert case["name"] == twin["name"] + "|refit"
            assert be._model_keywords(twin) == keywords
        else:
            assert "twin" not in case
    without = [
        c["name"]
        for c in cases
        if c["cls"] == "MultinomialHMM"
        and be._model_keywords(c)["n_trials"] is None
    ]
    assert sorted(without) == sorted(
        n
        for n, c in by_name.items()
        if c.get("build") == "sample" and c["cls"] == "MultinomialHMM"
    )
    assert len(without) == 2


class _CountingModel:
    """Counts the calls of ``fit``."""

    def __init__(self):
        self.fits = 0

    def fit(self, X, lengths=None):
        self.fits += 1
        return self


@pytest.mark.parametrize(
    "build, fits", [("refit", 2), ("sample", 1), (None, 1)]
)
def test_a_refit_case_calls_fit_twice(build, fits):
    case = {"family": "refit", "build": build, "params": None}
    model = _CountingModel()
    be._fit(_PACKAGE, model, case, np.zeros((sum(LENGTHS), 1)), LENGTHS)
    assert model.fits == fits


class _Monitor:
    history = (-3.0, -2.0)
    iter = 2
    converged = True


class _SampledModel:
    """
    The calls ``_dump_fit`` makes on a discrete model; each ``sample``
    returns the number of the call and records its ``random_state``.
    """

    def __init__(self, **keywords):
        self.keywords = keywords
        self.n_components = keywords["n_components"]
        self.monitor_ = _Monitor()
        self.calls = []

    def get_params(self, deep=True):
        return dict(self.keywords)

    def fit(self, X, lengths=None):
        self.startprob_ = np.full(NC, 1 / NC)
        posteriors = np.full((len(X), NC), 1 / NC)
        self._accumulate_sufficient_statistics(
            {}, X, None, posteriors, None, None
        )
        self._do_mstep({})
        return self

    def _accumulate_sufficient_statistics(self, *args):
        pass

    def _do_mstep(self, stats):
        pass

    def score(self, X, lengths=None):
        return -1.5

    def decode(self, X, lengths=None, algorithm="viterbi"):
        return -2.5, np.zeros(len(X), dtype=int)

    def predict_proba(self, X, lengths=None):
        return np.full((len(X), NC), 1 / NC)

    def sample(self, n_samples, random_state=None):
        self.calls.append(random_state)
        X = np.full((n_samples, 1), len(self.calls))
        return X, np.zeros(n_samples, dtype=int)


@pytest.mark.parametrize("build", ["sample", "refit"])
def test_a_sample_case_records_the_two_samples_last(tmp_path, build):
    """
    ``_dump_fit`` of a ``sample`` case draws, after the probes, the
    recorded refit and the pickle, a sample with ``MODEL_SEED`` and then
    one without ``random_state``; a ``refit`` case draws neither.
    """
    index, recipe = next(
        (i, c)
        for i, c in _added_cases("refit")
        if c["build"] == build and c["cls"] == "CategoricalHMM"
    )
    case = dict(recipe, index=index, lengths=LENGTHS, n_features=1)
    modules = {
        "hmm": types.SimpleNamespace(CategoricalHMM=_SampledModel),
        "vhmm": _PACKAGE["vhmm"],
    }
    data = {
        "X": np.zeros((sum(LENGTHS), 1), dtype=int),
        "lengths": LENGTHS,
        "truth": {},
    }
    out = be._dump_fit(modules, case, data, tmp_path)
    arrays = out["arrays"]
    assert arrays["sample_X"].tobytes() == np.full((50, 1), 1).tobytes()
    pickled = pickle.loads((tmp_path / f"{index:04d}.pkl").read_bytes())
    assert pickled.calls == [be.SAMPLE_SEED]
    keys = {k for k in arrays if k.startswith(("sample_model", "sample_un"))}
    if build == "refit":
        assert keys == set()
        return
    assert keys == {
        "sample_model_seed_X",
        "sample_model_seed_states",
        "sample_unseeded_X",
        "sample_unseeded_states",
    }
    assert (arrays["sample_model_seed_X"] == 2).all()
    assert (arrays["sample_unseeded_X"] == 3).all()
    assert list(arrays)[-4:] == [
        "sample_model_seed_X",
        "sample_model_seed_states",
        "sample_unseeded_X",
        "sample_unseeded_states",
    ]


# E13: the GMMHMM priors stay as passed --------------------------------------

GMM_PRIORS = (
    "weights_prior",
    "means_prior",
    "means_weight",
    "covars_prior",
    "covars_weight",
)
# Mixture components of the cases below: NC, GMM_NM and NF pairwise
# different, so that an array of one shape cannot pass for another.
GMM_NM = 4
# The shapes hmmlearn 0.3.3's fit stores the covariance priors with, and the
# numbers it fills a None one with, for NC states, GMM_NM components and NF
# features.
COVARIANCE_PRIORS = {
    "full": {
        "covars_prior": ((NC, GMM_NM, NF, NF), 0.0),
        "covars_weight": ((NC, GMM_NM), -(1.0 + NF + 1.0)),
    },
    "tied": {
        "covars_prior": ((NC, NF, NF), 0.0),
        "covars_weight": ((NC,), -(GMM_NM + NF + 1.0)),
    },
    "diag": {
        "covars_prior": ((NC, GMM_NM, NF), -1.5),
        "covars_weight": ((NC, GMM_NM, NF), 0.0),
    },
    "spherical": {
        "covars_prior": ((NC, GMM_NM), -(GMM_NM + 2.0) / 2.0),
        "covars_weight": ((NC, GMM_NM), 0.0),
    },
}


def gmm_case(name="g", cov="diag", **meta):
    """
    A ``GMMHMM`` fit as this package records it: the priors as passed, the
    constructor's defaults.
    """
    case = fit_case(name, cov=cov, cls="GMMHMM")
    case["meta"].update(meta)
    case["params"] = {
        "n_iter": 10,
        "tol": 0.01,
        "n_components": NC,
        "n_mix": GMM_NM,
        "covariance_type": cov,
        "weights_prior": 1.0,
        "means_prior": 0.0,
        "means_weight": 0.0,
        "covars_prior": None,
        "covars_weight": None,
    }
    return case


def as_stored_priors(case):
    """
    ``case`` as hmmlearn 0.3.3 records it: each prior broadcast to the shape
    its fit stores, a None covariance prior replaced by its number.
    """
    ref = copy.deepcopy(case)
    params = ref["params"]
    stored = {
        "weights_prior": ((NC, GMM_NM), None),
        "means_prior": ((NC, GMM_NM, NF), None),
        "means_weight": ((NC, GMM_NM), None),
        **COVARIANCE_PRIORS[params["covariance_type"]],
    }
    for name, (shape, default) in stored.items():
        value = default if params[name] is None else params[name]
        params[name] = np.broadcast_to(np.asarray(value), shape).tolist()
    return ref


def gmm_prior_pair(cov="diag"):
    fork = gmm_case(cov=cov)
    return as_stored_priors(fork), with_additions(fork)


@pytest.mark.parametrize("cov", be.COVARIANCE_TYPES)
def test_e13_excuses_the_priors_as_passed_only_when_allowed(tmp_path, cov):
    """
    Without E13 the five priors as passed, against the arrays 0.3.3 stores,
    are differences; with E13 they are excused and nothing else is.
    """
    ref, fork = gmm_prior_pair(cov)
    result = run(tmp_path / "off", [ref], [fork], allow=ALL_BUT_E13)
    assert {d.key for d in result.differences} == {
        "params:" + name for name in GMM_PRIORS
    }
    assert not result.fired["E13"]
    result = run(tmp_path / "on", [ref], [fork], allow=ALL_HMMLEARN)
    assert result.code == 0, result.differences
    assert result.fired["E13"] == 5
    assert result.examples["E13"] == ["g"]


def test_e13_excuses_arrays_passed_at_another_shape(tmp_path):
    """
    A prior passed as an array of a shape that broadcasts to the stored one
    is excused where 0.3.3's array is its broadcast, entry for entry.
    """
    fork = gmm_case(cov="full")
    fork["params"].update(
        weights_prior=[2.0, 3.0, 4.0, 5.0],
        means_prior=[[1.0, 2.0]],
        covars_prior=np.eye(NF).tolist(),
        covars_weight=[[6.0]] * NC,
    )
    ref = as_stored_priors(fork)
    result = run(tmp_path, [ref], [with_additions(fork)], allow=ALL_HMMLEARN)
    assert result.code == 0, result.differences
    assert result.fired["E13"] == 5


def _break_e13(ref, fork, change):
    params = ref["params"]
    if change == "one-ulp":
        value = params["means_weight"]
        value[1][2] = float(np.nextafter(value[1][2], np.inf))
    elif change == "other-default":
        params["covars_weight"] = np.full((NC, GMM_NM), -8.0).tolist()
    elif change == "other-shape":
        params["weights_prior"] = np.ones((1, GMM_NM)).tolist()
    elif change == "int-entries":
        params["means_prior"] = np.zeros((NC, GMM_NM, NF), int).tolist()
    elif change == "fork-does-not-broadcast":
        fork["params"]["means_prior"] = [0.0] * GMM_NM
    elif change == "other-class":
        for side in (ref, fork):
            side["meta"]["cls"] = "GaussianHMM"


@pytest.mark.parametrize(
    "change, keys",
    [
        pytest.param("one-ulp", {"params:means_weight"}, id="one-ulp"),
        pytest.param(
            "other-default", {"params:covars_weight"}, id="other-default"
        ),
        pytest.param("other-shape", {"params:weights_prior"}, id="shape"),
        pytest.param("int-entries", {"params:means_prior"}, id="int"),
        pytest.param(
            "fork-does-not-broadcast",
            {"params:means_prior"},
            id="fork-does-not-broadcast",
        ),
        pytest.param(
            "other-class",
            {"params:" + name for name in GMM_PRIORS},
            id="other-class",
        ),
    ],
)
def test_e13_fails_outside_its_shape(tmp_path, change, keys):
    """
    E13 excuses a prior only where 0.3.3's value has the shape its fit
    stores and equals, entry for entry and type for type, this package's
    value broadcast to it, a None covariance prior standing for the default
    of the covariance type, and only for a ``GMMHMM``.
    """
    ref, fork = gmm_prior_pair("full")
    _break_e13(ref, fork, change)
    result = run(tmp_path, [ref], [fork], allow=ALL_HMMLEARN)
    assert result.code == 1
    assert {d.key for d in result.differences} == keys


def test_e13_does_not_apply_to_a_pickled_model(tmp_path):
    """
    The model 0.3.3 pickled is compared with 0.3.3's own result without
    E13: priors as passed where 0.3.3's model held arrays stay differences.
    """
    ref, fork = gmm_prior_pair()
    pickled = _pickled(ref)
    pickled["params"]["covars_weight"] = None
    result = run(tmp_path, [ref], [fork, pickled], allow=ALL_HMMLEARN)
    assert [(d.case, d.key) for d in result.differences] == [
        ("pickled:g", "params:covars_weight")
    ]


# The keys in which 0.3.3's tied-then-full fit differs from its fit of the
# twin.
E13_MOVED = {"covars_", "monitor_history", "score"}


def leftover_cases():
    """
    The twin ``t``, a ``full`` fit, and the ``tied-then-full`` case ``l``:
    their reference results, ``l``'s fitted with the covariance weight the
    ``tied`` fit left, and this package's, ``l``'s equal to the twin's
    reference but for the priors as passed.
    """
    fork_twin = gmm_case("t", cov="full")
    twin = as_stored_priors(fork_twin)
    with_additions(fork_twin)
    own = copy.deepcopy(twin)
    own["meta"].update(
        name="l",
        index=1,
        cov="tied",
        family="leftover",
        build="tied-then-full",
        twin="t",
    )
    own["params"]["covars_weight"] = np.full(
        (NC, GMM_NM), -(GMM_NM + NF + 1.0)
    ).tolist()
    own["arrays"]["covars_"] = own["arrays"]["covars_"] + 0.25
    own["arrays"]["monitor_history"] = own["arrays"]["monitor_history"] - 1
    own["arrays"]["score"] = own["arrays"]["score"] - 1.0
    fork = copy.deepcopy(fork_twin)
    fork["meta"] = copy.deepcopy(own["meta"])
    return [twin, own], [fork_twin, fork]


def test_e13_compares_a_leftover_case_with_its_twin_only_when_allowed(
    tmp_path,
):
    """
    Without E13 a ``tied-then-full`` case is compared with its own reference
    and shows every key that moved and the priors; with E13 it is compared
    with its twin's reference, the priors excused as in any case, and
    ``compare`` prints both counts.
    """
    ref, fork = leftover_cases()
    result = run(tmp_path / "off", ref, fork, allow=ALL_BUT_E13)
    assert {d.key for d in result.differences if d.case == "l"} == {
        *E13_MOVED,
        *("params:" + name for name in GMM_PRIORS),
    }
    result = run(tmp_path / "on", ref, fork, allow=ALL_HMMLEARN)
    assert result.code == 0, result.differences
    assert result.fired["E13"] == 10
    assert sorted(result.examples["E13"]) == ["l", "t"]
    assert result.swapped["E13"] == 1
    (line,) = [x for x in be.format_result(result).splitlines() if "E13" in x]
    assert "excused 10 difference(s) in 2 case(s)" in line
    assert "compared 1 case(s) with their twin's reference" in line


def _break_e13_leftover(ref, fork, change):
    twin, own = ref
    case = fork[1]
    if change == "fork-ulp":
        value = case["arrays"]["covars_"]
        value[0, 1] = np.nextafter(value[0, 1], np.inf)
    elif change == "fork-equals-own-reference":
        case["arrays"] = copy.deepcopy(own["arrays"])
        with_additions(case)
    elif change == "reference-equals-twin":
        own["arrays"] = copy.deepcopy(twin["arrays"])
    elif change == "twin-absent":
        for side in (own, case):
            side["meta"]["twin"] = "absent"
    elif change == "plain":
        for side in (own, case):
            del side["meta"]["build"]


@pytest.mark.parametrize(
    "change, keys",
    [
        pytest.param("fork-ulp", {"covars_"}, id="fork-ulp"),
        pytest.param(
            "fork-equals-own-reference",
            E13_MOVED,
            id="fork-equals-own-reference",
        ),
        pytest.param("reference-equals-twin", {"E13"}, id="reference-equals"),
        pytest.param(
            "twin-absent",
            {*E13_MOVED, "params:covars_weight"},
            id="twin-absent",
        ),
        pytest.param(
            "plain", {*E13_MOVED, "params:covars_weight"}, id="plain-case"
        ),
    ],
)
def test_e13_leftover_fails_outside_its_shape(tmp_path, change, keys):
    """
    E13 swaps the reference of a ``tied-then-full`` fit whose twin is in the
    reference dump and excuses no fitted key: a difference from the twin
    stays; a fork equal to its own reference fails; a reference equal to its
    twin's is a problem; a case without its twin and a plain case are
    compared with their own reference, where the covariance weight the
    ``tied`` fit left is not the ``full`` default.
    """
    ref, fork = leftover_cases()
    _break_e13_leftover(ref, fork, change)
    result = run(tmp_path, ref, fork, allow=ALL_HMMLEARN)
    assert result.code == 1
    assert {d.case for d in result.differences} == {"l"}
    assert {d.key for d in result.differences} == keys
    assert not result.swapped["E13"]


def test_e13_compares_a_pickled_leftover_model_with_its_own_reference(
    tmp_path,
):
    """
    The model 0.3.3 pickled from a ``tied-then-full`` fit is compared with
    0.3.3's own result for that fit: equal to it, it is equal though it
    differs from the twin; one ulp from it is the one difference.
    """
    ref, fork = leftover_cases()
    pickled = _pickled(ref[1])
    result = run(tmp_path / "ok", ref, [*fork, pickled], allow=ALL_HMMLEARN)
    assert result.code == 0, result.differences
    value = pickled["arrays"]["score"]
    pickled["arrays"]["score"] = np.nextafter(value, np.inf)
    result = run(tmp_path / "ulp", ref, [*fork, pickled], allow=ALL_HMMLEARN)
    assert [(d.case, d.key) for d in result.differences] == [
        ("pickled:l", "score")
    ]


def test_leftover_cases_refit_a_tied_mixture_as_full():
    """
    The ``leftover`` family, appended after every other added family and
    before the cases of 0.6.0's branches, fits a ``GMMHMM`` with as many
    mixture components as states on the four-feature data from its seeded
    start, with both implementations: as ``full`` once (the twin), and as
    ``tied`` and then as ``full`` on the same object (``tied-then-full``),
    whose twin is that ``full`` fit.
    """
    cases = be.build_cases()
    by_name = {c["name"]: c for c in cases}
    leftover = _added_cases("leftover")
    end = len(cases) - N_NAMED_CASES
    assert [i for i, _ in leftover] == list(range(end - len(leftover), end))
    got = sorted(
        (c["cov"], c["impl"], c.get("build", "-")) for _, c in leftover
    )
    assert got == sorted(
        (cov, impl, build)
        for impl in be.IMPLEMENTATIONS
        for cov, build in (("full", "-"), ("tied", "tied-then-full"))
    )
    for _, case in leftover:
        assert case["cls"] == "GMMHMM"
        assert case["data"] == "wide4"
        assert case["start"] == "seeded"
        assert case["tol"] == "default"
        assert case["prior"] is None
        assert case["params"] is None
        keywords = be._model_keywords(case)
        assert keywords["n_mix"] == keywords["n_components"] == 3
        assert keywords["random_state"] == be.MODEL_SEED
        if case.get("build") == "tied-then-full":
            twin = by_name[case["twin"]]
            assert twin["family"] == "leftover"
            assert case["name"] == (
                twin["name"].replace("|full|", "|tied|") + "|tied-then-full"
            )
            assert be._model_keywords(twin) == dict(
                keywords, covariance_type="full"
            )
        else:
            assert case["name"].endswith("|n_mix=3")
            assert "twin" not in case
    others = [c for c in cases if c["cls"] == "GMMHMM"]
    assert {
        be._model_keywords(c)["n_mix"]
        for c in others
        if c.get("family") != "leftover"
    } == {2}


class _TypeRecordingModel:
    """Records ``covariance_type`` at each call of ``fit``."""

    def __init__(self):
        self.covariance_type = "tied"
        self.fitted_as = []

    def fit(self, X, lengths=None):
        self.fitted_as.append(self.covariance_type)
        return self


@pytest.mark.parametrize(
    "build, fitted_as",
    [("tied-then-full", ["tied", "full"]), (None, ["tied"])],
)
def test_a_tied_then_full_case_fits_as_tied_then_as_full(build, fitted_as):
    case = {"family": "leftover", "build": build, "params": None}
    model = _TypeRecordingModel()
    be._fit(_PACKAGE, model, case, np.zeros((sum(LENGTHS), NF)), LENGTHS)
    assert model.fitted_as == fitted_as
    assert model.covariance_type == fitted_as[-1]


def test_format_result_lists_exceptions_in_the_order_they_are_given():
    """The exceptions a comparison fired or swapped print in the order
    ``EXCEPTIONS`` gives them: E10 after E9, not between E1 and E2."""
    result = be.Result()
    result.ref_environment = copy.deepcopy(ENVIRONMENT)
    result.fork_environment = copy.deepcopy(ENVIRONMENT)
    for exception in ("E10", "E2", "E9", "E1"):
        result.fire(exception, "c")
    result.swapped["E12"] += 1
    ids = [
        line.split()[1]
        for line in be.format_result(result).splitlines()
        if line.startswith("exception ")
    ]
    assert ids == ["E1", "E2", "E9", "E10", "E12"]


# The cases of 0.6.0's branches reach them ------------------------------------
# These tests fit with the installed package: each asserts a value that only
# the branch its case is for gives.


def _named(family, **match):
    return [
        c
        for c in be.build_cases()
        if c.get("family") == family
        and all(c.get(k) == v for k, v in match.items())
    ]


def _fit_named(case):
    """
    Build the model of ``case`` as ``dump`` does, fit it with the installed
    package with every warning ignored, and return ``(start, model, error)``.
    """
    modules = {
        name: pytest.importorskip(f"hmmcraft.{name}")
        for name in ("hmm", "vhmm")
    }
    data = _all_data()[case["data"]]
    np.random.seed(be.GLOBAL_SEED)
    model = be.build_model(modules, case, data)
    start = copy.deepcopy(model)
    error = None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            be._fit(modules, model, case, data["X"], data["lengths"])
        except ValueError as exc:
            error = exc
    return start, model, error


def test_named_families_carry_their_release():
    """The cases of 0.6.0's branches, and those added to show a change named
    against 0.6.0, follow every other case, each family with its count,
    each case naming 0.6.0: hmmlearn's dump and an older release's leave
    them out, 0.6.0's and a build between releases run them."""
    cases = be.build_cases()
    named = [c for c in cases if c.get("family") in NAMED_FAMILIES]
    assert Counter(c["family"] for c in named) == NAMED_FAMILIES
    assert named == cases[len(cases) - len(named) :]
    assert all(c["since"] == "0.6.0" for c in named)
    assert [c for c in cases if "since" in c] == named
    for case in named:
        assert not be.runs_case(case["since"], "hmmlearn", "0.3.3")
        assert not be.runs_case(case["since"], "hmmcraft", "0.5.0")
        assert be.runs_case(case["since"], "hmmcraft", "0.6.0")
        assert be.runs_case(case["since"], "hmmcraft", FORK_BUILD)


@pytest.mark.parametrize(
    "case",
    _named("empty-state", cls="GaussianHMM"),
    ids=lambda c: c["name"],
)
def test_empty_state_keeps_its_gaussian_mean_and_covariance(case):
    """No posterior mass reaches the first state: it keeps its start mean
    and, but for tied, its start covariance, where dividing gives NaN."""
    start, model, error = _fit_named(case)
    assert error is None
    assert np.array_equal(model.means_[0], start.means_[0])
    if case["cov"] != "tied":
        assert np.array_equal(model._covars_[0], start._covars_[0])
    assert np.isfinite(model.means_).all()
    assert np.isfinite(model._covars_).all()


@pytest.mark.parametrize(
    "case",
    _named("empty-state", cls="GMMHMM", params="c")
    + _named("empty-component", prior=None),
    ids=lambda c: c["name"],
)
def test_component_without_mass_keeps_its_covariance(case):
    """A mixture component without posterior mass keeps its covariance:
    every component of the unreachable state, the zero-weight one of the
    first state."""
    start, model, error = _fit_named(case)
    assert error is None
    kept = (0,) if case["start"] == "unreachable" else (0, 1)
    assert np.array_equal(
        np.asarray(model.covars_)[kept], np.asarray(start.covars_)[kept]
    )
    assert np.isfinite(model.covars_).all()


@pytest.mark.parametrize(
    "case",
    _named("empty-component", prior="weak-weights"),
    ids=lambda c: c["name"],
)
def test_weight_below_zero_is_clipped(case):
    """Under a weights_prior of 1 / n_mix the component without mass has a
    negative numerator: its weight is 0, every weight is at least 0."""
    _, model, error = _fit_named(case)
    assert error is None
    weights = np.asarray(model.weights_)
    assert weights[0, 1] == 0
    assert (weights >= 0).all()


@pytest.mark.parametrize(
    "case",
    [
        c
        for c in _named("empty-state")
        if c["cls"] == "PoissonHMM" or c["params"] is None
    ],
    ids=lambda c: c["name"],
)
def test_fit_left_not_finite_raises_once_its_loop_ends(case):
    """A fit whose M-steps leave a value that is not finite raises after
    its loop, every iteration run; one whose E-step cannot use them (a
    full or tied mixture) raises there, at the second iteration, naming
    the value and that E-step, with the E-step's error as its cause."""
    _, model, error = _fit_named(case)
    assert error is not None
    if case["cov"] in ("full", "tied"):
        assert re.search(
            r"^\w+ was not finite \(NaN or infinite\) after the M-step of "
            r"iteration 1; fit ended in the E-step of iteration 2\.$",
            str(error),
        )
        assert isinstance(error.__cause__, ValueError)
        assert len(model.monitor_.history) == 1
    else:
        assert "not finite (NaN or infinite) after the M-step" in str(error)
        assert len(model.monitor_.history) == be.N_ITER


@pytest.mark.parametrize("case", _named("kept-rows"), ids=lambda c: c["name"])
def test_kept_rows_keep_the_start_rows_of_the_state_without_mass(case):
    """The first state of a ``CategoricalHMM`` case gets no posterior mass:
    it keeps its start rows of ``transmat_`` and ``emissionprob_``, the rows
    E17 excuses, and the fit returns."""
    start, model, error = _fit_named(case)
    assert error is None
    for name in ("transmat_", "emissionprob_"):
        row = np.asarray(getattr(model, name))[0]
        assert row.tobytes() == np.asarray(getattr(start, name))[0].tobytes()
        assert row.tobytes() == be._e17_start(name)[0].tobytes()


@pytest.mark.parametrize(
    "case", _named("per-state-prior"), ids=lambda c: c["name"]
)
def test_poisson_prior_of_one_entry_per_state_is_a_column(case):
    """The prior's entries, one per state and unequal, are read per state:
    the fit equals, to the bit, the fit given them as a column."""
    _, model, error = _fit_named(case)
    assert error is None
    hmm = pytest.importorskip("hmmcraft.hmm")
    data = _all_data()[case["data"]]
    np.random.seed(be.GLOBAL_SEED)
    column = be.build_model({"hmm": hmm}, case, data)
    column.lambdas_prior = np.reshape(column.lambdas_prior, (-1, 1))
    column.lambdas_weight = np.reshape(column.lambdas_weight, (-1, 1))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        column.fit(data["X"], data["lengths"])
    assert len(set(np.asarray(model.lambdas_prior))) == be.N_COMPONENTS
    assert np.asarray(model.lambdas_).tobytes() == (
        np.asarray(column.lambdas_).tobytes()
    )


@pytest.mark.parametrize("case", _named("kept-means"), ids=lambda c: c["name"])
def test_kept_means_fit_replaces_an_unusable_scale(case, monkeypatch):
    """A variational fit with "c" but not "m" replaces at least one
    M-step's scales by the update about the kept means."""
    vhmm = pytest.importorskip("hmmcraft.vhmm")
    name = (
        "_full_scales_about_means"
        if case["cov"] == "full"
        else "_diagonal_scales_about_means"
    )
    calls = []
    original = getattr(vhmm, name)

    def counted(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(vhmm, name, counted)
    _, _, error = _fit_named(case)
    assert error is None
    assert calls


def test_a_fitted_model_records_a_stop_reason_the_rule_accepts():
    """
    With the package installed, a fitted model's recorded arrays hold
    ``stop_reason_`` as a 0-d string (not an object array), the value the
    rule recomputes from its history, count and parameters. Skipped
    without the package, or with a build that sets no ``stop_reason_``.
    """
    hmm = pytest.importorskip("hmmcraft.hmm")
    model = hmm.GaussianHMM(n_components=2, n_iter=5, random_state=0)
    X = np.random.RandomState(0).standard_normal((40, 1))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.fit(X)
    if "stop_reason_" not in vars(model):
        pytest.skip("this build of the package sets no stop_reason_")
    arrays = be._model_arrays(model)
    value = arrays["stop_reason_"]
    assert value.dtype.kind == "U"
    assert value.shape == ()
    assert value.item() == model.stop_reason_
    fork = {
        "meta": {"name": "c", "kind": "fit"},
        "arrays": arrays,
        "errors": {},
        "params": be._params_json(model),
    }
    case = be._Case("c", fork, fork, (), be.Result())
    assert be._stop_reason_problem(case, value) is None
