"""
The k-means start of ``GaussianHMM``, ``GMMHMM`` and
``VariationalGaussianHMM``: it runs on one thread, and takes its options
from ``kmeans_params``.

scikit-learn's k-means adds per-thread partial sums, so its result can change
with the number of threads; the seeded start does not.
"""

import inspect
import pickle
import re
from types import MappingProxyType

import numpy as np
import pytest
from sklearn.base import clone
from sklearn.cluster import KMeans
from threadpoolctl import threadpool_limits

from .. import _utils
from ..hmm import GMMHMM, GaussianHMM
from ..vhmm import VariationalGaussianHMM

COVARIANCE_TYPES = ["spherical", "diag", "full", "tied"]
CLASSES = {
    "GaussianHMM": GaussianHMM,
    "GMMHMM": GMMHMM,
    "VariationalGaussianHMM": VariationalGaussianHMM,
}
MODELS = {
    "GaussianHMM": lambda covariance_type, **kwargs: GaussianHMM(
        3, covariance_type, random_state=0, n_iter=0, **kwargs
    ),
    "GMMHMM": lambda covariance_type, **kwargs: GMMHMM(
        3,
        n_mix=2,
        covariance_type=covariance_type,
        random_state=0,
        n_iter=0,
        **kwargs,
    ),
    "VariationalGaussianHMM": lambda covariance_type, **kwargs: (
        VariationalGaussianHMM(
            3,
            covariance_type=covariance_type,
            random_state=0,
            n_iter=0,
            **kwargs,
        )
    ),
}


def _three_groups(n_samples=1200, seed=0):
    # Three groups in random order. scikit-learn's k-means shares blocks of
    # 256 rows among its threads and adds the threads' sums, so with two
    # threads or more the rows of every group are summed in parts.
    rng = np.random.RandomState(seed)
    centers = np.array([[0.0, 0.0], [4.0, 0.0], [0.0, 4.0]])
    return centers[rng.randint(3, size=n_samples)] + rng.normal(
        size=(n_samples, 2)
    )


def _start(model, covariance_type, threads, **kwargs):
    """Every attribute ``fit`` sets when it runs no iteration: the start."""
    h = MODELS[model](covariance_type, **kwargs)
    with threadpool_limits(limits=threads):
        h.fit(_three_groups())
    return {
        name: np.asarray(value)
        for name, value in vars(h).items()
        if name.endswith("_") and name != "monitor_"
    }


@pytest.mark.parametrize("threads", [2, 4])
@pytest.mark.parametrize("covariance_type", COVARIANCE_TYPES)
@pytest.mark.parametrize("model", list(MODELS))
def test_seeded_kmeans_start_is_the_one_thread_start(
    model, covariance_type, threads
):
    """
    With ``random_state`` fixed, the start at two or four threads has the
    bytes of the start at one thread, in every array it sets. Unless
    ``OMP_NUM_THREADS`` is set, scikit-learn uses no more OpenMP threads than
    the machine has cores, so on one core this test cannot fail.
    """
    one = _start(model, covariance_type, 1)
    many = _start(model, covariance_type, threads)
    assert many.keys() == one.keys()
    for name, value in one.items():
        assert many[name].dtype == value.dtype, name
        assert many[name].shape == value.shape, name
        assert many[name].tobytes() == value.tobytes(), name


# kmeans_params ---------------------------------------------------------------

KMEANS_KEYS_THE_MODEL_SETS = {"n_clusters": 3, "random_state": 0}


@pytest.mark.parametrize(
    "value, expected",
    [
        (None, {"n_init": 10}),
        ({}, {"n_init": 10}),
        ({"tol": 0.5}, {"n_init": 10, "tol": 0.5}),
        ({"n_init": 1}, {"n_init": 1}),
        (
            {"n_init": "auto", "max_iter": 5},
            {"n_init": "auto", "max_iter": 5},
        ),
        (MappingProxyType({"tol": 0.5}), {"n_init": 10, "tol": 0.5}),
    ],
    ids=["none", "empty", "tol", "n_init", "auto-and-max_iter", "mapping"],
)
def test_kmeans_options_are_n_init_10_updated_with_the_dict(value, expected):
    """A new dict: ``n_init=10`` unless the dict gives ``n_init``, every
    other key as given; the dict passed is not modified."""
    before = None if value is None else dict(value)
    options = _utils.kmeans_options(value)
    assert options == expected
    assert options is not value
    if value is not None:
        assert dict(value) == before


@pytest.mark.parametrize(
    "value",
    ["n_clusters", [("n_init", 2)], 3, True],
    ids=["str", "list", "int", "bool"],
)
def test_kmeans_options_refuse_a_value_that_is_not_a_dict(value):
    """ValueError naming the value; a string holding a refused key is
    refused as a string."""
    message = f"kmeans_params must be None or a dict, got {value!r}"
    with pytest.raises(ValueError, match=f"^{re.escape(message)}$"):
        _utils.kmeans_options(value)


@pytest.mark.parametrize(
    "value, key",
    [
        ({"n_clusters": 2}, "n_clusters"),
        ({"random_state": 0}, "random_state"),
        ({"random_state": None}, "random_state"),
        ({"random_state": 0, "n_clusters": 2}, "n_clusters"),
    ],
    ids=["n_clusters", "random_state", "random_state-none", "both"],
)
def test_kmeans_options_refuse_the_keys_the_model_sets(value, key):
    """The key is refused whatever its value; ``n_clusters`` is named
    first when both are given."""
    message = f"kmeans_params cannot contain {key!r}: the model sets it"
    with pytest.raises(ValueError, match=f"^{re.escape(message)}$"):
        _utils.kmeans_options(value)


@pytest.mark.parametrize(
    "kmeans_params", [None, {}, {"n_init": 10}], ids=["none", "empty", "ten"]
)
@pytest.mark.parametrize("covariance_type", COVARIANCE_TYPES)
@pytest.mark.parametrize("model", list(MODELS))
def test_kmeans_params_at_the_default_keep_the_start(
    model, covariance_type, kmeans_params
):
    """``None``, ``{}`` and ``{"n_init": 10}`` give the bytes of the start
    of a model built without ``kmeans_params``, in every array it sets."""
    default = _start(model, covariance_type, 1)
    given = _start(model, covariance_type, 1, kmeans_params=kmeans_params)
    assert given.keys() == default.keys()
    for name, value in default.items():
        assert given[name].dtype == value.dtype, name
        assert given[name].shape == value.shape, name
        assert given[name].tobytes() == value.tobytes(), name


@pytest.fixture
def kmeans_fits(monkeypatch):
    """The parameters of every ``KMeans`` fitted while the test runs."""
    calls = []
    original = KMeans.fit

    def fit(self, *args, **kwargs):
        calls.append(self.get_params())
        return original(self, *args, **kwargs)

    monkeypatch.setattr(KMeans, "fit", fit)
    return calls


@pytest.mark.parametrize(
    "kmeans_params",
    [None, {"n_init": 2, "max_iter": 7, "tol": 0.5}],
    ids=["none", "given"],
)
@pytest.mark.parametrize("model", list(MODELS))
def test_kmeans_params_reach_every_kmeans_of_the_start(
    kmeans_fits, model, kmeans_params
):
    """Every ``KMeans`` the start fits, ``GMMHMM``'s per-state ones
    included, gets the dict, ``n_init=10`` unless it gives one,
    scikit-learn's defaults for the rest, ``n_clusters`` from the model
    and ``random_state`` as the model holds it."""
    MODELS[model]("diag", kmeans_params=kmeans_params).fit(_three_groups())
    n_clusters = [3, 2, 2, 2] if model == "GMMHMM" else [3]
    assert [call["n_clusters"] for call in kmeans_fits] == n_clusters
    expected = {
        **KMeans().get_params(),
        **_utils.kmeans_options(kmeans_params),
        "random_state": 0,
    }
    for call, k in zip(kmeans_fits, n_clusters, strict=True):
        assert call == dict(expected, n_clusters=k)


@pytest.mark.parametrize("init_params", ["default", ""])
@pytest.mark.parametrize("key", list(KMEANS_KEYS_THE_MODEL_SETS))
@pytest.mark.parametrize("model", list(MODELS))
def test_fit_refuses_kmeans_params_with_a_key_the_model_sets(
    model, key, init_params
):
    """ValueError naming the key, whatever ``init_params`` says, before
    the start draws from ``random_state`` or sets anything."""
    h = MODELS[model](
        "diag", kmeans_params={key: KMEANS_KEYS_THE_MODEL_SETS[key]}
    )
    random_state = np.random.RandomState(0)
    h.set_params(random_state=random_state)
    if init_params != "default":
        h.set_params(init_params=init_params)
    message = f"kmeans_params cannot contain {key!r}: the model sets it"
    with pytest.raises(ValueError, match=f"^{re.escape(message)}$"):
        h.fit(_three_groups())
    assert random_state.randint(2**31) == np.random.RandomState(0).randint(
        2**31
    )
    assert [n for n in vars(h) if n.endswith("_") and n != "monitor_"] == []


@pytest.mark.parametrize("model", list(MODELS))
def test_fit_passes_an_unknown_kmeans_key_to_scikit_learn(model):
    """scikit-learn refuses a key ``KMeans`` does not take."""
    h = MODELS[model]("diag", kmeans_params={"n_clusterz": 2})
    with pytest.raises(TypeError, match="n_clusterz"):
        h.fit(_three_groups())


@pytest.mark.parametrize(
    "kmeans_params", [{}, {"n_init": 2}], ids=["empty", "n_init"]
)
@pytest.mark.parametrize("model", list(MODELS))
def test_kmeans_params_is_stored_and_kept_as_given(model, kmeans_params):
    """Default None; the dict is stored as given, unchanged by ``fit``,
    read by ``get_params``, set by ``set_params`` and kept by ``clone``."""
    cls = CLASSES[model]
    assert inspect.signature(cls).parameters["kmeans_params"].default is None
    assert cls().get_params()["kmeans_params"] is None
    before = dict(kmeans_params)
    h = MODELS[model]("diag", kmeans_params=kmeans_params)
    h.fit(_three_groups())
    assert h.kmeans_params is kmeans_params
    assert kmeans_params == before
    assert h.get_params()["kmeans_params"] is kmeans_params
    assert vars(clone(h))["kmeans_params"] == before
    assert cls().set_params(kmeans_params=kmeans_params).kmeans_params is (
        kmeans_params
    )


@pytest.mark.parametrize("model", list(MODELS))
def test_fit_at_the_default_kmeans_params_leaves_the_callers_X(model):
    """With ``kmeans_params=None`` the start does not write to the array
    passed to ``fit``: its dtype and every value stay as they were."""
    X = _three_groups()
    before = X.copy()
    MODELS[model]("diag", kmeans_params=None).fit(X)
    assert X.dtype == before.dtype
    assert np.array_equal(X, before)


@pytest.mark.parametrize("model", list(MODELS))
def test_a_model_pickled_without_kmeans_params_loads_with_none(model):
    """A model pickled before ``kmeans_params`` existed loads with None and
    fits the start it fitted."""
    fitted = MODELS[model]("diag").fit(_three_groups())
    state = pickle.loads(pickle.dumps(fitted)).__getstate__()
    del state["kmeans_params"]
    cls = CLASSES[model]
    loaded = cls.__new__(cls)
    loaded.__setstate__(state)
    assert loaded.get_params()["kmeans_params"] is None
    loaded.fit(_three_groups())
    for name, value in vars(fitted).items():
        if name.endswith("_") and name != "monitor_":
            assert np.asarray(getattr(loaded, name)).tobytes() == (
                np.asarray(value).tobytes()
            ), name
