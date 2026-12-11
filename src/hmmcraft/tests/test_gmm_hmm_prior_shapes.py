import pickle
import re

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from sklearn.base import clone

from ..hmm import GMMHMM
from .test_gmm_hmm_new import prep_params

# n_components and n_mix as in test_gmm_hmm_new.py, n_features as in the
# data of test_gmm_hmm_multisequence.py: pairwise different, so that an
# array sized for one of them cannot broadcast along another.
NC, NM, NF = 3, 2, 4
COVARIANCE_TYPES = ["spherical", "diag", "full", "tied"]
# the shape the M-step uses for each prior
FITTED_SHAPES = {
    "weights_prior": dict.fromkeys(COVARIANCE_TYPES, (NC, NM)),
    "means_prior": dict.fromkeys(COVARIANCE_TYPES, (NC, NM, NF)),
    "means_weight": dict.fromkeys(COVARIANCE_TYPES, (NC, NM)),
    "covars_prior": {
        "spherical": (NC, NM),
        "diag": (NC, NM, NF),
        "full": (NC, NM, NF, NF),
        "tied": (NC, NF, NF),
    },
    "covars_weight": {
        "spherical": (NC, NM),
        "diag": (NC, NM, NF),
        "full": (NC, NM),
        "tied": (NC,),
    },
}
# the number each prior is set to: covars_prior as in test_gmm_hmm.py, the
# weights as in test_fit_with_priors of test_gaussian_hmm.py
NUMBERS = {
    "weights_prior": 2.0,
    "means_prior": 1.0,
    "means_weight": 2.0,
    "covars_prior": 1.0,
    "covars_weight": 2.0,
}


def _model(covariance_type, **priors):
    """A model with the start of test_gmm_hmm_new.py and no k-means."""
    prng = np.random.RandomState(14)
    covars, means, startprob, transmat, weights = prep_params(
        NC, NM, NF, covariance_type, 10, 15, prng
    )
    h = GMMHMM(
        NC,
        NM,
        covariance_type=covariance_type,
        init_params="",
        n_iter=1,
        random_state=0,
        **priors,
    )
    h.startprob_, h.transmat_, h.weights_ = startprob, transmat, weights
    h.means_, h.covars_ = means, covars
    return h, prng


def _model_and_sample(covariance_type, **priors):
    """
    The model of _model with *priors*, and a seeded sample drawn by a model
    without priors: sample() broadcasts the priors too.
    """
    h, prng = _model(covariance_type)
    X, _ = h.sample(200, random_state=prng)
    h, _ = _model(covariance_type, **priors)
    return h, X


def _fit(covariance_type, **priors):
    """One EM iteration from a fixed start on a seeded sample."""
    h, X = _model_and_sample(covariance_type, **priors)
    return h.fit(X)


def _value(covariance_type, prior, shape):
    """
    The prior's number for shape (), else an array of that shape with a
    different value along each axis; for "full" and "tied" covars_prior,
    symmetric positive definite matrices.
    """
    number = NUMBERS[prior]
    if shape == ():
        return number
    if prior == "covars_prior" and covariance_type in ("full", "tied"):
        lead = shape[:-2]
        scale = number + np.arange(np.prod(lead)).reshape(lead) / 10
        return scale[..., None, None] * (np.eye(NF) + 0.5)
    return number + np.arange(np.prod(shape)).reshape(shape) / 10


def _others(prior):
    # means_prior has no effect while means_weight is 0, its default
    return (
        {"means_weight": NUMBERS["means_weight"]}
        if prior == "means_prior"
        else {}
    )


# (covariance_type, prior, shape) of each documented form; () is a number
PER_MIX = [(), (NM,), (NC, 1), (NC, NM)]
PER_FEATURE = [(), (NF,), (NM, 1), (NC, 1, 1), (NM, NF), (NC, NM, NF)]
DOCUMENTED = [
    *[
        (ct, prior, shape)
        for ct in COVARIANCE_TYPES
        for prior, shapes in [
            ("weights_prior", PER_MIX),
            ("means_prior", PER_FEATURE),
            ("means_weight", PER_MIX),
        ]
        for shape in shapes
    ],
    *[
        ("spherical", prior, shape)
        for prior in ["covars_prior", "covars_weight"]
        for shape in PER_MIX
    ],
    *[
        ("diag", prior, shape)
        for prior in ["covars_prior", "covars_weight"]
        for shape in PER_FEATURE
    ],
    *[
        ("full", "covars_prior", shape)
        for shape in [(), (NF, NF), (NM, NF, NF), (NC, NM, NF, NF)]
    ],
    *[("full", "covars_weight", shape) for shape in PER_MIX],
    *[
        ("tied", "covars_prior", shape)
        for shape in [(), (NF, NF), (NC, NF, NF)]
    ],
    *[("tied", "covars_weight", shape) for shape in [(), (NC,)]],
]


@pytest.mark.parametrize(
    "covariance_type, prior, shape",
    DOCUMENTED,
    ids=lambda v: str(v).replace(" ", ""),
)
def test_documented_prior_form_fits_as_its_broadcast(
    covariance_type, prior, shape
):
    """
    Each documented form of a prior fits, and gives the fit of the form
    broadcast to the shape the M-step uses, which the model accepts too.
    """
    value = _value(covariance_type, prior, shape)
    others = _others(prior)
    h = _fit(covariance_type, **others, **{prior: value})
    fitted_shape = FITTED_SHAPES[prior][covariance_type]
    ref = _fit(
        covariance_type,
        **others,
        **{prior: np.broadcast_to(value, fitted_shape)},
    )
    assert_array_equal(h.weights_, ref.weights_)
    assert_array_equal(h.means_, ref.means_)
    assert_array_equal(h.covars_, ref.covars_)


@pytest.mark.parametrize(
    "covariance_type, prior",
    [
        *[(ct, "means_weight") for ct in COVARIANCE_TYPES],
        ("spherical", "covars_prior"),
        ("spherical", "covars_weight"),
        ("full", "covars_weight"),
    ],
)
def test_n_mix_array_gives_one_value_per_mixture_component(
    covariance_type, prior
):
    """
    An array of shape (n_mix,) applies its entry j to mixture component j
    of every state: after one iteration from the same start, component j
    has the parameters of the fit with the number in entry j.
    """
    entries = NUMBERS[prior] + np.arange(NM)
    h = _fit(covariance_type, **{prior: entries})
    for j, number in enumerate(entries):
        ref = _fit(covariance_type, **{prior: number})
        assert_array_equal(h.means_[:, j], ref.means_[:, j])
        if covariance_type != "tied":  # one covariance for all components
            assert_array_equal(h.covars_[:, j], ref.covars_[:, j])


@pytest.mark.parametrize(
    "covariance_type, prior, shape",
    [
        *[
            ("diag", prior, (NC, 1))
            for prior in ["weights_prior", "means_weight"]
        ],
        ("diag", "means_prior", (NC, 1, 1)),
        ("spherical", "covars_prior", (NC, 1)),
        ("diag", "covars_prior", (NC, 1, 1)),
        ("spherical", "covars_weight", (NC, 1)),
        ("diag", "covars_weight", (NC, 1, 1)),
        ("full", "covars_weight", (NC, 1)),
        ("tied", "covars_weight", (NC,)),
    ],
    ids=lambda v: str(v).replace(" ", ""),
)
def test_prior_column_gives_one_value_per_state(covariance_type, prior, shape):
    """
    A column of shape (n_components, 1) or (n_components, 1, 1), or for
    "tied" covars_weight an array of shape (n_components,), applies its
    entry k to state k: after one iteration from the same start, state k
    has the parameters of the fit with the number in entry k.
    """
    entries = NUMBERS[prior] + np.arange(NC)
    h = _fit(
        covariance_type, **_others(prior), **{prior: entries.reshape(shape)}
    )
    for k, number in enumerate(entries):
        ref = _fit(covariance_type, **_others(prior), **{prior: number})
        assert_array_equal(h.weights_[k], ref.weights_[k])
        assert_array_equal(h.means_[k], ref.means_[k])
        assert_array_equal(h.covars_[k], ref.covars_[k])


# (covariance_type, prior, shape) of forms that raise ValueError
RAISES = [
    # (n_mix,), which the docstring gave every prior before
    *[(ct, "means_prior", (NM,)) for ct in COVARIANCE_TYPES],
    *[(ct, "covars_prior", (NM,)) for ct in ["diag", "full", "tied"]],
    *[(ct, "covars_weight", (NM,)) for ct in ["diag", "tied"]],
    # (n_components,) where the M-step shape is (n_components, n_mix)
    *[
        (ct, prior, (NC,))
        for ct in COVARIANCE_TYPES
        for prior in ["weights_prior", "means_weight"]
    ],
    ("spherical", "covars_prior", (NC,)),
    ("spherical", "covars_weight", (NC,)),
    ("full", "covars_weight", (NC,)),
]


@pytest.mark.parametrize(
    "covariance_type, prior, shape",
    RAISES,
    ids=lambda v: str(v).replace(" ", ""),
)
def test_undocumented_prior_shape_raises(covariance_type, prior, shape):
    """
    With n_components, n_mix and n_features pairwise different, an array
    of shape (n_mix,) raises ValueError for every prior whose M-step shape
    does not end in n_mix, and an array of shape (n_components,) for every
    prior whose M-step shape is (n_components, n_mix). The error names the
    prior and the shape the M-step reads it with.
    """
    message = (
        f"{prior} must broadcast to shape "
        f"{FITTED_SHAPES[prior][covariance_type]}, actual shape: {shape}"
    )
    with pytest.raises(ValueError, match=f"^{re.escape(message)}$") as info:
        _fit(covariance_type, **{prior: np.full(shape, NUMBERS[prior])})
    assert info.type is ValueError


# (covariance_type, prior, shape) of a prior set on a fitted model
PREDICTED_WITH = [
    ("diag", "weights_prior", (NC,)),
    ("diag", "means_prior", (NM,)),
    ("diag", "means_weight", (NC,)),
    ("full", "covars_prior", (NM,)),
    ("tied", "covars_weight", (NM,)),
]


@pytest.mark.parametrize(
    "covariance_type, prior, shape",
    PREDICTED_WITH,
    ids=lambda v: str(v).replace(" ", ""),
)
def test_prediction_names_a_prior_that_does_not_broadcast(
    covariance_type, prior, shape
):
    """
    A fitted model given a prior that does not broadcast to the shape the
    M-step reads it with raises, in score, decode (both algorithms),
    predict_proba and sample, a ValueError naming the prior.
    """
    h, X = _model_and_sample(covariance_type)
    h.fit(X)
    setattr(h, prior, np.full(shape, NUMBERS[prior]))
    message = (
        f"{prior} must broadcast to shape "
        f"{FITTED_SHAPES[prior][covariance_type]}, actual shape: {shape}"
    )
    calls = [
        lambda: h.score(X),
        lambda: h.decode(X, algorithm="viterbi"),
        lambda: h.decode(X, algorithm="map"),
        lambda: h.predict_proba(X),
        lambda: h.sample(5, random_state=0),
    ]
    for call in calls:
        with pytest.raises(
            ValueError, match=f"^{re.escape(message)}$"
        ) as info:
            call()
        assert info.type is ValueError


# Values that are not numbers or arrays of numbers, each of shape () or
# with no shape (the ragged sequence), so no shape test fires first.
NOT_NUMBERS = [
    ("None", None),
    ("str", "2.0"),
    ("bytes", b"2"),
    ("complex", 1j),
    ("object-None", np.array(None, dtype=object)),
    ("ragged", [[1.0], [1.0, 2.0]]),
]
NOT_NUMBERS_ROWS = [
    pytest.param(name, value, id=f"{name}-{label}")
    for name in NUMBERS
    for label, value in NOT_NUMBERS
    # None is the default of a covariance prior
    if not (value is None and name in ("covars_prior", "covars_weight"))
]


def _not_numbers(name, value):
    return f"{name} must be a number or an array of numbers, got {value!r}"


@pytest.mark.parametrize("name, value", NOT_NUMBERS_ROWS)
@pytest.mark.parametrize("covariance_type", ["diag", "full"])
@pytest.mark.parametrize("n_iter", [0, 1], ids=lambda n: f"n_iter{n}")
def test_fit_refuses_a_prior_that_is_not_numbers(
    n_iter, covariance_type, name, value
):
    """
    With every parameter in params, fit raises a ValueError naming a prior
    that is not a number or an array of numbers, whatever n_iter is:
    before the first iteration, so the start is left as it was, and the
    prior is the object given.
    """
    h, X = _model_and_sample(covariance_type, **{name: value})
    h.n_iter = n_iter
    start = {attribute: np.copy(getattr(h, attribute)) for attribute in START}
    message = _not_numbers(name, value)
    with pytest.raises(ValueError, match=f"^{re.escape(message)}$") as info:
        h.fit(X)
    assert info.type is ValueError
    for attribute in START:
        assert_array_equal(getattr(h, attribute), start[attribute])
    assert getattr(h, name) is value


def _above_zero(minimum):
    return f"weights_prior must be above 0, got a minimum of {minimum}"


FINITE = "weights_prior must contain only finite values"
WEIGHTS_PRIOR_REFUSED = [
    pytest.param(0.0, _above_zero("0"), id="zero"),
    pytest.param(-0.0, _above_zero("-0"), id="negative-zero"),
    pytest.param(-1.0, _above_zero("-1"), id="negative"),
    pytest.param(False, _above_zero("0"), id="False"),
    pytest.param(np.array([2.0, 0.0]), _above_zero("0"), id="n_mix-zero"),
    pytest.param(
        np.array([[1.0], [-0.5], [2.0]]),
        _above_zero("-0.5"),
        id="column-negative",
    ),
    pytest.param(np.nan, FINITE, id="nan"),
    pytest.param(np.inf, FINITE, id="inf"),
    pytest.param(-np.inf, FINITE, id="-inf"),
    pytest.param(np.array([[1.0], [np.nan], [2.0]]), FINITE, id="column-nan"),
]


@pytest.mark.parametrize("value, message", WEIGHTS_PRIOR_REFUSED)
@pytest.mark.parametrize("n_iter", [0, 1], ids=lambda n: f"n_iter{n}")
def test_fit_refuses_a_weights_prior_not_finite_or_above_zero(
    n_iter, value, message
):
    """
    With "w" in params, fit raises a ValueError naming weights_prior when
    an entry is NaN, an infinity, 0 or below 0, whatever n_iter is: before
    the first iteration, so the start is left as it was.
    """
    h, X = _model_and_sample("diag", weights_prior=value)
    h.n_iter = n_iter
    start = {attribute: np.copy(getattr(h, attribute)) for attribute in START}
    with pytest.raises(ValueError, match=f"^{re.escape(message)}$") as info:
        h.fit(X)
    assert info.type is ValueError
    for attribute in START:
        assert_array_equal(getattr(h, attribute), start[attribute])
    assert h.weights_prior is value


@pytest.mark.parametrize(
    "value, broadcast",
    [
        pytest.param(np.nextafter(0.0, 1.0), None, id="smallest-subnormal"),
        pytest.param(0.5, np.full((NC, NM), 0.5), id="half"),
        pytest.param(True, None, id="True"),
        pytest.param(np.array([0.25, 0.75]), None, id="n_mix-below-one"),
    ],
)
def test_fit_accepts_a_weights_prior_above_zero(value, broadcast):
    """
    A weights_prior whose entries are above 0, below 1 included, fits:
    with n_iter=0 the start is returned as it was, and 0.5 gives, after
    one iteration, the fit of the array it broadcasts to.
    """
    h, X = _model_and_sample("diag", weights_prior=value)
    h.n_iter = 0
    start = {attribute: np.copy(getattr(h, attribute)) for attribute in START}
    assert h.fit(X) is h
    for attribute in START:
        assert_array_equal(getattr(h, attribute), start[attribute])
    if broadcast is not None:
        h, X = _model_and_sample("diag", weights_prior=value)
        ref, _ = _model_and_sample("diag", weights_prior=broadcast)
        assert _fit_state(h.fit(X), X) == _fit_state(ref.fit(X), X)


PRIORS = list(NUMBERS)


def _identity(covariance_type, n_components, n_mix, n_features):
    """Identity covariances of a model, in the shape of its type."""
    eye = np.eye(n_features)
    return {
        "full": np.tile(eye, (n_components, n_mix, 1, 1)),
        "tied": np.tile(eye, (n_components, 1, 1)),
        "diag": np.ones((n_components, n_mix, n_features)),
        "spherical": np.ones((n_components, n_mix)),
    }[covariance_type]


def _started(covariance_type, means, **priors):
    """
    A model with ``init_params="st"``, equal mixture weights, *means* and
    identity covariances.
    """
    nc, nm, nf = means.shape
    h = GMMHMM(
        nc,
        nm,
        covariance_type=covariance_type,
        init_params="st",
        random_state=0,
        **priors,
    )
    h.weights_ = np.full((nc, nm), 1 / nm)
    h.means_ = means
    h.covars_ = _identity(covariance_type, nc, nm, nf)
    return h


def _fit_bytes(model, X):
    """The fitted arrays, the five priors and the score, as bytes."""
    arrays = {
        name: value
        for name, value in vars(model).items()
        if name.endswith("_") and name not in ("monitor_", "state_occupancy_")
    }
    arrays.update({name: getattr(model, name) for name in PRIORS})
    arrays["score"] = model.score(X)
    return {
        name: (np.asarray(v).dtype.str, np.shape(v), np.asarray(v).tobytes())
        for name, v in arrays.items()
    }


def test_type_change_after_a_refusal_fits_as_a_new_model():
    """
    A ``tied`` model refused on ``X`` of another width, then changed to
    ``full`` with parameters of that width, fits as a new ``full`` model
    with those parameters: its ``covars_weight`` is the ``full`` default
    for four features, ``-(1 + 4 + 1)``, not the ``tied`` one,
    ``-(n_mix + 4 + 1)``.
    """
    rs = np.random.RandomState(0)
    model = _started("tied", rs.normal(size=(1, 2, 3)))
    X4 = rs.normal(size=(50, 4))
    with pytest.raises(
        ValueError,
        match=re.escape(
            "means_ must have shape (n_components, n_mix, n_features)"
        ),
    ):
        model.fit(X4)
    means = rs.normal(size=(1, 2, 4))
    model.covariance_type = "full"
    model.means_ = means
    model.covars_ = np.tile(np.eye(4), (1, 2, 1, 1))
    model.fit(X4)
    expected = _started("full", means).fit(X4)
    assert _fit_bytes(model, X4) == _fit_bytes(expected, X4)
    with_default = _started(
        "full", means, covars_prior=0.0, covars_weight=-6.0
    ).fit(X4)
    assert (
        _fit_bytes(model, X4)["covars_"]
        == (_fit_bytes(with_default, X4)["covars_"])
    )


@pytest.mark.parametrize("covariance_type", ["full", "tied"])
def test_refit_at_another_width_fits_as_a_new_model(covariance_type):
    """
    A model refused on one column, given ``n_features`` of its means and
    fitted on ``X`` of that width, fits as a new model: its covariance
    priors are the defaults for that width, not for the refused one.
    """
    rs = np.random.RandomState(0)
    means = rs.normal(size=(2, 2, 3))
    model = _started(covariance_type, means)
    X1 = rs.normal(size=(50, 1))
    X3 = rs.normal(size=(50, 3))
    with pytest.raises(
        ValueError,
        match=re.escape(
            "means_ must have shape (n_components, n_mix, n_features)"
        ),
    ):
        model.fit(X1)
    model.n_features = 3
    model.fit(X3)
    expected = _started(covariance_type, means).fit(X3)
    assert _fit_bytes(model, X3) == _fit_bytes(expected, X3)


@pytest.mark.parametrize(
    "covariance_type, n_mix, X_width, priors, error",
    [
        ("full", 2, 4, {}, ValueError),
        ("tied", 2, 4, {}, ValueError),
        ("diag", 2, 4, {}, ValueError),
        ("spherical", 2, 4, {}, ValueError),
        ("diag", 2, 3, {"means_prior": np.zeros(5)}, ValueError),
        # the start counts the parameters of each known type
        ("bogus", 2, 3, {}, KeyError),
        # scikit-learn's KMeans refuses n_clusters=0
        ("diag", 0, 3, {}, ValueError),
    ],
    ids=[
        "full-width",
        "tied-width",
        "diag-width",
        "spherical-width",
        "diag-means_prior",
        "bogus-type",
        "diag-no-mixture-component",
    ],
)
def test_refused_fit_leaves_the_covariance_priors_as_passed(
    covariance_type, n_mix, X_width, priors, error
):
    """
    A ``fit`` refused, on the width of ``X`` or by another prior, leaves a
    ``None`` ``covars_prior`` and ``covars_weight`` ``None`` and the other
    priors as the objects passed, and keeps no priors broadcast for the
    refused call; the caller gets the error of the refusal.
    """
    rs = np.random.RandomState(0)
    means = rs.normal(size=(2, 2, 3))
    valid = "diag" if covariance_type == "bogus" else covariance_type
    model = _started(valid, means, **priors)
    model.covariance_type = covariance_type
    model.n_mix = n_mix
    passed = {name: getattr(model, name) for name in PRIORS}
    with pytest.raises(error):
        model.fit(rs.normal(size=(50, X_width)))
    assert model.covars_prior is None
    assert model.covars_weight is None
    for name in PRIORS:
        assert getattr(model, name) is passed[name]
    assert "_broadcast_priors" not in vars(model)


# The model of the issue's example: two states, two mixture components and
# the seeded k-means start.
def _seeded(covariance_type, **keywords):
    """A model with the default start, seeded."""
    return GMMHMM(
        2,
        2,
        covariance_type=covariance_type,
        n_iter=5,
        random_state=0,
        **keywords,
    )


def _normal(n_features):
    """50 rows of standard normal samples, seeded."""
    return np.random.RandomState(0).normal(size=(50, n_features))


@pytest.mark.parametrize("form", ["defaults", "numbers", "arrays"])
@pytest.mark.parametrize("covariance_type", COVARIANCE_TYPES)
def test_fit_leaves_the_priors_as_passed(covariance_type, form):
    """
    ``fit`` leaves each of the five priors as the object passed, an array
    with its bytes, and ``get_params()`` returns it: a ``None``
    ``covars_prior`` or ``covars_weight`` stays ``None``. Given as the
    defaults, as numbers, and as arrays of the shapes the M-step reads.
    """
    if form == "defaults":
        priors = {}
    elif form == "numbers":
        priors = dict(NUMBERS)
    else:
        priors = {
            name: _value(
                covariance_type, name, FITTED_SHAPES[name][covariance_type]
            )
            for name in PRIORS
        }
    h, X = _model_and_sample(covariance_type, **priors)
    before = h.get_params()
    arrays = {
        name: before[name].tobytes()
        for name in PRIORS
        if isinstance(before[name], np.ndarray)
    }
    h.fit(X)
    after = h.get_params()
    for name in PRIORS:
        assert after[name] is before[name], name
        assert getattr(h, name) is before[name], name
    for name, data in arrays.items():
        assert after[name].tobytes() == data, name
    if form == "defaults":
        assert h.covars_prior is None
        assert h.covars_weight is None


@pytest.mark.parametrize(
    "change", [{"n_components": 3}, {"n_mix": 3}], ids=lambda c: next(iter(c))
)
@pytest.mark.parametrize("covariance_type", COVARIANCE_TYPES)
def test_a_clone_with_another_n_components_or_n_mix_fits(
    covariance_type, change
):
    """
    A clone of a fitted model given another ``n_components`` or ``n_mix``
    fits, byte for byte, as a new model given them.
    """
    X = _normal(3)
    fitted = _seeded(covariance_type).fit(X)
    model = clone(fitted)
    assert isinstance(model, GMMHMM)
    model.set_params(**change).fit(X)
    expected = _seeded(covariance_type).set_params(**change).fit(X)
    assert _fit_bytes(model, X) == _fit_bytes(expected, X)


@pytest.mark.parametrize(
    "first, then, n_features",
    [
        ({"covariance_type": "tied"}, {"covariance_type": "full"}, 3),
        ({"covariance_type": "tied"}, {"n_mix": 3}, 3),
        ({"covariance_type": "spherical"}, {"covariance_type": "diag"}, 2),
    ],
    ids=["tied-then-full", "tied-then-n_mix", "spherical-then-diag"],
)
def test_fit_under_another_covariance_type_takes_its_defaults(
    first, then, n_features
):
    """
    A fitted model whose ``covariance_type`` or ``n_mix`` is changed fits
    again, byte for byte, as a new model given the changed values: the
    ``None`` covariance priors take the defaults of the model as it is at
    that ``fit``, not those of the first.
    """
    X = _normal(n_features)
    covariance_type = first["covariance_type"]
    model = _seeded(covariance_type).fit(X)
    model.set_params(**then)
    model.fit(X)
    expected = _seeded(covariance_type).set_params(**then).fit(X)
    assert _fit_bytes(model, X) == _fit_bytes(expected, X)


# The arrays an earlier version's fit stored in the five priors of
# _seeded("full") on three features: the defaults broadcast to the shapes
# the M-step reads.
STORED_PRIORS = {
    "weights_prior": np.ones((2, 2)),
    "means_prior": np.zeros((2, 2, 3)),
    "means_weight": np.zeros((2, 2)),
    "covars_prior": np.zeros((2, 2, 3, 3)),
    "covars_weight": np.full((2, 2), -(1.0 + 3 + 1.0)),
}


def test_a_state_holding_broadcast_priors_loads_and_refits_as_before():
    """
    A fitted model pickled by an earlier version holds its priors as the
    arrays its ``fit`` stored. It loads with no attribute added, predicts
    as the model it was pickled from, and fits as a new model given those
    arrays, which fits as one given the defaults.
    """
    X = _normal(3)
    fitted = _seeded("full").fit(X)
    state = pickle.loads(pickle.dumps(fitted)).__getstate__()
    state.pop("_broadcast_priors", None)
    state.update({name: value.copy() for name, value in STORED_PRIORS.items()})
    loaded = GMMHMM.__new__(GMMHMM)
    loaded.__setstate__(dict(state))
    assert vars(loaded).keys() == state.keys()
    assert _prediction_bytes(loaded, X) == _prediction_bytes(fitted, X)
    loaded.fit(X)
    expected = _seeded("full", **STORED_PRIORS).fit(X)
    assert _fit_bytes(loaded, X) == _fit_bytes(expected, X)
    assert _fit_state(loaded, X) == _fit_state(fitted, X)


# the row of the reported example, (n_features,), and a value per state
ROW = np.array([1.0, 2.0, 3.0, 4.0])
PER_STATE = np.arange(12.0).reshape(NC, 1, NF)


def _distinct(shape):
    """Distinct values, so the matrices of the broadcast are not symmetric."""
    return 0.1 * (1 + np.arange(np.prod(shape)).reshape(shape))


def _shape_id(covariance_type, value):
    dims = "x".join(map(str, np.shape(value)))
    return f"{covariance_type}-shape-{dims}"


# the parameters of the start, which a refused fit leaves as they were
START = ["weights_", "means_", "covars_"]
ASYMMETRIC = [
    ("full", ROW),
    ("tied", ROW),
    ("tied", PER_STATE),
    *[(ct, _distinct((NF, 1))) for ct in ["full", "tied"]],
    *[
        ("full", _distinct(shape))
        for shape in [(NF, NF), (NM, NF, NF), (NC, NM, NF, NF)]
    ],
    *[("tied", _distinct(shape)) for shape in [(NF, NF), (NC, NF, NF)]],
]


@pytest.mark.parametrize("n_iter", [0, 1], ids=lambda n: f"n_iter{n}")
@pytest.mark.parametrize(
    "covariance_type, value",
    ASYMMETRIC,
    ids=[_shape_id(ct, value) for ct, value in ASYMMETRIC],
)
def test_asymmetric_covars_prior_raises(covariance_type, value, n_iter):
    """
    With "full" or "tied" and "c" in params, fit raises ValueError naming
    covars_prior when the prior, broadcast to the shape of covars_, is not
    symmetric, whatever n_iter is: before the first iteration, so the
    start is left as it was, and the prior is the object given.
    """
    h, X = _model_and_sample(covariance_type, covars_prior=value)
    h.n_iter = n_iter
    start = {name: np.copy(getattr(h, name)) for name in START}
    message = (
        "covars_prior must be symmetric with "
        f'covariance_type="{covariance_type}"'
    )
    with pytest.raises(ValueError, match=f"^{re.escape(message)}$"):
        h.fit(X)
    for name in START:
        assert_array_equal(getattr(h, name), start[name])
    assert h.covars_prior is value


def _symmetric_matrices(lead):
    """Symmetric positive definite matrices, a different scale for each."""
    scale = 1.0 + np.arange(np.prod(lead)).reshape(lead) / 10
    return scale[..., None, None] * (np.eye(NF) + 0.5)


SYMMETRIC_UNDOCUMENTED = [
    ("tied", np.full(NF, 2.0)),
    ("tied", (1.0 + np.arange(NC)).reshape(NC, 1, 1)),
    ("tied", _symmetric_matrices((1,))),
    ("full", _symmetric_matrices((1,))),
    ("full", _symmetric_matrices((NC, 1))),
    ("full", (1.0 + np.arange(NC * NM)).reshape(NC, NM, 1, 1)),
]


@pytest.mark.parametrize(
    "covariance_type, value",
    SYMMETRIC_UNDOCUMENTED,
    ids=[_shape_id(ct, value) for ct, value in SYMMETRIC_UNDOCUMENTED],
)
def test_symmetric_covars_prior_of_an_undocumented_shape_fits_as_its_broadcast(
    covariance_type, value
):
    """
    A "full" or "tied" covars_prior of a shape the constructor does not
    document, whose broadcast to the shape of covars_ is symmetric, fits,
    and gives the fit of that broadcast: symmetry decides, not the shape.
    """
    h = _fit(covariance_type, covars_prior=value)
    fitted_shape = FITTED_SHAPES["covars_prior"][covariance_type]
    ref = _fit(
        covariance_type,
        covars_prior=np.broadcast_to(value, fitted_shape),
    )
    assert_array_equal(h.weights_, ref.weights_)
    assert_array_equal(h.means_, ref.means_)
    assert_array_equal(h.covars_, ref.covars_)


@pytest.mark.parametrize("covariance_type", ["full", "tied"])
def test_covars_prior_close_to_symmetric_fits(covariance_type):
    """
    The symmetry test is np.allclose's: a covars_prior one ulp from
    symmetric fits, close to the fit of its symmetric copy.
    """
    prior = np.eye(NF) + 0.5
    moved = prior.copy()
    moved[0, 1] = np.nextafter(moved[0, 1], 1.0)
    assert not np.array_equal(moved, moved.T)
    ref = _fit(covariance_type, covars_prior=prior)
    h = _fit(covariance_type, covars_prior=moved)
    for name in START:
        assert_allclose(getattr(h, name), getattr(ref, name), rtol=1e-12)


def _fit_state(model, X):
    """The fitted arrays, the history and the score, as bytes."""
    names = ["weights_", "means_", "covars_", "transmat_", "startprob_"]
    out = {name: getattr(model, name).tobytes() for name in names}
    out["history"] = np.asarray(model.monitor_.history, float).tobytes()
    out["score"] = np.float64(model.score(X)).tobytes()
    return out


UNREAD = [
    ("diag", "stmc", "weights_prior", None),
    ("diag", "stmc", "weights_prior", -1.0),
    ("diag", "stw", "means_prior", "a"),
    ("diag", "stw", "means_weight", None),
    ("full", "stmw", "covars_prior", "a"),
    ("full", "stmw", "covars_weight", 1j),
    # asymmetric
    ("full", "stmw", "covars_prior", ROW),
    ("tied", "stmw", "covars_prior", ROW),
]


@pytest.mark.parametrize(
    "covariance_type, params, prior, value",
    UNREAD,
    ids=[
        f"{ct}-{params}-{prior}-{'x'.join(map(str, np.shape(value))) or value}"
        for ct, params, prior, value in UNREAD
    ],
)
def test_a_prior_the_m_step_does_not_read_is_not_tested(
    covariance_type, params, prior, value
):
    """
    A prior the M-step does not read under params (weights_prior without
    "w", means_prior and means_weight without "m" or "c", the covariance
    priors without "c") is not tested: one that is not a number, not
    above 0 or not symmetric gives the fit of the default prior.
    """
    h, X = _model_and_sample(covariance_type, **{prior: value})
    ref, _ = _model_and_sample(covariance_type)
    h.params = ref.params = params
    assert _fit_state(h.fit(X), X) == _fit_state(ref.fit(X), X)


def _prediction_bytes(model, X):
    """score, decode (viterbi, map), predict_proba and sample, as bytes."""
    out: dict[str, object] = {"score": np.float64(model.score(X)).tobytes()}
    for algorithm in ["viterbi", "map"]:
        logprob, states = model.decode(X, algorithm=algorithm)
        out[algorithm] = (np.float64(logprob).tobytes(), states.tobytes())
    out["predict_proba"] = model.predict_proba(X).tobytes()
    sample, states = model.sample(5, random_state=0)
    out["sample"] = (sample.tobytes(), states.tobytes())
    return out


@pytest.mark.parametrize(
    "covariance_type, value",
    [("full", ROW), ("tied", ROW), ("tied", PER_STATE)],
    ids=lambda v: v if isinstance(v, str) else "x".join(map(str, v.shape)),
)
def test_prediction_ignores_an_asymmetric_covars_prior(covariance_type, value):
    """
    A prediction does not read the priors: a fitted model gives the same
    score, decode, predict_proba and sample after an asymmetric
    covars_prior is set.
    """
    h, X = _model_and_sample(covariance_type)
    h.fit(X)
    before = _prediction_bytes(h, X)
    h.covars_prior = value
    assert _prediction_bytes(h, X) == before
