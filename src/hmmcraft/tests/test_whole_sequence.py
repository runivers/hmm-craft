import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from hmmcraft import hmm

# upstream's CategoricalHMM test model (test_categorical_hmm.py)
STARTPROB = np.array([0.6, 0.4])
TRANSMAT = np.array([[0.7, 0.3], [0.4, 0.6]])
EMISSIONPROB = np.array([[0.1, 0.4, 0.5], [0.6, 0.3, 0.1]])


def _model(implementation, algorithm="viterbi"):
    h = hmm.CategoricalHMM(
        2, algorithm=algorithm, implementation=implementation
    )
    h.n_features = 3
    h.startprob_ = STARTPROB
    h.transmat_ = TRANSMAT
    h.emissionprob_ = EMISSIONPROB
    return h


def _symbols(n_samples, seed):
    return np.random.RandomState(seed).randint(3, size=(n_samples, 1))


def _forward_filter(X):
    """P(state at t | samples 0..t), one normalised step at a time."""
    filtered = []
    alpha = STARTPROB * EMISSIONPROB[:, X[0, 0]]
    filtered.append(alpha / alpha.sum())
    for x in X[1:, 0]:
        alpha = (filtered[-1] @ TRANSMAT) * EMISSIONPROB[:, x]
        filtered.append(alpha / alpha.sum())
    return np.array(filtered)


@pytest.mark.parametrize("implementation", ["log", "scaling"])
def test_last_posterior_of_each_prefix_is_the_filtered_probability(
    implementation,
):
    """
    The last row of ``predict_proba(X[:t + 1])`` is the probability of each
    state given the samples up to ``t`` only, for every prefix.
    """
    h = _model(implementation)
    X = _symbols(30, seed=0)
    expected = _forward_filter(X)
    actual = np.array([h.predict_proba(X[: t + 1])[-1] for t in range(len(X))])
    assert_allclose(actual, expected, rtol=1e-10, atol=0)


@pytest.mark.parametrize("implementation", ["log", "scaling"])
def test_filtered_rows_are_the_filtered_probability_of_each_sequence(
    implementation,
):
    """
    ``predict_proba(X, lengths, filtered=True)`` gives, at each sample, the
    probability of each state given the samples of its sequence up to that
    sample: each sequence's rows equal a step-by-step forward filter of that
    sequence and the last row of ``predict_proba`` of each of its prefixes,
    and every row sums to 1.
    """
    h = _model(implementation)
    X = _symbols(30, seed=0)
    lengths = [12, 18]
    actual = h.predict_proba(X, lengths, filtered=True)
    assert actual.dtype == np.float64
    assert actual.shape == (30, 2)
    sequences = [X[:12], X[12:]]
    expected = np.concatenate([_forward_filter(sub) for sub in sequences])
    assert_allclose(actual, expected, rtol=1e-10, atol=0)
    prefixes = np.concatenate(
        [
            [h.predict_proba(sub[: t + 1])[-1] for t in range(len(sub))]
            for sub in sequences
        ]
    )
    assert_allclose(actual, prefixes, rtol=1e-10, atol=0)
    assert_allclose(actual.sum(axis=1), 1, rtol=1e-12)


@pytest.mark.parametrize("implementation", ["log", "scaling"])
def test_filtered_equals_smoothed_for_a_one_sample_sequence(implementation):
    """
    For a sequence of one sample, the filtered and the smoothed posteriors
    are the same probability. Under ``"log"`` they are the same bytes: the
    backward lattice of the last sample is 0, so the smoothed rows normalise
    the same values. Under ``"scaling"`` the smoothed rows go through other
    products and agree up to rounding.
    """
    h = _model(implementation)
    X = _symbols(30, seed=0)[:1]
    filtered = h.predict_proba(X, filtered=True)
    smoothed = h.predict_proba(X)
    if implementation == "log":
        assert_array_equal(filtered, smoothed)
    else:
        assert_allclose(filtered, smoothed, rtol=1e-10, atol=0)


def test_filtered_is_keyword_only():
    """``filtered`` cannot be passed by position."""
    h = _model("log")
    # A list, so that the type checker does not reject the call itself.
    args = [_symbols(5, seed=0), None, True]
    with pytest.raises(TypeError, match="positional"):
        h.predict_proba(*args)


@pytest.mark.parametrize("implementation", ["log", "scaling"])
def test_filtered_false_is_the_default(implementation):
    """
    ``filtered=False`` and no ``filtered`` give the same bytes, those of
    ``score_samples``' posteriors.
    """
    h = _model(implementation)
    X = _symbols(30, seed=0)
    explicit = h.predict_proba(X, [12, 18], filtered=False)
    default = h.predict_proba(X, [12, 18])
    _, posteriors = h.score_samples(X, [12, 18])
    for result in (explicit, default):
        assert result.dtype == posteriors.dtype
        assert result.shape == posteriors.shape
        assert result.tobytes() == posteriors.tobytes()


@pytest.mark.parametrize("implementation", ["log", "scaling"])
def test_one_state_filtered_rows_are_one(implementation):
    """
    With one state, every filtered row is exactly 1, as every smoothed row
    is: each row is divided by its own sum. The emission probabilities are
    values ``x`` for which ``x * (1 / x)`` is not 1 in float64, so a row
    multiplied by the inverse of its sum instead would not give 1.
    """
    h = hmm.CategoricalHMM(1, implementation=implementation)
    h.n_features = 3
    h.startprob_ = np.array([1.0])
    h.transmat_ = np.array([[1.0]])
    h.emissionprob_ = np.array([[0.09, 0.18, 0.73]])
    X = _symbols(30, seed=0)
    assert_array_equal(h.predict_proba(X, filtered=True), np.ones((30, 1)))


@pytest.mark.parametrize("implementation", ["log", "scaling"])
@pytest.mark.parametrize(
    "method, algorithm, kwargs",
    [
        ("predict_proba", "viterbi", {}),
        ("predict_proba", "viterbi", {"filtered": True}),
        ("predict", "viterbi", {}),
        ("predict", "map", {}),
    ],
    ids=[
        "predict_proba-viterbi",
        "predict_proba-viterbi-filtered",
        "predict-viterbi",
        "predict-map",
    ],
)
def test_each_sequence_uses_only_its_own_samples(
    implementation, method, algorithm, kwargs
):
    """
    With ``lengths``, the result for one sequence equals the result for that
    sequence alone. The two sequences are chosen so that every result
    differs when they are decoded as one sequence.
    """
    h = _model(implementation, algorithm)
    first, second = np.array([[0], [1], [1]]), np.array([[0], [0]])
    call = getattr(h, method)
    together = call(np.concatenate([first, second]), [3, 2], **kwargs)
    alone = np.concatenate([call(first, **kwargs), call(second, **kwargs)])
    assert_array_equal(together, alone)
