import numpy as np
import pytest

from fllog.partition import (
    assign_types, client_type_matrix, fit_session_types, js_divergence, partition_by_type, session_frequencies,
)
from fllog.seed import make_rng
from fllog.windows import SessionStore


def toy_store():
    seqs = [[2, 2, 3], [2, 3, 3, 3], [4, 4, 4, 5], [4, 5, 5], [2, 2, 2, 2], [5, 5, 4, 4, 4, 4]]
    lens = [len(s) for s in seqs]
    return SessionStore(np.array([e for s in seqs for e in s], dtype=np.int32), np.concatenate(([0], np.cumsum(lens))).astype(np.int64),
                        np.zeros(6, dtype=np.int8), np.array(["train"] * 6, dtype=object))


def test_event_frequency_vector_is_length_independent():
    X = session_frequencies(toy_store(), np.arange(6), vocab_size=6)
    assert np.allclose(X.sum(axis=1), 1.0)
    assert np.allclose(X[0], [0, 0, 2 / 3, 1 / 3, 0, 0])
    assert np.allclose(X[4], [0, 0, 1, 0, 0, 0])


def test_types_separate_content_profiles_and_are_sorted_by_size():
    rng = np.random.default_rng(0)
    A = np.abs(rng.normal([0.8, 0.2, 0, 0], 0.02, size=(300, 4)))
    B = np.abs(rng.normal([0, 0, 0.5, 0.5], 0.02, size=(100, 4)))
    X = np.vstack([A, B]).astype(np.float32)
    centers = fit_session_types(X, 2, seed=0)
    t = assign_types(X, centers)
    assert (t[:300] == 0).all() and (t[300:] == 1).all()          # T1 is the populous one
    # a new session is assigned to the nearest type
    assert assign_types(np.array([[0.1, 0, 0.45, 0.45]], dtype=np.float32), centers)[0] == 1


def setup(n=20000, n_types=5, seed=0):
    rng = np.random.default_rng(seed)
    types = rng.integers(0, n_types, size=n).astype(np.int8)
    strata = rng.integers(0, 3, size=n)                           # 0 train, 1 validation, 2 test
    return types, strata


def mean_js(owner, types, K, C):
    M = client_type_matrix(owner, types, K, C).astype(float)
    return float(np.mean([js_divergence(M[k], M.sum(axis=0)) for k in range(K) if M[k].sum() > 0]))


def test_every_session_at_exactly_one_client():
    types, strata = setup()
    for alpha in (None, 0.5, 0.1):
        owner, P, _ = partition_by_type(types, strata, 10, alpha, make_rng(0, "t"))
        assert owner.shape == types.shape and owner.min() >= 0 and owner.max() <= 9
        assert np.allclose(P.sum(axis=1), 1.0)


def test_iid_is_balanced_with_same_type_mix():
    types, strata = setup()
    owner, _, _ = partition_by_type(types, strata, 10, None, make_rng(0, "t"))
    sizes = np.bincount(owner, minlength=10)
    assert sizes.max() - sizes.min() <= 0.02 * sizes.mean()
    assert mean_js(owner, types, 10, 5) < 1e-3


def test_heterogeneity_grows_as_alpha_decreases():
    types, strata = setup()
    js = {a: np.mean([mean_js(partition_by_type(types, strata, 10, a, make_rng(s, "t"))[0], types, 10, 5) for s in range(5)]) for a in (None, 100.0, 0.5, 0.1)}
    assert js[None] < js[100.0] < js[0.5] < js[0.1]
    assert js[0.1] > 0.3


def test_test_set_has_same_mix_as_training():
    types, strata = setup(n=60000)
    owner, _, _ = partition_by_type(types, strata, 10, 0.5, make_rng(0, "t"))
    train = client_type_matrix(owner[strata == 0], types[strata == 0], 10, 5).astype(float)
    test = client_type_matrix(owner[strata == 2], types[strata == 2], 10, 5).astype(float)
    for k in range(10):
        if train[k].sum() > 200 and test[k].sum() > 200:
            assert js_divergence(train[k], test[k]) < 0.01          # the test set of a client, from its own training distribution


def test_same_seed_same_partition_different_seed_different_partition():
    types, strata = setup()
    a = partition_by_type(types, strata, 10, 0.1, make_rng(3, "t"))[0]
    assert np.array_equal(a, partition_by_type(types, strata, 10, 0.1, make_rng(3, "t"))[0])
    assert not np.array_equal(a, partition_by_type(types, strata, 10, 0.1, make_rng(4, "t"))[0])


def test_min_train_sessions_condition():
    types, strata = setup()
    owner, _, attempts = partition_by_type(types, strata, 10, 0.1, make_rng(0, "t"), train_mask=strata == 0, min_train=100)
    assert np.bincount(owner[strata == 0], minlength=10).min() >= 100 and attempts >= 1
    with pytest.raises(RuntimeError):
        partition_by_type(types, strata, 10, 0.1, make_rng(0, "t"), train_mask=strata == 0, min_train=10**6, max_attempts=3)


def test_js_divergence_bounds():
    assert js_divergence(np.array([1.0, 1.0]), np.array([2.0, 2.0])) == pytest.approx(0.0)
    assert js_divergence(np.array([1.0, 0.0]), np.array([0.0, 1.0])) == pytest.approx(1.0)
