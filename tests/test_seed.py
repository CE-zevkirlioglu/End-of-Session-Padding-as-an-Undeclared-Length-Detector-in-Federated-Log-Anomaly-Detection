import numpy as np
import torch

from fllog.seed import derive_seed, get_device, make_rng, set_seed


def test_same_seed_gives_same_numbers():
    set_seed(123)
    a = (np.random.rand(3), torch.rand(3))
    set_seed(123)
    b = (np.random.rand(3), torch.rand(3))
    assert np.array_equal(a[0], b[0]) and torch.equal(a[1], b[1])


def test_different_seed_gives_different_numbers():
    set_seed(1)
    a = torch.rand(5)
    set_seed(2)
    assert not torch.equal(a, torch.rand(5))


def test_derived_seeds_stable_and_distinct():
    assert derive_seed(0, "partition") == derive_seed(0, "partition")
    seeds = {derive_seed(0, "client", k) for k in range(20)}
    assert len(seeds) == 20
    assert derive_seed(0, "partition") != derive_seed(1, "partition")
    assert 0 <= derive_seed(42, "x") < 2**32


def test_independent_generators():
    assert np.array_equal(make_rng(0, "partition").random(4), make_rng(0, "partition").random(4))
    assert not np.array_equal(make_rng(0, "partition").random(4), make_rng(0, "model").random(4))


def test_model_initialisation_repeats_with_seed():
    def weights():
        set_seed(7)
        return torch.nn.LSTM(8, 16, num_layers=2).weight_ih_l0.detach().clone()

    assert torch.equal(weights(), weights())


def test_device_selection():
    assert get_device("cpu").type == "cpu"
    assert get_device("auto").type in {"cpu", "mps", "cuda"}
