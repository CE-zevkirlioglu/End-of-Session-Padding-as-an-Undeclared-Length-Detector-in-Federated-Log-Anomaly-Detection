import pytest

from fllog.config import apply_overrides, config_fingerprint, deep_merge, load_config, save_config


def test_default_configuration_values():
    cfg = load_config()
    assert cfg["data"]["window_size"] == 10
    assert cfg["data"]["pad_id"] == 0 and cfg["data"]["unk_id"] == 1
    assert cfg["partition"]["num_clients"] == 10
    assert cfg["dgc"]["mu0"] == 0.1 and cfg["dgc"]["beta"] == 0.5
    # [μ_min, μ_max] = [0.1·μ₀, 1.5·μ₀] = [0.01, 0.15]
    assert cfg["dgc"]["mu0"] * cfg["dgc"]["mu_min_factor"] == pytest.approx(0.01)
    assert cfg["dgc"]["mu0"] * cfg["dgc"]["mu_max_factor"] == pytest.approx(0.15)
    assert cfg["sfl"]["gamma"] == 2.0 and cfg["dasi"]["lambda"] == 0.1


def test_deep_merge_changes_only_given_field():
    base = {"a": {"x": 1, "y": 2}, "b": 3}
    out = deep_merge(base, {"a": {"y": 20}})
    assert out == {"a": {"x": 1, "y": 20}, "b": 3}
    assert base["a"]["y"] == 2  # the input is unchanged


def test_override_parses_types():
    cfg = load_config(overrides=["fl.rounds=100", "dgc.mu0=0.01", "sfl.enabled=true", "experiment.seeds=[7, 8]"])
    assert cfg["fl"]["rounds"] == 100
    assert cfg["dgc"]["mu0"] == 0.01
    assert cfg["sfl"]["enabled"] is True
    assert cfg["experiment"]["seeds"] == [7, 8]


def test_unknown_key_raises():
    with pytest.raises(KeyError):
        apply_overrides(load_config(), ["fl.roundz=100"])
    with pytest.raises(ValueError):
        apply_overrides(load_config(), ["fl.rounds"])


def test_experiment_file_overrides_defaults(tmp_path):
    exp = tmp_path / "experiment.yaml"
    exp.write_text("partition:\n  scenario: dirichlet\n  alpha: 0.1\n", encoding="utf-8")
    cfg = load_config(exp)
    assert cfg["partition"]["scenario"] == "dirichlet" and cfg["partition"]["alpha"] == 0.1
    assert cfg["partition"]["num_clients"] == 10  # an untouched field keeps its default


def test_save_and_digest_stable(tmp_path):
    cfg = load_config()
    save_config(cfg, tmp_path / "runs" / "config.yaml")
    assert (tmp_path / "runs" / "config.yaml").exists()
    assert config_fingerprint(cfg) == config_fingerprint(load_config())
    assert config_fingerprint(cfg) != config_fingerprint(load_config(overrides=["fl.rounds=51"]))
