import pytest

from volproject import paths
from volproject.cli import main
from volproject.config import load_config, spec_hash
from volproject.models.base import Forecaster


def test_default_config_loads():
    cfg = load_config()
    assert cfg.universe.tickers[0] == "SPY"
    assert len(cfg.universe.stock_list) == 30
    assert len(set(cfg.universe.tickers)) == 31
    assert cfg.universe.sector_of["FCX"] == "Materials"
    assert cfg.target.horizon == 5
    assert cfg.evaluation.embargo >= cfg.target.horizon


def test_embargo_shorter_than_horizon_rejected():
    with pytest.raises(ValueError, match="embargo"):
        load_config(overrides={"evaluation": {"embargo": 2}})


def test_bad_sample_order_rejected():
    with pytest.raises(ValueError, match="sample dates"):
        load_config(overrides={"sample": {"oos_start": "2010-01-01"}})


def test_unknown_key_rejected():
    with pytest.raises(ValueError):
        load_config(overrides={"target": {"nonsense": 1}})


def test_missing_config_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_config(tmp_path / "nope.yaml")


def test_spec_hash_is_order_invariant():
    assert spec_hash({"a": 1, "b": 2}) == spec_hash({"b": 2, "a": 1})
    assert spec_hash({"a": 1}) != spec_hash({"a": 2})


def test_forecaster_protocol_is_structural():
    class Dummy:
        name = "dummy"
        config: dict = {}

        def fit(self, train):
            return self

        def predict(self, X):
            return X.iloc[:, 0]

    assert isinstance(Dummy(), Forecaster)
    assert not isinstance(object(), Forecaster)


def test_cli_check_config():
    assert main(["check-config"]) == 0


def test_paths_ensure(tmp_path):
    assert paths.ensure(tmp_path / "a" / "b").is_dir()


def test_spec_hash_rejects_non_json_types():
    with pytest.raises(TypeError):
        spec_hash({"a": {1, 2}})
    with pytest.raises(TypeError):
        spec_hash({"a": object()})
    with pytest.raises(ValueError):
        spec_hash({"a": float("nan")})


def test_empty_config_file(tmp_path):
    f = tmp_path / "e.yaml"
    f.write_text("")
    with pytest.raises(ValueError, match="empty"):
        load_config(f)


def test_paths_root_is_repo():
    assert paths.DEFAULT_CONFIG.exists() and paths.SMOKE_CONFIG.exists()


def test_stage_logs_failure(caplog):
    import logging

    from volproject.logging_utils import stage

    with caplog.at_level(logging.INFO), pytest.raises(RuntimeError), stage("boom"):
        raise RuntimeError("x")
    assert "failed after" in caplog.text and "done in" not in caplog.text
