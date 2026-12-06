"""The LSTM path of the smoke run, and the registered LSTM models under the leakage checks."""

import numpy as np
import pandas as pd
import pytest

from tests.helpers import fixture_dataset
from volproject import paths, smoke
from volproject.models.registry import lstm_specs
from volproject.walkforward import pipeline, splits


def test_torch_smoke_run_and_tables(tmp_path):
    assert smoke.run(tmp_path, smoke.TORCH_STEPS) < smoke.SMOKE_BUDGET_SECONDS
    cfg = smoke.smoke_config()
    with paths.override(tmp_path):
        stored = pd.read_parquet(paths.FORECAST_STORE)
        assert {"lstm", "lstm_ticker", "lstm_vixlag1", "harx_vixlag1", "rm22"} <= set(stored["model"])
        seeds = pd.read_csv(paths.TABLES / "lstm_seeds_dev.csv")
        assert len(seeds) == 5 and (seeds["qlike_seed_min"] <= seeds["qlike_seed_max"]).all()
        tuning = pd.read_csv(paths.TABLES / "lstm_tuning.csv")
        assert tuning["val_mse"].is_monotonic_increasing
        assert pipeline.load_lstm_arch(cfg) is not None
        refits = pd.read_csv(paths.TABLES / "lstm_refits_dev.csv")
        assert len(refits) == 5 and (refits["dropped_incomplete_window"] > 0).all()
        data = pd.read_parquet(paths.PROCESSED / "dataset_gk.parquet")
        assert len(pipeline.lstm_checkpoints(data)) == 2 * cfg.lstm.n_seeds
        # a second run finds every part and every checkpoint
        pipeline.run(cfg, group="lstm")
        pd.testing.assert_frame_equal(stored, pd.read_parquet(paths.FORECAST_STORE))
        pipeline.run(cfg, group="lstm", models=["lstm"], force=True)  # force retrains: cache was cleared
        assert len(pipeline.lstm_checkpoints(data)) == cfg.lstm.n_seeds
        pipeline.lstm_arch_path().write_text('{"arch": {}, "search": "other"}')
        with pytest.raises(ValueError, match="run the tune stage"):
            pipeline.run(cfg, group="lstm")


def test_registered_lstm_ignores_targets_unavailable_at_the_refit_date_and_later_block_rows():
    cfg, ds = fixture_dataset()
    cal = pd.DatetimeIndex(np.sort(ds["date"].unique()))
    h = cfg.target.horizon
    block = splits.make_blocks(
        cal, pd.Timestamp(cfg.sample.val_start), pd.Timestamp(cfg.sample.val_end), "annual"
    )[0]
    x = ds.loc[(ds["date"] >= block.first_origin) & (ds["date"] <= block.last_origin)].drop(
        columns=list(splits.TARGET_COLUMNS)
    )
    arch = {"seq_len": 22.0, "hidden": 8.0, "layers": 1.0, "dropout": 0.1}
    with pytest.raises(ValueError, match="run the tune stage"):
        lstm_specs(cfg, None)
    spec = lstm_specs(cfg, arch)[0]
    assert spec.refit == "annual"
    model = spec.build().fit(splits.training_view(ds, cal, block.fit_end, h))
    full = model.predict(x)
    cut = x.loc[x["date"] <= cal[splits.position(cal, block.first_origin) + 7]]
    np.testing.assert_allclose(full.loc[cut.index].to_numpy(), model.predict(cut).to_numpy(), rtol=1e-6)
    assert (full > 0).all()
