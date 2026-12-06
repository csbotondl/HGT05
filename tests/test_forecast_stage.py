"""Forecast store, the forecast and evaluate stages, and the loss table."""

import json

import numpy as np
import pandas as pd
import pytest

from volproject import paths, smoke
from volproject.evaluation import pipeline as evaluation
from volproject.evaluation.summary import leakage_alarms, loss_table
from volproject.walkforward import pipeline, splits, store


def test_json_dir_cache_roundtrip(tmp_path):
    cache = store.JsonDirCache(tmp_path / "c")
    assert len(cache) == 0 and "a/b" not in cache
    cache["a/b"] = {"x": 1.5}
    cache["z"] = {"x": 2.0}
    assert cache["a/b"] == {"x": 1.5} and sorted(cache) == ["a/b", "z"]
    del cache["z"]
    assert len(cache) == 1
    with pytest.raises(KeyError):
        cache["z"]
    with pytest.raises(KeyError):
        del cache["z"]


def test_prepare_model_dir_discards_parts_of_another_run(tmp_path):
    d = tmp_path / "m"
    store.prepare_model_dir(d, "h1", force=False)
    part = store.part_path(d, "2013-01")
    part.write_text("x")
    store.prepare_model_dir(d, "h1", force=False)
    assert part.exists()  # same run: parts are kept (resume)
    store.prepare_model_dir(d, "h2", force=False)
    assert not part.exists()
    part.write_text("x")
    store.prepare_model_dir(d, "h2", force=True)
    assert not part.exists()


def _store(models: dict[str, list[float]], realized: list[float]) -> pd.DataFrame:
    dates = pd.bdate_range("2013-01-02", periods=len(realized))
    parts = [
        pd.DataFrame(
            {"date": dates, "ticker": "A", "model": m, "target_proxy": "gk", "forecast_var": f}
        ).assign(realized_var=realized, refit_id="2013-01")
        for m, f in models.items()
    ]
    return pd.concat(parts, ignore_index=True)


def test_loss_table_by_hand():
    table = loss_table(_store({"rm22": [2.0, 2.0], "perfect": [1.0, 4.0]}, [1.0, 4.0])).set_index("model")
    assert table.loc["perfect", "qlike"] == 0.0 and table.loc["perfect", "r2_qlike_vs_rm22"] == 1.0
    expected = np.mean([0.5 - np.log(0.5) - 1, 2 - np.log(2) - 1])
    assert table.loc["rm22", "qlike"] == pytest.approx(expected)
    assert table.loc["rm22", "mse"] == pytest.approx(2.5) and table.loc["rm22", "r2_mse_vs_rm22"] == 0.0
    assert table.loc["rm22", "forecast_to_realized"] == pytest.approx(0.8)
    assert table.loc["perfect", "r2_log"] == 1.0
    alarms = leakage_alarms(table.reset_index(), 0.9, 0.2, "rm22")
    assert len(alarms) == 2 and all("gk/perfect" in a for a in alarms)
    with pytest.raises(ValueError, match="reference model"):
        leakage_alarms(table.reset_index(), 0.9, 0.2, "absent")
    shuffled = loss_table(_store({"rm22": [2.0, 2.0], "m_shuffled": [1.0, 4.0]}, [1.0, 4.0]))
    assert any("permuted targets" in a for a in leakage_alarms(shuffled, 2.0, 2.0, "rm22"))
    # log-scale R2 by hand: ln RV = (0, ln 4), forecast ln = (ln 2, ln 2): SSE = 2 ln(2)^2 = SST
    assert table.loc["rm22", "r2_log"] == pytest.approx(0.0)
    with pytest.raises(ValueError, match="no forecasts"):
        loss_table(_store({"other": [1.0]}, [1.0]))
    ragged = pd.concat([_store({"rm22": [1.0, 1.0]}, [1.0, 1.0]), _store({"m": [1.0]}, [1.0])])
    with pytest.raises(ValueError, match="different rows"):
        loss_table(ragged)
    mixed = pd.concat([_store({"rm22": [1.0]}, [1.0]), _store({"m": [1.0]}, [2.0])])
    with pytest.raises(ValueError, match="different realised"):
        loss_table(mixed)


def test_forecast_stage_resumes_and_refuses_oos(tmp_path, caplog):
    cfg = smoke.smoke_config()
    with paths.override(tmp_path):
        smoke.step_fixture(tmp_path)
        smoke.step_data(tmp_path)
        smoke.step_features(tmp_path)
        pipeline.run(cfg, models=["rm22", "loghar", "garch"])
        first = pd.read_parquet(paths.FORECAST_STORE)
        assert set(first["model"]) == {"rm22", "loghar", "garch"} and set(first["target_proxy"]) == {
            "gk",
            "r2",
        }
        assert first["date"].max() <= pd.Timestamp(cfg.sample.val_end)
        victim = store.part_path(store.model_dir("dev", "gk", "loghar"), "2013-03")
        victim.unlink()
        with caplog.at_level("INFO"):
            pipeline.run(cfg, models=["rm22", "loghar", "garch"])
        assert "dev gk loghar: 1 of 6 blocks computed" in caplog.text
        assert "dev gk rm22: 0 of 6 blocks computed" in caplog.text
        pd.testing.assert_frame_equal(first, pd.read_parquet(paths.FORECAST_STORE))
        diag = pipeline.diagnostics_table("dev", {("gk", "garch"), ("r2", "garch")}).set_index(
            ["target_proxy", "model"]
        )
        assert diag.loc[("gk", "garch"), "estimated"] == 18 and diag.loc[("r2", "garch"), "estimated"] == 0
        # a directory of an unregistered model, and one whose run hash is not current, are left out
        ghost = store.model_dir("dev", "gk", "ghost")
        store.prepare_model_dir(ghost, "x", force=False)
        first.query("model == 'rm22' and target_proxy == 'gk'").assign(model="ghost").to_parquet(
            store.part_path(ghost, "2013-01")
        )
        store.prepare_model_dir(store.model_dir("dev", "r2", "garch"), "other-run", force=False)
        combined, included = store.combine(pipeline.valid_parts(cfg))
        assert ("dev", "gk", "garch") in included and ("dev", "r2", "garch") not in included
        assert "ghost" not in set(combined["model"])
        assert set(combined.query("target_proxy == 'r2'")["model"]) == {"rm22", "loghar"}
        pipeline.run(cfg, models=["garch"])
        pd.testing.assert_frame_equal(first, pd.read_parquet(paths.FORECAST_STORE))
        # the last validation target ends inside the validation window
        cal = pd.DatetimeIndex(
            np.sort(pd.read_parquet(paths.PROCESSED / "dataset_gk.parquet")["date"].unique())
        )
        last = cal.get_loc(first["date"].max())
        assert (
            cal[last + cfg.target.horizon]
            <= pd.Timestamp(cfg.sample.val_end)
            < cal[last + cfg.target.horizon + 1]
        )
        # the GARCH cache is keyed by the return scale
        data = pd.read_parquet(paths.PROCESSED / "dataset_gk.parquet")
        other = cfg.model_copy(update={"benchmarks": cfg.benchmarks.model_copy(update={"garch_scale": 1.0})})
        assert pipeline.garch_cache(cfg, data).root != pipeline.garch_cache(other, data).root
        assert len(pipeline.garch_cache(cfg, data)) == 18 and len(pipeline.garch_cache(other, data)) == 0
        table = evaluation.run(cfg)
        assert (paths.TABLES / "dev_losses.csv").exists() and len(table) == 6
        for name in ("dm_panel", "dm_ticker", "winloss", "mcs", "mz", "subperiod_losses", "subperiod_dm"):
            assert len(pd.read_csv(paths.TABLES / f"dev_{name}.csv")) > 0, name
        for name in ("regime_losses", "regime_dm", "nonoverlap_losses", "nonoverlap_dm"):
            assert (paths.TABLES / f"dev_{name}.csv").exists(), name
        with pytest.raises(ValueError, match="unknown scope"):
            evaluation.scope_store(cfg, "other")
        with pytest.raises(RuntimeError, match="frozen"):
            pipeline.run(cfg, scope="oos")
        with pytest.raises(RuntimeError, match="frozen"):
            evaluation.run(cfg, scope="oos")
        with pytest.raises(ValueError, match="unknown models"):
            pipeline.run(cfg, models=["nope"])
        with pytest.raises(ValueError, match="run the tune stage"):
            pipeline.run(cfg, group="lgbm")
        with pytest.raises(ValueError, match="for the lstm group"):
            pipeline.run(cfg, group="lstm")
        with pytest.raises(NotImplementedError):
            pipeline.run(cfg, group="nope")
        tuned = pipeline.tune_lgbm(cfg)
        assert list(tuned["objective"]) == ["log", "gamma"] and (paths.TABLES / "lgbm_tuning.csv").exists()
        pipeline.run(cfg, group="lgbm", models=["lgbm_log", "lgbm_shuffled"])
        both = pd.read_parquet(paths.FORECAST_STORE)
        assert {"lgbm_log", "lgbm_shuffled", "loghar"} <= set(both["model"])
        shap = pd.read_csv(paths.TABLES / "lgbm_shap_dev.csv")
        refits = pd.read_csv(paths.TABLES / "lgbm_refits_dev.csv")
        assert set(refits["model"]) == {"lgbm_log", "lgbm_shuffled"} and (shap["mean_abs_shap"] >= 0).all()
        # the tuning split: validation targets end by the refit date, which is before oos_start
        data = pd.read_parquet(paths.PROCESSED / "dataset_gk.parquet")
        fit_end = pipeline.tuning_window(cfg, cal)
        assert fit_end < pd.Timestamp(cfg.sample.oos_start) <= cal[cal.get_loc(fit_end) + 1]
        view = splits.training_view(data, cal, fit_end, cfg.target.horizon)
        last_target = cal[cal.get_loc(view.loc[view["y"].notna(), "date"].max()) + cfg.target.horizon]
        assert last_target == fit_end
        # a stale part directory is left out of the tables as well as the store
        store.prepare_model_dir(store.model_dir("dev", "gk", "lgbm_shuffled"), "other-run", force=False)
        pipeline.run(cfg, group="lgbm", models=["lgbm_log"])
        refits = pd.read_csv(paths.TABLES / "lgbm_refits_dev.csv")
        assert ("gk", "lgbm_shuffled") not in set(zip(refits["target_proxy"], refits["model"], strict=True))
        # later tuning windows: before each retune year, only once frozen
        assert pipeline.retune_windows(cfg, cal) == []
        retune = cfg.model_copy(update={"lgbm": cfg.lgbm.model_copy(update={"retune_years": [2013, 2030]})})
        assert pipeline.retune_windows(retune, cal) == [cal[cal.year == 2012][-1]]
        assert pipeline.load_retuned(retune) is None and pipeline.load_retuned(cfg) == {
            "log": {},
            "gamma": {},
        }
        with pytest.raises(RuntimeError, match="frozen"):
            pipeline.tune_lgbm(cfg, scope="oos")
        pipeline.run(cfg, models=["harx_vixlag1", "harx"])
        lagged = pd.read_parquet(paths.FORECAST_STORE).query("model in ['harx', 'harx_vixlag1']")
        assert set(lagged.query("model == 'harx_vixlag1'")["target_proxy"]) == {"gk"}  # primary proxy only
        wide = lagged.query("target_proxy == 'gk'").pivot(index=["date", "ticker"], columns="model")
        assert (wide["realized_var"]["harx"] == wide["realized_var"]["harx_vixlag1"]).all()
        assert not np.allclose(wide["forecast_var"]["harx"], wide["forecast_var"]["harx_vixlag1"])
        # the freeze: out-of-sample work needs a frozen state that still matches
        from volproject.walkforward import freeze

        with pytest.raises(ValueError, match="cannot freeze"):
            freeze.write_frozen(cfg)  # the LSTM group has no selected architecture in this process
        snap = freeze.write_frozen(cfg, allow_partial=True)
        assert {"rm22", "loghar", "lgbm_log"} <= set(snap["models"]) and "lstm" not in snap["models"]
        with pytest.raises(RuntimeError, match="happens once"):
            freeze.write_frozen(cfg, allow_partial=True)
        freeze.require_frozen(cfg)
        changed = cfg.model_copy(
            update={"benchmarks": cfg.benchmarks.model_copy(update={"har_min_train": 130})}
        )
        with pytest.raises(RuntimeError, match=r"differs from configs/frozen.yaml.*model:loghar"):
            freeze.require_frozen(changed)
        with pytest.raises(RuntimeError, match="differs"):
            pipeline.run(changed, scope="oos", models=["rm22"])
        pipeline.run(cfg, scope="oos", models=["rm22", "loghar"])
        with pytest.raises(ValueError, match=r"missing: \['garch', 'harx'\]"):
            evaluation.run(cfg, scope="oos")  # every configured model must have forecasts
        pipeline.run(cfg, scope="oos", models=["harx", "garch"])
        oos = pd.read_parquet(paths.FORECAST_STORE)
        oos = oos[oos["date"] >= pd.Timestamp(cfg.sample.oos_start)]
        assert set(oos["model"]) == {"rm22", "loghar", "harx", "garch"} and oos["realized_var"].notna().all()
        assert oos["date"].max() == cal[-1 - cfg.target.horizon]  # last origin with a realised target
        oos_table = evaluation.run(cfg, scope="oos")
        assert len(oos_table) == 8 and (paths.TABLES / "oos_dm_panel.csv").exists()
        assert list(pd.read_csv(paths.TABLES / "changes_since_freeze.csv").columns) == [
            "frozen_commit",
            "file",
        ]
        assert snap["git_commit"] and snap["lockfile"]
        regimes = evaluation.regime_labels(pd.DatetimeIndex(sorted(oos["date"].unique())))
        assert set(regimes.dropna()) <= {"high", "low"} and regimes.notna().all()
        assert set(evaluation.period_labels(cfg, "oos", regimes.index).dropna()) == {"2013H2"}
        assert set(evaluation.period_labels(cfg, "dev", regimes.index)) == {"2013"}
        with pytest.raises(RuntimeError, match="cannot be redone"):
            freeze.write_frozen(cfg, force=True, allow_partial=True)
        periods = pd.read_csv(paths.TABLES / "oos_subperiod_losses.csv")
        assert set(periods["group"]) == {"2013H2"}
        dev_again = evaluation.run(cfg)  # development tables do not pick up out-of-sample rows
        assert int(dev_again["n"].max()) == int(table["n"].max())
        paths.FROZEN_CONFIG.unlink()
        # tuned parameters of another search are refused
        saved = json.loads(pipeline.tuned_path("log").read_text())
        pipeline.tuned_path("log").write_text(json.dumps({**saved, "search": "other"}))
        assert "log" not in pipeline.load_tuned(cfg)
        with pytest.raises(ValueError, match="run the tune stage"):
            pipeline.run(cfg, group="lgbm")
