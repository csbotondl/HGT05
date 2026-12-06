"""Evaluation tables on small synthetic stores: structure, hand-checkable cells, known outcomes."""

import numpy as np
import pandas as pd
import pytest

from volproject.evaluation import stats, tables


def make_store(n_dates: int = 120, tickers=("A", "B", "C"), seed: int = 0) -> pd.DataFrame:
    """Three models: ``good`` (small error), ``bad`` (large error), ``twin`` (good with other noise)."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2015-01-05", periods=n_dates)
    rows = []
    for ticker in tickers:
        rv = np.exp(rng.normal(-9, 0.5, n_dates))
        forecasts = {
            "good": rv * np.exp(rng.normal(0, 0.1, n_dates)),
            "twin": rv * np.exp(rng.normal(0, 0.1, n_dates)),
            "bad": rv * np.exp(rng.normal(0, 0.8, n_dates)),
        }
        for model, f in forecasts.items():
            rows.append(
                pd.DataFrame(
                    {
                        "date": dates,
                        "ticker": ticker,
                        "model": model,
                        "target_proxy": "gk",
                        "forecast_var": f,
                        "realized_var": rv,
                        "refit_id": "2015",
                    }
                )
            )
    return pd.concat(rows, ignore_index=True)


STORE = make_store()


def test_loss_panel_alignment_and_daily_mean():
    panel = tables.loss_panel(STORE, "qlike")
    assert list(panel.columns) == ["bad", "good", "twin"] and len(panel) == 360
    daily = tables.daily_mean(panel)
    assert len(daily) == 120
    first = panel.xs(daily.index[0], level="date")["good"].mean()
    assert daily["good"].iloc[0] == pytest.approx(first)
    with pytest.raises(ValueError, match="same rows"):
        tables.loss_panel(STORE.drop(index=STORE.index[0]), "qlike")
    with pytest.raises(ValueError, match="no forecasts"):
        tables.loss_panel(STORE.iloc[:0], "qlike")


def test_dm_panel_matches_a_direct_calculation():
    out = tables.dm_panel_table(STORE, [("good", "bad"), ("good", "twin"), ("good", "absent")], [5, 10], 5)
    assert len(out) == 2 * 2 * 2  # losses x pairs present x lags
    row = out.query("loss == 'qlike' and other == 'bad' and lag == 5").iloc[0]
    daily = tables.daily_mean(tables.loss_panel(STORE, "qlike"))
    direct = stats.diebold_mariano((daily["good"] - daily["bad"]).to_numpy(), 5, 5)
    assert row["dm_stat"] == pytest.approx(direct.stat) and row["p_value"] < 1e-6 and row["mean_diff"] < 0
    assert row["rel_diff"] == pytest.approx(direct.mean_diff / daily["bad"].mean())
    twin = out.query("loss == 'qlike' and other == 'twin' and lag == 5").iloc[0]
    assert twin["p_value"] > 0.01  # two equally good models


def test_ticker_tests_holm_and_winloss():
    by_ticker = tables.dm_ticker_table(STORE, ["good", "twin", "bad"], "bad", 5, 5)
    assert len(by_ticker) == 2 * 2 * 3  # losses x models x tickers
    family = by_ticker.query("loss == 'qlike' and model == 'good'")
    np.testing.assert_allclose(family["p_holm"], stats.holm(family["p_value"].to_numpy()))
    wl = tables.winloss_table(by_ticker, 0.05).query("loss == 'qlike' and model == 'good'").iloc[0]
    assert (wl["tickers"], wl["wins"], wl["losses"], wl["ties"], wl["significant_wins"]) == (3, 3, 0, 0, 3)
    with pytest.raises(ValueError, match="reference model"):
        tables.dm_ticker_table(STORE, ["good"], "absent", 5, 5)


def test_mcs_drops_the_bad_model():
    out = tables.mcs_table(STORE, ["good", "twin", "bad", "absent"], 0.10, 10, 200, 1).query(
        "loss == 'qlike'"
    )
    by = out.set_index("model")
    assert (
        not by.loc["bad", "in_panel_set"]
        and by.loc["good", "in_panel_set"]
        and by.loc["twin", "in_panel_set"]
    )
    assert by.loc["bad", "tickers_in_set"] == 0 and by.loc["good", "tickers"] == 3
    with pytest.raises(ValueError, match="at least two"):
        tables.mcs_table(STORE, ["good"], 0.10, 10, 50, 1)


def test_mz_pooled_and_per_ticker():
    out = tables.mz_table(STORE, ["good", "bad"], 5)
    assert len(out) == 2 * (1 + 3) * 2  # models x (pooled + tickers) x scales
    pooled = out.query("model == 'good' and ticker == 'ALL' and scale == 'level'").iloc[0]
    assert pooled["b"] == pytest.approx(1.0, abs=0.05) and pooled["n"] == 360 and pooled["r2"] > 0.9
    assert out.query("model == 'bad' and ticker == 'ALL' and scale == 'level'")["r2"].iloc[0] < pooled["r2"]
    logs = out.query("model == 'good' and ticker == 'ALL' and scale == 'log'").iloc[0]
    assert logs["b"] == pytest.approx(1.0, abs=0.05) and np.isnan(logs["p_value"]) and logs["p_slope"] > 0.01
    assert logs["p_slope"] == pytest.approx(stats.two_sided_normal((logs["b"] - 1) / logs["se_b"]))


def test_group_tables_reproduce_group_means_and_the_contrast():
    dates = pd.DatetimeIndex(sorted(STORE["date"].unique()))
    labels = pd.Series(np.where(np.arange(120) % 3 == 0, "high", "low"), index=dates).astype("object")
    labels.iloc[:6] = pd.NA  # unlabelled dates are left out
    losses = tables.group_losses(STORE, labels, "bad")
    assert set(losses["group"]) == {"high", "low"}
    cell = losses.query("group == 'high' and model == 'good'").iloc[0]
    panel = tables.loss_panel(STORE, "qlike")
    keep = labels.reindex(panel.index.get_level_values("date")).fillna("").to_numpy() == "high"
    assert cell["qlike"] == pytest.approx(panel.loc[keep, "good"].mean()) and cell["n"] == keep.sum()
    assert cell["n_dates"] == 38 and losses.query("model == 'bad'")["r2_qlike_vs_bad"].abs().max() == 0

    dm = tables.group_dm_table(STORE, labels, [("good", "bad")], 5, ("high", "low")).query("loss == 'qlike'")
    by = dm.set_index("group")
    daily = tables.daily_mean(panel)
    d = daily["good"] - daily["bad"]
    for name in ("high", "low"):
        assert by.loc[name, "mean_diff"] == pytest.approx(d[(labels.fillna("") == name).to_numpy()].mean())
    contrast = by.loc["high-minus-low"]
    assert contrast["mean_diff"] == pytest.approx(by.loc["high", "mean_diff"] - by.loc["low", "mean_diff"])
    assert contrast["p_value"] > 0.01 and by.loc["high", "p_value"] < 1e-6  # same gain in both groups
    assert contrast["n_dates"] == 114 and by.loc["high", "n_dates"] + by.loc["low", "n_dates"] == 114
    # the contrast standard error from an independent HAC regression on (constant, high dummy)
    import statsmodels.api as sm

    lab = labels.fillna("").to_numpy()
    y = np.where(lab != "", d.to_numpy(), 0.0)
    x = np.column_stack([(lab == "high").astype(float), (lab == "low").astype(float)])
    ref = sm.OLS(y, x).fit(cov_type="HAC", cov_kwds={"maxlags": 5, "use_correction": False})
    test = ref.t_test([1.0, -1.0])
    assert contrast["se"] == pytest.approx(float(test.sd[0, 0]), rel=1e-6)
    with pytest.raises(ValueError, match="not both present"):
        tables.group_dm_table(STORE, labels.replace("low", "high"), [("good", "bad")], 5, ("high", "low"))


def test_every_kth_origin():
    sparse = tables.every_kth_origin(STORE, 5)
    assert sparse["date"].nunique() == 24 and len(sparse) == 24 * 9
    assert sparse["date"].min() == STORE["date"].min()


def test_hac_ols_matches_statsmodels():
    import statsmodels.api as sm

    rng = np.random.default_rng(4)
    x = np.column_stack([np.ones(300), rng.normal(size=300)])
    y = x @ np.array([0.5, 2.0]) + np.convolve(rng.normal(size=304), np.ones(5) / 5, mode="valid")
    beta, cov = stats.hac_ols(x, y, 6)
    ref = sm.OLS(y, x).fit(cov_type="HAC", cov_kwds={"maxlags": 6, "use_correction": False})
    np.testing.assert_allclose(beta, ref.params, rtol=1e-8)
    np.testing.assert_allclose(np.sqrt(np.diag(cov)), ref.bse, rtol=1e-6)
    assert stats.two_sided_t(0.0, 10) == pytest.approx(1.0)
    with pytest.raises(ValueError, match="bad shapes"):
        stats.hac_ols(x[:5], y[:5], 6)
