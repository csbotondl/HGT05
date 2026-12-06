"""LightGBM forecasters: both objectives learn a known signal, timing, determinism, tuning."""

import numpy as np
import pandas as pd
import pytest

from tests.helpers import fixture_dataset
from volproject.evaluation.losses import qlike
from volproject.models import tuning
from volproject.models.base import Forecaster
from volproject.models.lgbm import LgbmForecaster, inner_val_start
from volproject.walkforward import splits

PARAMS = {
    "num_leaves": 15.0,
    "learning_rate": 0.1,
    "min_data_in_leaf": 20.0,
    "feature_fraction": 1.0,
    "bagging_fraction": 1.0,
    "lambda_l2": 0.001,
}
FEATURES = ["a", "b"]


def simulated(n_days: int = 400, seed: int = 0) -> pd.DataFrame:
    """Two tickers; ln RV = -9 + a + 0.5*|b| + noise (a non-linear signal a tree can learn)."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2010-01-04", periods=n_days)
    parts = []
    for ticker in ("A", "B"):
        a, b = rng.normal(0, 1, n_days), rng.normal(0, 1, n_days)
        y = -9.0 + a + 0.5 * np.abs(b) + rng.normal(0, 0.3, n_days)
        parts.append(
            pd.DataFrame({"date": dates, "ticker": ticker, "a": a, "b": b, "y": y, "rv_fwd": np.exp(y)})
        )
    return pd.concat(parts, ignore_index=True)


def model(objective="log", **kw):
    args = {
        "ticker_feature": False,
        "max_rounds": 300,
        "early_stopping_rounds": 20,
        "inner_val_sessions": 80,
        "embargo": 5,
        "seed": 1,
        "threads": 1,
    }
    return LgbmForecaster(f"lgbm_{objective}", objective, PARAMS, FEATURES, **{**args, **kw})


@pytest.mark.parametrize("objective", ["log", "gamma"])
def test_learns_signal_and_is_unbiased_on_the_variance_scale(objective):
    data = simulated()
    train, test = data[data["date"] < "2011-04-01"], data[data["date"] >= "2011-04-01"]
    m = model(objective).fit(train)
    assert isinstance(m, Forecaster)
    pred = m.predict(test.drop(columns=["y", "rv_fwd"]))
    assert (pred > 0).all() and pred.index.equals(test.index)
    rv = test["rv_fwd"].to_numpy()
    naive = np.full(len(test), train["rv_fwd"].mean())
    assert qlike(rv, pred.to_numpy()).mean() < 0.5 * qlike(rv, naive).mean()
    assert pred.mean() == pytest.approx(rv.mean(), rel=0.15)
    extra = m.diagnostics["extra"]
    assert extra["shap"]["a"] > extra["shap"]["b"] > 0 and 1 <= extra["rounds"] <= 300
    assert (extra["smear"] > 1.0) == (objective == "log")


def test_inner_split_respects_embargo_and_fit_is_deterministic():
    data = simulated()
    m = model().fit(data)
    extra = m.diagnostics["extra"]
    dates = np.sort(data["date"].unique())
    assert extra["val_start"] == str(pd.Timestamp(dates[-80]).date()) == str(inner_val_start(data, 80).date())
    assert extra["n_val"] == 2 * 80 and extra["n_inner"] == 2 * (400 - 80 - 5)  # embargo of 5 sessions
    x = data.drop(columns=["y", "rv_fwd"])
    np.testing.assert_array_equal(m.predict(x).to_numpy(), model().fit(data).predict(x).to_numpy())
    np.testing.assert_array_equal(m.predict(x).iloc[:10].to_numpy(), m.predict(x.iloc[:10]).to_numpy())
    with pytest.raises(ValueError, match="before fit"):
        model().predict(x)
    with pytest.raises(ValueError, match="inner validation needs"):
        inner_val_start(data, 400)


def test_ticker_feature_and_unknown_ticker():
    data = simulated()
    m = model(ticker_feature=True).fit(data)
    assert "ticker" in m.diagnostics["extra"]["shap"]
    x = data.drop(columns=["y", "rv_fwd"])
    full = m.predict(x)
    only_b = x[x["ticker"] == "B"]  # category codes must not depend on which tickers are present
    np.testing.assert_array_equal(full.loc[only_b.index].to_numpy(), m.predict(only_b).to_numpy())
    with pytest.raises(ValueError, match="not seen in training"):
        m.predict(x.assign(ticker="C"))


def test_unrealised_rows_are_ignored():
    data = simulated()
    late = data["date"] >= data["date"].max() - pd.Timedelta(days=6)
    blank, other = data.copy(), data.copy()
    blank.loc[late, ["y", "rv_fwd"]] = np.nan
    other.loc[late, ["a", "b"]] = 99.0  # features of rows without a target must not matter either
    other.loc[late, ["y", "rv_fwd"]] = np.nan
    x = data.drop(columns=["y", "rv_fwd"]).head(50)
    a, b = model().fit(blank), model().fit(other)
    assert a.diagnostics["extra"]["n_inner"] + a.diagnostics["extra"]["n_val"] < int((~late).sum())
    np.testing.assert_array_equal(a.predict(x).to_numpy(), b.predict(x).to_numpy())


def test_tuning_resumes_from_storage(tmp_path):
    from volproject import smoke

    cfg = smoke.smoke_config().lgbm
    data = simulated()
    cal = pd.DatetimeIndex(np.sort(data["date"].unique()))
    inner, val = splits.inner_split(data, cal, inner_val_start(data, 80), 5)
    storage = f"sqlite:///{tmp_path / 'optuna.db'}"
    first = tuning.tune(inner, val, "log", FEATURES, cfg, 3, "s", storage)
    assert first["n_trials"] == cfg.n_trials and set(first["params"]) == set(cfg.search_space)
    lo, hi = cfg.search_space["num_leaves"]
    assert lo <= first["params"]["num_leaves"] <= hi and first["params"]["num_leaves"].is_integer()
    again = tuning.tune(inner, val, "log", FEATURES, cfg, 3, "s", storage)  # nothing left to run
    assert again == first


def test_registered_lgbm_models_on_the_fixture_and_the_shuffle_test():
    """Leakage rule 5 on the fixture: permuted targets give a forecast no better than RM22."""
    from volproject.models.benchmarks import RollingMean
    from volproject.models.registry import lgbm_specs

    cfg, ds = fixture_dataset()
    cal = pd.DatetimeIndex(np.sort(ds["date"].unique()))
    block = splits.make_blocks(
        cal, pd.Timestamp(cfg.sample.val_start), pd.Timestamp(cfg.sample.val_end), "annual"
    )[0]
    train = splits.training_view(ds, cal, block.fit_end, cfg.target.horizon)
    test = ds.loc[(ds["date"] >= block.first_origin) & (ds["date"] <= block.last_origin)]
    x, rv = test.drop(columns=["y", "rv_fwd"]), test["rv_fwd"].to_numpy()
    with pytest.raises(ValueError, match="run the tune stage"):
        lgbm_specs(cfg, {"log": PARAMS})
    specs = {s.name: s for s in lgbm_specs(cfg, {"log": PARAMS, "gamma": PARAMS})}
    assert {s.refit for s in specs.values()} == {"annual"}
    loss = {name: qlike(rv, specs[name].build().fit(train).predict(x).to_numpy()).mean() for name in specs}
    rm22 = qlike(rv, RollingMean().predict(x).to_numpy()).mean()
    assert loss["lgbm_shuffled"] > rm22
    assert all(np.isfinite(v) for v in loss.values())


def test_retuned_parameters_apply_only_from_their_own_refit_date():
    other = {**PARAMS, "num_leaves": 31.0}
    m = model(retuned={"2011-01-31": other, "2011-06-30": {**PARAMS, "num_leaves": 63.0}})
    assert m.params_at(pd.Timestamp("2011-01-28")) == ("first", PARAMS)
    assert m.params_at(pd.Timestamp("2011-01-31")) == ("2011-01-31", other)
    assert m.params_at(pd.Timestamp("2011-06-29"))[0] == "2011-01-31"
    assert m.params_at(pd.Timestamp("2012-01-02"))[1]["num_leaves"] == 63.0
    data = simulated()
    early, late = data[data["date"] < "2011-01-15"], data[data["date"] <= "2011-03-31"]
    assert m.fit(early).diagnostics["extra"]["tuned_on"] == "first"
    assert m.fit(late).diagnostics["extra"]["tuned_on"] == "2011-01-31"
    assert model().config["retuned"] == {}
