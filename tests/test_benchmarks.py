"""Benchmark models: parameter recovery on simulated data, smearing, floors, the Forecaster contract."""

import numpy as np
import pandas as pd
import pytest

from tests.helpers import fixture_dataset
from volproject.models import benchmarks as bm
from volproject.models import common
from volproject.models.base import Forecaster
from volproject.walkforward import splits
from volproject.walkforward.engine import walk_forward

BETA = {"A": np.array([-1.0, 0.3, 0.4, 0.2]), "B": np.array([-2.0, 0.1, 0.2, 0.5])}
SIGMA = {"A": 0.3, "B": 0.6}


def simulated(n: int = 4000, seed: int = 0) -> pd.DataFrame:
    """Log-linear data with known coefficients and Gaussian log errors."""
    rng = np.random.default_rng(seed)
    parts = []
    for ticker, beta in BETA.items():
        x = rng.normal(-9.0, 1.0, size=(n, 3))
        y = beta[0] + x @ beta[1:] + rng.normal(0.0, SIGMA[ticker], n)
        part = pd.DataFrame(x, columns=bm.HAR_REGRESSORS)
        part["log_iv"] = rng.normal(-8.5, 0.5, n)
        part["ret_neg"] = -np.abs(rng.normal(0.0, 0.01, n))
        part["ticker"], part["y"], part["rv_fwd"] = ticker, y, np.exp(y)
        parts.append(part)
    return pd.concat(parts, ignore_index=True)


def test_smearing_and_ols_hand_cases():
    assert common.smearing_factor(np.array([0.0, np.log(3.0)])) == pytest.approx(2.0)
    with pytest.raises(ValueError):
        common.smearing_factor(np.array([]))
    with pytest.raises(ValueError):
        common.smearing_factor(np.array([0.0, np.inf]))
    x = np.column_stack([np.ones(3), [0.0, 1.0, 2.0]])
    np.testing.assert_allclose(common.ols(x, np.array([1.0, 3.0, 5.0])), [1.0, 2.0], atol=1e-12)
    with pytest.raises(ValueError):
        common.ols(x[:1], np.array([1.0]))
    with pytest.raises(ValueError):
        common.design(pd.DataFrame({"a": [1.0, np.nan]}), ["a"])


def test_fit_rows_excludes_unrealised_targets_and_warmup():
    frame = pd.DataFrame({"y": [1.0, np.nan, 2.0], "a": [np.nan, 1.0, 1.0]})
    assert common.fit_rows(frame, ["a"], "t").index.tolist() == [2]


def test_loghar_recovers_coefficients_and_smearing():
    data = simulated()
    model = bm.LogHAR(min_train=100).fit(data)
    for ticker, beta in BETA.items():
        np.testing.assert_allclose(model._params[ticker]["beta"][1:], beta[1:], atol=0.03)
        assert model._params[ticker]["beta"][0] == pytest.approx(beta[0], abs=0.3)  # x is centred at -9
        assert model._params[ticker]["smear"] == pytest.approx(np.exp(SIGMA[ticker] ** 2 / 2), abs=0.015)
    x = data.drop(columns=["y", "rv_fwd"])
    pred = model.predict(x)
    assert pred.index.equals(x.index) and (pred > 0).all()
    # smearing removes the retransformation bias: mean forecast matches mean realised variance
    assert pred.mean() == pytest.approx(data["rv_fwd"].mean(), rel=0.03)
    naive = pred / pred.index.map(lambda i: model._params[x.loc[i, "ticker"]]["smear"])
    assert naive.mean() < data["rv_fwd"].mean()


def test_pooled_and_harx_variants():
    data = simulated()
    pooled = bm.LogHAR("loghar_pooled", pooled=True, min_train=100).fit(data)
    assert list(pooled._params) == ["__pooled__"]
    harx = bm.LogHAR("harx", regressors=bm.HARX_REGRESSORS, min_train=100).fit(data)
    assert harx._params["A"]["beta"].shape == (6,)
    assert harx._params["A"]["beta"][4] == pytest.approx(0.0, abs=0.05)  # log_iv is irrelevant here
    assert (pooled.predict(data.drop(columns=["y", "rv_fwd"])) > 0).all()


def test_level_har_recovers_coefficients_and_floors_negative_forecasts():
    rng = np.random.default_rng(1)
    n = 3000
    lv = rng.uniform(1e-4, 4e-4, size=(n, 3))
    beta = np.array([1e-5, 0.4, 0.3, 0.2])
    target = beta[0] + lv @ beta[1:] + rng.normal(0, 1e-6, n)
    data = pd.DataFrame(np.log(lv), columns=bm.HAR_REGRESSORS)
    data["ticker"], data["rv_fwd"], data["y"] = "A", target, np.log(target)
    model = bm.LevelHAR(min_train=100).fit(data)
    np.testing.assert_allclose(model._params["A"]["beta"][1:], beta[1:], atol=0.01)
    model._params["A"]["beta"] = np.array([-1.0, 0.0, 0.0, 0.0])  # force negative forecasts
    pred = model.predict(data.drop(columns=["y", "rv_fwd"]).head(7))
    assert (pred == target.min()).all() and model.diagnostics["floored"] == 7


def test_fit_and_predict_fail_loudly():
    data = simulated(n=50)
    with pytest.raises(ValueError, match="only 50 training rows"):
        bm.LogHAR(min_train=100).fit(data)
    model = bm.LogHAR(min_train=10).fit(data[data["ticker"] == "A"])
    with pytest.raises(ValueError, match="no fitted parameters"):
        model.predict(data.drop(columns=["y", "rv_fwd"]))


def test_benchmarks_run_through_the_engine_on_the_fixture():
    cfg, ds = fixture_dataset()
    cal = pd.DatetimeIndex(np.sort(ds["date"].unique()))
    blocks = splits.make_blocks(
        cal, pd.Timestamp(cfg.sample.val_start), pd.Timestamp(cfg.sample.val_end), "monthly"
    )[:2]
    complete = ds.dropna(subset=bm.HARX_REGRESSORS).reset_index(drop=True)  # test-only: warm-up rows
    n = cfg.benchmarks.har_min_train
    factories = [
        bm.RollingMean,
        lambda: bm.LevelHAR(min_train=n),
        lambda: bm.LogHAR(min_train=n),
        lambda: bm.LogHAR("harx", regressors=bm.HARX_REGRESSORS, min_train=n),
        lambda: bm.LogHAR("loghar_pooled", pooled=True, min_train=n),
    ]
    for factory in factories:
        assert isinstance(factory(), Forecaster)
        out = walk_forward(factory, complete, cal, blocks, cfg.target.horizon, "gk")
        fc = pd.concat([f for f, _ in out])
        assert (fc["forecast_var"] > 0).all() and not fc.duplicated(["date", "ticker"]).any()
