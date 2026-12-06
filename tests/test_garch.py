"""GARCH and GJR: filter and forecast by hand, agreement with ``arch``, recovery, timing, cache."""

import numpy as np
import pandas as pd
import pytest

from tests.helpers import fixture_dataset
from volproject.models import garch
from volproject.models.base import Forecaster
from volproject.walkforward import splits
from volproject.walkforward.engine import walk_forward

TRUE = {"mu": 0.05, "omega": 0.05, "alpha": 0.08, "gamma": 0.0, "beta": 0.90, "nu": 8.0}


def simulate(n: int, params: dict[str, float], seed: int) -> np.ndarray:
    """A GARCH/GJR path with unit-variance Student-t innovations."""
    rng = np.random.default_rng(seed)
    nu = params["nu"]
    z = rng.standard_t(nu, size=n) * np.sqrt((nu - 2) / nu)
    x = np.empty(n)
    var = params["omega"] / (1 - params["alpha"] - params["gamma"] / 2 - params["beta"])
    for i in range(n):
        eps = np.sqrt(var) * z[i]
        x[i] = params["mu"] + eps
        var = (
            params["omega"] + (params["alpha"] + params["gamma"] * (eps < 0)) * eps**2 + params["beta"] * var
        )
    return x


def test_filter_and_mean_forecast_by_hand():
    p = {"mu": 0.0, "omega": 0.1, "alpha": 0.2, "gamma": 0.4, "beta": 0.5}
    nxt = garch.filter_next(np.array([1.0, -1.0]), p, first_var=2.0)
    # 0.1 + 0.2*1 + 0.5*2 = 1.3 ; 0.1 + (0.2+0.4)*1 + 0.5*1.3 = 1.35
    np.testing.assert_allclose(nxt, [1.3, 1.35])
    # persistence 0.2 + 0.2 + 0.5 = 0.9: h1 = 1, h2 = 1.0, h3 = 1.0 when h1 = omega/(1-0.9) = 1
    np.testing.assert_allclose(garch.mean_forecast(np.array([1.0]), p, 3), [1.0])
    # h1 = 2: h2 = 0.1 + 1.8 = 1.9, h3 = 0.1 + 1.71 = 1.81
    np.testing.assert_allclose(garch.mean_forecast(np.array([2.0]), p, 3), [(2 + 1.9 + 1.81) / 3])


def test_filter_is_causal():
    x = simulate(300, TRUE, 3)
    full = garch.filter_next(x, TRUE, 1.0)
    np.testing.assert_array_equal(full[:200], garch.filter_next(x[:200], TRUE, 1.0))


@pytest.mark.parametrize("gjr", [False, True])
def test_forecast_matches_arch(gjr):
    from arch import arch_model

    true = {**TRUE, "gamma": 0.08, "alpha": 0.04} if gjr else TRUE
    x = simulate(1500, true, 11)
    params = garch.estimate(x, gjr)
    assert params["converged"] == 1.0
    res = arch_model(x, mean="Constant", vol="GARCH", p=1, o=int(gjr), q=1, dist="t", rescale=False).fit(
        disp="off"
    )
    expected = res.forecast(horizon=5).variance.to_numpy()[-1].mean()
    nxt = garch.filter_next(x, params, float(np.var(x - params["mu"])))
    ours = garch.mean_forecast(nxt[-1:], params, 5)[0]
    assert ours == pytest.approx(expected, rel=1e-6)


def test_estimation_recovers_simulated_parameters():
    params = garch.estimate(simulate(8000, TRUE, 5), gjr=False)
    assert params["alpha"] == pytest.approx(TRUE["alpha"], abs=0.02)
    assert params["beta"] == pytest.approx(TRUE["beta"], abs=0.03)
    assert params["omega"] == pytest.approx(TRUE["omega"], abs=0.03)
    assert params["nu"] == pytest.approx(TRUE["nu"], abs=2.0)
    assert params["gamma"] == 0.0


def _frame(x: np.ndarray, ticker: str = "A") -> pd.DataFrame:
    dates = pd.bdate_range("2010-01-04", periods=x.size)
    ret = x / 100.0
    fwd = pd.Series(ret**2).rolling(5).mean().shift(-5).to_numpy()
    return pd.DataFrame({"date": dates, "ticker": ticker, "ret": ret, "rv_fwd": fwd, "y": np.log(fwd)})


def _model(**kw):
    args = {"name": "garch", "gjr": False, "calibrated": False, "horizon": 5, "min_obs": 250, "scale": 100.0}
    return garch.Garch(**{**args, **kw})


def test_predict_uses_only_returns_up_to_each_origin_and_continues_the_filter():
    data = _frame(simulate(1200, TRUE, 7))
    train, block = data.iloc[:1000], data.iloc[1000:].drop(columns=["rv_fwd", "y"])
    model = _model().fit(train)
    pred = model.predict(block)
    assert (pred > 0).all() and pred.index.equals(block.index)
    np.testing.assert_array_equal(pred.iloc[:50].to_numpy(), model.predict(block.iloc[:50]).to_numpy())
    # the block forecasts equal a single filter run over train + block with the same parameters
    p = model._state["A"]["params"]
    x = data["ret"].to_numpy() * 100
    nxt = garch.filter_next(x, p, float(np.var(x[:1000] - p["mu"])))
    np.testing.assert_allclose(pred.to_numpy(), garch.mean_forecast(nxt[1000:], p, 5) / 1e4, rtol=1e-12)
    # unconditional level: the average forecast is close to the average squared return
    assert pred.mean() == pytest.approx((data["ret"] ** 2).mean(), rel=0.5)


def test_cache_calibration_and_failures():
    data = _frame(simulate(1200, TRUE, 9))
    train, block = data.iloc[:1000], data.iloc[1000:].drop(columns=["rv_fwd", "y"])
    cache: dict[str, dict[str, float]] = {}
    raw = _model(cache=cache).fit(train)
    assert raw.diagnostics["estimated"] == 1 and len(cache) == 1
    cal = _model(name="garch_cal", calibrated=True, cache=cache).fit(train)
    assert cal.diagnostics["estimated"] == 0  # parameters came from the cache
    a, b = cal._state["A"]["map"]
    np.testing.assert_allclose(cal.predict(block).to_numpy(), a + b * raw.predict(block).to_numpy())
    cal._state["A"]["map"] = np.array([-1.0, 0.0])
    floored = cal.predict(block)
    assert (floored == train["rv_fwd"].min()).all() and cal.diagnostics["floored"] == len(block)
    with pytest.raises(ValueError, match="only 100 returns"):
        _model().fit(train.iloc[:100])
    with pytest.raises(ValueError, match="no fitted parameters"):
        raw.predict(block.assign(ticker="B"))
    with pytest.raises(ValueError, match="after the refit date"):
        raw.predict(train.iloc[-5:].drop(columns=["rv_fwd", "y"]))


def test_garch_runs_through_the_engine_on_the_fixture():
    cfg, ds = fixture_dataset()
    cal = pd.DatetimeIndex(np.sort(ds["date"].unique()))
    blocks = splits.make_blocks(
        cal, pd.Timestamp(cfg.sample.val_start), pd.Timestamp(cfg.sample.val_end), "monthly"
    )[:2]
    cache: dict[str, dict[str, float]] = {}
    for gjr in (False, True):
        factory = lambda gjr=gjr: _model(gjr=gjr, min_obs=200, cache=cache)  # noqa: E731
        assert isinstance(factory(), Forecaster)
        out = walk_forward(factory, ds, cal, blocks, cfg.target.horizon, "gk", cfg.benchmarks.garch_window)
        fc = pd.concat([f for f, _ in out])
        assert (fc["forecast_var"] > 0).all() and len(fc) == sum(len(f) for f, _ in out)
    assert len(cache) == 2 * 2 * 3  # spec x block x ticker
