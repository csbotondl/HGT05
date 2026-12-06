"""Leakage rule 1: every feature at origin t is computable from data at or before the close of t."""

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from tests.helpers import fixture_inputs
from volproject.features import build
from volproject.targets.target import backward_mean, by_ticker, forward_mean

CFG, PRICES, VIX, FLOORS = fixture_inputs()
FULL = {
    (proxy, lag): build.build_dataset(PRICES, VIX, FLOORS, CFG.target, CFG.universe.etf, proxy, lag)[0]
    for proxy, lag in [("gk", 0), ("r2", 0), ("gk", 1)]
}
DATES = np.sort(PRICES["date"].unique())


def _truncated(cutoff, proxy, lag):
    p = PRICES[PRICES["date"] <= cutoff].reset_index(drop=True)
    v = VIX[VIX["date"] <= cutoff].reset_index(drop=True)
    return build.build_dataset(p, v, FLOORS, CFG.target, CFG.universe.etf, proxy, lag)[0]


@pytest.mark.parametrize(("proxy", "lag"), [("gk", 0), ("r2", 0), ("gk", 1)])
def test_truncation_bitwise_on_random_origins(proxy, lag):
    rng = np.random.default_rng(CFG.seed)
    full = FULL[(proxy, lag)]
    for cutoff in rng.choice(DATES[70:], size=25, replace=False):
        trunc = _truncated(cutoff, proxy, lag)
        a = trunc.loc[trunc["date"] == cutoff, ["ticker", "var_d", *build.ALL_FEATURES]].reset_index(
            drop=True
        )
        b = full.loc[full["date"] == cutoff, ["ticker", "var_d", *build.ALL_FEATURES]].reset_index(drop=True)
        assert len(a) == 3 and not a[build.ALL_FEATURES].isna().any().any()
        pd.testing.assert_frame_equal(a, b, check_exact=True)  # bitwise identical


def test_truncation_test_catches_a_planted_leak():
    """A feature that reads tomorrow's variance must fail the same comparison."""
    full = FULL[("gk", 0)].copy()
    full["leaky"] = full.groupby("ticker")["log_rv_d"].shift(-1)
    cutoff = DATES[200]
    trunc = _truncated(cutoff, "gk", 0)
    trunc["leaky"] = trunc.groupby("ticker")["log_rv_d"].shift(-1)
    a = trunc.loc[trunc["date"] == cutoff, "leaky"].to_numpy()
    b = full.loc[full["date"] == cutoff, "leaky"].to_numpy()
    assert np.isnan(a).all() and not np.isnan(b).any()  # differs -> the check has power


def test_target_uses_only_future_days_and_weekly_identity():
    """y_t = ln mean(var_{t+1..t+5}); so y_t equals the weekly HAR component at t+5, and the target
    at t is unchanged if the data at or before t is altered."""
    ds = FULL[("gk", 0)]
    fwd_week = ds.groupby("ticker")["log_rv_w"].shift(-5)
    both = pd.concat([fwd_week, ds["y"]], axis=1).dropna()
    np.testing.assert_allclose(both.iloc[:, 0], both.iloc[:, 1], rtol=1e-12)
    cutoff = DATES[300]
    p = PRICES.copy()
    past = p["date"] <= cutoff
    p.loc[past, ["open", "high", "low", "close"]] *= np.array([1.0, 1.02, 0.98, 1.0])  # widen past ranges
    alt = build.build_dataset(p, VIX, FLOORS, CFG.target, CFG.universe.etf, "gk")[0]
    same = (ds["date"] == cutoff).to_numpy()
    np.testing.assert_array_equal(alt.loc[same, "y"].to_numpy(), ds.loc[same, "y"].to_numpy())
    assert not np.array_equal(alt.loc[same, "log_rv_d"].to_numpy(), ds.loc[same, "log_rv_d"].to_numpy())


def test_last_h_rows_have_no_target_and_warmup_has_no_features():
    ds = FULL[("gk", 0)]
    tail = ds.groupby("ticker").tail(CFG.target.horizon)
    assert tail["y"].isna().all() and ds["y"].isna().sum() == 3 * CFG.target.horizon
    head = ds.groupby("ticker").head(CFG.target.har_windows["q"])  # first row has no return
    assert head["log_rv_q"].isna().all()
    assert ds.groupby("ticker")["log_rv_q"].apply(lambda s: s.notna().sum()).eq(len(DATES) - 66).all()


def test_vix_lag_shifts_by_one_session():
    a, b = FULL[("gk", 0)], FULL[("gk", 1)]
    spy_a = a[a["ticker"] == "SPY"].reset_index(drop=True)
    spy_b = b[b["ticker"] == "SPY"].reset_index(drop=True)
    np.testing.assert_array_equal(spy_b["log_vix"].to_numpy()[1:], spy_a["log_vix"].to_numpy()[:-1])
    with pytest.raises(ValueError):
        build.vix_features(VIX, -1)


def test_feature_formulas_by_hand():
    ds = FULL[("gk", 0)]
    row = ds[(ds["ticker"] == "AAPL")].reset_index(drop=True)
    i = 150
    var = row["var_d"].to_numpy()
    assert row.loc[i, "log_rv_d"] == pytest.approx(np.log(var[i]))
    assert row.loc[i, "log_rv_w"] == pytest.approx(np.log(var[i - 4 : i + 1].mean()))
    assert row.loc[i, "log_rv_m"] == pytest.approx(np.log(var[i - 21 : i + 1].mean()))
    assert row.loc[i, "log_rv_q"] == pytest.approx(np.log(var[i - 65 : i + 1].mean()))
    assert row.loc[i, "y"] == pytest.approx(np.log(var[i + 1 : i + 6].mean()))
    assert row.loc[i, "ret_5"] == pytest.approx(row["ret"].to_numpy()[i - 4 : i + 1].sum())
    assert row.loc[i, "ret_neg"] == min(row.loc[i, "ret"], 0.0) and row.loc[i, "abs_ret"] == abs(
        row.loc[i, "ret"]
    )
    vix_i = VIX.loc[VIX["date"] == row.loc[i, "date"], "vix"].iloc[0]
    assert row.loc[i, "log_iv"] == pytest.approx(np.log((vix_i / 100) ** 2 / 252))
    assert row.loc[i, "vrp"] == pytest.approx(row.loc[i, "log_iv"] - row.loc[i, "log_rv_m"])
    spy = ds[ds["ticker"] == "SPY"].reset_index(drop=True)
    assert row.loc[i, "mkt_log_rv_m"] == spy.loc[i, "log_rv_m"]
    assert row.loc[i, "dow"] == row.loc[i, "date"].dayofweek
    dv = PRICES[PRICES["ticker"] == "AAPL"]["dollar_volume"].to_numpy()
    assert row.loc[i, "liq"] == pytest.approx(np.log(dv[i]) - np.log(dv[i - 65 : i + 1]).mean())


def test_window_functions_hand_cases():
    x = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    np.testing.assert_array_equal(backward_mean(x, 3), [np.nan, np.nan, 2.0, 3.0, 4.0, 5.0])
    np.testing.assert_array_equal(forward_mean(x, 2), [2.5, 3.5, 4.5, 5.5, np.nan, np.nan])
    assert np.isnan(backward_mean(np.array([1.0, np.nan, 3.0]), 2)[1:]).all()
    assert (
        np.isnan(forward_mean(np.array([1.0]), 2)).all() and np.isnan(backward_mean(np.array([1.0]), 2)).all()
    )
    vals = pd.Series([1.0, 2.0, 3.0, 10.0, 20.0, 30.0])
    tick = pd.Series(["A"] * 3 + ["B"] * 3)
    out = by_ticker(vals, tick, "forward_mean", 1).to_numpy()
    np.testing.assert_array_equal(out, [2.0, 3.0, np.nan, 20.0, 30.0, np.nan])  # never crosses tickers
    with pytest.raises(ValueError):
        by_ticker(vals, tick, "nope", 1)
    with pytest.raises(ValueError):
        backward_mean(x, 0)


@settings(max_examples=60, deadline=None)
@given(
    x=st.lists(st.floats(min_value=1e-8, max_value=1e-2), min_size=8, max_size=40),
    extra=st.lists(st.floats(min_value=1e-8, max_value=1e-2), min_size=1, max_size=10),
    w=st.integers(min_value=1, max_value=6),
)
def test_backward_windows_unchanged_when_future_rows_are_appended(x, extra, w):
    a = backward_mean(np.array(x), w)
    b = backward_mean(np.array(x + extra), w)[: len(x)]
    np.testing.assert_array_equal(a, b)


def test_floors_fit_on_development_rows_only():
    from volproject.targets.proxy import daily_variance

    daily = daily_variance(PRICES)
    dev_end = pd.Timestamp(CFG.sample.dev_end)
    base = build.fit_floors(daily, PRICES["date"], dev_end, CFG.target)
    poisoned = daily.copy()
    later = (PRICES["date"] > dev_end).to_numpy()
    poisoned.loc[later, ["var", "var_r2", "var_on", "var_gk"]] = 1e-30  # absurd values after the dev period
    assert build.fit_floors(poisoned, PRICES["date"], dev_end, CFG.target) == base
    with pytest.raises(ValueError):
        build.fit_floors(daily, PRICES["date"], pd.Timestamp("1990-01-01"), CFG.target)
    unsorted = PRICES.iloc[::-1].reset_index(drop=True)
    with pytest.raises(ValueError, match="sorted"):
        build.build_dataset(unsorted, VIX, FLOORS, CFG.target, "SPY")
    with pytest.raises(ValueError, match="market ETF"):
        build.build_dataset(PRICES, VIX, FLOORS, CFG.target, "QQQ")
