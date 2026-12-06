r"""Feature and target construction. Pure functions; no I/O.

Every feature on the row of origin $t$ is a function of data timestamped at or before the close of
$t$ (it is $\mathcal F_t$-measurable); the target uses days $t+1,\dots,t+h$ only. The truncation test
in ``tests/leakage`` rebuilds features from data cut off at $t$ and requires bitwise equality.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Literal

import pandas as pd

from volproject.config import TargetCfg
from volproject.data.schemas import assert_no_session_gaps, assert_sorted_panel
from volproject.mathutils import TRADING_DAYS_PER_YEAR, ln
from volproject.targets.proxy import apply_floor, daily_variance, fit_floor
from volproject.targets.target import by_ticker

Proxy = Literal["gk", "r2"]
PROXY_COLUMN: dict[str, str] = {"gk": "var", "r2": "var_r2"}

HAR_COLS = ["log_rv_d", "log_rv_w", "log_rv_m", "log_rv_q"]
PART_COLS = ["log_on", "log_gk"]
RETURN_COLS = ["ret", "abs_ret", "ret_neg", "ret_5", "ret_22"]
MARKET_COLS = ["mkt_log_rv_d", "mkt_log_rv_w", "mkt_log_rv_m", "mkt_log_rv_q"]
VIX_COLS = ["log_vix", "dlog_vix_1", "dlog_vix_5", "log_iv", "vrp"]
OTHER_COLS = ["liq", "dow", "half_day"]
RELATIVE_COLS = ["rv_d_minus_q", "rv_w_minus_q", "rv_m_minus_q", "rv_minus_mkt"]
BASE_FEATURES = [*HAR_COLS, *PART_COLS, *RETURN_COLS, *MARKET_COLS, *VIX_COLS, *OTHER_COLS]
ALL_FEATURES = [*BASE_FEATURES, *RELATIVE_COLS]
TARGET_COLS = ["rv_fwd", "y"]
KEY_COLS = ["date", "ticker"]


@dataclass(frozen=True)
class Floors:
    """Positive floors applied to the daily variance series before any log is taken."""

    var: float
    var_r2: float
    var_on: float
    var_gk: float


def fit_floors(daily: pd.DataFrame, dates: pd.Series, dev_end: pd.Timestamp, cfg: TargetCfg) -> Floors:
    """Fit each floor as a low quantile of the positive values on development-period rows only.

    ``floor_quantile`` for the two proxies and the GK part; ``overnight_floor_quantile`` for the
    overnight part, whose smallest values are floating-point noise around a zero gap.
    """
    dev = (dates <= dev_end).to_numpy()
    if not dev.any():
        raise ValueError("no development-period rows to fit the floors on")
    q = {"var": cfg.floor_quantile, "var_r2": cfg.floor_quantile, "var_gk": cfg.floor_quantile}
    q["var_on"] = cfg.overnight_floor_quantile
    return Floors(**{name: fit_floor(daily.loc[dev, name], quant) for name, quant in q.items()})


def floor_daily(daily: pd.DataFrame, floors: Floors) -> tuple[pd.DataFrame, dict[str, int]]:
    """Apply the floors to ``var``, ``var_r2``, ``var_on``, ``var_gk``; return the frame and hit counts."""
    out = daily.copy()
    hits: dict[str, int] = {}
    for name, floor in asdict(floors).items():
        out[name], hits[name] = apply_floor(daily[name], floor)
    return out, hits


def _har_logs(var: pd.Series, tickers: pd.Series, windows: dict[str, int]) -> pd.DataFrame:
    r"""HAR components in logs, one per window $w_k$:

    $$\ln RV^{(k)}_t, \qquad RV^{(k)}_t = \frac1{w_k}\sum_{i=0}^{w_k-1}\hat\sigma^2_{t-i}.$$
    """
    out = pd.DataFrame(index=var.index)
    for key, window in windows.items():
        out[f"log_rv_{key}"] = ln(by_ticker(var, tickers, "backward_mean", window))
    return out


def vix_features(vix: pd.DataFrame, lag: int) -> pd.DataFrame:
    r"""VIX features by date, using $VIX_{t-\text{lag}}$ (``lag=1`` for the timing robustness check).

    $\ln VIX$, its 1- and 5-day log changes, and the implied daily variance
    $IV_t = (VIX_t/100)^2/252$ in logs. Indexed by date.
    """
    if lag < 0:
        raise ValueError("vix lag must be non-negative")
    v = vix.sort_values("date").set_index("date")["vix"].shift(lag)
    log_vix = ln(v)
    out = pd.DataFrame({"log_vix": log_vix})
    out["dlog_vix_1"] = log_vix - log_vix.shift(1)
    out["dlog_vix_5"] = log_vix - log_vix.shift(5)
    out["log_iv"] = ln((v / 100.0) ** 2 / TRADING_DAYS_PER_YEAR)
    return out


def build_dataset(
    prices: pd.DataFrame,
    vix: pd.DataFrame,
    floors: Floors,
    cfg: TargetCfg,
    etf: str,
    proxy: Proxy = "gk",
    vix_lag: int = 0,
) -> tuple[pd.DataFrame, dict[str, int]]:
    r"""One row per (ticker, date): keys, features known at $t$, and the forward target.

    Target: $RV^{(h)}_t = \frac1h\sum_{j=1}^{h}\hat\sigma^2_{t+j}$ and $y_t=\ln RV^{(h)}_t$, where
    $\hat\sigma^2$ is the chosen ``proxy`` after flooring. HAR components, market components (the
    ETF's HAR components joined by date), the variance-risk-premium proxy
    $\ln IV_t - \ln RV^{m}_t$ and the relative features are all built from the same proxy.
    Liquidity is $\ln DV_t - \frac1{w}\sum_{i=0}^{w-1}\ln DV_{t-i}$ with $DV$ the dollar volume.

    Rows are never dropped: warm-up rows have NaN features and the last $h$ rows of each ticker
    have NaN targets. Returns the dataset and the floor hit counts.
    """
    assert_sorted_panel(prices)
    assert_no_session_gaps(prices)
    tick = prices["ticker"]
    daily, hits = floor_daily(daily_variance(prices), floors)
    var = daily[PROXY_COLUMN[proxy]]
    out = prices[KEY_COLS].copy()
    out["var_d"] = var
    har = _har_logs(var, tick, cfg.har_windows)
    out[HAR_COLS] = har[HAR_COLS]
    out["log_on"], out["log_gk"] = ln(daily["var_on"]), ln(daily["var_gk"])
    ret = daily["ret"]
    out["ret"], out["abs_ret"], out["ret_neg"] = ret, ret.abs(), ret.clip(upper=0.0)
    out["ret_5"] = by_ticker(ret, tick, "backward_sum", cfg.har_windows["w"])
    out["ret_22"] = by_ticker(ret, tick, "backward_sum", cfg.har_windows["m"])
    market = out.loc[tick == etf, ["date", *HAR_COLS]].rename(columns={c: f"mkt_{c}" for c in HAR_COLS})
    if market.empty:
        raise ValueError(f"market ETF {etf} is not in the panel")
    out = out.merge(market, on="date", how="left", validate="many_to_one")
    vf = vix_features(vix, vix_lag).reset_index()
    out = out.merge(vf, on="date", how="left", validate="many_to_one")
    out["vrp"] = out["log_iv"] - out["log_rv_m"]
    log_dv = ln(prices["dollar_volume"].where(prices["dollar_volume"] > 0)).reset_index(drop=True)
    out["liq"] = log_dv - by_ticker(log_dv, out["ticker"], "backward_mean", cfg.volume_window)
    out["dow"] = out["date"].dt.dayofweek.astype("int64")
    out["half_day"] = prices["half_day"].to_numpy().astype("int64")
    out["rv_d_minus_q"] = out["log_rv_d"] - out["log_rv_q"]
    out["rv_w_minus_q"] = out["log_rv_w"] - out["log_rv_q"]
    out["rv_m_minus_q"] = out["log_rv_m"] - out["log_rv_q"]
    out["rv_minus_mkt"] = out["log_rv_m"] - out["mkt_log_rv_m"]
    out["rv_fwd"] = by_ticker(out["var_d"], out["ticker"], "forward_mean", cfg.horizon)
    out["y"] = ln(out["rv_fwd"])
    return out[[*KEY_COLS, "var_d", *ALL_FEATURES, *TARGET_COLS]], hits
