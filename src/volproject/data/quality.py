"""Data-quality checks. Pure functions: frames in, small result tables out.

Statistics here use the full sample (robust scales, medians). They are diagnostics for cleaning
decisions and are never used as model features.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from volproject.config import DataCfg
from volproject.mathutils import TRADING_DAYS_PER_YEAR, ln
from volproject.targets.proxy import daily_variance

MAD_TO_SD = 1.4826


def calendar_check(raw: pd.DataFrame, sessions: pd.DataFrame) -> pd.DataFrame:
    """Per ticker: rows, missing sessions, non-session dates, duplicate dates, first and last date."""
    sess = pd.DatetimeIndex(sessions["date"])
    rows = []
    for ticker, grp in raw.groupby("ticker", sort=True):
        dates = pd.DatetimeIndex(grp["date"])
        rows.append(
            {
                "ticker": ticker,
                "rows": len(grp),
                "missing_sessions": len(sess.difference(dates)),
                "non_session_dates": len(dates.difference(sess)),
                "duplicate_dates": int(dates.duplicated().sum()),
                "first_date": dates.min().date(),
                "last_date": dates.max().date(),
            }
        )
    return pd.DataFrame(rows)


def ohlc_check(raw: pd.DataFrame, tol: float = 1e-9) -> pd.DataFrame:
    """Per ticker counts of impossible or suspicious bars."""
    d = raw
    flags = pd.DataFrame(
        {
            "ticker": d["ticker"],
            "high_lt_low": d["high"] < d["low"],
            "close_outside_range": (d["close"] > d["high"] * (1 + tol)) | (d["close"] < d["low"] * (1 - tol)),
            "open_outside_range": (d["open"] > d["high"] * (1 + tol)) | (d["open"] < d["low"] * (1 - tol)),
            "zero_range": d["high"] == d["low"],
            "zero_volume": d["volume"] == 0,
            "non_positive_price": (d[["open", "high", "low", "close", "adj_close"]] <= 0).any(axis=1),
        }
    )
    return flags.groupby("ticker", sort=True).sum().astype(int).reset_index()


def stale_close_runs(raw: pd.DataFrame, min_len: int = 3) -> pd.DataFrame:
    """Runs of at least ``min_len`` identical closes per ticker (possible stale quotes)."""
    rows = []
    for ticker, grp in raw.sort_values(["ticker", "date"]).groupby("ticker", sort=True):
        run_id = (grp["close"] != grp["close"].shift()).cumsum()
        sizes = grp.groupby(run_id)["date"].agg(["min", "size"])
        for _, r in sizes[sizes["size"] >= min_len].iterrows():
            rows.append({"ticker": ticker, "start": r["min"].date(), "length": int(r["size"])})
    return pd.DataFrame(rows, columns=["ticker", "start", "length"])


def robust_z(x: pd.Series) -> pd.Series:
    r"""Robust z-score $(x - \mathrm{med})/(1.4826\,\mathrm{MAD})$ (MAD scaled to a normal SD)."""
    med = x.median()
    mad = (x - med).abs().median() * MAD_TO_SD
    if not mad > 0:
        raise ValueError("robust_z: zero MAD")
    return (x - med) / mad


def flagged_moves(prices: pd.DataFrame, events: pd.DataFrame, etf: str, cfg: DataCfg) -> pd.DataFrame:
    r"""Extreme returns and large overnight gaps, each with an automatic classification.

    A row is flagged if $|r_t| >$ ``extreme_return`` or the overnight return is more than
    ``overnight_robust_sd`` robust SDs from its ticker median. Flags are computed on the series
    **before** the spin-off treatment so the treatment itself can be checked. Classification, first
    match wins: ``corporate_event`` (in the events file), ``market_wide`` (|ETF return| above
    ``market_wide_spy_move`` or at least ``market_wide_min_tickers`` flagged that day),
    ``volume_confirmed`` (volume at least ``volume_spike_ratio`` times the median of the previous
    ``volume_spike_window`` sessions), else ``unexplained``. ``reverses_next_day`` marks moves
    that are mostly undone on the following session (a bad close print); ``reverses_intraday``
    marks overnight gaps mostly undone by the close of the same day, $|r_t| <$ ``reversal_ratio``
    $\cdot |r^{on}_t|$ (what a bad open print would look like; also what a real gap-and-fade looks like).
    """
    p = prices.assign(drop_overnight=False)
    v = daily_variance(p)
    df = p[["date", "ticker", "volume"]].copy()
    df["open_at_extreme"] = (p["open"] == p["high"]) | (p["open"] == p["low"])
    df["ret"], df["ret_on"] = v["ret"], v["ret_on"]
    grp = df.groupby("ticker", sort=False)
    df["on_z"] = grp["ret_on"].transform(robust_z)
    next_ret = grp["ret"].shift(-1)
    df["reverses_next_day"] = (df["ret"] + next_ret).abs() < cfg.reversal_ratio * df["ret"].abs()
    df["reverses_intraday"] = df["ret"].abs() < cfg.reversal_ratio * df["ret_on"].abs()
    prior_med = grp["volume"].transform(lambda s: s.shift(1).rolling(cfg.volume_spike_window).median())
    df["volume_ratio"] = df["volume"] / prior_med
    df["extreme_return"] = df["ret"].abs() > cfg.extreme_return
    df["overnight_gap"] = df["on_z"].abs() > cfg.overnight_robust_sd
    flagged = df[df["extreme_return"] | df["overnight_gap"]].copy()
    etf_ret = df.loc[df["ticker"] == etf].set_index("date")["ret"].abs()
    n_day = flagged.groupby("date")["ticker"].transform("size")
    market = (flagged["date"].map(etf_ret) > cfg.market_wide_spy_move) | (
        n_day >= cfg.market_wide_min_tickers
    )
    ev = events.set_index(["ticker", "date"])
    keys = pd.MultiIndex.from_frame(flagged[["ticker", "date"]])
    is_event = keys.isin(ev.index)
    cls = np.where(flagged["volume_ratio"] >= cfg.volume_spike_ratio, "volume_confirmed", "unexplained")
    cls = np.where(market, "market_wide", cls)
    cls = np.where(is_event, "corporate_event", cls)
    flagged["classification"] = cls
    flagged["event_type"] = ev["type"].reindex(keys).to_numpy()
    flagged["event_note"] = ev["note"].reindex(keys).to_numpy()
    cols = ["date", "ticker", "ret", "ret_on", "on_z", "volume_ratio", "extreme_return", "overnight_gap"]
    cols += [
        "reverses_next_day",
        "reverses_intraday",
        "open_at_extreme",
        "classification",
        "event_type",
        "event_note",
    ]
    return flagged[cols].sort_values(["date", "ticker"]).reset_index(drop=True)


def split_check(
    actions: pd.DataFrame, events: pd.DataFrame, prices: pd.DataFrame, start: pd.Timestamp
) -> pd.DataFrame:
    """Every Yahoo split since ``start`` against the events file, with the return on that day.

    ``in_events`` and ``ratio_matches`` verify the hand-maintained file; ``ret`` and ``ret_on``
    (adjusted, before the spin-off treatment) show whether the adjustment left a jump.
    """
    sp = actions[(actions["stock_splits"] != 0) & (actions["date"] >= start)][
        ["ticker", "date", "stock_splits"]
    ]
    out = sp.merge(events, on=["ticker", "date"], how="outer", indicator=True)
    out = out[(out["_merge"] != "right_only") | out["type"].isin(["split", "spinoff"])]
    out["in_events"] = out["_merge"] == "both"
    out["in_yahoo"] = out["_merge"] != "right_only"
    out["ratio_matches"] = np.isclose(out["stock_splits"], out["yahoo_split"], rtol=1e-3)
    v = daily_variance(prices.assign(drop_overnight=False))
    rets = prices[["ticker", "date"]].assign(ret=v["ret"], ret_on=v["ret_on"])
    out = out.merge(rets, on=["ticker", "date"], how="left")
    cols = [
        "ticker",
        "date",
        "stock_splits",
        "type",
        "treatment",
        "note",
        "in_yahoo",
        "in_events",
        "ratio_matches",
    ]
    return out[[*cols, "ret", "ret_on"]].sort_values(["date", "ticker"]).reset_index(drop=True)


def return_correlation(a: pd.Series, b: pd.Series) -> tuple[float, int]:
    """Correlation of the log returns of two price series indexed by date (common dates only)."""
    both = pd.concat([ln(a).diff(), ln(b).diff()], axis=1, join="inner").dropna()
    return float(both.iloc[:, 0].corr(both.iloc[:, 1])), len(both)


def vix_check(
    cboe: pd.DataFrame, yahoo_close: pd.Series, sessions: pd.DataFrame, tol: float
) -> tuple[dict[str, int], pd.DataFrame]:
    """Cboe VIX against the NYSE calendar and against Yahoo ``^VIX``.

    Returns summary counts and the table of sessions where the two closes differ by more than ``tol``.
    """
    sess = pd.DatetimeIndex(sessions["date"])
    c = cboe.set_index("date").loc[sess.min() : sess.max()]
    y = yahoo_close.dropna()
    both = pd.concat([c["close"].rename("cboe"), y.rename("yahoo")], axis=1, join="inner")
    both = both[both.index.isin(sess)]
    both["abs_diff"] = (both["cboe"] - both["yahoo"]).abs()
    bad_ohlc = (
        (c["open"] > c["high"]) | (c["open"] < c["low"]) | (c["close"] > c["high"]) | (c["close"] < c["low"])
    )
    summary = {
        "cboe_rows_in_range": len(c),
        "cboe_non_session_rows": int((~c.index.isin(sess)).sum()),
        "sessions_missing_in_cboe": int((~sess.isin(c.index)).sum()),
        "cboe_duplicate_dates": int(c.index.duplicated().sum()),
        "cboe_inconsistent_ohlc_rows": int(bad_ohlc.sum()),
        "yahoo_non_session_rows": int((~y.index.isin(sess)).sum()),
        "sessions_missing_in_yahoo": int((~sess.isin(y.index)).sum()),
        "sessions_compared": len(both),
        "close_differs": int((both["abs_diff"] > tol).sum()),
    }
    diffs = both[both["abs_diff"] > tol].reset_index().rename(columns={"index": "date"})
    return summary, diffs


def snapshot_diff(old: pd.DataFrame, new: pd.DataFrame) -> pd.DataFrame:
    """How much the vendor revised history between two raw snapshots (common dates, per ticker).

    Columns: largest relative change in ``close`` and ``adj_close``, largest absolute change in the
    adjusted log return, and the number of rows whose volume changed.
    """
    m = old.merge(new, on=["ticker", "date"], suffixes=("_old", "_new"), validate="one_to_one")
    m = m.sort_values(["ticker", "date"])
    g = m.groupby("ticker", sort=True)
    r_old = ln(m["adj_close_old"]) - ln(g["adj_close_old"].shift())
    r_new = ln(m["adj_close_new"]) - ln(g["adj_close_new"].shift())
    stats = pd.DataFrame(
        {
            "ticker": m["ticker"],
            "close_rel": (m["close_new"] / m["close_old"] - 1).abs(),
            "adj_close_rel": (m["adj_close_new"] / m["adj_close_old"] - 1).abs(),
            "adj_return_abs": (r_new - r_old).abs(),
            "volume_changed": m["volume_new"] != m["volume_old"],
        }
    )
    out = stats.groupby("ticker", sort=True).agg(
        rows=("close_rel", "size"),
        max_close_rel_change=("close_rel", "max"),
        max_adj_close_rel_change=("adj_close_rel", "max"),
        max_adj_return_abs_change=("adj_return_abs", "max"),
        volume_rows_changed=("volume_changed", "sum"),
    )
    return out.reset_index()


def spinoff_effect(prices: pd.DataFrame, horizon: int) -> pd.DataFrame:
    """Effect of dropping the overnight term on each flagged spin-off date.

    For every ``drop_overnight`` row: the daily proxy with and without the treatment, and the
    largest ratio (untreated / treated) among the ``horizon`` forward targets that contain that day.
    """
    treated = daily_variance(prices)
    after = treated["var"]
    before = daily_variance(prices.assign(drop_overnight=False))
    g = prices["ticker"]

    def fwd(s: pd.Series) -> pd.Series:
        return s.groupby(g, sort=False).transform(lambda x: x.rolling(horizon).mean().shift(-horizon))

    ratio = fwd(before["var"]) / fwd(after)
    worst = ratio.groupby(g, sort=False).transform(lambda x: x.rolling(horizon).max().shift(1))
    rows = prices["drop_overnight"].to_numpy(dtype=bool)
    out = prices.loc[rows, ["date", "ticker"]].copy()
    out["overnight_return"] = before.loc[rows, "ret_on"]
    out["var_before"] = before.loc[rows, "var"]
    out["var_after"] = after[rows]
    out["daily_ratio"] = out["var_before"] / out["var_after"]
    out["max_target_ratio"] = worst[rows]
    out["r2_before"] = before.loc[rows, "var_r2"]
    out["r2_after"] = treated.loc[rows, "var_r2"]
    return out.reset_index(drop=True)


def survivorship_summary(prices: pd.DataFrame, etf: str) -> pd.DataFrame:
    """What can be quantified about hindsight selection: annualised return of each name vs the ETF."""
    span = prices.groupby("ticker", sort=True)["close"].agg(["first", "last", "size"])
    years = (span["size"] - 1) / TRADING_DAYS_PER_YEAR
    cagr = (span["last"] / span["first"]) ** (1 / years) - 1
    out = pd.DataFrame({"ticker": span.index, "annualised_return": cagr.to_numpy()})
    out["excess_over_etf"] = out["annualised_return"] - float(cagr[etf])
    return out
